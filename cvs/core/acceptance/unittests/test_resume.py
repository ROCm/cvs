'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Unit tests for acceptance resume and failed-test re-execution.
'''

import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from cvs.core.acceptance import runner
from cvs.core.acceptance.attempt import MANIFEST_COPY, SUMMARY_NAME, Attempt
from cvs.core.acceptance.outcome import REQ_DISABLED, REQ_FAILED, REQ_NOT_RUN, REQ_PASSED, REQ_SKIPPED
from cvs.core.acceptance.plan import SuiteRun, build_plan
from cvs.core.acceptance.resume import (
    ResumeError,
    build_subset_cluster,
    check_subset_guard,
    compile_summary,
    extract_failed_nodes,
    is_cluster_wide,
    latest_report_dirs,
    load_prior_summary,
    parse_csv_arg,
    select_requirements,
)
from cvs.core.acceptance.summary import display_verdict


def _fake_manifest(reqs):
    return SimpleNamespace(
        path='/tmp/m.json',
        sha256='sha-new',
        canonical=None,
        is_custom=False,
        requirements=reqs,
        enabled_requirements=[r for r in reqs if r.enabled],
    )


def _fake_req(req_id, suite='host_configs_cvs', enabled=True, kind='Required'):
    return SimpleNamespace(
        req_id=req_id,
        suite=suite,
        enabled=enabled,
        kind=kind,
        counts_toward_gate=enabled and kind == 'Required',
        block={'REQ_ID': req_id},
    )


class TestParseCsvArg(unittest.TestCase):
    def test_splits_strips_and_deduplicates(self):
        self.assertEqual(parse_csv_arg(' A , B, A , , C '), ['A', 'B', 'C'])
        self.assertEqual(parse_csv_arg(''), [])
        self.assertEqual(parse_csv_arg(None), [])


class TestAttemptForRerun(unittest.TestCase):
    def test_creates_incrementing_rerun_dirs_with_root_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, 'accept-20261221-100000')
            os.mkdir(root)
            first = Attempt.for_rerun(root)
            second = Attempt.for_rerun(root)
            dry = Attempt.for_rerun(root, dry_run=True)

            self.assertEqual(first.rerun_id, 'rerun-01')
            self.assertEqual(second.rerun_id, 'rerun-02')
            self.assertEqual(dry.rerun_id, 'rerun-01-dry_run')
            self.assertEqual(first.root, os.path.abspath(root))
            self.assertEqual(first.summary_path, os.path.join(os.path.abspath(root), SUMMARY_NAME))
            self.assertEqual(
                first.relative(first.junit_path('host')), os.path.join('reruns', 'rerun-01', 'junit', 'host.xml')
            )


class TestLoadPriorSummary(unittest.TestCase):
    def test_errors_on_missing_dir_summary_or_manifest_and_follows_latest_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ResumeError):
                load_prior_summary(os.path.join(tmp, 'missing'))
            with self.assertRaises(ResumeError):
                load_prior_summary(tmp)
            with open(os.path.join(tmp, SUMMARY_NAME), 'w', encoding='utf-8') as handle:
                json.dump({'results': {}}, handle)
            with self.assertRaises(ResumeError):
                load_prior_summary(tmp)
            with open(os.path.join(tmp, MANIFEST_COPY), 'w', encoding='utf-8') as handle:
                handle.write('{}')
            data, manifest_path = load_prior_summary(tmp)
            self.assertEqual(
                (data, manifest_path), ({'results': {}}, os.path.join(os.path.abspath(tmp), MANIFEST_COPY))
            )
            os.makedirs(os.path.join(tmp, 'reruns', 'rerun-01'))
            latest = os.path.join(tmp, 'reruns', 'rerun-01', MANIFEST_COPY)
            with open(latest, 'w', encoding='utf-8') as handle:
                handle.write('{}')
            with open(os.path.join(tmp, SUMMARY_NAME), 'w', encoding='utf-8') as handle:
                json.dump({'results': {}, 'manifest': {'copy': 'reruns/rerun-01/acceptance_manifest.json'}}, handle)
            _, resolved = load_prior_summary(tmp)
            self.assertEqual(resolved, os.path.abspath(latest))


class TestSelectRequirements(unittest.TestCase):
    def setUp(self):
        self.manifest = _fake_manifest(
            [
                _fake_req('R-PASS'),
                _fake_req('R-FAIL'),
                _fake_req('R-SKIP'),
                _fake_req('R-NOTRUN'),
                _fake_req('R-DIS', enabled=False),
            ]
        )
        self.prior = {
            'results': {
                'R-PASS': {'status': REQ_PASSED},
                'R-FAIL': {'status': REQ_FAILED},
                'R-SKIP': {'status': REQ_SKIPPED},
                'R-NOTRUN': {'status': REQ_NOT_RUN},
                'R-DIS': {'status': REQ_DISABLED},
            }
        }

    def test_default_selects_all_non_passing_enabled(self):
        self.assertEqual(select_requirements(self.prior, self.manifest), ['R-FAIL', 'R-SKIP', 'R-NOTRUN'])

    def test_raises_when_all_passed_and_none_requested(self):
        all_passed = {'results': {r.req_id: {'status': REQ_PASSED} for r in self.manifest.enabled_requirements}}
        with self.assertRaisesRegex(ResumeError, 'already passed'):
            select_requirements(all_passed, self.manifest)

    def test_explicit_requested_validates_unknown_and_disabled(self):
        self.assertEqual(select_requirements(self.prior, self.manifest, ['R-PASS']), ['R-PASS'])
        with self.assertRaisesRegex(ResumeError, 'unknown'):
            select_requirements(self.prior, self.manifest, ['R-NOPE'])
        with self.assertRaisesRegex(ResumeError, 'disabled'):
            select_requirements(self.prior, self.manifest, ['R-DIS'])


class TestSubsetNodesAndGuard(unittest.TestCase):
    def test_build_subset_cluster_and_validations(self):
        cluster = {'head_node_dict': {'mgmt_ip': 'n1'}, 'node_dict': {'n1': {'ip': '1'}, 'n2': {'ip': '2'}}}
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, 'subset.json')
            subset, path = build_subset_cluster(cluster, ['n2'], ['n1', 'n2'], dest)
            self.assertEqual(path, dest)
            self.assertEqual(list(subset['node_dict'].keys()), ['n2'])
            with self.assertRaisesRegex(ResumeError, 'not found in cluster file'):
                build_subset_cluster(cluster, ['n3'], ['n1', 'n2'], dest)
            with self.assertRaisesRegex(ResumeError, 'not in the original attempt cluster'):
                build_subset_cluster(cluster, ['n2'], ['n1'], dest)

    def test_subset_guard_blocks_cluster_wide_and_allows_node_level(self):
        node_run = SuiteRun('host_configs_cvs', None, requirements=[_fake_req('MI325X-SN-01')])
        drift_run = SuiteRun(
            'version_compatibility_check',
            None,
            requirements=[_fake_req('MI325X-VER-01', 'version_compatibility_check')],
        )
        mn_run = SuiteRun('custom_suite', None, requirements=[_fake_req('MI325X-MN-04', 'custom_suite')])

        self.assertFalse(is_cluster_wide(node_run))
        self.assertTrue(is_cluster_wide(drift_run))
        self.assertTrue(is_cluster_wide(mn_run))

        # Node-level suite on subset passes guard.
        check_subset_guard(SimpleNamespace(suites=[node_run]), ['n2'], ['n1', 'n2'])
        # Cluster-wide suite on full cluster passes guard.
        check_subset_guard(SimpleNamespace(suites=[drift_run]), ['n1', 'n2'], ['n1', 'n2'])
        # Cluster-wide suite on strict subset raises ResumeError.
        with self.assertRaisesRegex(ResumeError, 'cluster-wide'):
            check_subset_guard(SimpleNamespace(suites=[node_run, drift_run]), ['n2'], ['n1', 'n2'])


class TestExtractFailedNodes(unittest.TestCase):
    def test_extracts_failed_nodes_from_status_matrix_deck(self):
        with tempfile.TemporaryDirectory() as tmp:
            html_dir = os.path.join(tmp, 'host_configs_cvs_html')
            os.makedirs(html_dir)
            deck = {
                'schema_version': 1,
                'suite_id': 'host_configs_cvs',
                'deck_profile': 'host_configs_cvs_rundeck',
                'overall_status': 'fail',
                'report': {'title': 'Host'},
                'datasets': {
                    'status_matrix': {
                        'grid': {
                            'node-a': {'check1': {'status': 'pass'}},
                            'node-b': {'check1': {'status': 'fail'}, 'check2': {'status': 'pass'}},
                            'node-c': {'check1': {'status': 'fail'}},
                        }
                    }
                },
            }
            with open(os.path.join(html_dir, 'host_configs_run_deck.json'), 'w', encoding='utf-8') as handle:
                json.dump(deck, handle)
            self.assertEqual(extract_failed_nodes(tmp), ['node-b', 'node-c'])
            self.assertEqual(extract_failed_nodes(os.path.join(tmp, 'missing')), [])


def _prior_summary(manifest_path, sha, results, suite_runs):
    return {
        'schema_version': 1,
        'manifest': {'file': manifest_path, 'copy': MANIFEST_COPY, 'sha256': sha},
        'label': 'AMD Acceptance',
        'gate': False,
        'display_verdict': 'AMD Acceptance — FAILED',
        'readiness': {'requirements_enabled': len(results), 'requirements_passed': 1, 'requirements_failed': 1},
        'failed_requirements': [k for k, v in results.items() if v.get('status') == REQ_FAILED],
        'skipped_requirements': [],
        'failed_nodes': ['n2'],
        'results': results,
        'suite_coverage': {},
        'suite_runs': suite_runs,
        'evidence': {'test_environment': {'started_at': 't0', 'finished_at': 't1', 'cluster': {'nodes': ['n1', 'n2']}}},
    }


class TestCompileSummary(unittest.TestCase):
    def test_merges_results_preserves_history_and_recomputes_gate(self):
        manifest = _fake_manifest([_fake_req('R1', 's1'), _fake_req('R2', 's2')])
        prior = _prior_summary(
            '/m.json',
            'sha-1',
            {
                'R1': {'REQ_ID': 'R1', 'status': REQ_PASSED, 'failed_nodes': []},
                'R2': {'REQ_ID': 'R2', 'status': REQ_FAILED, 'failed_nodes': ['n2']},
            },
            [
                {'order': 1, 'name': 's1', 'installer': False, 'run_dir': 'suites/s1/run1'},
                {'order': 2, 'name': 's2', 'installer': False, 'run_dir': 'suites/s2/run1'},
            ],
        )
        new_summary = {
            'manifest': {'file': '/m.json', 'copy': 'reruns/rerun-01/acceptance_manifest.json', 'sha256': 'sha-1'},
            'label': 'AMD Acceptance',
            'interrupted': False,
            'results': {
                'R1': {'REQ_ID': 'R1', 'status': REQ_NOT_RUN, 'failed_nodes': []},
                'R2': {'REQ_ID': 'R2', 'status': REQ_PASSED, 'failed_nodes': []},
            },
            'suite_coverage': {'s2': {'suite': 's2', 'suite_status': REQ_PASSED}},
            'suite_runs': [{'order': 1, 'name': 's2', 'installer': False, 'run_dir': 'reruns/rerun-01/suites/s2/run2'}],
            'evidence': {'test_environment': {'started_at': 't2', 'finished_at': 't3'}},
        }

        compiled = compile_summary(prior, new_summary, manifest, 'rerun-01', ['R2'], ['n2'], display_verdict)
        self.assertTrue(compiled['gate'])
        self.assertEqual(compiled['failed_requirements'], [])
        self.assertEqual(compiled['failed_nodes'], [])
        self.assertEqual(
            (compiled['results']['R1']['status'], compiled['results']['R1']['pass_id']), (REQ_PASSED, 'initial')
        )
        self.assertEqual(
            (compiled['results']['R2']['status'], compiled['results']['R2']['pass_id']), (REQ_PASSED, 'rerun-01')
        )
        self.assertEqual(compiled['results']['R2']['previous_statuses'], [{'pass_id': 'initial', 'status': REQ_FAILED}])
        self.assertEqual([h['pass_id'] for h in compiled['history']], ['initial', 'rerun-01'])
        self.assertEqual(
            [r['run_dir'] for r in compiled['suite_runs']], ['suites/s1/run1', 'reruns/rerun-01/suites/s2/run2']
        )

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'suites', 's1', 'run1'))
            os.makedirs(os.path.join(tmp, 'reruns', 'rerun-01', 'suites', 's2', 'run2'))
            att = Attempt(os.path.dirname(tmp), os.path.join(tmp, 'reruns', 'rerun-01'), root=tmp, rerun_id='rerun-01')
            self.assertEqual(
                latest_report_dirs(att, compiled),
                [
                    os.path.join(tmp, 'suites', 's1', 'run1'),
                    os.path.join(tmp, 'reruns', 'rerun-01', 'suites', 's2', 'run2'),
                ],
            )


_SHIPPED_MANIFEST = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        '..',
        '..',
        '..',
        'input',
        'acceptance_manifest',
        'mi325x_acceptance_manifest_v1.json',
    )
)


class TestPlanFilteringAndRunnerValidation(unittest.TestCase):
    def _args(self, **overrides):
        base = dict(
            manifest='m.json',
            cluster_file='c.json',
            job_id=None,
            workspace=None,
            config_gen_dir=None,
            golden_node=None,
            redetect=False,
            skip_install=False,
            fail_fast=False,
            dry_run=True,
            resume=None,
            requirements=None,
            nodes=None,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_runner_rejects_resume_only_flags_without_resume(self):
        with self.assertRaisesRegex(runner.AcceptError, 'only be used with --resume'):
            runner.prepare(self._args(requirements='R1'))

    def test_runner_requires_manifest_without_resume(self):
        with self.assertRaisesRegex(runner.AcceptError, '--manifest is required'):
            runner.prepare(self._args(manifest=None))

    def test_build_plan_only_requirements_filters_suites(self):
        from cvs.core.acceptance.manifest import load_manifest

        manifest = load_manifest(_SHIPPED_MANIFEST)
        full = build_plan(manifest, skip_install=True)
        filtered = build_plan(manifest, skip_install=True, only_requirements=['MI325X-SN-01'])
        self.assertGreater(len(full.suites), len(filtered.suites))
        self.assertEqual([r.req_id for r in filtered.suites[0].requirements], ['MI325X-SN-01'])

    def test_run_acceptance_resume_compiles_summary_and_rebuilds_report(self):
        from cvs.core.acceptance.manifest import load_manifest
        from cvs.core.acceptance.outcome import RequirementResult

        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, 'accept-20261221-100000')
            os.makedirs(os.path.join(root, 'suites', 'host_configs_cvs', 'run1'))
            with open(os.path.join(root, MANIFEST_COPY), 'wb') as handle:
                handle.write(Path(_SHIPPED_MANIFEST).read_bytes())
            cluster = os.path.join(tmp, 'cluster.json')
            with open(cluster, 'w', encoding='utf-8') as handle:
                json.dump({'head_node_dict': {'mgmt_ip': 'n1'}, 'node_dict': {'n1': {}, 'n2': {}}}, handle)
            manifest = load_manifest(_SHIPPED_MANIFEST)
            results = {}
            for req in manifest.requirements:
                failed = req.req_id == 'MI325X-SN-01'
                status = REQ_FAILED if failed else (REQ_DISABLED if not req.enabled else REQ_PASSED)
                results[req.req_id] = {
                    'REQ_ID': req.req_id,
                    'status': status,
                    'failed_nodes': ['n2'] if failed else [],
                }
            run = {
                'order': 1,
                'name': 'host_configs_cvs',
                'installer': False,
                'run_dir': 'suites/host_configs_cvs/run1',
            }
            with open(os.path.join(root, SUMMARY_NAME), 'w', encoding='utf-8') as handle:
                json.dump(_prior_summary(_SHIPPED_MANIFEST, manifest.sha256, results, [run]), handle)

            def execute(plan, attempt, run_cluster, fail_fast, target=None):
                run_dir = os.path.join(attempt.suite_workspace('host_configs_cvs'), 'run2')
                os.makedirs(run_dir)
                rec = SimpleNamespace(
                    run=plan.suites[0],
                    status='passed',
                    reason=None,
                    exit_code=0,
                    step=None,
                    started=True,
                    started_at='t2',
                    finished_at='t3',
                    run_dir=run_dir,
                    junit=None,
                    bundle=None,
                )
                return SimpleNamespace(records=[rec], interrupted=False, describe=lambda: 'ok')

            def judge(plan, execution):
                out = {}
                for req in plan.manifest.requirements:
                    if req.req_id == 'MI325X-SN-01':
                        status = REQ_PASSED
                    elif req.enabled:
                        status = REQ_NOT_RUN
                    else:
                        status = REQ_DISABLED
                    out[req.req_id] = RequirementResult(status)
                return SimpleNamespace(results=out, cases={}, outcomes={'host_configs_cvs': REQ_PASSED})

            args = self._args(
                manifest=None,
                cluster_file=cluster,
                workspace=tmp,
                skip_install=True,
                dry_run=False,
                resume=root,
                nodes='n2',
            )
            facts = SimpleNamespace(path=cluster, data={}, provenance={})
            with (
                mock.patch.object(runner, 'report_available', return_value=True),
                mock.patch.object(runner, 'prepare_facts', return_value=facts),
                mock.patch.object(runner, 'generate_configs', return_value=[]),
                mock.patch.object(runner, 'unresolved_fields', return_value=[]),
                mock.patch.object(runner, 'check_selections'),
                mock.patch.object(runner, 'execute_plan', side_effect=execute),
                mock.patch.object(runner, 'judge', side_effect=judge),
                mock.patch.object(runner, 'runs_without_deck', return_value=[]),
                mock.patch.object(runner, 'build_report', return_value=(os.path.join(root, 'report'), 0)) as built,
            ):
                self.assertEqual(runner.run_acceptance(args), runner.EXIT_PASSED)
            with open(os.path.join(root, SUMMARY_NAME), encoding='utf-8') as handle:
                compiled = json.load(handle)
            self.assertTrue(compiled['gate'])
            self.assertEqual(compiled['results']['MI325X-SN-01']['pass_id'], 'rerun-01')
            self.assertIn('rerun-01', built.call_args.kwargs['log_dirs'][0])


if __name__ == '__main__':
    unittest.main()
