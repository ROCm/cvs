import os
import unittest

from cvs.cli_plugins.list_plugin import ListPlugin
from cvs.core.acceptance import manifest as mf
from cvs.core.acceptance.plan import SETUP_TESTS, build_plan, runs_whole
from cvs.core.acceptance.unittests.fixtures import SUITES, AcceptanceCase, base_manifest, requirement


def multi_suite_manifest():
    data = base_manifest()
    data['acceptance_check_list'] = [
        {'REQ_ID': 'R-1', 'enabled': True},
        {'REQ_ID': 'R-2', 'enabled': True},
        {'REQ_ID': 'R-3', 'enabled': True},
        {'REQ_ID': 'R-4', 'enabled': False, '_reason': 'later'},
        {'REQ_ID': 'R-5', 'enabled': True},
    ]
    data['guide_requirements'] = {
        'R-1': requirement('suite_a', ['test_a']),
        'R-2': requirement('rvs_cvs', ['test_rvs_level_config']),
        'R-3': requirement('suite_a', ['test_b']),
        'R-4': requirement('suite_b', ['test_c']),
        'R-5': requirement('rccl_perf', ['test_rccl_perf[all_reduce_perf]']),
    }
    config = {'config_file': 'a_config.json', 'config_overrides': {}}
    data['suite_inputs'] = {
        name: dict(config) for name in ('suite_a', 'suite_b', 'rvs_cvs', 'rccl_perf', 'install_rvs', 'install_ompi')
    }
    data['suite_inputs']['install_rccl_tests'] = dict(config)
    return data


class TestBuildPlan(AcceptanceCase):
    def test_suites_in_first_use_order_with_their_requirements(self):
        plan = build_plan(self.load(multi_suite_manifest()))
        self.assertEqual([run.suite for run in plan.suites], ['suite_a', 'rvs_cvs', 'rccl_perf'])
        self.assertEqual([req.req_id for req in plan.suites[0].requirements], ['R-1', 'R-3'])
        self.assertTrue(all(not run.installer for run in plan.suites))

    def test_suite_with_only_disabled_requirements_does_not_run(self):
        plan = build_plan(self.load(multi_suite_manifest()))
        self.assertNotIn('suite_b', [run.suite for run in plan.runs])
        self.assertEqual([req.req_id for req in plan.disabled], ['R-4'])

    def test_installers_first_once_each(self):
        plan = build_plan(self.load(multi_suite_manifest()))
        self.assertEqual([run.suite for run in plan.installers], ['install_rvs', 'install_ompi', 'install_rccl_tests'])
        self.assertTrue(all(run.installer and run.installers == () for run in plan.installers))
        self.assertEqual(plan.runs[:3], plan.installers)
        self.assertEqual(plan.suites[2].installers, ('install_ompi', 'install_rccl_tests'))

    def test_missing_installer_input_names_the_suite_needing_it(self):
        data = multi_suite_manifest()
        del data['suite_inputs']['install_ompi']
        with self.assertRaises(mf.ManifestError) as ctx:
            build_plan(self.load(data))
        self.assertIn('installer install_ompi (needed by rccl_perf) has no suite_inputs entry', str(ctx.exception))

    def test_installer_overrides_are_checked(self):
        data = multi_suite_manifest()
        data['suite_inputs']['install_rvs']['config_overrides'] = {'nope.key': 1}
        with self.assertRaises(mf.ManifestError) as ctx:
            build_plan(self.load(data))
        self.assertIn('suite_inputs.install_rvs.config_overrides', str(ctx.exception))

    def test_tests_are_the_union_in_first_named_order(self):
        data = multi_suite_manifest()
        data['guide_requirements']['R-3']['tests'] = ['test_b', 'test_a', 'test_c']
        plan = build_plan(self.load(data))
        self.assertEqual(plan.suites[0].tests, ['test_a', 'test_b', 'test_c'])
        self.assertIsNone(plan.installers[0].tests)

    def test_setup_and_report_tests_join_a_selection(self):
        plan = build_plan(self.load(multi_suite_manifest()))
        rccl = plan.suites[2]
        self.assertEqual(rccl.tests, ['test_rccl_perf[all_reduce_perf]'])
        self.assertEqual(rccl.setup_tests, list(SETUP_TESTS['rccl_perf']))
        self.assertEqual(rccl.selection, rccl.tests + list(SETUP_TESTS['rccl_perf']))
        self.assertEqual(plan.suites[0].setup_tests, [])
        self.assertIn('setup and report tests: test_collect_hostinfo', plan.describe())

    def test_a_setup_test_a_requirement_names_is_not_repeated(self):
        data = multi_suite_manifest()
        data['guide_requirements']['R-5']['tests'] = ['test_rccl_perf', 'test_gen_graph']
        rccl = build_plan(self.load(data)).suites[2]
        self.assertEqual(rccl.selection.count('test_gen_graph'), 1)
        self.assertNotIn('test_gen_graph', rccl.setup_tests)

    def test_whole_suite_adds_no_setup_tests(self):
        data = multi_suite_manifest()
        data['guide_requirements']['R-5']['tests'] = ['*']
        rccl = build_plan(self.load(data)).suites[2]
        self.assertEqual((rccl.setup_tests, rccl.selection), ([], None))

    def test_setup_tests_exist_in_their_suites(self):
        listing = ListPlugin()
        for suite, tests in SETUP_TESTS.items():
            path = listing.get_test_file(listing._find_test(suite))
            with open(path, encoding='utf-8') as handle:
                source = handle.read()
            for test in tests:
                self.assertIn(f'def {test}(', source, f'{suite}: {test}')

    def test_workload_suites_run_whole(self):
        for suite in ('jaxmaxtext_single', 'torchtitan_single', 'megatron_distributed', 'vllm_single', 'aorta_single'):
            self.assertTrue(runs_whole(suite), suite)
        for suite in ('host_configs_cvs', 'preflight_checks', 'rccl_perf', 'suite_a'):
            self.assertFalse(runs_whole(suite), suite)

    def test_prerequisites_companions_and_legacy_names(self):
        self.write_json('p_config.json', {'p': {'level': 1}})
        data = base_manifest()
        data['guide_requirements']['R-1'] = requirement(
            'preflight_checks', ['test_node_smoke_tier2', 'test_tier3_info']
        )
        data['suite_inputs'] = {'preflight_checks': {'config_file': 'p_config.json'}}
        run = build_plan(self.load(data, suites=SUITES | {'preflight_checks'})).suites[0]
        self.assertEqual(run.tests, ['test_node_smoke_tier2', 'test_node_smoke_tier3'])
        self.assertEqual(run.setup_tests, ['test_generate_preflight_report', 'test_node_smoke_tier1'])
        self.assertEqual(
            run.selection,
            [
                'test_node_smoke_tier2',
                'test_node_smoke_tier2_check',
                'test_node_smoke_tier3',
                'test_node_smoke_tier3_check',
                'test_generate_preflight_report',
                'test_node_smoke_tier1',
                'test_node_smoke_tier1_check',
            ],
        )

    def test_the_suites_own_config_keeps_the_bare_name(self):
        self.write_json('single.json', {'a': {'level': 1}})
        data = multi_suite_manifest()
        data['guide_requirements']['R-1']['config_file'] = 'single.json'
        names = [run.name for run in build_plan(self.load(data)).suites]
        self.assertEqual(names, ['suite_a__single', 'rvs_cvs', 'suite_a', 'rccl_perf'])

    def test_a_suite_with_no_config_stops_cleanly(self):
        data = multi_suite_manifest()
        data['suite_inputs']['suite_a'] = {'config_overrides': {}}
        with self.assertRaises(mf.ManifestError) as ctx:
            build_plan(self.load(data))
        self.assertIn('suite_inputs.suite_a: needs a config_file (for R-1)', str(ctx.exception))

    def test_training_suites_always_run_whole(self):
        data = multi_suite_manifest()
        data['guide_requirements']['R-2'] = requirement('jaxmaxtext_single', ['test_metric'])
        data['suite_inputs']['jaxmaxtext_single'] = {'config_file': 'a_config.json'}
        plan = build_plan(self.load(data, suites=SUITES | {'jaxmaxtext_single'}))
        run = next(r for r in plan.suites if r.suite == 'jaxmaxtext_single')
        self.assertEqual((run.tests, run.selection, run.setup_tests), (None, None, []))

    def test_whole_suite_from_any_requirement(self):
        data = multi_suite_manifest()
        data['guide_requirements']['R-3']['tests'] = ['*']
        plan = build_plan(self.load(data))
        self.assertIsNone(plan.suites[0].tests)
        self.assertIn('tests: whole suite', plan.describe())

    def test_requirement_with_its_own_config_adds_a_run(self):
        self.write_json('single.json', {'a': {'level': 1}})
        data = multi_suite_manifest()
        data['suite_inputs']['suite_a']['config_overrides'] = {'level': 3}
        data['guide_requirements']['R-3']['config_file'] = 'single.json'
        plan = build_plan(self.load(data))
        self.assertEqual([run.name for run in plan.suites], ['suite_a', 'rvs_cvs', 'suite_a__single', 'rccl_perf'])
        variant = plan.suites[2]
        self.assertEqual((variant.suite, variant.inputs.config_file), ('suite_a', 'single.json'))
        self.assertEqual(variant.inputs.config_overrides, {'level': 3})
        self.assertEqual([req.req_id for req in variant.requirements], ['R-3'])
        self.assertIs(plan.run_of(plan.manifest.requirements[2]), variant)
        self.assertIsNone(plan.run_of(plan.manifest.requirements[3]))

    def test_requirement_naming_the_suites_own_config_shares_its_run(self):
        data = multi_suite_manifest()
        data['guide_requirements']['R-3']['config_file'] = 'a_config.json'
        self.assertEqual(len(build_plan(self.load(data)).suites), 3)

    def test_own_config_is_checked(self):
        data = multi_suite_manifest()
        data['guide_requirements']['R-3']['config_file'] = 'absent.json'
        with self.assertRaises(mf.ManifestError) as ctx:
            build_plan(self.load(data))
        self.assertIn('cannot read', str(ctx.exception))

    def test_second_run_names_stay_unique(self):
        for name in ('x.json', 'sub/x.json'):
            if '/' in name:
                os.makedirs(os.path.join(self.dir, 'sub'), exist_ok=True)
            self.write_json(name, {'a': {'level': 1}})
        data = multi_suite_manifest()
        data['acceptance_check_list'].append({'REQ_ID': 'R-6', 'enabled': True})
        data['guide_requirements']['R-6'] = requirement('suite_a', ['test_z'])
        data['guide_requirements']['R-3']['config_file'] = 'x.json'
        data['guide_requirements']['R-6']['config_file'] = 'sub/x.json'
        names = [run.name for run in build_plan(self.load(data)).suites]
        self.assertEqual(names, ['suite_a', 'rvs_cvs', 'suite_a__x', 'rccl_perf', 'suite_a__x-2'])

    def test_skip_install_needs_no_installer_inputs(self):
        data = multi_suite_manifest()
        del data['suite_inputs']['install_ompi']
        data['suite_inputs']['install_rvs']['config_overrides'] = {'nope.key': 1}
        plan = build_plan(self.load(data), skip_install=True)
        self.assertEqual([run.suite for run in plan.installers], ['install_rvs', 'install_ompi', 'install_rccl_tests'])
        self.assertTrue(all(run.skipped for run in plan.installers))
        self.assertEqual(plan.active_runs, plan.suites)
        self.assertIn('install_ompi  (for rccl_perf, skipped: --skip_install)', plan.describe())

    def test_skip_install_still_checks_the_suites(self):
        data = multi_suite_manifest()
        data['suite_inputs']['rvs_cvs']['config_overrides'] = {'nope.key': 1}
        with self.assertRaises(mf.ManifestError):
            build_plan(self.load(data), skip_install=True)

    def test_nothing_enabled_gives_an_empty_plan(self):
        data = base_manifest()
        data['acceptance_check_list'][0]['enabled'] = False
        plan = build_plan(self.load(data))
        self.assertEqual(plan.runs, [])
        self.assertIn('0 suite run(s)', plan.describe())

    def test_describe(self):
        text = build_plan(self.load(multi_suite_manifest())).describe()
        self.assertIn('3 installer(s), 3 suite run(s), 4 of 5 requirements enabled', text)
        self.assertIn('1. install_rvs  (for rvs_cvs)', text)
        self.assertIn('2. install_ompi  (for rccl_perf)', text)
        self.assertIn('1. suite_a  config a_config.json', text)
        self.assertIn('tests: test_a, test_b', text)
        self.assertIn('R-3: test_b', text)
        self.assertIn('Disabled: R-4', text)


class TestShippedPlan(unittest.TestCase):
    def test_mi325x_plan(self):
        manifest = mf.load_manifest(os.path.join(mf.shipped_manifest_dir(), 'mi325x_acceptance_manifest_v1.json'))
        plan = build_plan(manifest)
        self.assertEqual(
            [run.suite for run in plan.suites],
            [
                'host_configs_cvs',
                'preflight_checks',
                'rvs_cvs',
                'csp_qual_agfhc',
                'jaxmaxtext_single',
                'jaxmaxtext_distributed',
                'transferbench_cvs',
                'rocblas_cvs',
            ],
        )
        self.assertEqual(
            [run.suite for run in plan.installers],
            ['install_rvs', 'install_agfhc', 'install_transferbench', 'install_rocblas'],
        )
        self.assertEqual(sum(len(run.requirements) for run in plan.suites), 26)


if __name__ == '__main__':
    unittest.main()
