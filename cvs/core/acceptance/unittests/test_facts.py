import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from unittest import mock

from cvs.core.acceptance import facts as facts_mod
from cvs.core.acceptance.facts import FACTS_NAME, FactsError, describe_age, prepare_facts

NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)


class FakeAttempt:
    def __init__(self, root):
        self.workspace = os.path.join(root, 'ws')
        os.makedirs(self.workspace)
        self.path = os.path.join(self.workspace, 'accept-1')
        self.config_gen_dir = os.path.join(self.path, 'gen')


def facts_document(cluster_sha, node='10.0.0.1', verified=True, generated_at='2026-12-08T10:00:00Z'):
    return {
        '_provenance': {
            'source_node': node,
            'source': 'golden_node' if verified else 'head_node',
            'verified': verified,
            'cluster_file_sha256': cluster_sha,
            'generated_at': generated_at,
        },
        'rocm_version': '6.4.1',
    }


class FactsCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.attempt = FakeAttempt(self.tmp.name)
        self.cluster = os.path.join(self.tmp.name, 'cluster.json')
        with open(self.cluster, 'w', encoding='utf-8') as handle:
            json.dump({'node_dict': {'10.0.0.1': {}, '10.0.0.2': {}}}, handle)
        with open(self.cluster, 'rb') as handle:
            self.cluster_sha = hashlib.sha256(handle.read()).hexdigest()
        self.workspace_file = os.path.join(self.attempt.workspace, FACTS_NAME)
        self.calls = []

    def write_facts(self, document, path=None):
        with open(path or self.workspace_file, 'w', encoding='utf-8') as handle:
            json.dump(document, handle)

    def fake_cvs(self, code=0, verified=True):
        def run(*args, env=None):
            if (env or {}).get('CVS_BETA') != '1':
                raise AssertionError('cvs generate must run with CVS_BETA=1')
            self.calls.append(list(args))
            if code == 0:
                node = args[args.index('--golden_node') + 1] if '--golden_node' in args else '10.0.0.1'
                self.write_facts(facts_document(self.cluster_sha, node, verified), args[args.index('-o') + 1])
            return code

        return mock.patch.object(facts_mod, 'run_cvs', side_effect=run)

    def prepare(self, **kwargs):
        out = io.StringIO()
        with redirect_stdout(out):
            result = prepare_facts(self.attempt, self.cluster, now=NOW, **kwargs)
        return result, out.getvalue()


class TestDetect(FactsCase):
    def test_missing_file_is_detected_into_the_workspace(self):
        with self.fake_cvs():
            result, out = self.prepare(golden_node='10.0.0.2')
        self.assertEqual(
            self.calls,
            [
                [
                    'generate',
                    'detected_config_json',
                    '--template',
                    os.path.join(self.attempt.workspace, 'detected_config_template.json'),
                    '--cluster_file',
                    self.cluster,
                    '--golden_node',
                    '10.0.0.2',
                    '-o',
                    self.workspace_file,
                ]
            ],
        )
        self.assertIn('Detecting the cluster facts', out)
        self.assertFalse(result.provenance['reused'])
        self.assertEqual(result.provenance['source_node'], '10.0.0.2')
        self.assertEqual(result.path, os.path.join(self.attempt.config_gen_dir, FACTS_NAME))
        with open(result.path, encoding='utf-8') as copy, open(self.workspace_file, encoding='utf-8') as original:
            self.assertEqual(copy.read(), original.read())

    def test_without_golden_node_the_flag_is_left_off(self):
        with self.fake_cvs(verified=False):
            result, _ = self.prepare()
        self.assertNotIn('--golden_node', self.calls[0])
        self.assertFalse(result.provenance['verified'])

    def test_detection_failure_stops(self):
        with self.fake_cvs(code=1), self.assertRaises(FactsError) as ctx:
            self.prepare()
        self.assertIn('fact detection failed (exit 1)', str(ctx.exception))

    def test_detection_that_writes_nothing_stops(self):
        with mock.patch.object(facts_mod, 'run_cvs', return_value=0), self.assertRaises(FactsError) as ctx:
            self.prepare()
        self.assertIn('cannot read', str(ctx.exception))

    def test_redetect_keeps_the_old_file(self):
        self.write_facts(facts_document('other-cluster'))
        with self.fake_cvs():
            result, out = self.prepare(redetect=True)
        self.assertEqual(len(self.calls), 1)
        kept = [n for n in os.listdir(self.attempt.workspace) if n.startswith('detected_config_inputs.')]
        self.assertEqual(len(kept), 2)
        self.assertIn('--redetect: kept the old facts file', out)
        self.assertEqual(result.provenance['cluster_file_sha256'], self.cluster_sha)

    def test_redetect_twice_keeps_both_old_files(self):
        self.write_facts(facts_document('a'))
        os.utime(self.workspace_file, (0, 0))
        facts_mod._set_aside(self.workspace_file)
        self.write_facts(facts_document('b'))
        os.utime(self.workspace_file, (0, 0))
        facts_mod._set_aside(self.workspace_file)
        self.assertEqual(len(os.listdir(self.attempt.workspace)), 2)


class TestReuse(FactsCase):
    def test_matching_file_is_reused_and_its_age_printed(self):
        self.write_facts(facts_document(self.cluster_sha))
        with self.fake_cvs():
            result, out = self.prepare()
        self.assertEqual(self.calls, [])
        self.assertTrue(result.provenance['reused'])
        self.assertEqual(result.provenance['file'], self.workspace_file)
        self.assertIn('Reusing', out)
        self.assertIn('detected 2 h ago', out)
        self.assertEqual(result.data['rocm_version'], '6.4.1')

    def test_golden_node_is_compared_only_when_given(self):
        self.write_facts(facts_document(self.cluster_sha, node='10.0.0.2'))
        self.prepare()
        with self.assertRaises(FactsError) as ctx:
            self.prepare(golden_node='10.0.0.1')
        self.assertIn('read from 10.0.0.2, not from --golden_node 10.0.0.1', str(ctx.exception))

    def test_other_cluster_file_stops_and_names_redetect(self):
        self.write_facts(facts_document('another'))
        with self.assertRaises(FactsError) as ctx:
            self.prepare()
        self.assertIn('different cluster file', str(ctx.exception))
        self.assertIn('--redetect', str(ctx.exception))

    def test_hand_written_file_is_reused_unverified(self):
        self.write_facts({'rocm_version': '6.4.1'})
        result, out = self.prepare()
        self.assertIn('has no _provenance', out)
        self.assertFalse(result.provenance['verified'])
        self.assertTrue(result.provenance['reused'])

    def test_hand_written_file_is_refused_with_golden_node(self):
        self.write_facts({'rocm_version': '6.4.1'})
        with self.assertRaises(FactsError) as ctx:
            self.prepare(golden_node='10.0.0.1')
        self.assertIn(
            'has no _provenance, so it cannot show it was read from --golden_node 10.0.0.1', str(ctx.exception)
        )

    def test_provenance_that_is_not_an_object_counts_as_missing(self):
        self.write_facts({'_provenance': 'by hand', 'rocm_version': '6.4.1'})
        result, out = self.prepare()
        self.assertIn('has no _provenance', out)
        self.assertFalse(result.provenance['verified'])

    def test_unverified_source_is_warned(self):
        self.write_facts(facts_document(self.cluster_sha, verified=False))
        _, out = self.prepare()
        self.assertIn('nobody vouched for', out)

    def test_unreadable_time_is_tolerated(self):
        self.write_facts(facts_document(self.cluster_sha, generated_at='yesterday'))
        _, out = self.prepare()
        self.assertNotIn('ago', out)

    def test_bad_file(self):
        with open(self.workspace_file, 'w', encoding='utf-8') as handle:
            handle.write('[1]')
        with self.assertRaises(FactsError):
            self.prepare()


class TestDescribeAge(unittest.TestCase):
    def test_units(self):
        self.assertEqual(describe_age(125), '2 min')
        self.assertEqual(describe_age(-5), '0 min')
        self.assertEqual(describe_age(5 * 3600), '5 h')
        self.assertEqual(describe_age(3 * 86400), '3 days')


class FakeJob:
    nodes = ['g38', 'g39']

    def node_list_sha256(self):
        return hashlib.sha256('\n'.join(self.nodes).encode('utf-8')).hexdigest()


class FakeTarget:
    job_id = '4813'
    scheduler = 'slurm'

    def __init__(self):
        self.job = FakeJob()
        self.nodes = FakeJob.nodes

    def step_prefix(self, name, gpus=True):
        return ['srun', '--jobid=4813', f'--job-name=cvs-accept:{name}']

    def step_environment(self, environ):
        return dict(environ)

    def cancel(self, name):
        pass


class TestDetectInJob(FactsCase):
    def setUp(self):
        super().setUp()
        self.target = FakeTarget()
        self.launches = []

    def fake_step(self, nodes=('g38', 'g39'), step_hash=None):
        def run(*args, env=None, prefix=None, on_interrupt=None):
            if (env or {}).get('CVS_BETA') != '1':
                raise AssertionError('cvs generate must run with CVS_BETA=1')
            self.calls.append(list(args))
            self.launches.append(prefix)
            template = args[args.index('--template') + 1]
            if '--local' not in args:
                with open(template, 'w', encoding='utf-8') as handle:
                    json.dump({'rocm_version': '<detect>'}, handle)
                return 0
            folder = args[args.index('--output_dir') + 1]
            os.makedirs(folder, exist_ok=True)
            for node in nodes:
                document = {
                    '_provenance': {
                        'source_node': node,
                        'source': 'local',
                        'verified': False,
                        'scheduler': 'slurm',
                        'job_id': '4813',
                        'node_list_sha256': step_hash or self.target.job.node_list_sha256(),
                        'generated_at': '2026-12-08T10:00:00Z',
                    },
                    'rocm_version': f'6.4.1-{node}',
                }
                self.write_facts(document, os.path.join(folder, f'{node}.json'))
            return 0

        return mock.patch.object(facts_mod, 'run_cvs', side_effect=run)

    def prepare_in_job(self, **kwargs):
        out = io.StringIO()
        with redirect_stdout(out):
            result = prepare_facts(self.attempt, None, now=NOW, target=self.target, **kwargs)
        return result, out.getvalue()

    def test_detected_as_a_step_on_every_node(self):
        with self.fake_step():
            result, out = self.prepare_in_job()
        template = os.path.join(self.attempt.workspace, facts_mod.TEMPLATE_NAME)
        folder = os.path.join(self.attempt.path, facts_mod.FACTS_DIR)
        self.assertEqual(self.calls[0], ['generate', 'detected_config_json', '--template', template])
        self.assertEqual(
            self.calls[1],
            ['generate', 'detected_config_json', '--local', '--template', template, '--output_dir', folder],
        )
        self.assertEqual(self.launches, [None, ['srun', '--jobid=4813', '--job-name=cvs-accept:facts']])
        self.assertEqual(result.data['rocm_version'], '6.4.1-g38')
        prov = result.provenance
        self.assertEqual((prov['source_node'], prov['source'], prov['verified']), ('g38', 'head_node', False))
        self.assertEqual((prov['scheduler'], prov['job_id']), ('slurm', '4813'))
        self.assertTrue(os.path.isfile(os.path.join(folder, 'g39.json')))
        self.assertIn('on every node of job 4813', out)

    def test_the_golden_nodes_file_is_used(self):
        with self.fake_step():
            result, _ = self.prepare_in_job(golden_node='g39')
        self.assertEqual(result.data['rocm_version'], '6.4.1-g39')
        self.assertEqual((result.provenance['source'], result.provenance['verified']), ('golden_node', True))

    def test_no_file_for_the_golden_node(self):
        with self.fake_step(nodes=('g38',)), self.assertRaises(FactsError) as ctx:
            self.prepare_in_job(golden_node='g39')
        self.assertIn('wrote no facts for g39; it wrote: g38.json', str(ctx.exception))

    def test_reused_only_on_the_same_nodes(self):
        with self.fake_step():
            self.prepare_in_job()
        self.calls.clear()
        with self.fake_step():
            result, out = self.prepare_in_job()
        self.assertEqual(self.calls, [])
        self.assertTrue(result.provenance['reused'])
        self.target.job.nodes = ['g40', 'g41']
        with self.fake_step(), self.assertRaises(FactsError) as ctx:
            self.prepare_in_job()
        self.assertIn("it was read on other nodes than this job's", str(ctx.exception))

    def test_an_ssh_mode_file_is_not_reused_in_a_job(self):
        self.write_facts(facts_document(self.cluster_sha))
        with self.fake_step(), self.assertRaises(FactsError) as ctx:
            self.prepare_in_job()
        self.assertIn("other nodes than this job's", str(ctx.exception))


class TestJobProvenance(TestDetectInJob):
    def test_a_file_without_provenance_is_not_reused_in_a_job(self):
        self.write_facts({'rocm_version': '6.4.1'})
        with self.fake_step(), self.assertRaises(FactsError) as ctx:
            self.prepare_in_job()
        self.assertIn('cannot show it was read on the nodes of this job', str(ctx.exception))

    def test_fresh_facts_from_other_nodes_are_refused(self):
        with self.fake_step(step_hash='hash-of-other-nodes'), self.assertRaises(FactsError) as ctx:
            self.prepare_in_job()
        self.assertIn('did not run in slurm job 4813 on the nodes checked', str(ctx.exception))


class TestNodeFactsFile(unittest.TestCase):
    def test_found_by_name_or_by_short_name(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('g38.json', 'g39.cluster.example.json'):
                open(os.path.join(folder, name), 'w', encoding='utf-8').close()
            self.assertEqual(os.path.basename(facts_mod._node_facts_file(folder, 'g38')), 'g38.json')
            self.assertEqual(os.path.basename(facts_mod._node_facts_file(folder, 'g39')), 'g39.cluster.example.json')
            self.assertEqual(os.path.basename(facts_mod._node_facts_file(folder, 'g38.cluster.example')), 'g38.json')
            with self.assertRaises(FactsError) as ctx:
                facts_mod._node_facts_file(folder, 'g40')
            self.assertIn('wrote no facts for g40; it wrote: g38.json, g39.cluster.example.json', str(ctx.exception))

    def test_two_long_names_are_not_one_host(self):
        with tempfile.TemporaryDirectory() as folder:
            open(os.path.join(folder, 'g38.b.example.json'), 'w', encoding='utf-8').close()
            with self.assertRaises(FactsError):
                facts_mod._node_facts_file(folder, 'g38.a.example')

    def test_two_files_with_the_same_short_name_are_not_guessed(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('g38.a.json', 'g38.b.json'):
                open(os.path.join(folder, name), 'w', encoding='utf-8').close()
            with self.assertRaises(FactsError):
                facts_mod._node_facts_file(folder, 'g38')


class TestJobIdentity(TestDetectInJob):
    def test_a_long_hostname_is_saved_under_the_jobs_name_and_reused(self):
        def long_names(*args, env=None, prefix=None, on_interrupt=None):
            code = run(*args, env=env, prefix=prefix, on_interrupt=on_interrupt)
            folder = args[args.index('--output_dir') + 1] if '--output_dir' in args else None
            if folder:
                path = os.path.join(folder, 'g39.json')
                os.rename(path, os.path.join(folder, 'g39.cluster.example.json'))
            return code

        with self.fake_step() as fake:
            run = fake.side_effect
            fake.side_effect = long_names
            result, _ = self.prepare_in_job(golden_node='g39')
        self.assertEqual(result.provenance['source_node'], 'g39')
        with self.fake_step():
            result, _ = self.prepare_in_job(golden_node='g39')
        self.assertTrue(result.provenance['reused'])

    def test_fresh_facts_from_another_job_or_scheduler_are_refused(self):
        for key, value in (('job_id', '99'), ('scheduler', 'spur')):
            with self.subTest(key=key):
                original = self.fake_step

                def patched(nodes=('g38', 'g39'), step_hash=None, key=key, value=value):
                    patcher = original(nodes, step_hash)
                    inner = patcher.kwargs['side_effect']

                    def run(*args, **kwargs):
                        code = inner(*args, **kwargs)
                        if '--output_dir' in args:
                            folder = args[args.index('--output_dir') + 1]
                            for name in os.listdir(folder):
                                path = os.path.join(folder, name)
                                with open(path, encoding='utf-8') as handle:
                                    document = json.load(handle)
                                document['_provenance'][key] = value
                                self.write_facts(document, path)
                        return code

                    return mock.patch.object(facts_mod, 'run_cvs', side_effect=run)

                if os.path.exists(self.workspace_file):
                    os.remove(self.workspace_file)
                with patched(), self.assertRaises(FactsError) as ctx:
                    self.prepare_in_job()
                self.assertIn(f"'{key}': '{value}'", str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
