import os
import tempfile
import unittest
from unittest import mock

from cvs.core.acceptance import evidence as ev
from cvs.core.acceptance.job import JobTarget
from cvs.core.schedulers.slurm_job import Job


class FakeManifest:
    sha256 = 'abc'
    bkc = {'rocm_version': '6.4.1', 'sbios': '<amd-pending: s>'}


class FakeFacts:
    def __init__(self, path, data):
        self.path = path
        self.data = data


class TestGit(unittest.TestCase):
    def test_git_output_and_failures(self):
        with mock.patch.object(ev.subprocess, 'run') as run:
            run.return_value.returncode, run.return_value.stdout = 0, ' abc \n'
            self.assertEqual(ev._git('/x', 'rev-parse', 'HEAD'), 'abc')
            run.assert_called_once_with(
                ['git', '-C', '/x', 'rev-parse', 'HEAD'],
                capture_output=True,
                text=True,
                timeout=ev.GIT_TIMEOUT_SECONDS,
                check=False,
            )
            run.return_value.returncode = 128
            self.assertIsNone(ev._git('/x', 'rev-parse', 'HEAD'))
            run.side_effect = OSError('no git')
            self.assertIsNone(ev._git('/x', 'status'))
            run.side_effect = ev.subprocess.TimeoutExpired('git', 1)
            self.assertIsNone(ev._git('/x', 'status'))

    def test_installed_package_has_no_source(self):
        with mock.patch.object(ev.os.path, 'exists', return_value=False):
            self.assertIsNone(ev.cvs_source())

    def test_checkout(self):
        answers = {
            'rev-parse HEAD': 'sha1',
            'status': ' M x.py',
            'log': '2026-12-08T10:00:00+05:30',
            'rev-parse --abbrev-ref HEAD': 'b',
        }

        def git(folder, *args):
            key = ' '.join(args) if args[0] == 'rev-parse' else args[0]
            return answers[key]

        with mock.patch.object(ev.os.path, 'exists', return_value=True), mock.patch.object(ev, '_git', side_effect=git):
            self.assertEqual(
                ev.cvs_source(),
                {'git_sha': 'sha1', 'commit_date': '2026-12-08T10:00:00+05:30', 'branch': 'b', 'local_changes': True},
            )
            answers['status'] = ''
            self.assertFalse(ev.cvs_source()['local_changes'])
            answers['rev-parse HEAD'] = None
            self.assertIsNone(ev.cvs_source())


class TestEnvironment(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cluster_file = os.path.join(self.tmp.name, 'cluster.json')
        with open(self.cluster_file, 'w', encoding='utf-8') as handle:
            handle.write('{}')
        self.facts = FakeFacts(self.cluster_file, {'rocm_version': '6.4.1', 'gpu_name': 'MI325X'})

    def test_sha256_file(self):
        self.assertEqual(ev.sha256_file(self.cluster_file), ev.hashlib.sha256(b'{}').hexdigest())
        self.assertIsNone(ev.sha256_file(os.path.join(self.tmp.name, 'absent')))

    def test_user_without_a_password_entry(self):
        for error in (OSError('no name'), KeyError('uid')):
            with self.subTest(error=type(error).__name__), mock.patch.object(ev.getpass, 'getuser', side_effect=error):
                self.assertEqual(ev._user(), str(os.getuid()))

    def test_cluster_of_a_slurm_job(self):
        job = Job('4813', 'RUNNING', 'me', ['g38', 'g39'], gpus_per_node=8)
        cluster = ev.describe_cluster(None, {}, JobTarget(job))
        self.assertEqual(
            cluster,
            {
                'scheduler': 'slurm',
                'job_id': '4813',
                'nodes': ['g38', 'g39'],
                'gpus_per_node': 8,
                'node_list_sha256': job.node_list_sha256(),
                'file_sha256': None,
            },
        )

    def test_describe_environment(self):
        with (
            mock.patch.object(ev, 'cvs_source', return_value=None),
            mock.patch.object(ev, 'get_version', return_value='cvs: 0.4.0\next: 1.0'),
            mock.patch.object(ev.socket, 'gethostname', return_value='runner-1'),
            mock.patch.object(ev.getpass, 'getuser', return_value='operator'),
            mock.patch.object(ev.sys, 'argv', ['cvs', 'accept', '--manifest', 'm.json']),
        ):
            env = ev.describe_environment(
                FakeManifest(), self.cluster_file, {'node_dict': {'n1': {}, 'n2': {}}}, self.facts, 'a', 'b', 7
            )
        self.assertEqual(env['cvs_version'], ['cvs: 0.4.0', 'ext: 1.0'])
        self.assertEqual(env['install'], 'installed package')
        self.assertEqual((env['runner_host'], env['user']), ('runner-1', 'operator'))
        self.assertEqual(env['command'], 'cvs accept --manifest m.json')
        self.assertEqual((env['started_at'], env['finished_at'], env['duration_s']), ('a', 'b', 7))
        self.assertEqual(env['cluster']['nodes'], ['n1', 'n2'])
        self.assertEqual(env['cluster']['scheduler'], 'ssh')
        self.assertEqual(env['cluster']['file_sha256'], ev.sha256_file(self.cluster_file))
        self.assertEqual(env['manifest_sha256'], 'abc')
        self.assertEqual(env['facts_sha256'], ev.sha256_file(self.cluster_file))
        self.assertEqual(env['reference_node']['gpu_name'], 'MI325X')
        self.assertIsNone(env['reference_node']['os_version'])

    def test_source_checkout_and_bad_node_dict(self):
        with (
            mock.patch.object(ev, 'cvs_source', return_value={'git_sha': 'x'}),
            mock.patch.object(ev, 'get_version', return_value='cvs: 0.4.0'),
        ):
            env = ev.describe_environment(FakeManifest(), self.cluster_file, {'node_dict': []}, self.facts, 'a', 'b', 1)
        self.assertEqual(env['install'], 'source checkout')
        self.assertEqual(env['cluster']['nodes'], [])

    def test_collect_evidence_keeps_the_deferred_keys(self):
        with mock.patch.object(ev, 'describe_environment', return_value={'x': 1}):
            evidence = ev.collect_evidence(FakeManifest(), self.cluster_file, {}, self.facts, 'a', 'b', 1)
        self.assertEqual(evidence['test_environment'], {'x': 1})
        self.assertEqual((evidence['node_inventory'], evidence['measurements']), ([], []))
        self.assertEqual([row['result'] for row in evidence['bkc_comparison']], ['match', 'bkc_pending'])


class TestBkcComparison(unittest.TestCase):
    def results(self, bkc, facts):
        return [(row['field'], row['result']) for row in ev.bkc_comparison(bkc, facts)]

    def test_each_result(self):
        facts = {'rocm_version': '6.4.1', 'bios_version': '2.0a', 'fw_dict': {'PM': '85.1', 'RLC': '9'}}
        bkc = {
            'rocm_version': '6.4.1',
            'rocm_min_version': '6.3.2',
            'sbios': '2.1',
            'gpu_firmware': {'PM': '85.1', 'RLC': '10', 'VCN': '1'},
            'release': '<amd-pending: name>',
            'kernel_parameters': ['iommu=pt'],
        }
        self.assertEqual(
            self.results(bkc, facts),
            [
                ('rocm_version', 'match'),
                ('rocm_min_version', 'match'),
                ('sbios', 'mismatch'),
                ('gpu_firmware.PM', 'match'),
                ('gpu_firmware.RLC', 'mismatch'),
                ('gpu_firmware.VCN', 'not_evaluated'),
                ('release', 'bkc_pending'),
                ('kernel_parameters', 'not_evaluated'),
            ],
        )

    def test_minimum_version(self):
        self.assertEqual(
            self.results({'rocm_min_version': '6.3.2'}, {'rocm_version': '6.3.1'}), [('rocm_min_version', 'mismatch')]
        )
        self.assertEqual(
            self.results({'rocm_min_version': '6.3.2'}, {'rocm_version': '7.0.0-12'}), [('rocm_min_version', 'match')]
        )

    def test_unparsable_minimum_is_not_evaluated(self):
        self.assertEqual(
            self.results({'rocm_min_version': 'garbage'}, {'rocm_version': '6.4.1'}),
            [('rocm_min_version', 'not_evaluated')],
        )
        self.assertEqual(
            self.results({'rocm_min_version': '6.3'}, {'rocm_version': 'unknown'}),
            [('rocm_min_version', 'not_evaluated')],
        )

    def test_no_reading(self):
        self.assertEqual(
            self.results({'rocm_version': '6.4.1', 'gpu_firmware': {'PM': '1'}}, {}),
            [('rocm_version', 'not_evaluated'), ('gpu_firmware.PM', 'not_evaluated')],
        )


if __name__ == '__main__':
    unittest.main()
