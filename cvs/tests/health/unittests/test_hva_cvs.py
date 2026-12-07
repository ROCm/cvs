'''HIP runtime selection in the HVA health suite.'''

import unittest
from unittest.mock import Mock, patch

import pytest

from cvs.lib import globals
from cvs.lib.report.health_lifecycle import HealthLifecycle
from cvs.tests.health import hva_cvs


class TestHipRuntimeSelection(unittest.TestCase):
    def setUp(self):
        self.orch = Mock(hosts=['n1', 'n2'])
        self.config = {'path': '/opt/hva'}
        self.paths = {'n1': '/opt/rocm/core-7', 'n2': '/opt/rocm'}
        self.results = {}
        self.lifecycle = HealthLifecycle()
        errors = patch.object(globals, 'error_list', [])
        errors.start()
        self.addCleanup(errors.stop)

    def test_configured_path_must_be_present_on_every_host(self):
        self.config['rocm_path'] = '/custom/rocm'
        for missing in ({'n2': ''}, {}):
            with self.subTest(missing=missing):
                self.orch.exec.return_value = {'n1': 'HVA_ROCM=/custom/rocm', **missing}
                with self.assertRaisesRegex(pytest.fail.Exception, r'libamdhip64\.so.*configured.*custom/rocm.*n2'):
                    hva_cvs.rocm_paths.__wrapped__(self.orch, self.config)

    def test_hip_uses_the_path_resolved_on_each_host(self):
        self.orch.exec.return_value = {node: f'HVA_ROCM={path}' for node, path in reversed(self.paths.items())}
        paths = hva_cvs.rocm_paths.__wrapped__(self.orch, self.config)
        self.orch.exec_cmd_list.return_value = {}
        hva_cvs.test_hva_hip(self.orch, self.config, {}, paths, self.results, self.lifecycle)
        cmds = self.orch.exec_cmd_list.call_args.args[0]
        self.assertEqual(len(cmds), 2)
        for cmd, node in zip(cmds, self.orch.hosts):
            self.assertIn(f'export ROCM_PATH={self.paths[node]} ', cmd)

    def test_verbs_launches_only_pairs_with_matching_runtime_paths(self):
        self.orch.hosts = ['n1', 'n2', 'n3']
        self.paths = {'n1': '/opt/rocm', 'n2': '/opt/rocm', 'n3': '/opt/rocm/core-7'}
        self.orch.exec.return_value = {
            'n1': 'HVA_EXIT=0\n===HVA_REPORT_BEGIN===\n{"tests":[{"status":"pass"}]}\n===HVA_REPORT_END===\n'
        }
        with self.assertRaisesRegex(pytest.fail.Exception, 'n3=/opt/rocm/core-7, n1=/opt/rocm'):
            hva_cvs.test_hva_verbs(self.orch, self.config, {}, self.paths, self.results, self.lifecycle)
        self.orch.exec.assert_called_once()
        self.assertIn('-hosts n1,n2', self.orch.exec.call_args.args[0])
        nodes = self.results['groups']['verbs']['nodes']
        self.assertEqual(
            {node: record['status'] for node, record in nodes.items()}, {'n1': 'fail', 'n2': 'pass', 'n3': 'fail'}
        )

    def test_disjoint_launchers_share_a_batch_before_the_odd_pair(self):
        self.orch.hosts = list('abcde')
        paths = dict.fromkeys(self.orch.hosts, '/opt/rocm')
        passed = 'HVA_EXIT=0\n===HVA_REPORT_BEGIN===\n{"tests":[{"status":"pass"}]}\n===HVA_REPORT_END===\n'
        self.orch.exec_cmd_list.return_value = {'a': passed, 'c': passed}
        self.orch.exec.return_value = {'e': ''}
        with self.assertRaisesRegex(pytest.fail.Exception, 'did not run'):
            hva_cvs.test_hva_verbs(self.orch, self.config, {}, paths, self.results, self.lifecycle)
        batch, tail = self.orch.method_calls
        self.assertEqual(batch[0], 'exec_cmd_list')
        cmd_a, idle_b, cmd_c, idle_d, idle_e = batch.args[0]
        self.assertIn('-hosts a,b', cmd_a)
        self.assertIn('-hosts c,d', cmd_c)
        self.assertEqual([idle_b, idle_d, idle_e], ['true'] * 3)
        self.assertEqual(tail[0], 'exec')
        self.assertEqual(tail.kwargs['hosts'], ['e'])
        self.assertIn('-hosts e,a', tail.args[0])
        states = {node: entry['status'] for node, entry in self.results['groups']['verbs']['nodes'].items()}
        self.assertEqual(states, {'a': 'fail', 'b': 'pass', 'c': 'pass', 'd': 'pass', 'e': 'fail'})
