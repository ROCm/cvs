"""Unit tests for locating RVS and building its runtime environment."""

import unittest
from unittest.mock import MagicMock

from cvs.lib import rvs_env
from cvs.lib.rvs_env import RvsEnvError

NODE_A = '10.0.0.11'
NODE_B = '10.0.0.12'


def _orch(outputs):
    """An orchestrator whose exec() answers with ``outputs`` (node -> text), recording each command."""
    orch = MagicMock()
    orch.commands = []

    def run(cmd, **kwargs):
        orch.commands.append(cmd)
        return outputs(cmd, **kwargs) if callable(outputs) else outputs

    orch.exec.side_effect = run
    return orch


class TestDetectRocmPath(unittest.TestCase):
    def test_configured_path_wins(self):
        orch = _orch({})
        self.assertEqual(rvs_env.detect_rocm_path(orch, '/opt/rocm/core-10.0'), '/opt/rocm/core-10.0')
        orch.exec.assert_not_called()

    def test_placeholder_is_auto_detected_from_highest_core_dir(self):
        orch = _orch({NODE_A: '/opt/rocm/core-10.0\n'})
        self.assertEqual(rvs_env.detect_rocm_path(orch, '<changeme>'), '/opt/rocm/core-10.0')
        self.assertIn('sort -V', orch.commands[0])

    def test_legacy_layout_when_no_core_dir(self):
        def outputs(cmd, **kwargs):
            if kwargs.get('detailed'):
                return {NODE_A: {'exit_code': 0}}
            return {NODE_A: ''}

        self.assertEqual(rvs_env.detect_rocm_path(_orch(outputs), ''), '/opt/rocm')

    def test_defaults_to_legacy_root_when_nothing_found(self):
        def outputs(cmd, **kwargs):
            if kwargs.get('detailed'):
                return {NODE_A: {'exit_code': 1}}
            return {NODE_A: ''}

        self.assertEqual(rvs_env.detect_rocm_path(_orch(outputs), ''), '/opt/rocm')


class TestDetectRocmMajor(unittest.TestCase):
    def test_core_directory_name_gives_major(self):
        orch = _orch({})
        self.assertEqual(rvs_env.detect_rocm_major(orch, '/opt/rocm/core-10.0'), 10)
        self.assertEqual(rvs_env.detect_rocm_major(orch, '/opt/rocm/core-7.14'), 7)
        orch.exec.assert_not_called()

    def test_info_version_is_the_fallback(self):
        orch = _orch({NODE_A: '10.1.0-12345\n'})
        self.assertEqual(rvs_env.detect_rocm_major(orch, '/opt/rocm'), 10)
        self.assertIn('/opt/rocm/.info/version', orch.commands[0])

    def test_unreadable_version_counts_as_legacy(self):
        self.assertEqual(rvs_env.detect_rocm_major(_orch({NODE_A: ''}), '/opt/rocm'), rvs_env.LEGACY_ROCM_MAJOR)

    def test_nodes_that_disagree_fail_with_a_count_per_major(self):
        orch = _orch({NODE_A: '10.0.0\n', NODE_B: '7.2.0\n', '10.0.0.13': '7.1.0\n'})
        with self.assertRaises(RvsEnvError) as ctx:
            rvs_env.detect_rocm_major(orch, '/opt/rocm')
        message = str(ctx.exception)
        self.assertIn('7 x2, 10 x1', message)
        self.assertNotIn(NODE_A, message)


class TestRvsBinCandidates(unittest.TestCase):
    def test_order_is_configured_extras_then_core_bin(self):
        self.assertEqual(
            rvs_env.rvs_bin_candidates('/custom/bin', '/opt/rocm/core-10.0', 10),
            ['/custom/bin', '/opt/rocm/extras-10/bin', '/opt/rocm/core-10.0/bin'],
        )

    def test_duplicates_and_placeholders_are_dropped(self):
        self.assertEqual(
            rvs_env.rvs_bin_candidates('<changeme>/bin', '/opt/rocm', 7),
            ['/opt/rocm/extras-7/bin', '/opt/rocm/bin'],
        )
        self.assertEqual(
            rvs_env.rvs_bin_candidates('/opt/rocm/extras-10/bin', '/opt/rocm/core-10.0', 10),
            ['/opt/rocm/extras-10/bin', '/opt/rocm/core-10.0/bin'],
        )

    def test_user_level_install_directories_come_after_the_rocm_ones(self):
        self.assertEqual(
            rvs_env.rvs_bin_candidates('/custom/bin', '/opt/rocm/core-10.0', 10, ['/home/u/INSTALL/rvs/bin']),
            ['/custom/bin', '/opt/rocm/extras-10/bin', '/opt/rocm/core-10.0/bin', '/home/u/INSTALL/rvs/bin'],
        )

    def test_other_extras_directories_are_never_searched(self):
        candidates = rvs_env.rvs_bin_candidates('', '/opt/rocm/core-10.0', 10)
        self.assertNotIn('/opt/rocm/extras-7/bin', candidates)


class TestResolveRvsBinDir(unittest.TestCase):
    def test_returns_the_directory_every_node_reports(self):
        orch = _orch({NODE_A: 'RVS_BIN_DIR:/opt/rocm/extras-10/bin\n', NODE_B: 'RVS_BIN_DIR:/opt/rocm/extras-10/bin\n'})
        found = rvs_env.resolve_rvs_bin_dir(orch, '', '/opt/rocm/core-10.0', 10)
        self.assertEqual(found, '/opt/rocm/extras-10/bin')

    def test_command_searches_candidates_in_order_then_path(self):
        orch = _orch({NODE_A: 'RVS_BIN_DIR:/x/bin\n'})
        rvs_env.resolve_rvs_bin_dir(orch, '/x/bin', '/opt/rocm/core-10.0', 10)
        cmd = orch.commands[0]
        self.assertLess(cmd.index('/x/bin'), cmd.index('/opt/rocm/extras-10/bin'))
        self.assertLess(cmd.index('/opt/rocm/extras-10/bin'), cmd.index('/opt/rocm/core-10.0/bin'))
        self.assertLess(cmd.index('/opt/rocm/core-10.0/bin'), cmd.index('command -v rvs'))

    def test_finds_a_user_level_install_in_the_extra_directories(self):
        orch = _orch({NODE_A: 'RVS_BIN_DIR:/home/u/INSTALL/rvs/bin\n'})
        found = rvs_env.resolve_rvs_bin_dir(orch, '', '/opt/rocm/core-10.0', 10, ['/home/u/INSTALL/rvs/bin'])
        self.assertEqual(found, '/home/u/INSTALL/rvs/bin')
        cmd = orch.commands[0]
        self.assertLess(cmd.index('/opt/rocm/core-10.0/bin'), cmd.index('/home/u/INSTALL/rvs/bin'))
        self.assertLess(cmd.index('/home/u/INSTALL/rvs/bin'), cmd.index('command -v rvs'))

    def test_node_without_rvs_is_named(self):
        orch = _orch({NODE_A: 'RVS_BIN_DIR:/opt/rocm/extras-10/bin\n', NODE_B: 'RVS_BIN_DIR:\n'})
        with self.assertRaises(RvsEnvError) as ctx:
            rvs_env.resolve_rvs_bin_dir(orch, '', '/opt/rocm/core-10.0', 10)
        self.assertIn(NODE_B, str(ctx.exception))
        self.assertNotIn(NODE_A, str(ctx.exception))

    def test_unreachable_node_output_counts_as_missing(self):
        orch = _orch({NODE_A: ''})
        with self.assertRaises(RvsEnvError):
            rvs_env.resolve_rvs_bin_dir(orch, '', '/opt/rocm', 7)

    def test_nodes_in_different_directories_fail(self):
        orch = _orch({NODE_A: 'RVS_BIN_DIR:/opt/rocm/extras-10/bin\n', NODE_B: 'RVS_BIN_DIR:/opt/rocm/bin\n'})
        with self.assertRaises(RvsEnvError) as ctx:
            rvs_env.resolve_rvs_bin_dir(orch, '', '/opt/rocm/core-10.0', 10)
        self.assertIn('different directories', str(ctx.exception))

    def test_differing_directories_are_summarised_not_listed_per_node(self):
        outputs = {f'10.0.1.{index}': 'RVS_BIN_DIR:/opt/rocm/extras-10/bin\n' for index in range(40)}
        outputs['10.0.2.1'] = 'RVS_BIN_DIR:/opt/rocm/bin\n'
        with self.assertRaises(RvsEnvError) as ctx:
            rvs_env.resolve_rvs_bin_dir(_orch(outputs), '', '/opt/rocm/core-10.0', 10)
        message = str(ctx.exception)
        self.assertIn('/opt/rocm/extras-10/bin x40', message)
        self.assertIn('/opt/rocm/bin x1', message)
        self.assertNotIn('10.0.1.', message)

    def test_no_nodes_fail(self):
        with self.assertRaises(RvsEnvError):
            rvs_env.resolve_rvs_bin_dir(_orch({}), '', '/opt/rocm', 7)


class TestBuildRvsLdPath(unittest.TestCase):
    def test_extras_install_gets_its_lib_then_the_rocm_libs(self):
        self.assertEqual(
            rvs_env.build_rvs_ld_path('/opt/rocm/extras-10/bin', '/opt/rocm/core-10.0'),
            '/opt/rocm/extras-10/lib:/opt/rocm/core-10.0/lib:/opt/rocm/core-10.0/lib/llvm/lib',
        )

    def test_user_override_comes_first(self):
        self.assertEqual(
            rvs_env.build_rvs_ld_path('/opt/rocm/extras-10/bin', '/opt/rocm/core-10.0', '/home/u/lib:/home/u/llvm'),
            '/home/u/lib:/home/u/llvm:/opt/rocm/extras-10/lib:/opt/rocm/core-10.0/lib:/opt/rocm/core-10.0/lib/llvm/lib',
        )

    def test_binary_in_rocm_bin_adds_only_rocm_libs(self):
        self.assertEqual(
            rvs_env.build_rvs_ld_path('/opt/rocm/core-10.0/bin', '/opt/rocm/core-10.0'),
            '/opt/rocm/core-10.0/lib:/opt/rocm/core-10.0/lib/llvm/lib',
        )

    def test_system_bin_directory_adds_no_install_lib(self):
        self.assertEqual(
            rvs_env.build_rvs_ld_path('/usr/bin', '/opt/rocm'),
            '/opt/rocm/lib:/opt/rocm/lib/llvm/lib',
        )

    def test_custom_install_root_gets_its_lib(self):
        self.assertEqual(
            rvs_env.build_rvs_ld_path('/home/u/INSTALL/rvs/bin', '/opt/rocm/core-10.0'),
            '/home/u/INSTALL/rvs/lib:/opt/rocm/core-10.0/lib:/opt/rocm/core-10.0/lib/llvm/lib',
        )

    def test_repeated_directories_appear_once(self):
        ld_path = rvs_env.build_rvs_ld_path('/opt/rocm/bin', '/opt/rocm', '/opt/rocm/lib')
        self.assertEqual(ld_path.split(':').count('/opt/rocm/lib'), 1)


class TestVerifyRvsRuntime(unittest.TestCase):
    def test_clean_ldd_passes(self):
        orch = _orch({NODE_A: '\tlibrocm_smi64.so.1 => /opt/rocm/lib/librocm_smi64.so.1\nRVS_LDD_STATUS:0\n'})
        rvs_env.verify_rvs_runtime(orch, '/opt/rocm/extras-10/bin', '/opt/rocm/lib')
        self.assertIn('LD_LIBRARY_PATH=/opt/rocm/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"', orch.commands[0])
        self.assertIn('ldd /opt/rocm/extras-10/bin/rvs', orch.commands[0])

    def test_config_supplied_directories_cannot_expand_or_split(self):
        orch = _orch({NODE_A: 'RVS_LDD_STATUS:0\n'})
        rvs_env.verify_rvs_runtime(orch, '/home/u/my rvs/bin', '/home/u/$(id):/opt/rocm/lib')
        cmd = orch.commands[0]
        self.assertIn("LD_LIBRARY_PATH='/home/u/$(id):/opt/rocm/lib'", cmd)
        self.assertIn("ldd '/home/u/my rvs/bin/rvs'", cmd)

    def test_unresolved_libraries_are_named_per_node(self):
        orch = _orch(
            {
                NODE_A: 'RVS_LDD_STATUS:0\n',
                NODE_B: '\tlibamd_smi.so.26 => not found\n\tlibhsa-runtime64.so.1 => not found\nRVS_LDD_STATUS:0\n',
            }
        )
        with self.assertRaises(RvsEnvError) as ctx:
            rvs_env.verify_rvs_runtime(orch, '/opt/rocm/extras-10/bin', '/opt/rocm/lib')
        message = str(ctx.exception)
        self.assertIn(NODE_B, message)
        self.assertIn('libamd_smi.so.26', message)
        self.assertIn('libhsa-runtime64.so.1', message)
        self.assertNotIn(NODE_A, message)

    def test_ldd_failure_without_missing_libraries_is_reported(self):
        orch = _orch({NODE_A: 'ldd: /x/bin/rvs: No such file or directory\nRVS_LDD_STATUS:1\n'})
        with self.assertRaises(RvsEnvError) as ctx:
            rvs_env.verify_rvs_runtime(orch, '/x/bin', '/opt/rocm/lib')
        self.assertIn('No such file or directory', str(ctx.exception))


class TestAlignConfPaths(unittest.TestCase):
    def _config(self):
        return {
            'config_path_default': '/opt/rocm/share/rocm-validation-suite/conf',
            'config_path_mi300x': '/opt/rocm/share/rocm-validation-suite/conf/MI300X',
        }

    def _orch_with_confs(self, present):
        def outputs(cmd, **kwargs):
            exit_code = 0 if any(f'{directory}/gst_single.conf' in cmd for directory in present) else 1
            return {NODE_A: {'exit_code': exit_code}}

        return _orch(outputs)

    def test_configured_directory_is_kept_when_it_has_the_conf(self):
        config = self._config()
        orch = self._orch_with_confs(['/opt/rocm/share/rocm-validation-suite/conf'])
        rvs_env.align_conf_paths(orch, '/opt/rocm/extras-10/bin', config)
        self.assertEqual(config, self._config())

    def test_install_root_configs_are_used_when_the_configured_ones_are_missing(self):
        config = self._config()
        orch = self._orch_with_confs(['/opt/rocm/extras-10/share/rocm-validation-suite/conf'])
        rvs_env.align_conf_paths(orch, '/opt/rocm/extras-10/bin', config)
        self.assertEqual(config['config_path_default'], '/opt/rocm/extras-10/share/rocm-validation-suite/conf')
        self.assertEqual(config['config_path_mi300x'], '/opt/rocm/extras-10/share/rocm-validation-suite/conf/MI300X')

    def test_nothing_changes_when_no_directory_has_the_conf(self):
        config = self._config()
        rvs_env.align_conf_paths(self._orch_with_confs([]), '/opt/rocm/extras-10/bin', config)
        self.assertEqual(config, self._config())

    def test_config_without_an_mi300x_directory_is_supported(self):
        config = {'config_path_default': '/opt/rocm/share/rocm-validation-suite/conf'}
        orch = self._orch_with_confs(['/opt/rocm/extras-10/share/rocm-validation-suite/conf'])
        rvs_env.align_conf_paths(orch, '/opt/rocm/extras-10/bin', config)
        self.assertEqual(config['config_path_default'], '/opt/rocm/extras-10/share/rocm-validation-suite/conf')
        self.assertNotIn('config_path_mi300x', config)

    def test_config_without_a_default_directory_is_supported(self):
        config = {}
        orch = self._orch_with_confs(['/opt/rocm/extras-10/share/rocm-validation-suite/conf'])
        rvs_env.align_conf_paths(orch, '/opt/rocm/extras-10/bin', config)
        self.assertEqual(config, {'config_path_default': '/opt/rocm/extras-10/share/rocm-validation-suite/conf'})

    def test_empty_config_with_no_confs_anywhere_is_left_alone(self):
        config = {}
        rvs_env.align_conf_paths(self._orch_with_confs([]), '/opt/rocm/extras-10/bin', config)
        self.assertEqual(config, {})

    def test_a_node_missing_the_conf_counts_as_missing(self):
        config = self._config()

        def outputs(cmd, **kwargs):
            return {NODE_A: {'exit_code': 0}, NODE_B: {'exit_code': 1}}

        rvs_env.align_conf_paths(_orch(outputs), '/opt/rocm/extras-10/bin', config)
        self.assertEqual(config, self._config())


if __name__ == '__main__':
    unittest.main()
