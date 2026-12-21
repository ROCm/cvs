# cvs/lib/unittests/test_utils_lib.py
import json
import os
import shlex
import tempfile
import unittest

import pytest
from unittest.mock import patch

import cvs.lib.utils_lib as utils_lib
from cvs.core.run_layout import RunLayout


# Built from rdma-core load_driver()'s warning format, not a verbatim captured log.
PVRDMA_WARNING = (
    "libibverbs: Warning: couldn't load driver 'libvmw_pvrdma-rdmav34.so': "
    "libvmw_pvrdma-rdmav34.so: cannot open shared object file: No such file or directory"
)
PROVIDER_VARIANTS = tuple(
    PVRDMA_WARNING.replace('libvmw_pvrdma', provider) for provider in ('libionic', 'libbnxt_re', 'libmlx5')
)
PVRDMA_OTHER_ERROR = (
    "libibverbs: Warning: couldn't load driver 'libvmw_pvrdma-rdmav34.so': "
    "libvmw_pvrdma-rdmav34.so: undefined symbol: verbs_register_driver_34"
)
PVRDMA_MENTION = "cp: cannot stat '/opt/libvmw_pvrdma-rdmav34.so': No such file or directory"
BASH_MISSING = (
    'bash: /opt/rccl-tests/build/all_reduce_perf: No such file or directory',
    'bash: /opt/vmware/x: No such file or directory',
)
PVRDMA_WITH_TRAILER = PVRDMA_WARNING + ' ORTE was unable to reliably start'
# Built from RCCL ncclDebugLog's INFO header format, not a verbatim captured log.
NCCL_INFO_PLUGIN = (
    'node-a:12345:12345 [0] NCCL INFO NET/Plugin : dlerror=librccl-net.so: cannot open shared object file: '
    'No such file or directory No plugin found (librccl-net.so), using internal implementation'
)


class TestUtilsLib(unittest.TestCase):
    def test_is_nccl_debug_info_line_matches_header_variants(self):
        lines = (
            NCCL_INFO_PLUGIN,
            '[1,3]<stdout>:' + NCCL_INFO_PLUGIN,
            '[0,0]<stderr>: ' + NCCL_INFO_PLUGIN,
            '12: ' + NCCL_INFO_PLUGIN,
            '[2026-12-03 10:00:00] ' + NCCL_INFO_PLUGIN,
            'node-a.example:1:2 [-1] NCCL INFO cudaDriverVersion 60443484',
            'node-a:1:2 [0] init.cc:123 NCCL INFO x',
            'node-a:1:2 [0] NCCL INFO NET/Plugin: Could not find: librccl-net.so.',
            '  ' + NCCL_INFO_PLUGIN + '\r',
        )
        for line in lines:
            with self.subTest(line=line):
                self.assertTrue(utils_lib.is_nccl_debug_info_line(line))

    def test_is_nccl_debug_info_line_rejects_warn_and_error_lines(self):
        lines = (
            'node-a:1:2 [0] misc/ibvwrap.cc:100 NCCL WARN Call to ibv_open_device failed: No such file or directory',
            'NCCL ERROR: unhandled system error',
            'node-a: Test failure common.cu:891',
            'node-a:1:2 [0] NCCL WARN x',
            'node-a:1:2 [0] NCCL INFO NET/Plugin: librccl-anp.so: libdep.so: cannot open shared object file: No such file or directory',
            '[1,0]<stderr>:node-a:1:2 [0] NCCL INFO NET/Plugin: librccl-anp.so: libdep.so: cannot open shared object file: No such file or directory',
        )
        for line in lines:
            with self.subTest(line=line):
                self.assertFalse(utils_lib.is_nccl_debug_info_line(line))

    def test_is_nccl_debug_info_line_rejects_mid_line_header(self):
        lines = (
            'bash: /opt/rccl-tests/build/all_reduce_perf: No such file or directory ' + NCCL_INFO_PLUGIN,
            'Test failure common.cu:1 ' + NCCL_INFO_PLUGIN,
            'ORTE was unable to reliably start node-a:1:1 [0] NCCL INFO x',
        )
        for line in lines:
            with self.subTest(line=line):
                self.assertFalse(utils_lib.is_nccl_debug_info_line(line))

    def test_is_nccl_debug_info_line_rejects_non_info(self):
        lines = BASH_MISSING + (PVRDMA_WARNING, '# Avg bus bandwidth    : 406.0', 'NCCL INFO bare')
        for line in lines:
            with self.subTest(line=line):
                self.assertFalse(utils_lib.is_nccl_debug_info_line(line))

    def test_is_nccl_debug_info_line_rejects_empty(self):
        for line in ('', None, '   '):
            with self.subTest(line=line):
                self.assertFalse(utils_lib.is_nccl_debug_info_line(line))

    def test_is_unselected_pvrdma_warning_matches_rdma_core_format(self):
        lines = (
            PVRDMA_WARNING,
            '[1,3]<stderr>:' + PVRDMA_WARNING,
            '[0,0]<stdout>: ' + PVRDMA_WARNING,
            '  ' + PVRDMA_WARNING + '\r',
            PVRDMA_WARNING.replace('rdmav34', 'rdmav2'),
        )
        for line in lines:
            with self.subTest(line=line):
                self.assertTrue(utils_lib.is_unselected_pvrdma_warning(line))

    def test_is_unselected_pvrdma_warning_matches_name_and_prefix_variants(self):
        # The real line has not been captured: cover the shapes it could take.
        bare = PVRDMA_WARNING.replace("'libvmw_pvrdma-rdmav34.so'", "'vmw_pvrdma'")
        path = PVRDMA_WARNING.replace(
            "'libvmw_pvrdma-rdmav34.so'", "'/usr/lib/x86_64-linux-gnu/libibverbs/libvmw_pvrdma-rdmav34.so'"
        ).replace(
            ": libvmw_pvrdma-rdmav34.so: cannot",
            ": /usr/lib/x86_64-linux-gnu/libibverbs/libvmw_pvrdma-rdmav34.so: cannot",
        )
        lines = (bare, path, '3: ' + PVRDMA_WARNING, '12: ' + bare)
        for line in lines:
            with self.subTest(line=line):
                self.assertTrue(utils_lib.is_unselected_pvrdma_warning(line))

    def test_is_unselected_pvrdma_warning_rejects_foreign_prefix_or_name(self):
        lines = (
            'node1: ' + PVRDMA_WARNING,
            '2024-01-01T00:00:00 ' + PVRDMA_WARNING,
            PVRDMA_WARNING.replace("'libvmw_pvrdma-rdmav34.so'", "'/opt/vmw_pvrdma/libionic-rdmav34.so'"),
            PVRDMA_WARNING.replace("'libvmw_pvrdma-rdmav34.so'", "'libionic-vmw_pvrdma.so'"),
        )
        for line in lines:
            with self.subTest(line=line):
                self.assertFalse(utils_lib.is_unselected_pvrdma_warning(line))

    def test_is_unselected_pvrdma_warning_rejects_selected_providers(self):
        for line in PROVIDER_VARIANTS:
            with self.subTest(line=line):
                self.assertFalse(utils_lib.is_unselected_pvrdma_warning(line))

    def test_is_unselected_pvrdma_warning_rejects_other_pvrdma_error(self):
        self.assertFalse(utils_lib.is_unselected_pvrdma_warning(PVRDMA_OTHER_ERROR))

    def test_is_unselected_pvrdma_warning_rejects_non_libibverbs_mention(self):
        self.assertFalse(utils_lib.is_unselected_pvrdma_warning(PVRDMA_MENTION))

    def test_is_unselected_pvrdma_warning_rejects_bash_missing_binary(self):
        for line in BASH_MISSING:
            with self.subTest(line=line):
                self.assertFalse(utils_lib.is_unselected_pvrdma_warning(line))

    def test_is_unselected_pvrdma_warning_rejects_trailing_text(self):
        self.assertFalse(utils_lib.is_unselected_pvrdma_warning(PVRDMA_WITH_TRAILER))

    def test_is_unselected_pvrdma_warning_rejects_empty(self):
        for line in ('', None):
            with self.subTest(line=line):
                self.assertFalse(utils_lib.is_unselected_pvrdma_warning(line))

    def test_strip_benign_scan_noise_unchanged_for_pvrdma_line(self):
        self.assertEqual(utils_lib.strip_benign_scan_noise(PVRDMA_WARNING + '\n'), PVRDMA_WARNING + '\n')

    @patch('cvs.lib.utils_lib.fail_test')
    def test_scan_test_results_with_failure(self, mock_fail_test):
        out_dict = {'host1': 'some output test FAIL more text'}
        utils_lib.scan_test_results(out_dict)
        mock_fail_test.assert_called()

    @patch('cvs.lib.utils_lib.fail_test')
    def test_scan_test_results_no_failure(self, mock_fail_test):
        out_dict = {'host1': 'some output success'}
        utils_lib.scan_test_results(out_dict)
        mock_fail_test.assert_not_called()

    @patch('cvs.lib.utils_lib.fail_test')
    def test_scan_test_results_cpuset_allocation_abort(self, mock_fail_test):
        out_dict = {
            'host1': 'Transfer 0: DST 0: CPU 2 on rank 0 cannot allocate memory due to process memory policy/cpuset'
        }
        utils_lib.scan_test_results(out_dict)
        mock_fail_test.assert_called()

    @patch('cvs.lib.utils_lib.fail_test')
    def test_scan_test_results_ignores_benign_vmware_provider_warning(self, mock_fail_test):
        out_dict = {
            'host1': (
                'RTotal 326.1 325.0 326.4 324.7 324.8 326.3 324.6 326.7\n'
                'Failed to open VMware provider: No such file or directory\n'
            )
        }
        utils_lib.scan_test_results(out_dict)
        mock_fail_test.assert_not_called()

    @patch('cvs.lib.utils_lib.fail_test')
    def test_scan_test_results_still_fails_real_no_such_file(self, mock_fail_test):
        out_dict = {'host1': 'bash: /opt/missing/TransferBench: No such file or directory'}
        utils_lib.scan_test_results(out_dict)
        mock_fail_test.assert_called()

    @patch('cvs.lib.utils_lib.fail_test')
    def test_scan_test_results_still_fails_non_vmware_provider_warning(self, mock_fail_test):
        out_dict = {'host1': 'Failed to open ionic provider: No such file or directory'}
        utils_lib.scan_test_results(out_dict)
        mock_fail_test.assert_called()

    def test_cluster_target_output_label_strips_and_sanitizes(self):
        self.assertEqual(utils_lib.cluster_target_output_label("  node1.example.com  "), "node1.example.com")
        self.assertEqual(utils_lib.cluster_target_output_label("a/b"), "a_b")
        self.assertEqual(utils_lib.cluster_target_output_label(""), "unknown_node")

    def test_get_model_from_rocm_smi_output_matches_marketing_name(self):
        self.assertEqual(utils_lib.get_model_from_rocm_smi_output('Card series: AMD Instinct MI300X'), 'mi300x')
        self.assertEqual(utils_lib.get_model_from_rocm_smi_output('Card series: AMD Instinct MI325X'), 'mi325')
        self.assertEqual(utils_lib.get_model_from_rocm_smi_output('Card series: AMD Instinct MI350X'), 'mi350')
        self.assertEqual(utils_lib.get_model_from_rocm_smi_output('Card series: AMD Instinct MI355X'), 'mi355')

    def test_get_model_from_rocm_smi_output_falls_back_to_device_id_for_mi350(self):
        smi_output = 'Device Name:        AMD Radeon Graphics\nDevice ID:          0x75a0\nGFX Version:        gfx950\n'
        self.assertEqual(utils_lib.get_model_from_rocm_smi_output(smi_output), 'mi350')

    def test_get_model_from_rocm_smi_output_falls_back_to_device_id_for_mi355(self):
        smi_output = 'Device Name:        AMD Radeon Graphics\nDevice ID:          0x75a3\nGFX Version:        gfx950\n'
        self.assertEqual(utils_lib.get_model_from_rocm_smi_output(smi_output), 'mi355')

    def test_get_model_from_rocm_smi_output_defaults_to_mi300x_when_unrecognized(self):
        smi_output = 'Device Name:        AMD Radeon Graphics\nDevice ID:          0x1234\n'
        self.assertEqual(utils_lib.get_model_from_rocm_smi_output(smi_output), 'mi300x')

    def test_wan_hf_snapshot_offline_check_commands_paths_quoted(self):
        snap_root = '/data/my hf cache/snapshots/abc123'
        cmds = utils_lib.wan_hf_snapshot_offline_check_commands(snap_root)
        self.assertIn('configuration.json', cmds)
        self.assertIn('low_noise diffusion shards (6 x >500MiB)', cmds)
        quoted_cfg = shlex.quote(os.path.join(snap_root, 'configuration.json'))
        self.assertIn(quoted_cfg, cmds['configuration.json'])
        for label, cmd in cmds.items():
            self.assertIn('OK', cmd, msg=label)
            self.assertIn('MISSING', cmd, msg=label)

    def test_omit_doc_config_keys_drops_examples_and_comments(self):
        raw = {
            'os_version': '<changeme>',
            '_example_os_version': 'Ubuntu 24.04.1 LTS',
            '_comment': 'docs',
            'fw_dict': {'CP_MEC1': '<changeme>', '_example_CP_MEC1': '32945'},
            'notes': ['_keep', {'_comment': 'x', 'gpu_count': '<changeme>'}],
        }
        self.assertEqual(
            utils_lib.omit_doc_config_keys(raw),
            {
                'os_version': '<changeme>',
                'fw_dict': {'CP_MEC1': '<changeme>'},
                'notes': ['_keep', {'gpu_count': '<changeme>'}],
            },
        )


class TestConvertPhdlJsonToDict(unittest.TestCase):
    JSON = '{"card0": {"PCI Bus": "0000:05:00.0"}}'
    PARSED = {'card0': {'PCI Bus': '0000:05:00.0'}}
    WARNING = 'WARNING: ROCm-SMI is fully deprecated as of ROCm 10.1. Please switch to AMD-SMI.'

    @patch('cvs.lib.utils_lib.fail_test')
    def test_plain_json_parses(self, mock_fail_test):
        self.assertEqual(utils_lib.convert_phdl_json_to_dict({'n1': self.JSON + '\n'}), {'n1': self.PARSED})
        mock_fail_test.assert_not_called()

    @patch('cvs.lib.utils_lib.fail_test')
    def test_warning_after_json_is_dropped(self, mock_fail_test):
        out = utils_lib.convert_phdl_json_to_dict({'n1': self.JSON + '\n' + self.WARNING + '\n'})
        self.assertEqual(out, {'n1': self.PARSED})
        mock_fail_test.assert_not_called()

    @patch('cvs.lib.utils_lib.fail_test')
    def test_warning_before_json_is_dropped(self, mock_fail_test):
        out = utils_lib.convert_phdl_json_to_dict({'n1': self.WARNING + '\n' + self.JSON + '\n'})
        self.assertEqual(out, {'n1': self.PARSED})
        mock_fail_test.assert_not_called()

    @patch('cvs.lib.utils_lib.fail_test')
    def test_warning_only_output_fails(self, mock_fail_test):
        self.assertEqual(utils_lib.convert_phdl_json_to_dict({'n1': self.WARNING + '\n'}), {'n1': {}})
        self.assertEqual(mock_fail_test.call_count, 1)
        self.assertTrue(mock_fail_test.call_args.args[0].startswith('Could not read JSON output from node n1: '))

    @patch('cvs.lib.utils_lib.fail_test')
    def test_two_json_documents_are_reported_not_read(self, mock_fail_test):
        # amd-smi 27.1.0 prints the GPU array and then an AI-NIC array for one
        # `list --json` call (AIMVT-583). Two documents are not one JSON document, so the
        # node is failed with what the decoder said instead of being read in part.
        out = utils_lib.convert_phdl_json_to_dict({'n1': self.JSON + '\n' + self.JSON + '\n'})
        self.assertEqual(out, {'n1': {}})
        self.assertIn('Extra data', mock_fail_test.call_args.args[0])
        self.assertIn('n1', mock_fail_test.call_args.args[0])


class TestResolveTestConfigPlaceholdersPaths(unittest.TestCase):
    """Path substitution is independent of a suite-specific config schema."""

    def test_user_id_resolves_in_aorta_path(self):
        raw = {"aorta_path": "/scratch/users/{user-id}/aorta"}
        cluster = {"username": "jdoe", "home_mount_dir_name": "home", "node_dir_name": "root"}
        resolved = utils_lib.resolve_test_config_placeholders(raw, cluster)
        self.assertEqual(resolved["aorta_path"], "/scratch/users/jdoe/aorta")

    def test_explicit_aorta_path_unchanged(self):
        raw = {"aorta_path": "/opt/my-aorta"}
        cluster = {"username": "jdoe", "home_mount_dir_name": "home", "node_dir_name": "root"}
        resolved = utils_lib.resolve_test_config_placeholders(raw, cluster)
        self.assertEqual(resolved["aorta_path"], "/opt/my-aorta")


class TestUnresolvedPlaceholderError(unittest.TestCase):
    RAW = {"auth": {"token": "hf_FAKE123<changeme>"}}

    def _logged_error(self, resolve):
        with patch('cvs.lib.utils_lib.log') as mock_log, self.assertRaises(SystemExit) as ctx:
            resolve()
        self.assertEqual(ctx.exception.code, 1)
        self.assertNotIn("hf_FAKE123", repr(mock_log.mock_calls))
        mock_log.error.assert_called_once()
        fmt, *args = mock_log.error.call_args.args
        return fmt % tuple(args)

    def test_unresolved_placeholder_message_omits_value(self):
        message = self._logged_error(lambda: utils_lib.resolve_test_config_placeholders(self.RAW, {"username": "jdoe"}))
        self.assertIn("auth.token", message)
        self.assertNotIn("hf_FAKE123", message)

    def test_cluster_config_error_names_the_field_not_the_value(self):
        message = self._logged_error(lambda: utils_lib.resolve_cluster_config_placeholders(self.RAW))
        self.assertIn("Unresolved placeholder found in cluster file", message)
        self.assertIn("auth.token", message)
        self.assertNotIn("hf_FAKE123", message)

    def test_every_unresolved_field_is_reported_at_once(self):
        raw = {
            "image": "<changeme>",
            "env": {"NCCL_IB_HCA": "<auto-detect>"},
            "volumes": ["/home:/home", "<changeme-models-mount>:/models:ro"],
            "mounts": {"<changeme>": "/models"},
            "gid": "<detect>",
        }
        message = self._logged_error(lambda: utils_lib.resolve_test_config_placeholders(raw, {"username": "jdoe"}))
        for path in ("image", "env.NCCL_IB_HCA", "volumes[1]", "mounts.<changeme>", "gid"):
            with self.subTest(path=path):
                self.assertIn(f"  {path}: placeholder not replaced", message)

    def test_documentation_keys_do_not_stop_a_filled_config(self):
        raw = {"_comment": "replace every <changeme>", "path": "/home/{user-id}", "nested": {"_note": "<detect>"}}
        resolved = utils_lib.resolve_test_config_placeholders(raw, {"username": "jdoe"})
        self.assertEqual(resolved["path"], "/home/jdoe")


class TestResolveClusterKeyPath(unittest.TestCase):
    def test_tilde_in_priv_key_file_expands_after_user_id(self):
        raw = {"username": "{user-id}", "priv_key_file": "~/.ssh/{user-id}_key", "note": "~/leave-this"}
        with (
            patch.dict(os.environ, {"USER": "alice", "LOGNAME": "", "USERNAME": ""}, clear=False),
            patch(
                'cvs.lib.utils_lib.os.path.expanduser',
                side_effect=lambda path: path.replace('~', '/home/alice', 1),
            ),
        ):
            resolved = utils_lib.resolve_cluster_config_placeholders(raw)
        self.assertEqual(resolved['username'], 'alice')
        self.assertEqual(resolved['priv_key_file'], '/home/alice/.ssh/alice_key')
        self.assertEqual(resolved['note'], '~/leave-this')

    def test_absolute_priv_key_file_is_unchanged(self):
        raw = {"username": "jdoe", "priv_key_file": "/home/jdoe/.ssh/id_rsa"}
        with patch('cvs.lib.utils_lib.os.path.expanduser', side_effect=lambda path: path) as expanduser:
            resolved = utils_lib.resolve_cluster_config_placeholders(raw)
        expanduser.assert_called_once_with('/home/jdoe/.ssh/id_rsa')
        self.assertEqual(resolved['priv_key_file'], '/home/jdoe/.ssh/id_rsa')


class TestConfigPlaceholderMap(unittest.TestCase):
    def test_cluster_without_user_keys_falls_back_to_user_env_then_root(self):
        with (
            patch.dict(os.environ, {"USER": "envuser"}),
            patch('cvs.lib.utils_lib.os.path.expanduser', side_effect=lambda p: f"/homes/{p[1:]}"),
        ):
            mapping = utils_lib.config_placeholder_map({"path": "/opt"}, {})
        self.assertEqual(
            mapping,
            {
                'user-id': 'envuser',
                'user': 'envuser',
                'home': '/homes/envuser',
                'home-mount-dir': 'home',
                'node-dir-name': 'root',
                'run_dir': '',
            },
        )
        with patch.dict(os.environ, {}):
            os.environ.pop("USER", None)
            mapping = utils_lib.config_placeholder_map({}, {})
        self.assertEqual((mapping['user-id'], mapping['user']), ('root', 'root'))

    def test_resolver_expands_every_name_in_the_map(self):
        cluster = {'username': 'jdoe', 'home_mount_dir_name': 'mnt', 'node_dir_name': 'node7'}
        raw = {'path': '{user-id}:{user}:{home}:/{home-mount-dir}/{node-dir-name}'}
        with patch('cvs.lib.utils_lib.os.path.expanduser', side_effect=lambda p: f"/homes/{p[1:]}"):
            resolved = utils_lib.resolve_test_config_placeholders(raw, cluster)
        self.assertEqual(resolved['path'], 'jdoe:jdoe:/homes/jdoe:/mnt/node7')

    def test_resolver_keeps_a_blank_username_as_is(self):
        with patch.dict(os.environ, {'USER': 'envuser'}):
            resolved = utils_lib.resolve_test_config_placeholders({'path': '/home/{user-id}'}, {'username': ''})
        self.assertEqual(resolved['path'], '/home/')


class TestResolveRunDirPlaceholder(unittest.TestCase):
    """{run_dir} comes from RunLayout, the single source of truth for the paths.

    The import is deferred into the function under test: cvs.core.run_layout pulls
    in cvs/core/__init__.py, whose orchestrator factory reaches
    cvs/core/orchestrators/baremetal.py, which imports this module back at module
    level. By call time everything is imported and the cycle is gone.
    """

    CLUSTER = {"username": "jdoe", "home_mount_dir_name": "home", "node_dir_name": "root"}

    def setUp(self):
        RunLayout._reset()
        self.addCleanup(RunLayout._reset)
        patcher = patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_run_dir_substituted_from_the_layout(self):
        layout = RunLayout.get(self.tmp.name)
        raw = {"log_path": "{run_dir}/logs", "nested": ["{run_dir}/a", {"k": "{run_dir}/b"}]}
        resolved = utils_lib.resolve_test_config_placeholders(raw, self.CLUSTER)
        self.assertEqual(resolved["log_path"], f"{layout.run_dir}/logs")
        self.assertEqual(resolved["nested"][0], f"{layout.run_dir}/a")
        self.assertEqual(resolved["nested"][1]["k"], f"{layout.run_dir}/b")

    def test_environment_is_not_the_source_of_truth(self):
        # The layout is the one place the run directory is decided. An environment
        # that disagrees with it must not be able to redirect where artifacts land.
        layout = RunLayout.get(self.tmp.name)
        os.environ["CVS_RUN_DIR"] = "/somewhere/else"
        resolved = utils_lib.resolve_test_config_placeholders({"log_path": "{run_dir}/logs"}, self.CLUSTER)
        self.assertEqual(resolved["log_path"], f"{layout.run_dir}/logs")

    def test_run_dir_resolves_a_layout_when_none_exists_yet(self):
        # Leaving the token unresolved would create a directory literally named
        # "{run_dir}"; RunLayout.get() resolves one rather than substituting nothing.
        os.environ["CVS_WORKSPACE"] = self.tmp.name
        resolved = utils_lib.resolve_test_config_placeholders({"log_path": "{run_dir}/logs"}, self.CLUSTER)
        self.assertEqual(resolved["log_path"], f"{RunLayout.get().run_dir}/logs")

    def test_config_without_placeholder_resolves_no_layout(self):
        # Roughly half the test modules call this resolver and most of their configs
        # never mention {run_dir}. Reaching for the layout regardless would create a
        # run directory as a side effect of resolving an unrelated config.
        raw = {"log_path": "/var/log/cvs", "user": "{user-id}"}
        resolved = utils_lib.resolve_test_config_placeholders(raw, self.CLUSTER)
        self.assertEqual(resolved["log_path"], "/var/log/cvs")
        self.assertEqual(resolved["user"], "jdoe")
        self.assertIsNone(RunLayout._instance)


class TestLoadConfigSection(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)

    def write(self, text):
        path = os.path.join(self.tmpdir.name, 'config.json')
        with open(path, 'w') as f:
            f.write(text)
        return path

    def test_returns_requested_section(self):
        path = self.write(json.dumps({'transferbench': {'path': '/opt'}, 'other': {}}))
        self.assertEqual(utils_lib.load_config_section(path, 'transferbench'), {'path': '/opt'})

    def test_missing_section_names_sections_found(self):
        path = self.write(json.dumps({'_comment': 'x', 'topology_validation': {}}))
        with self.assertRaises(pytest.exit.Exception) as ctx:
            utils_lib.load_config_section(path, 'transferbench')
        message = str(ctx.exception)
        self.assertIn("no 'transferbench' section", message)
        self.assertIn('found: topology_validation', message)

    def test_missing_file(self):
        with self.assertRaises(pytest.exit.Exception) as ctx:
            utils_lib.load_config_section(os.path.join(self.tmpdir.name, 'nope.json'), 'transferbench')
        self.assertIn('not found', str(ctx.exception))

    def test_invalid_json(self):
        path = self.write('{not json')
        with self.assertRaises(pytest.exit.Exception) as ctx:
            utils_lib.load_config_section(path, 'transferbench')
        self.assertIn('not valid JSON', str(ctx.exception))

    def test_directory_is_reported_unreadable(self):
        with self.assertRaises(pytest.exit.Exception) as ctx:
            utils_lib.load_config_section(self.tmpdir.name, 'transferbench')
        self.assertIn('cannot be read', str(ctx.exception))

    def test_permission_denied_is_reported_unreadable(self):
        path = self.write('{}')
        with patch('builtins.open', side_effect=PermissionError(13, 'Permission denied')):
            with self.assertRaises(pytest.exit.Exception) as ctx:
                utils_lib.load_config_section(path, 'transferbench')
        self.assertIn('cannot be read', str(ctx.exception))
        self.assertIn('Permission denied', str(ctx.exception))

    def test_non_utf8_file_is_reported(self):
        path = os.path.join(self.tmpdir.name, 'binary.json')
        with open(path, 'wb') as f:
            f.write(b'\xff\xfe\x00{')
        with self.assertRaises(pytest.exit.Exception) as ctx:
            utils_lib.load_config_section(path, 'transferbench')
        self.assertIn('not UTF-8 text', str(ctx.exception))

    def test_non_object_section_is_rejected(self):
        for value in (None, [], 'x', 5):
            with self.subTest(value=value):
                path = self.write(json.dumps({'transferbench': value}))
                with self.assertRaises(pytest.exit.Exception) as ctx:
                    utils_lib.load_config_section(path, 'transferbench')
                self.assertIn("'transferbench' section that is not a JSON object", str(ctx.exception))
                self.assertIn(type(value).__name__, str(ctx.exception))

    def test_empty_section_is_returned(self):
        path = self.write(json.dumps({'transferbench': {}}))
        self.assertEqual(utils_lib.load_config_section(path, 'transferbench'), {})

    def test_only_underscore_keys_reports_none_found(self):
        path = self.write(json.dumps({'_a': 1, '_b': 2}))
        with self.assertRaises(pytest.exit.Exception) as ctx:
            utils_lib.load_config_section(path, 'transferbench')
        self.assertIn('found: none', str(ctx.exception))

    def test_underscore_section_name_is_returned(self):
        path = self.write(json.dumps({'_internal': {'x': 1}}))
        self.assertEqual(utils_lib.load_config_section(path, '_internal'), {'x': 1})

    def test_non_object_top_level_reports_none_found(self):
        for data in ([1, 2, 3], 'transferbench', 42):
            with self.subTest(data=data):
                path = self.write(json.dumps(data))
                with self.assertRaises(pytest.exit.Exception) as ctx:
                    utils_lib.load_config_section(path, 'transferbench')
                self.assertIn('found: none', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
