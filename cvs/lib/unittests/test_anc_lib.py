# cvs/lib/unittests/test_anc_lib.py
import os
import unittest
from unittest.mock import MagicMock, mock_open, patch

import cvs.lib.anc_lib as anc_lib
from cvs.unittests.support import TMP


def _patch_run_dir(run_dir):
    '''Patch RunLayout.get() so resolve_anc_log_folder resolves to a fixed run_dir
    without touching the filesystem or the scheduler environment.'''
    layout = MagicMock()
    layout.run_dir = run_dir
    return patch("cvs.core.run_layout.RunLayout.get", return_value=layout)


class TestAncExtraArgs(unittest.TestCase):
    """anc_extra_args / anc_py_args: config anc.extra_args is appended before the selection."""

    def test_missing_key_is_empty(self):
        self.assertEqual(anc_lib.anc_extra_args({}), "")
        self.assertEqual(anc_lib.anc_extra_args(None), "")

    def test_empty_values_are_empty(self):
        self.assertEqual(anc_lib.anc_extra_args({"extra_args": []}), "")
        self.assertEqual(anc_lib.anc_extra_args({"extra_args": ["  "]}), "")

    def test_list_is_split_quoted_and_joined(self):
        cfg = {"extra_args": ["--syssettings-skip", "--item-skip 'skip me'"]}
        self.assertEqual(anc_lib.anc_extra_args(cfg), "--syssettings-skip --item-skip 'skip me'")
        multi = {"extra_args": ["--flag value", "--other"]}
        self.assertEqual(anc_lib.anc_extra_args(multi), "--flag value --other")

    def test_invalid_shell_quoting_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid shell quoting"):
            anc_lib.anc_extra_args({"extra_args": ["--item-skip 'unclosed"]})

    def test_non_string_items_are_rejected(self):
        with self.assertRaises(ValueError):
            anc_lib.anc_extra_args({"extra_args": ["--syssettings-skip", 7]})
        with self.assertRaises(ValueError):
            anc_lib.anc_extra_args({"extra_args": {"flag": True}})
        with self.assertRaisesRegex(ValueError, "anc.extra_args must be a list"):
            anc_lib.anc_extra_args({"extra_args": "--syssettings-skip"})

    def test_py_args_without_extras_is_the_plain_selection(self):
        self.assertEqual(anc_lib.anc_py_args("", "-i", "no_op"), "-i no_op")

    def test_py_args_puts_extras_before_the_selection(self):
        self.assertEqual(anc_lib.anc_py_args("--syssettings-skip", "-g", "cpu gpu"), "--syssettings-skip -g cpu gpu")


class TestResolveAncInstallPrefix(unittest.TestCase):
    '''resolve_anc_install_prefix: tar honours ANC_INSTALL_PATH; deb/rpm ignore it.'''

    def test_tar_with_custom_path(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/my/anc"}}
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "tar"), "/home/u/my/anc")

    def test_tar_blank_falls_back_to_default(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": ""}}
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "tar"), anc_lib.ANC_TOOLS_PREFIX)

    def test_tar_whitespace_only_falls_back(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "   "}}
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "tar"), anc_lib.ANC_TOOLS_PREFIX)

    def test_tar_missing_key_falls_back(self):
        cfg = {"anc": {}}
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "tar"), anc_lib.ANC_TOOLS_PREFIX)

    def test_deb_ignores_custom_path(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/my/anc"}}
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "deb"), anc_lib.ANC_TOOLS_PREFIX)

    def test_rpm_ignores_custom_path(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/my/anc"}}
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "rpm"), anc_lib.ANC_TOOLS_PREFIX)

    def test_tilde_is_expanded(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "~/my/anc"}}
        expected = os.path.abspath(os.path.expanduser("~/my/anc"))
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "tar"), expected)

    def test_trailing_slash_normalised(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/my/anc/"}}
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "tar"), "/home/u/my/anc")


class TestResolveAncPaths(unittest.TestCase):
    '''resolve_anc_paths: derives anc_dir/anc_bin under the resolved prefix.'''

    def test_relocated_tar_paths(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/my/anc"}}
        paths = anc_lib.resolve_anc_paths(cfg, "tar")
        self.assertEqual(paths.prefix, "/home/u/my/anc")
        self.assertEqual(paths.anc_dir, "/home/u/my/anc/anc")
        self.assertEqual(paths.anc_bin, "/home/u/my/anc/anc/anc.py")

    def test_default_tar_paths_match_module_constants(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": ""}}
        paths = anc_lib.resolve_anc_paths(cfg, "tar")
        self.assertEqual(paths.prefix, anc_lib.ANC_TOOLS_PREFIX)
        self.assertEqual(paths.anc_dir, anc_lib.ANC_DIR)
        self.assertEqual(paths.anc_bin, anc_lib.ANC_BIN)

    def test_deb_paths_are_default(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/my/anc"}}
        paths = anc_lib.resolve_anc_paths(cfg, "deb")
        self.assertEqual(paths.anc_bin, anc_lib.ANC_BIN)


class TestResolveAncPathsFromConfig(unittest.TestCase):
    '''resolve_anc_paths_from_config: pkg flavour inferred from the release URL.'''

    def test_tar_url_relocated(self):
        cfg = {
            "anc": {
                "anc_release_url": "http://x/anc-release-1.4.9-tar-linux-x64.tar.gz",
                "ANC_INSTALL_PATH": "/home/u/my/anc",
            }
        }
        self.assertEqual(anc_lib.resolve_anc_paths_from_config(cfg).anc_bin, "/home/u/my/anc/anc/anc.py")

    def test_deb_url_ignores_install_path(self):
        cfg = {
            "anc": {
                "anc_release_url": "http://x/anc-release-1.4.9-deb-linux-x64.tar.gz",
                "ANC_INSTALL_PATH": "/home/u/my/anc",
            }
        }
        self.assertEqual(anc_lib.resolve_anc_paths_from_config(cfg).anc_bin, anc_lib.ANC_BIN)

    def test_missing_url_honours_install_path_as_tar(self):
        # No URL: a configured ANC_INSTALL_PATH is treated as a tar relocation so
        # the probe hits where ANC actually lives.
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/my/anc"}}
        self.assertEqual(anc_lib.resolve_anc_paths_from_config(cfg).anc_bin, "/home/u/my/anc/anc/anc.py")

    def test_unrecognised_url_honours_install_path_as_tar(self):
        cfg = {"anc": {"anc_release_url": "http://x/mystery.bin", "ANC_INSTALL_PATH": "/home/u/my/anc"}}
        self.assertEqual(anc_lib.resolve_anc_paths_from_config(cfg).anc_bin, "/home/u/my/anc/anc/anc.py")

    def test_missing_url_blank_install_path_falls_back_to_default(self):
        self.assertEqual(anc_lib.resolve_anc_paths_from_config({"anc": {}}).anc_bin, anc_lib.ANC_BIN)
        cfg = {"anc": {"ANC_INSTALL_PATH": ""}}
        self.assertEqual(anc_lib.resolve_anc_paths_from_config(cfg).anc_bin, anc_lib.ANC_BIN)

    def test_non_string_url_does_not_crash(self):
        # A non-string anc_release_url (e.g. JSON number) must not raise; it is
        # coerced before flavour detection and only validated on the install path.
        cfg = {"anc": {"anc_release_url": 123, "ANC_INSTALL_PATH": "/home/u/my/anc"}}
        self.assertEqual(anc_lib.resolve_anc_paths_from_config(cfg).anc_bin, "/home/u/my/anc/anc/anc.py")


class TestSudoPrefixSnippet(unittest.TestCase):
    '''_sudo_prefix_snippet: emits a shell probe that selects sudo by writability.'''

    def test_snippet_mentions_prefix_and_writability_branch(self):
        snippet = anc_lib._sudo_prefix_snippet("/home/u/my/anc")
        self.assertIn("/home/u/my/anc", snippet)
        self.assertIn("SUDO=''", snippet)
        self.assertIn("SUDO='sudo'", snippet)
        self.assertIn("-w", snippet)


class TestNodeVersionMatchesUsesAncBin(unittest.TestCase):
    '''node_version_matches queries the passed anc_bin path.'''

    def test_custom_anc_bin_in_command(self):
        # Legacy node (no anc-release-* line): content-list probe yields nothing,
        # so it falls back to --version, read from the labelled Release line.
        class FakeOrch:
            def __init__(self):
                self.cmd = None

            def exec(self, cmd, timeout=None):
                self.cmd = cmd
                return {"node1": "Release Version: 1.4.9\n"}

        orch = FakeOrch()
        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(orch, "1.4.9", anc_bin="/home/u/my/anc/anc/anc.py")
        self.assertIn("'/home/u/my/anc/anc/anc.py' --version", orch.cmd)
        self.assertTrue(result["node1"])

    def test_direct_uses_content_list(self):
        content_out = (
            "Available content plugins (2):\n"
            "  Name                      Version Description\n"
            "  anc-release-rack-nda    1.5.5   Rack NDA Release\n"
            "  base                      1.0.0   Base ANC items\n"
        )

        class FakeOrch:
            def __init__(self):
                self.cmd = None

            def exec(self, cmd, timeout=None):
                self.cmd = cmd
                return {"node1": content_out}

        orch = FakeOrch()
        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(orch, "1.5.5", anc_bin="/opt/amdtools/anc/anc.py")
        self.assertIn("'/opt/amdtools/anc/anc.py' --content-list", orch.cmd)
        self.assertTrue(result["node1"])

    def test_spaced_prefix_anc_bin_is_quoted(self):
        # A prefix with a space must stay one shell argument: both the
        # content-list and the --version fallback probes single-quote anc_bin, so
        # the path is not split and the installed version is read (not read as
        # absent). Regression for the unquoted-probe split.
        cmds = []

        class FakeOrch:
            def exec(self, cmd, timeout=None):
                cmds.append(cmd)
                # content-list yields no anc-release-* line -> falls back to --version.
                if "--content-list" in cmd:
                    return {"node1": "no release line here\n"}
                return {"node1": "Release Version: 1.4.9\n"}

        anc_bin = "/home/u/anc install/anc/anc.py"
        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(FakeOrch(), "1.4.9", anc_bin=anc_bin)
        self.assertTrue(result["node1"])
        for cmd in cmds:
            self.assertIn(f"'{anc_bin}'", cmd)

    def test_direct_mismatch_is_false(self):
        # Installed 1.5.4 does NOT satisfy a request for 1.5.5 (installed < required).
        content_out = "  anc-release-rack-nda    1.5.4   Rack NDA Release\n"

        class FakeOrch:
            def exec(self, cmd, timeout=None):
                return {"node1": content_out}

        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(FakeOrch(), "1.5.5", anc_bin="/opt/amdtools/anc/anc.py")
        self.assertFalse(result["node1"])

    def test_direct_higher_installed_satisfies(self):
        # Installed 1.6.0 satisfies a request for 1.5.5 (installed >= required).
        content_out = "  anc-release-rack-nda    1.6.0   Rack NDA Release\n"

        class FakeOrch:
            def exec(self, cmd, timeout=None):
                return {"node1": content_out}

        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(FakeOrch(), "1.5.5", anc_bin="/opt/amdtools/anc/anc.py")
        self.assertTrue(result["node1"])

    def test_direct_installed_rc_satisfies_base_request(self):
        # Installed 1.7.0-rc.1 satisfies a request for base 1.7.0 (rc == base).
        content_out = "  anc-release-rack-nda    1.7.0-rc.1 Rack NDA Release\n"

        class FakeOrch:
            def exec(self, cmd, timeout=None):
                return {"node1": content_out}

        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(FakeOrch(), "1.7.0", anc_bin="/opt/amdtools/anc/anc.py")
        self.assertTrue(result["node1"])

    def test_direct_installed_rc1_satisfies_rc2_same_base(self):
        # rc is treated as its base: installed 1.7.0-rc.1 satisfies 1.7.0-rc.2
        # (both reduce to 1.7.0, so the rc number is never compared).
        content_out = "  anc-release-rack-nda    1.7.0-rc.1 Rack NDA Release\n"

        class FakeOrch:
            def exec(self, cmd, timeout=None):
                return {"node1": content_out}

        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(FakeOrch(), "1.7.0-rc.2", anc_bin="/opt/amdtools/anc/anc.py")
        self.assertTrue(result["node1"])

    def test_legacy_reads_release_version_label(self):
        # Legacy (<=1.4.x) node: no anc-release-* line -> fall back to --version,
        # read from the labelled "Release Version:" record.
        def exec_impl(cmd, timeout=None):
            if "--content-list" in cmd:
                return {"node1": "Available content plugins (2):\n  base - Base items\n"}
            return {"node1": "Release Name: rack-nda\nRelease Version: 1.4.10\n"}

        class FakeOrch:
            def exec(self, cmd, timeout=None):
                return exec_impl(cmd, timeout)

        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(FakeOrch(), "1.4.9", anc_bin="/opt/amdtools/anc/anc.py")
        self.assertTrue(result["node1"])  # legacy 1.4.10 >= 1.4.9

    def test_generation_detected_from_node_not_url(self):
        # A direct build is present (anc-release-* line); its --version would
        # report an unrelated tool version, but that is never consulted because
        # the content-list line is authoritative. No is_direct flag is passed.
        cmds = []

        def exec_impl(cmd, timeout=None):
            cmds.append(cmd)
            if "--content-list" in cmd:
                return {"node1": "  anc-release-rack-nda    1.6.0   Rack NDA Release\n"}
            return {"node1": "Framework Version: 0.9.9"}

        class FakeOrch:
            def exec(self, cmd, timeout=None):
                return exec_impl(cmd, timeout)

        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(FakeOrch(), "1.5.5", anc_bin="/opt/amdtools/anc/anc.py")
        self.assertTrue(result["node1"])  # 1.6.0 (content-list) >= 1.5.5, not 0.9.9
        self.assertFalse(any("--version" in c for c in cmds))  # no fallback probe needed

    def test_absent_anc_does_not_satisfy(self):
        # No content-list line AND no Release Version line -> node does not satisfy.
        class FakeOrch:
            def exec(self, cmd, timeout=None):
                return {"node1": "anc.py: command not found"}

        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.node_version_matches(FakeOrch(), "1.4.9", anc_bin="/opt/amdtools/anc/anc.py")
        self.assertFalse(result["node1"])


class TestCompareAncVersions(unittest.TestCase):
    '''compare_anc_versions / parse_anc_version: ANC version ordering.'''

    def test_parse_strips_rc_to_base(self):
        # rc is stripped to its base: parse returns a bare base tuple, never a pair.
        self.assertEqual(anc_lib.parse_anc_version("1.7.0"), (1, 7, 0))
        self.assertEqual(anc_lib.parse_anc_version("1.7.0-rc.1"), (1, 7, 0))
        self.assertEqual(anc_lib.parse_anc_version("1.4.9"), (1, 4, 9))

    def test_parse_none_when_no_version(self):
        self.assertIsNone(anc_lib.parse_anc_version(""))
        self.assertIsNone(anc_lib.parse_anc_version("no-version-here"))

    def test_parse_bare_integer_is_not_a_version(self):
        self.assertIsNone(anc_lib.parse_anc_version("7"))

    def test_parse_rc_reduced_with_trailing_text(self):
        # The rc token is matched (so surrounding text does not drop it) but
        # reduced to its base; the rc number is never carried or compared.
        self.assertEqual(anc_lib.parse_anc_version("ANC 1.7.0-rc.1 build"), (1, 7, 0))
        self.assertEqual(anc_lib.compare_anc_versions("1.7.0-rc.1 build", "1.7.0-rc.2"), 0)

    def test_is_strict_anc_version(self):
        # Strict gate for user-configured values: whole-string match only. An
        # rc-form token is accepted (it means its base).
        self.assertTrue(anc_lib.is_strict_anc_version("1.7.0"))
        self.assertTrue(anc_lib.is_strict_anc_version("1.7.0-rc.1"))
        self.assertTrue(anc_lib.is_strict_anc_version(" 1.4.9 "))
        for bad in ("1.7.0-rc.bad", "release-1.7.0", "1.7.0 build", "1.7.0-RC.2", "7", "", None):
            self.assertFalse(anc_lib.is_strict_anc_version(bad), bad)

    def test_rc_equals_its_base(self):
        self.assertEqual(anc_lib.compare_anc_versions("1.7.0-rc.1", "1.7.0"), 0)
        self.assertEqual(anc_lib.compare_anc_versions("1.7.0", "1.7.0-rc.1"), 0)

    def test_rc_to_rc_of_same_base_is_equal(self):
        # rc number is never compared: any two rc of the same base are equal.
        self.assertEqual(anc_lib.compare_anc_versions("1.7.0-rc.1", "1.7.0-rc.2"), 0)
        self.assertEqual(anc_lib.compare_anc_versions("1.7.0-rc.2", "1.7.0-rc.1"), 0)
        self.assertEqual(anc_lib.compare_anc_versions("1.7.0-rc.2", "1.7.0-rc.10"), 0)

    def test_base_ordering(self):
        self.assertEqual(anc_lib.compare_anc_versions("1.6.0", "1.7.0-rc.1"), -1)
        self.assertEqual(anc_lib.compare_anc_versions("1.7.0-rc.5", "1.8.0"), -1)
        self.assertEqual(anc_lib.compare_anc_versions("1.4.9", "1.4.10"), -1)

    def test_zero_padding(self):
        self.assertEqual(anc_lib.compare_anc_versions("1.7", "1.7.0"), 0)

    def test_unparseable_raises(self):
        with self.assertRaises(ValueError):
            anc_lib.compare_anc_versions("garbage", "1.7.0")

    def test_satisfies(self):
        self.assertTrue(anc_lib.anc_version_satisfies("1.7.0-rc.1", "1.7.0"))
        self.assertTrue(anc_lib.anc_version_satisfies("1.8.0", "1.7.0"))
        # rc is treated as its base: rc.1 satisfies rc.2 of the same base.
        self.assertTrue(anc_lib.anc_version_satisfies("1.7.0-rc.1", "1.7.0-rc.2"))
        self.assertFalse(anc_lib.anc_version_satisfies("1.6.0", "1.7.0"))
        self.assertFalse(anc_lib.anc_version_satisfies("garbage", "1.7.0"))


class TestParseReleaseVersionFromContentList(unittest.TestCase):
    '''parse_release_version_from_content_list: read the anc-release-* version column.'''

    def test_direct_155_output(self):
        out = (
            "Start Time: 2026-08-07 12:08:45\n"
            "Available content plugins (5):\n"
            "  Name                      Version Description\n"
            "  anc-release-rack-nda    1.5.5   Rack NDA Release\n"
            "  base                      1.0.0   Base ANC items\n"
            "Program exiting with return code ANC_SUCCESS [0]\n"
        )
        self.assertEqual(anc_lib.parse_release_version_from_content_list(out), "1.5.5")

    def test_legacy_two_column_returns_none(self):
        # Legacy <=1.4.x has no version column and no anc-release-* plugin.
        out = (
            "Available content plugins (4):\n"
            "  base - Base ANC items and utilities...\n"
            "  rack_nda - Rack NDA Test Content\n"
        )
        self.assertIsNone(anc_lib.parse_release_version_from_content_list(out))

    def test_hardware_discovery_failure_returns_none(self):
        out = "FATAL: Error occurred during hardware discovery\n"
        self.assertIsNone(anc_lib.parse_release_version_from_content_list(out))

    def test_empty_returns_none(self):
        self.assertIsNone(anc_lib.parse_release_version_from_content_list(""))
        self.assertIsNone(anc_lib.parse_release_version_from_content_list(None))

    def test_two_part_version(self):
        out = "  anc-release-cpu-nda    2.0   CPU NDA Release\n"
        self.assertEqual(anc_lib.parse_release_version_from_content_list(out), "2.0")

    def test_rc_version_from_real_node_output(self):
        # Shape of a real --content-list run that carries an rc release version.
        out = (
            "Start Time: 2026-09-23 07:43:13\n"
            "Log Directory: /home/testuser/logs/anc_20260923-074313\n\n"
            "Available content plugins (6):\n"
            "  Name                      Version Description\n"
            "  nic-nda                 1.0.0   NDA Test Content for AMD AINIC\n"
            "  anc-release-rack-nda    1.7.0-rc.1 Rack NDA Release\n"
            "  base                      1.1.0   Base ANC items and utilities available for all test plans\n"
            "  rack-nda                1.0.3   Rack NDA Test Content\n"
            "Program exiting with return code ANC_SUCCESS [0]\n"
        )
        self.assertEqual(anc_lib.parse_release_version_from_content_list(out), "1.7.0-rc.1")

    def test_malformed_rc_in_column_is_rejected(self):
        out = "  anc-release-rack-nda    1.7.0-rc.bad   Rack NDA Release\n"
        self.assertIsNone(anc_lib.parse_release_version_from_content_list(out))


class TestParseVersionFromVersionOutput(unittest.TestCase):
    '''_parse_version_from_version_output: read ONLY the labelled Release Version
    record, never an unrelated number from stdout/stderr.'''

    def test_reads_release_version_line(self):
        out = "Release Name: rack-nda\nRelease Version: 1.4.9\n"
        self.assertEqual(anc_lib._parse_version_from_version_output(out), "1.4.9")

    def test_label_is_case_insensitive_token_is_not(self):
        self.assertEqual(anc_lib._parse_version_from_version_output("release version: 1.4.9"), "1.4.9")
        self.assertEqual(anc_lib._parse_version_from_version_output("ANC Release Version: 1.7.0-rc.1"), "1.7.0-rc.1")
        # The label is case-insensitive but the -rc TOKEN is not: an uppercase RC
        # is rejected (None) rather than silently truncated to its base.
        self.assertIsNone(anc_lib._parse_version_from_version_output("Release Version: 1.7.0-RC.2"))

    def test_ignores_unrelated_numbers_and_paths(self):
        # A warning number before the version, or the version inside a "No such
        # file" path when ANC is absent, must NOT be read as the release.
        self.assertEqual(
            anc_lib._parse_version_from_version_output("WARNING: libfoo 2.3\nRelease Version: 1.4.9\n"), "1.4.9"
        )
        self.assertIsNone(anc_lib._parse_version_from_version_output("bash: /opt/anc-1.6.0/anc/anc.py: No such file\n"))

    def test_no_release_line_is_none(self):
        self.assertIsNone(anc_lib._parse_version_from_version_output("anc.py: command not found"))
        self.assertIsNone(anc_lib._parse_version_from_version_output(""))
        self.assertIsNone(anc_lib._parse_version_from_version_output(None))


class TestDetectPackageFlavour(unittest.TestCase):
    '''detect_package_flavour: flavour + legacy/direct generation from the name.'''

    def test_legacy_tar_token(self):
        url = "http://x/anc-release-rack-nda-1.4.9-tar-linux-x64.tar.gz"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("tar", False))

    def test_legacy_deb_token(self):
        url = "http://x/anc-release-rack-nda-1.4.9-deb-linux-x64.tar.gz"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("deb", False))

    def test_legacy_rpm_token(self):
        url = "http://x/anc-release-rack-nda-1.4.9-rpm-linux-x64.tar.gz"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("rpm", False))

    def test_legacy_dot_token_tar(self):
        # Trailing "-tar." before the extension is legacy, NOT a direct tar.
        url = "http://x/anc-release-rack-nda-1.4.9-tar.tar.gz"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("tar", False))

    def test_legacy_dot_token_deb(self):
        url = "http://x/anc-release-rack-nda-1.4.9-deb.tar.gz"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("deb", False))

    def test_direct_deb(self):
        url = "http://x/anc-release-rack-nda_1.5.5_amd64.deb"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("deb", True))

    def test_direct_rpm(self):
        url = "http://x/anc-release-rack-nda-1.5.5-1.x86_64.rpm"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("rpm", True))

    def test_direct_tar(self):
        url = "http://x/anc-release-rack-nda-1.5.5-x86_64.tar.gz"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("tar", True))

    def test_direct_tgz(self):
        url = "http://x/anc-release-rack-nda-1.5.5-x86_64.tgz"
        self.assertEqual(anc_lib.detect_package_flavour(url), anc_lib.PackageFlavour("tar", True))

    def test_unrecognised_raises(self):
        with self.assertRaises(ValueError):
            anc_lib.detect_package_flavour("http://x/mystery.bin")

    def test_detect_package_type_wrapper_direct_tar(self):
        self.assertEqual(anc_lib.detect_package_type("http://x/anc-1.5.5-x86_64.tar.gz"), "tar")

    def test_detect_package_type_wrapper_legacy_deb(self):
        self.assertEqual(anc_lib.detect_package_type("http://x/anc-1.4.9-deb-linux-x64.tar.gz"), "deb")


class TestParseVersionFromUrl(unittest.TestCase):
    '''parse_version_from_url: first dotted-numeric run in the filename.'''

    def test_legacy_url(self):
        self.assertEqual(
            anc_lib.parse_version_from_url("http://x/anc-release-rack-nda-1.4.9-tar-linux-x64.tar.gz"),
            "1.4.9",
        )

    def test_direct_tar_url(self):
        self.assertEqual(
            anc_lib.parse_version_from_url("http://x/anc-release-rack-nda-1.5.5-x86_64.tar.gz"),
            "1.5.5",
        )

    def test_direct_deb_url(self):
        self.assertEqual(
            anc_lib.parse_version_from_url("http://x/anc-release-rack-nda_1.5.5_amd64.deb"),
            "1.5.5",
        )

    def test_no_version_returns_none(self):
        self.assertIsNone(anc_lib.parse_version_from_url("http://x/anc-release.tar.gz"))

    def test_empty_returns_none(self):
        self.assertIsNone(anc_lib.parse_version_from_url(""))

    def test_rc_url_keeps_suffix(self):
        # The rc suffix is part of the version; the trailing package revision is not.
        self.assertEqual(
            anc_lib.parse_version_from_url("http://x/anc-release-rack-nda-1.7.0-rc.1-1.x86_64.rpm"),
            "1.7.0-rc.1",
        )

    def test_malformed_or_uppercase_rc_rejected(self):
        # Attached malformed / uppercase rc must NOT truncate to the base.
        self.assertIsNone(anc_lib.parse_version_from_url("http://x/anc-1.7.0-rc.bad.rpm"))
        self.assertIsNone(anc_lib.parse_version_from_url("http://x/anc-1.7.0-rc.1foo.rpm"))
        self.assertIsNone(anc_lib.parse_version_from_url("http://x/anc-1.7.0-RC.1.rpm"))

    def test_malformed_first_token_not_skipped(self):
        # A malformed leading token must be rejected, not skipped for a later
        # unrelated number (the 2.31 in a -glibc-2.31 suffix).
        self.assertIsNone(anc_lib.parse_version_from_url("http://x/anc-1.7.0-rc.bad-glibc-2.31.tar.gz"))

    def test_package_revision_still_allowed(self):
        self.assertEqual(
            anc_lib.parse_version_from_url("http://x/anc-1.7.0-rc.10-2.x86_64.rpm"),
            "1.7.0-rc.10",
        )


class TestConfiguredAncVersion(unittest.TestCase):
    '''_configured_anc_version: None only for None/blank, else the value as-is.'''

    def test_none_or_blank_is_unset(self):
        for unset in (None, "", "   "):
            self.assertIsNone(anc_lib._configured_anc_version({"anc_version": unset}), repr(unset))
        self.assertIsNone(anc_lib._configured_anc_version({}))

    def test_set_value_returned_as_is(self):
        self.assertEqual(anc_lib._configured_anc_version({"anc_version": "1.7.0"}), "1.7.0")
        self.assertEqual(anc_lib._configured_anc_version({"anc_version": "1.7.0-rc.1"}), "1.7.0-rc.1")

    def test_falsy_nonblank_is_set(self):
        # A present-but-falsy value (0 / False / "0") is NOT "unset": it reaches
        # the strict-token check instead of silently disabling the comparison.
        for falsy in (0, False, "0"):
            self.assertEqual(anc_lib._configured_anc_version({"anc_version": falsy}), falsy, repr(falsy))


class TestUrlTooOld(unittest.TestCase):
    '''_url_too_old: True only when the URL version is strictly below anc_version.'''

    def test_url_newer_is_not_too_old(self):
        cfg = {"anc_release_url": "http://x/anc-1.5.5-x86_64.tar.gz"}
        too_old, url_version = anc_lib._url_too_old(cfg, "1.5.4")
        self.assertFalse(too_old)
        self.assertEqual(url_version, "1.5.5")

    def test_url_equal_is_not_too_old(self):
        cfg = {"anc_release_url": "http://x/anc-1.5.5-x86_64.tar.gz"}
        too_old, _ = anc_lib._url_too_old(cfg, "1.5.5")
        self.assertFalse(too_old)

    def test_url_older_is_too_old(self):
        cfg = {"anc_release_url": "http://x/anc-1.5.5-x86_64.tar.gz"}
        too_old, url_version = anc_lib._url_too_old(cfg, "1.5.6")
        self.assertTrue(too_old)
        self.assertEqual(url_version, "1.5.5")

    def test_rc_url_equals_base_request(self):
        # rc is treated as its base, so an rc URL is NOT too old for its base.
        cfg = {"anc_release_url": "http://x/anc-1.7.0-rc.1-1.x86_64.rpm"}
        too_old, _ = anc_lib._url_too_old(cfg, "1.7.0")
        self.assertFalse(too_old)

    def test_unparseable_url_is_no_opinion(self):
        cfg = {"anc_release_url": "http://x/anc-release.tar.gz"}
        too_old, url_version = anc_lib._url_too_old(cfg, "1.5.5")
        self.assertFalse(too_old)
        self.assertIsNone(url_version)


class _RecordingOrch:
    '''Minimal orch stand-in: records the install command, returns a success line.'''

    def __init__(self, response):
        self.cmd = None
        self._response = response

    def exec(self, cmd, timeout=None):  # noqa: ARG002
        self.cmd = cmd
        return dict(self._response)


class TestDirectInstallers(unittest.TestCase):
    '''Direct 1.5.0+ installers issue single-artifact download + install commands.'''

    CLUSTER = {"node_dict": {"node1": {}}, "username": "u", "priv_key_file": "k"}

    def _cfg(self, url, install_path=""):
        return {"anc": {"anc_release_url": url, "ANC_INSTALL_PATH": install_path}}

    def test_deb_direct_command_shape(self):
        cfg = self._cfg("http://x/anc-release-rack-nda_1.5.5_amd64.deb")
        orch = _RecordingOrch({"node1": "ANC_INSTALL_SUCCESS"})
        with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "update_test_result"):
            anc_lib._install_anc_deb_direct(orch, self.CLUSTER, cfg)
        self.assertIn("dpkg -i --force-depends ./anc.deb", orch.cmd)
        self.assertIn("anc-release-rack-nda_1.5.5_amd64.deb", orch.cmd)
        # No outer-tarball extraction for a direct package.
        self.assertNotIn("outer.tar.gz", orch.cmd)

    def test_rpm_direct_command_shape(self):
        cfg = self._cfg("http://x/anc-release-rack-nda-1.5.5-1.x86_64.rpm")
        orch = _RecordingOrch({"node1": "ANC_INSTALL_SUCCESS"})
        with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "update_test_result"):
            anc_lib._install_anc_rpm_direct(orch, self.CLUSTER, cfg)
        self.assertIn("dnf install -y ./anc.rpm", orch.cmd)
        self.assertNotIn("outer.tar.gz", orch.cmd)

    def test_tar_direct_default_prefix_no_rewrite(self):
        cfg = self._cfg("http://x/anc-release-rack-nda-1.5.5-x86_64.tar.gz")
        orch = _RecordingOrch({"node1": "ANC_INSTALL_SUCCESS"})
        with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "_validate_exe_paths"):
            anc_lib._install_anc_tar_direct(orch, self.CLUSTER, cfg)
        self.assertIn(f"tar -xzf anc.tar.gz -C '{anc_lib.ANC_TOOLS_PREFIX}'", orch.cmd)
        # Single archive, no inner anc-tool/anc-content tarballs.
        self.assertNotIn("anc-tool", orch.cmd)
        self.assertNotIn("anc-content", orch.cmd)
        # Default prefix -> no exe_path rewrite.
        self.assertNotIn("Rewriting exe_path", orch.cmd)

    def test_tar_direct_relocated_rewrites_exe_path(self):
        cfg = self._cfg("http://x/anc-release-rack-nda-1.5.5-x86_64.tar.gz", install_path="/home/u/anc")
        orch = _RecordingOrch({"node1": "ANC_INSTALL_SUCCESS"})
        with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "_validate_exe_paths"):
            anc_lib._install_anc_tar_direct(orch, self.CLUSTER, cfg)
        self.assertIn("tar -xzf anc.tar.gz -C '/home/u/anc'", orch.cmd)
        self.assertIn("Rewriting exe_path", orch.cmd)
        self.assertIn(f"s#{anc_lib.ANC_TOOLS_PREFIX}#/home/u/anc#g", orch.cmd)


class _ProbeOrch:
    '''orch stand-in for resolve_anc_install_location: records the probe command
    and returns a canned per-host response.'''

    def __init__(self, response):
        self.cmd = None
        self._response = response

    def exec(self, cmd, timeout=None):  # noqa: ARG002
        self.cmd = cmd
        return dict(self._response)


class TestResolveAncInstallLocation(unittest.TestCase):
    '''resolve_anc_install_location: probe by URL flavour, verify, cache.'''

    def setUp(self):
        anc_lib._ANC_INSTALL_PATHS = None
        globals_patcher = patch.object(anc_lib.globals, "error_list", [])
        globals_patcher.start()
        self.addCleanup(globals_patcher.stop)
        self.addCleanup(setattr, anc_lib, "_ANC_INSTALL_PATHS", None)

    def _cluster(self):
        return {"node_dict": {"node1": {}}, "username": "u", "priv_key_file": "k"}

    def test_deb_probes_default_prefix(self):
        cfg = {"anc": {"anc_release_url": "http://x/anc_1.5.5_amd64.deb", "ANC_INSTALL_PATH": "/home/u/anc"}}
        orch = _ProbeOrch({"node1": "ANC_PRESENT"})
        with patch.object(anc_lib, "print_test_output"):
            paths = anc_lib.resolve_anc_install_location(orch, self._cluster(), cfg)
        self.assertEqual(paths.anc_bin, anc_lib.ANC_BIN)
        self.assertIn(anc_lib.ANC_BIN, orch.cmd)
        self.assertIs(anc_lib._ANC_INSTALL_PATHS, paths)

    def test_tar_probes_relocated_prefix(self):
        cfg = {"anc": {"anc_release_url": "http://x/anc-1.5.5-x86_64.tar.gz", "ANC_INSTALL_PATH": "/home/u/anc"}}
        orch = _ProbeOrch({"node1": "ANC_PRESENT"})
        with patch.object(anc_lib, "print_test_output"):
            paths = anc_lib.resolve_anc_install_location(orch, self._cluster(), cfg)
        self.assertEqual(paths.anc_bin, "/home/u/anc/anc/anc.py")
        self.assertIn("/home/u/anc/anc/anc.py", orch.cmd)

    def test_missing_fails_and_clears_cache(self):
        cfg = {"anc": {"anc_release_url": "http://x/anc-1.5.5-x86_64.tar.gz", "ANC_INSTALL_PATH": "/home/u/anc"}}
        orch = _ProbeOrch({"node1": ""})
        with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "fail_test") as ft:
            result = anc_lib.resolve_anc_install_location(orch, self._cluster(), cfg)
        self.assertIsNone(result)
        self.assertIsNone(anc_lib._ANC_INSTALL_PATHS)
        ft.assert_called_once()
        self.assertIn("/home/u/anc/anc/anc.py", ft.call_args[0][0])

    def _run(self, nodes, response):
        '''Resolve against a cluster of ``nodes`` with a canned probe ``response``.

        Returns (result, recorded_failure_messages).
        '''
        cluster = {"node_dict": {n: {} for n in nodes}, "username": "u", "priv_key_file": "k"}
        cfg = {"anc": {"anc_release_url": "http://x/anc-1.5.5-x86_64.tar.gz", "ANC_INSTALL_PATH": "/home/u/anc"}}
        with patch.object(anc_lib, "print_test_output"):
            result = anc_lib.resolve_anc_install_location(_ProbeOrch(response), cluster, cfg)
        return result, list(anc_lib.globals.error_list)

    def test_partial_coverage_fails(self):
        result, errors = self._run(["node1", "node2"], {"node1": "ANC_PRESENT", "node2": ""})
        self.assertIsNone(result)
        self.assertIsNone(anc_lib._ANC_INSTALL_PATHS)
        self.assertEqual(len(errors), 1)
        self.assertIn("node2", errors[0])
        self.assertIn("ANC installation not found in the path", errors[0])

    def test_unreachable_node_is_not_reported_as_a_missing_install(self):
        # node2 produced no output at all, so orch.exec drops it from the result.
        result, errors = self._run(["node1", "node2"], {"node1": "ANC_PRESENT"})
        self.assertIsNone(result)
        self.assertIsNone(anc_lib._ANC_INSTALL_PATHS)
        self.assertEqual(len(errors), 1)
        self.assertIn("node2", errors[0])
        self.assertIn("unreachable", errors[0])
        self.assertIn("install location probe", errors[0])
        self.assertNotIn("ANC installation not found in the path", errors[0])

    def test_transport_unreachable_marker_is_not_a_missing_install(self):
        # The SSH backends KEEP an unreachable host and give it the marker as its
        # output, so it is present in out_dict. Judging only absence would send
        # this node down the presence loop and blame a healthy install path.
        from cvs.lib.parallel.phandle import UNREACHABLE_MARKER

        result, errors = self._run(["node1", "node2"], {"node1": "ANC_PRESENT", "node2": UNREACHABLE_MARKER})
        self.assertIsNone(result)
        self.assertIsNone(anc_lib._ANC_INSTALL_PATHS)
        self.assertEqual(len(errors), 1)
        self.assertIn("node2", errors[0])
        self.assertIn("unreachable", errors[0])
        self.assertNotIn("ANC installation not found in the path", errors[0])

    def test_marker_appended_to_partial_output_still_reads_as_unreachable(self):
        from cvs.lib.parallel.phandle import UNREACHABLE_MARKER

        result, errors = self._run(["node1"], {"node1": "ANC_PRESENT" + UNREACHABLE_MARKER})
        self.assertIsNone(result)
        self.assertEqual(len(errors), 1)
        self.assertIn("unreachable", errors[0])

    def test_unreachable_and_missing_yield_exactly_one_message_each(self):
        result, errors = self._run(["node1", "node2", "node3"], {"node1": "ANC_PRESENT", "node2": ""})
        self.assertIsNone(result)
        self.assertEqual(len(errors), 2)
        joined = "\n".join(errors)
        self.assertEqual(joined.count("node2"), 1)
        self.assertEqual(joined.count("node3"), 1)
        self.assertEqual(joined.count("ANC installation not found in the path"), 1)
        self.assertEqual(joined.count("unreachable"), 1)

    def test_every_node_unreachable_fails_and_caches_nothing(self):
        result, errors = self._run(["node1", "node2"], {})
        self.assertIsNone(result)
        self.assertIsNone(anc_lib._ANC_INSTALL_PATHS)
        self.assertEqual(len(errors), 2)
        self.assertTrue(all("unreachable" in e for e in errors))

    def test_unreachable_node_clears_a_previously_cached_path(self):
        anc_lib._ANC_INSTALL_PATHS = anc_lib.AncPaths("/stale", "/stale/anc", "/stale/anc/anc.py")
        result, _ = self._run(["node1"], {})
        self.assertIsNone(result)
        self.assertIsNone(anc_lib._ANC_INSTALL_PATHS)


class TestClusterPathAddition(unittest.TestCase):
    """_cluster_path_addition keeps only the entries the cluster file adds."""

    def test_prepend_form_yields_only_the_added_entries(self):
        self.assertEqual(anc_lib._cluster_path_addition("PATH", "/opt/tools/bin:$PATH"), "/opt/tools/bin")

    def test_append_form_yields_only_the_added_entries(self):
        self.assertEqual(anc_lib._cluster_path_addition("PATH", "$PATH:/opt/tools/bin"), "/opt/tools/bin")

    def test_plain_literal_is_kept_whole(self):
        self.assertEqual(anc_lib._cluster_path_addition("PATH", "/a:/b"), "/a:/b")

    def test_self_reference_alone_adds_nothing(self):
        self.assertEqual(anc_lib._cluster_path_addition("PATH", "$PATH"), "")

    def test_mid_string_self_reference_is_dropped_not_mirrored(self):
        # build_env_prefix treats this unsupported form as a LITERAL, so the host
        # shell gets a path entry spelled "$PATH". Dropping it is deliberate: a
        # literal "$PATH" entry resolves to nothing on root's search path.
        self.assertEqual(anc_lib._cluster_path_addition("PATH", "/a:$PATH:/b"), "/a:/b")

    def test_empty_components_are_dropped(self):
        # An empty component means "the current directory"; it must never reach
        # a root process's search path.
        self.assertEqual(anc_lib._cluster_path_addition("LD_LIBRARY_PATH", "$LD_LIBRARY_PATH:/opt/x"), "/opt/x")
        self.assertEqual(anc_lib._cluster_path_addition("PATH", "/a::/b:"), "/a:/b")
        self.assertEqual(anc_lib._cluster_path_addition("PATH", ":"), "")


class TestResolvedEnvVars(unittest.TestCase):
    """_resolved_env_vars reads what the orchestrator actually exports."""

    @staticmethod
    def _orch_with_config(env_vars, *, has_key=True):
        class FakeConfig:
            def get(self, key, default=None):
                if key == "env_vars" and has_key:
                    return env_vars
                return default

        class FakeOrch:
            config = FakeConfig()

        return FakeOrch()

    def test_orchestrator_config_wins_over_the_cluster_file(self):
        # from_configs merges the testsuite config OVER the cluster file, and
        # dict.update replaces, so the cluster value can be superseded entirely.
        cluster = {"env_vars": {"ROCM_PATH": "/stale-from-cluster"}}
        orch = self._orch_with_config({"ROCM_PATH": "/from-test-config"})
        self.assertEqual(anc_lib._resolved_env_vars(orch, cluster), {"ROCM_PATH": "/from-test-config"})

    def test_test_config_only_name_is_not_dropped(self):
        orch = self._orch_with_config({"HSA_OVERRIDE": "1"})
        self.assertEqual(anc_lib._resolved_env_vars(orch, {}), {"HSA_OVERRIDE": "1"})

    def test_config_reporting_none_is_not_overridden_by_a_stale_cluster_value(self):
        # None means "nothing is exported", not "look somewhere else".
        orch = self._orch_with_config(None)
        self.assertIsNone(anc_lib._resolved_env_vars(orch, {"env_vars": {"ROCM_PATH": "/stale"}}))

    def test_falls_back_to_the_cluster_file_without_a_config(self):
        # Direct callers and the orchestrator fakes in these tests.
        class BareOrch:
            pass

        cluster = {"env_vars": {"ROCM_PATH": "/x"}}
        self.assertEqual(anc_lib._resolved_env_vars(BareOrch(), cluster), {"ROCM_PATH": "/x"})

    def test_absent_everywhere_is_none(self):
        class BareOrch:
            pass

        self.assertIsNone(anc_lib._resolved_env_vars(BareOrch(), {}))
        self.assertIsNone(anc_lib._resolved_env_vars(None, None))


class TestMergePathAssignment(unittest.TestCase):
    """_merge_path_assignment builds the capture and env argument for one search path."""

    def test_entry_adding_nothing_yields_nothing(self):
        # "$PATH" alone contributes no entries of its own, so there is nothing
        # to merge and the caller must emit no capture either.
        self.assertEqual(anc_lib._merge_path_assignment("PATH", "$PATH"), ([], ""))

    def test_checked_var_reads_root_then_guards_the_argument(self):
        capture, assignment = anc_lib._merge_path_assignment("PATH", "/opt/tools/bin")
        self.assertEqual(len(capture), 2)
        self.assertIn("sudo -n printenv PATH", capture[0])
        self.assertIn(anc_lib.SUDO_ENV_CAPTURE_FAILED, capture[1])
        # The whole argument vanishes on a failed capture rather than becoming
        # an empty one, which env would read as PATH="".
        self.assertEqual(assignment, '${__cvs_arg_PATH:+"$__cvs_arg_PATH"}')

    def test_unchecked_var_assigns_directly_with_a_conditional_separator(self):
        # Root has no LD_LIBRARY_PATH to lose, so there is no guard token and the
        # configured entries stand alone when the capture is empty.
        capture, assignment = anc_lib._merge_path_assignment("LD_LIBRARY_PATH", "/opt/rocm/lib")
        self.assertEqual(len(capture), 1)
        self.assertNotIn(anc_lib.SUDO_ENV_CAPTURE_FAILED, capture[0])
        self.assertEqual(
            assignment,
            'LD_LIBRARY_PATH="${__cvs_sudo_LD_LIBRARY_PATH}${__cvs_sudo_LD_LIBRARY_PATH:+:}"/opt/rocm/lib',
        )

    def test_value_with_spaces_stays_one_argument(self):
        _, assignment = anc_lib._merge_path_assignment("PYTHONPATH", "/opt/a b/lib")
        self.assertIn("'/opt/a b/lib'", assignment)


class TestSudoEnvForward(unittest.TestCase):
    """_sudo_env_forward carries cluster env_vars past sudo's env_reset."""

    def test_no_env_vars_key_yields_empty(self):
        self.assertEqual(anc_lib._sudo_env_forward(None), ("", ""))

    def test_empty_env_vars_yields_empty(self):
        self.assertEqual(anc_lib._sudo_env_forward({}), ("", ""))

    def test_non_dict_env_vars_yields_empty(self):
        for bad in ("ROCM_PATH=/x", ["ROCM_PATH"], 7, None):
            self.assertEqual(anc_lib._sudo_env_forward(bad), ("", ""))

    def test_single_var_forwarded_by_name(self):
        prelude, seg = anc_lib._sudo_env_forward({"ROCM_PATH": "/opt/custom-rocm"})
        self.assertEqual(prelude, "")
        self.assertEqual(seg, 'env ROCM_PATH="$ROCM_PATH" ')

    def test_value_is_never_interpolated_for_a_plain_var(self):
        prelude, seg = anc_lib._sudo_env_forward({"FOO": "'; rm -rf / #"})
        self.assertEqual((prelude, seg), ("", 'env FOO="$FOO" '))

    def test_illegal_names_rejected(self):
        for bad in ("FOO; rm -rf /", "FOO BAR", "2FOO", "", "FOO-BAR", "FOO$BAR", "FOO'"):
            with self.assertRaises(ValueError):
                anc_lib._sudo_env_forward({bad: "v"})

    def test_non_string_name_rejected(self):
        with self.assertRaises(ValueError):
            anc_lib._sudo_env_forward({7: "v"})

    def test_illegal_name_rejected_even_when_value_blank(self):
        with self.assertRaises(ValueError):
            anc_lib._sudo_env_forward({"BAD NAME": ""})

    def test_search_path_keeps_root_value_first(self):
        # Replacing PATH would substitute the login user's PATH for sudoers
        # secure_path, dropping /sbin and /bin and with them the root-only
        # helpers ANC shells out to.
        prelude, seg = anc_lib._sudo_env_forward({"PATH": "/opt/tools/bin:$PATH"})
        self.assertIn("__cvs_sudo_PATH=$(sudo -n printenv PATH", prelude)
        self.assertIn('__cvs_arg_PATH="PATH=${__cvs_sudo_PATH}:"/opt/tools/bin', prelude)
        self.assertEqual(seg, 'env ${__cvs_arg_PATH:+"$__cvs_arg_PATH"} ')

    def test_only_configured_entries_are_forwarded_not_the_login_path(self):
        # "$PATH" in the configured value expands to the login user's ENTIRE
        # PATH; forwarding that would put user-writable dirs on root's path.
        for form in ("/opt/tools/bin:$PATH", "$PATH:/opt/tools/bin"):
            prelude, seg = anc_lib._sudo_env_forward({"PATH": form})
            self.assertIn("/opt/tools/bin", prelude)
            self.assertNotIn("${PATH}", prelude)
            self.assertNotIn('"$PATH"', prelude)
            self.assertNotIn("${PATH}", seg)

    def test_separator_only_when_root_had_a_value(self):
        prelude, _ = anc_lib._sudo_env_forward({"LD_LIBRARY_PATH": "/x"})
        _, seg = anc_lib._sudo_env_forward({"LD_LIBRARY_PATH": "/x"})
        self.assertIn("${__cvs_sudo_LD_LIBRARY_PATH:+:}", seg)

    def test_search_path_adding_nothing_is_skipped(self):
        self.assertEqual(anc_lib._sudo_env_forward({"PATH": "$PATH"}), ("", ""))

    def test_configured_entries_are_shell_quoted(self):
        prelude, _ = anc_lib._sudo_env_forward({"PATH": "/opt/a b;rm -rf /"})
        self.assertIn("'/opt/a b;rm -rf /'", prelude)

    def test_refused_path_capture_emits_no_assignment_at_all(self):
        # An empty capture for PATH means the read was refused. Assigning anyway
        # would hand root a PATH of only the configured entries -- worse than the
        # replace this exists to prevent, and severe enough that /bin/sh stops
        # resolving. The argument must expand to nothing instead.
        prelude, seg = anc_lib._sudo_env_forward({"PATH": "/opt/tools/bin"})
        self.assertIn('__cvs_arg_PATH=""', prelude)
        self.assertIn('if [ -n "$__cvs_sudo_PATH" ]', prelude)
        self.assertEqual(seg, 'env ${__cvs_arg_PATH:+"$__cvs_arg_PATH"} ')

    def test_unset_ld_library_path_still_gets_the_configured_value(self):
        # Root legitimately has no LD_LIBRARY_PATH, so an empty capture there is
        # normal and the configured entries become the whole value -- it must NOT
        # be dropped the way a refused PATH capture is.
        prelude, seg = anc_lib._sudo_env_forward({"LD_LIBRARY_PATH": "/opt/x"})
        self.assertNotIn("__cvs_arg_LD_LIBRARY_PATH", prelude)
        self.assertEqual(
            seg,
            'env LD_LIBRARY_PATH="${__cvs_sudo_LD_LIBRARY_PATH}${__cvs_sudo_LD_LIBRARY_PATH:+:}"/opt/x ',
        )

    def test_capture_marker_only_for_path(self):
        # Root legitimately has no LD_LIBRARY_PATH (sudo strips LD_*) or
        # PYTHONPATH, so a marker there would fire on every healthy run.
        prelude, _ = anc_lib._sudo_env_forward({"PATH": "/x"})
        self.assertIn(anc_lib.SUDO_ENV_CAPTURE_FAILED, prelude)
        for name in ("LD_LIBRARY_PATH", "PYTHONPATH"):
            prelude, _ = anc_lib._sudo_env_forward({name: "/x"})
            self.assertIn(f"__cvs_sudo_{name}=$(sudo -n printenv {name}", prelude)
            self.assertNotIn(anc_lib.SUDO_ENV_CAPTURE_FAILED, prelude)

    def test_merge_set_is_limited_to_paths_anc_consults(self):
        # MANPATH is excluded: a leading/trailing colon there is meaningful.
        self.assertEqual(anc_lib._SUDO_MERGE_PATH_VARS, frozenset({"PATH", "LD_LIBRARY_PATH", "PYTHONPATH"}))
        for name in ("MANPATH", "PKG_CONFIG_PATH", "LIBRARY_PATH", "CPATH"):
            prelude, seg = anc_lib._sudo_env_forward({name: "/x"})
            self.assertEqual(prelude, "")
            self.assertEqual(seg, f'env {name}="${name}" ')

    def test_blank_value_is_not_forwarded(self):
        for blank in ("", "   "):
            self.assertEqual(anc_lib._sudo_env_forward({"ROCM_PATH": blank}), ("", ""))

    def test_null_value_is_rejected_not_treated_as_blank(self):
        # An explicitly-supplied key with a null value is a mistake, not "unset".
        with self.assertRaises(ValueError):
            anc_lib._sudo_env_forward({"ROCM_PATH": None})

    def test_blank_value_skipped_but_others_kept(self):
        prelude, seg = anc_lib._sudo_env_forward({"ROCM_PATH": "", "HSA_OVERRIDE": "1"})
        self.assertEqual(prelude, "")
        self.assertEqual(seg, 'env HSA_OVERRIDE="$HSA_OVERRIDE" ')

    def test_mixed_merge_and_replace(self):
        prelude, seg = anc_lib._sudo_env_forward({"PATH": "/x", "ROCM_PATH": "/y"})
        self.assertIn("__cvs_sudo_PATH=", prelude)
        self.assertNotIn("__cvs_sudo_ROCM_PATH", prelude)
        self.assertIn('ROCM_PATH="$ROCM_PATH"', seg)
        self.assertIn('${__cvs_arg_PATH:+"$__cvs_arg_PATH"}', seg)


class TestWarnOnSudoCaptureFailure(unittest.TestCase):
    '''_warn_on_sudo_capture_failure surfaces a dropped search-path addition as a warning.'''

    def test_marker_logs_a_warning_naming_host_and_var(self):
        out = {"node1": f"something\n{anc_lib.SUDO_ENV_CAPTURE_FAILED}=PATH\nmore"}
        with patch.object(anc_lib.log, "warning") as warn:
            anc_lib._warn_on_sudo_capture_failure(out)
        warn.assert_called_once()
        self.assertEqual(warn.call_args[0][1], "node1")
        self.assertEqual(warn.call_args[0][2], "PATH")

    def test_warning_reports_the_dropped_additions_not_a_lost_root_path(self):
        # _sudo_env_forward emits NO assignment when the capture fails, so root
        # keeps its own PATH. A warning claiming the value replaced root's would
        # send the user to debug a system path that is still intact.
        out = {"node1": f"{anc_lib.SUDO_ENV_CAPTURE_FAILED}=PATH"}
        with patch.object(anc_lib.log, "warning") as warn:
            anc_lib._warn_on_sudo_capture_failure(out)
        message = warn.call_args[0][0] % tuple(warn.call_args[0][1:])
        self.assertIn("NOT forwarded", message)
        self.assertIn("root's PATH", message)
        self.assertNotIn("REPLACES", message)

    def test_no_marker_logs_nothing(self):
        with patch.object(anc_lib.log, "warning") as warn:
            anc_lib._warn_on_sudo_capture_failure({"node1": "clean output"})
        warn.assert_not_called()

    def test_empty_and_none_outputs_are_safe(self):
        with patch.object(anc_lib.log, "warning") as warn:
            anc_lib._warn_on_sudo_capture_failure({"node1": None, "node2": ""})
            anc_lib._warn_on_sudo_capture_failure(None)
        warn.assert_not_called()

    def test_each_affected_node_warns_once_per_var(self):
        out = {
            "node1": f"{anc_lib.SUDO_ENV_CAPTURE_FAILED}=PATH",
            "node2": f"{anc_lib.SUDO_ENV_CAPTURE_FAILED}=LD_LIBRARY_PATH",
        }
        with patch.object(anc_lib.log, "warning") as warn:
            anc_lib._warn_on_sudo_capture_failure(out)
        self.assertEqual(warn.call_count, 2)


class TestRunAncSelectionForwardsEnv(unittest.TestCase):
    '''The group/item command carries cluster env_vars through sudo, in both console modes.'''

    def setUp(self):
        anc_lib._ANC_INSTALL_PATHS = anc_lib.AncPaths("/opt/amdtools", "/opt/amdtools/anc", "/opt/amdtools/anc/anc.py")
        self.addCleanup(setattr, anc_lib, "_ANC_INSTALL_PATHS", None)

    def _run(self, cluster, print_all="True"):
        cfg = {"anc": {"print_all_to_console": print_all}}
        captured = {}

        class FakeOrch:
            def exec(self, cmd, inactivity_timeout=None):  # noqa: ARG002
                captured["cmd"] = cmd
                return {}

        with _patch_run_dir("/ws/cvs_runs/1"):
            with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "update_test_result"):
                anc_lib.run_anc_groups(FakeOrch(), cluster, cfg, ["cpu_content_check"], "test_cpu_content_check")
        return captured["cmd"]

    def _cluster(self, env_vars=None):
        cluster = {"node_dict": {"node1": {}}, "username": "u", "priv_key_file": "k"}
        if env_vars is not None:
            cluster["env_vars"] = env_vars
        return cluster

    def test_no_env_vars_leaves_command_unchanged(self):
        cmd = self._run(self._cluster())
        self.assertIn("sudo ./anc.py -g cpu_content_check", cmd)
        self.assertNotIn("env ", cmd)

    def test_env_vars_forwarded_in_print_all_mode(self):
        cmd = self._run(self._cluster({"ROCM_PATH": "/opt/custom-rocm"}))
        self.assertIn('sudo env ROCM_PATH="$ROCM_PATH" ./anc.py -g cpu_content_check', cmd)

    def test_env_vars_forwarded_in_quiet_mode(self):
        cmd = self._run(self._cluster({"ROCM_PATH": "/opt/custom-rocm"}), print_all="False")
        self.assertIn('sudo env ROCM_PATH="$ROCM_PATH" ./anc.py -g cpu_content_check', cmd)

    def test_illegal_env_var_name_is_a_reported_failure_not_a_traceback(self):
        # install_anc validates at the readiness chokepoint, but a direct caller
        # can reach run_anc_selection without it, so it must report rather than
        # raise -- every other failure in that function goes through fail_test.
        cluster = self._cluster({"BAD NAME": "v"})
        cfg = {"anc": {"print_all_to_console": "True"}}
        ran = {}

        class FakeOrch:
            def exec(self, cmd, inactivity_timeout=None):  # noqa: ARG002
                ran["cmd"] = cmd
                return {}

        with _patch_run_dir("/ws/cvs_runs/1"):
            with (
                patch.object(anc_lib, "print_test_output"),
                patch.object(anc_lib, "update_test_result"),
                patch.object(anc_lib, "fail_test") as ft,
            ):
                anc_lib.run_anc_groups(FakeOrch(), cluster, cfg, ["cpu_content_check"], "test_cpu_content_check")
        # No command is built, so nothing runs on the nodes.
        self.assertNotIn("cmd", ran)
        ft.assert_called_once()
        self.assertIn("env_vars", ft.call_args[0][0])

    def test_command_uses_the_resolved_env_not_the_cluster_file(self):
        # A test config that replaces env_vars must be what reaches sudo.
        class FakeConfig:
            def get(self, key, default=None):
                return {"ROCM_PATH": "/from-test-config"} if key == "env_vars" else default

        cluster = self._cluster({"ROCM_PATH": "/stale-from-cluster"})
        cfg = {"anc": {"print_all_to_console": "True"}}
        captured = {}

        class FakeOrch:
            config = FakeConfig()

            def exec(self, cmd, inactivity_timeout=None, timeout=None):  # noqa: ARG002
                # The sudo capability probe runs first; keep the ANC command.
                if "anc.py" in cmd:
                    captured["cmd"] = cmd
                return {"node1": "SUDO_ENV_OK"}

        with _patch_run_dir("/ws/cvs_runs/1"):
            with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "update_test_result"):
                anc_lib.run_anc_groups(FakeOrch(), cluster, cfg, ["cpu_content_check"], "test_cpu_content_check")
        self.assertIn('ROCM_PATH="$ROCM_PATH"', captured["cmd"])

    def test_path_capture_precedes_the_cd_in_print_all_mode(self):
        # The capture has to run before the command it feeds, in the same shell.
        cmd = self._run(self._cluster({"PATH": "/opt/tools/bin:$PATH"}))
        self.assertTrue(cmd.startswith("__cvs_sudo_PATH=$(sudo -n printenv PATH"), cmd[:80])
        self.assertLess(cmd.index("__cvs_sudo_PATH="), cmd.index("cd '"))
        self.assertIn('sudo env ${__cvs_arg_PATH:+"$__cvs_arg_PATH"}', cmd)

    def test_path_capture_precedes_the_cd_in_quiet_mode(self):
        cmd = self._run(self._cluster({"PATH": "/opt/tools/bin:$PATH"}), print_all="False")
        self.assertTrue(cmd.startswith("__cvs_sudo_PATH=$(sudo -n printenv PATH"), cmd[:80])
        self.assertLess(cmd.index("__cvs_sudo_PATH="), cmd.index("mkdir -p"))
        self.assertIn('sudo env ${__cvs_arg_PATH:+"$__cvs_arg_PATH"}', cmd)

    def test_non_path_var_adds_no_prelude_to_the_command(self):
        cmd = self._run(self._cluster({"ROCM_PATH": "/opt/custom-rocm"}))
        self.assertNotIn("__cvs_sudo_", cmd)
        self.assertTrue(cmd.startswith("cd '"), cmd[:60])


class TestSudoEnvUsable(unittest.TestCase):
    """_sudo_env_usable: forwarding is dropped, not fatal, when sudo forbids env."""

    @staticmethod
    def _orch(out):
        class FakeOrch:
            def exec(self, cmd, timeout=None):  # noqa: ARG002
                return dict(out)

        return FakeOrch()

    def _cluster(self, *nodes):
        return {"node_dict": {n: {} for n in nodes}, "username": "u", "priv_key_file": "k"}

    def test_permitted_on_every_node(self):
        out = {"node1": "SUDO_ENV_OK", "node2": "SUDO_ENV_OK"}
        self.assertTrue(anc_lib._sudo_env_usable(self._orch(out), self._cluster("node1", "node2")))

    def test_denied_on_one_node_disables_forwarding_everywhere(self):
        # Every node must run the same command, so one refusal drops it for all.
        out = {"node1": "SUDO_ENV_OK", "node2": ""}
        with patch.object(anc_lib.log, "warning") as warn:
            self.assertFalse(anc_lib._sudo_env_usable(self._orch(out), self._cluster("node1", "node2")))
        self.assertIn("node2", warn.call_args[0][-1])

    def test_unreachable_node_counts_as_denied(self):
        out = {"node1": "SUDO_ENV_OK"}
        with patch.object(anc_lib.log, "warning"):
            self.assertFalse(anc_lib._sudo_env_usable(self._orch(out), self._cluster("node1", "node2")))

    def test_probe_failure_does_not_block_the_run(self):
        class ExplodingOrch:
            def exec(self, cmd, timeout=None):  # noqa: ARG002
                raise RuntimeError("ssh down")

        with patch.object(anc_lib.log, "warning"):
            self.assertTrue(anc_lib._sudo_env_usable(ExplodingOrch(), self._cluster("node1")))


class TestRunAncGroupsUsesCachedPath(unittest.TestCase):
    '''run_anc_groups builds the command from the session-cached install path.'''

    def setUp(self):
        self.addCleanup(setattr, anc_lib, "_ANC_INSTALL_PATHS", None)

    def test_cached_path_used_in_command(self):
        cached = anc_lib.AncPaths(prefix="/home/u/anc", anc_dir="/home/u/anc/anc", anc_bin="/home/u/anc/anc/anc.py")
        anc_lib._ANC_INSTALL_PATHS = cached
        cluster = {"node_dict": {"node1": {}}, "username": "u", "priv_key_file": "k"}
        cfg = {"anc": {"print_all_to_console": "True"}}

        captured = {}

        class FakeOrch:
            def exec(self, cmd, inactivity_timeout=None):  # noqa: ARG002
                captured["cmd"] = cmd
                return {}

        with _patch_run_dir("/ws/cvs_runs/1"):
            with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "update_test_result"):
                anc_lib.run_anc_groups(FakeOrch(), cluster, cfg, ["cpu_content_check"], "test_cpu_content_check")

        self.assertIn("cd '/home/u/anc/anc' && sudo ./anc.py -g cpu_content_check", captured["cmd"])


class TestRunAncItems(unittest.TestCase):
    '''run_anc_items runs ``anc.py -i <item>`` (the item selector, not -g).'''

    def setUp(self):
        self.addCleanup(setattr, anc_lib, "_ANC_INSTALL_PATHS", None)
        anc_lib._ANC_INSTALL_PATHS = anc_lib.AncPaths("/opt/amdtools", "/opt/amdtools/anc", "/opt/amdtools/anc/anc.py")

    def _run(self, cfg, item="gemm_fp8_trig"):
        cluster = {"node_dict": {"node1": {}}, "username": "bob", "priv_key_file": "k"}
        captured = {}

        class FakeOrch:
            def exec(self, cmd, inactivity_timeout=None):  # noqa: ARG002
                captured["cmd"] = cmd
                return {}

        with _patch_run_dir("/ws/cvs_runs/1"):
            with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "update_test_result"):
                anc_lib.run_anc_items(FakeOrch(), cluster, cfg, [item], f"test_{item}")
        return captured["cmd"]

    def test_item_selector_print_all(self):
        cmd = self._run({"anc": {"print_all_to_console": "True"}})
        self.assertIn("sudo ./anc.py -i gemm_fp8_trig", cmd)
        self.assertNotIn("-g gemm_fp8_trig", cmd)

    def test_item_selector_quiet_mode(self):
        cmd = self._run({"anc": {"print_all_to_console": "False"}})
        self.assertIn("sudo ./anc.py -i gemm_fp8_trig", cmd)
        # Quiet mode greps for a missing group OR item FATAL line.
        self.assertIn("FATAL: (Group|Item)", cmd)

    def test_extra_args_precede_the_selection_in_both_console_modes(self):
        for print_all in ("True", "False"):
            with self.subTest(print_all=print_all):
                cmd = self._run({"anc": {"print_all_to_console": print_all, "extra_args": ["--syssettings-skip"]}})
                self.assertIn("sudo ./anc.py --syssettings-skip -i gemm_fp8_trig", cmd)

    def test_bad_extra_args_fail_the_test_before_anc_runs(self):
        cluster = {"node_dict": {"node1": {}}, "username": "bob", "priv_key_file": "k"}
        orch = MagicMock()
        with _patch_run_dir("/ws/cvs_runs/1"):
            with patch.object(anc_lib, "update_test_result"), patch.object(anc_lib, "fail_test") as ft:
                anc_lib.run_anc_items(orch, cluster, {"anc": {"extra_args": "--x"}}, ["gemm_fp8_trig"], "t")
        ft.assert_called_once()
        orch.exec.assert_not_called()


class TestNotFoundRegexScopedToUnit(unittest.TestCase):
    '''anc_not_found_re matches ONLY its own unit's FATAL line (group vs item).'''

    def test_group_matcher_matches_group_line(self):
        self.assertTrue(anc_lib.anc_not_found_re("group").search("FATAL: Group 'cpu_mfg_l10' not found"))

    def test_group_matcher_ignores_item_line(self):
        # A group run must NOT be downgraded to "not available" by an item's
        # FATAL line (e.g. a missing leaf item inside an installed group).
        self.assertIsNone(anc_lib.anc_not_found_re("group").search("FATAL: Item 'gemm_fp8_trig' not found"))

    def test_item_matcher_matches_item_line(self):
        self.assertTrue(anc_lib.anc_not_found_re("item").search("FATAL: Item 'gemm_fp8_trig' not found"))

    def test_item_matcher_ignores_group_line(self):
        self.assertIsNone(anc_lib.anc_not_found_re("item").search("FATAL: Group 'cpu_mfg_l10' not found"))

    def test_unrelated_line_does_not_match(self):
        self.assertIsNone(anc_lib.anc_not_found_re("item").search("All items passed"))


class TestEvaluateNodeNotFoundScoping(unittest.TestCase):
    '''_evaluate_node keys "not available" off the unit-scoped FATAL line, not the
    ANC_PROG_NOT_FOUND return code (which ALSO fires for a missing leaf item in an
    otherwise-present group).'''

    def setUp(self):
        self.cluster = {"node_dict": {"n1": {}}, "username": "u", "priv_key_file": "k"}
        self.orch = MagicMock()
        # _evaluate_node pulls the log dir via orch; stub that so no SSH happens
        # and console_text is whatever the test supplies.
        patchers = [
            patch.object(anc_lib, "_node_label", return_value="n1"),
            patch.object(anc_lib, "resolve_anc_log_folder", return_value=f"{TMP}/dest"),
            patch.object(anc_lib.os, "makedirs"),
            patch.object(anc_lib, "_pull_log_dir", return_value=(f"{TMP}/dest/console.log", None)),
            patch.object(anc_lib, "_find_errors_json", return_value=None),
        ]
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)

    def _evaluate(self, console_text, unit):
        # Only the Log directory line is read from the streamed `output`; the
        # verdict comes from the collected console.log, which we supply here.
        output = "Log directory: /root/logs/run1"
        with patch("builtins.open", mock_open(read_data=console_text)):
            return anc_lib._evaluate_node(self.orch, self.cluster, "n1", output, "test_x", "ts", unit=unit)

    def test_group_run_with_missing_leaf_item_is_failure_not_na(self):
        # A group run whose leaf item is absent: ANC prints "FATAL: Item ..." and
        # exits ANC_PROG_NOT_FOUND. The group selection itself IS present, so this
        # must be a real FAILURE for the group, not "not available".
        console = "FATAL: Item 'gemm_fp8_trig' not found\nProgram exiting with return code ANC_PROG_NOT_FOUND [13]\n"
        result = self._evaluate(console, unit="group")
        self.assertIsNotNone(result.reason)
        self.assertNotIn("not available on the remote system", result.reason)
        self.assertIn("ANC_PROG_NOT_FOUND", result.reason)

    def test_group_run_with_missing_group_is_na(self):
        console = "FATAL: Group 'cpu_mfg_l10' not found\nProgram exiting with return code ANC_PROG_NOT_FOUND [13]\n"
        result = self._evaluate(console, unit="group")
        self.assertIn("not available on the remote system", result.reason)

    def test_item_run_with_missing_item_is_na(self):
        console = "FATAL: Item 'gemm_fp8_trig' not found\nProgram exiting with return code ANC_PROG_NOT_FOUND [13]\n"
        result = self._evaluate(console, unit="item")
        self.assertIn("not available on the remote system", result.reason)


class TestResolveAncLogFolder(unittest.TestCase):
    '''resolve_anc_log_folder lays the fixed anc_logs tree under this run's run_dir.'''

    def test_substitutes_node_test_and_timestamp_under_run_dir(self):
        with _patch_run_dir("/ws/cvs_runs/job-42"):
            path = anc_lib.resolve_anc_log_folder("test_cpu", "20261006-010203", node="10.0.0.5_node01")
        self.assertEqual(path, "/ws/cvs_runs/job-42/anc_logs/10.0.0.5_node01/test_cpu/20261006-010203")

    def test_node_token_left_intact_when_node_none(self):
        with _patch_run_dir("/ws/cvs_runs/job-42"):
            path = anc_lib.resolve_anc_log_folder("test_cpu", "20261006-010203")
        # The banner pattern keeps "<node>" so it can be shown before any node is known.
        self.assertEqual(path, "/ws/cvs_runs/job-42/anc_logs/<node>/test_cpu/20261006-010203")


class TestConsoleLogUnder(unittest.TestCase):
    '''_console_log_under locates the collected console.log under a node dir.'''

    def test_finds_nested_console_log(self):
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            nested = os.path.join(root, "anc_run", "deep")
            os.makedirs(nested)
            target = os.path.join(nested, anc_lib.CONSOLE_LOG)
            open(target, "w").close()
            self.assertEqual(anc_lib._console_log_under(root), target)

    def test_none_dest_dir(self):
        self.assertIsNone(anc_lib._console_log_under(None))

    def test_missing_dir(self):
        self.assertIsNone(anc_lib._console_log_under("/no/such/dir/xyz"))

    def test_empty_dir_has_no_console_log(self):
        import tempfile

        with tempfile.TemporaryDirectory() as empty:
            self.assertIsNone(anc_lib._console_log_under(empty))


class TestNodeStatusMapping(unittest.TestCase):
    '''_node_status maps a NodeResult reason to a deck status.'''

    def _result(self, reason):
        return anc_lib.NodeResult(reason=reason, dest_dir=None, label="n1", errors_json=None)

    def test_none_reason_is_pass(self):
        self.assertEqual(anc_lib._node_status(self._result(None)), "pass")

    def test_not_available_reason_is_na(self):
        reason = "This test is not available on the remote system [10.0.0.1_n1]"
        self.assertEqual(anc_lib._node_status(self._result(reason)), "na")

    def test_other_reason_is_fail(self):
        self.assertEqual(anc_lib._node_status(self._result("ANC returned ANC_PROG_FAIL_IN_ITEM [19]")), "fail")


class TestCaptureRundeckResultsWithoutFixture(unittest.TestCase):
    '''_capture_rundeck_results is a no-op when the suite has no anc_res_dict fixture.'''

    def test_missing_fixture_is_noop(self):
        import pytest

        class FakeRequest:
            config = type("C", (), {"_suite_name": "anc_installation"})()

            def getfixturevalue(self, name):
                # Match what pytest raises for an undefined fixture; construct via
                # __new__ to avoid the real ctor needing a live request stack.
                raise pytest.FixtureLookupError.__new__(pytest.FixtureLookupError)

        # Must not raise; simply returns without touching any store.
        anc_lib._capture_rundeck_results(
            FakeRequest(), {}, {}, ["cpu_content_check"], "test_cpu_content_check", "ts", [], {}, {}
        )


class TestAttachErrorsJsonReturnsRenamedHref(unittest.TestCase):
    '''_attach_node_errors_json returns the RENAMED file's basename per node.

    Regression guard: the Run Deck must link the copy actually placed next to the
    report (``<label>_<test>_<ts>_errors.json``), not the source ``errors.json``.
    '''

    def test_href_is_renamed_copy_not_source_basename(self):
        result = anc_lib.NodeResult(
            reason=None, dest_dir="/x", label="10.0.0.1_n1", errors_json="/some/src/errors.json"
        )

        class FakeMgr:
            def add_html_to_report(self, src, request=None, dest_name=None, track_in_reports=True):  # noqa: ARG002
                # add_html_to_report returns the RELATIVE path of the copied,
                # renamed file (mirrors the real manager).
                return f"anc_test_gpu_html/{dest_name}"

        with patch.object(anc_lib.os.path, "isfile", return_value=True), patch.object(anc_lib, "_stash_report_link"):
            hrefs = anc_lib._attach_node_errors_json(None, FakeMgr(), "test_hbm_lvl1", "20260101-000000", [result])

        self.assertEqual(hrefs["10.0.0.1_n1"], "10.0.0.1_n1_test_hbm_lvl1_20260101-000000_errors.json")
        self.assertNotEqual(hrefs["10.0.0.1_n1"], "errors.json")


class TestAssertShellSafe(unittest.TestCase):
    '''_assert_shell_safe rejects every shell-metacharacter that can subvert the
    remote command, not just a single quote.'''

    def test_accepts_clean_value(self):
        anc_lib._assert_shell_safe({"k": "/home/u/my/anc"}, ("k",))  # no raise

    def test_accepts_missing_key(self):
        anc_lib._assert_shell_safe({}, ("k",))  # None value is skipped, no raise

    def test_rejects_each_unsafe_char(self):
        for ch in ("'", '"', "`", "$", "\\", "\n"):
            with self.subTest(ch=ch):
                with self.assertRaises(ValueError):
                    anc_lib._assert_shell_safe({"k": f"/home/u{ch}anc"}, ("k",))

    def test_rejects_command_substitution(self):
        with self.assertRaises(ValueError):
            anc_lib._assert_shell_safe({"ANC_INSTALL_PATH": "/home/$(whoami)/anc"}, ("ANC_INSTALL_PATH",))


class TestResolveAncInstallPrefixValidation(unittest.TestCase):
    '''resolve_anc_install_prefix rejects unsafe/degenerate prefixes.'''

    def test_rejects_shell_unsafe_prefix(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/a$b"}}
        with self.assertRaises(ValueError):
            anc_lib.resolve_anc_install_prefix(cfg, "tar")

    def test_rejects_quote_prefix(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/o'brien/anc"}}
        with self.assertRaises(ValueError):
            anc_lib.resolve_anc_install_prefix(cfg, "tar")

    def test_rejects_root_prefix(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/"}}
        with self.assertRaises(ValueError):
            anc_lib.resolve_anc_install_prefix(cfg, "tar")

    def test_rejects_double_slash_root(self):
        # abspath preserves a leading "//" (POSIX-special); it is still root.
        for value in ("//", "///", "//x/.."):
            with self.subTest(value=value):
                cfg = {"anc": {"ANC_INSTALL_PATH": value}}
                with self.assertRaises(ValueError):
                    anc_lib.resolve_anc_install_prefix(cfg, "tar")

    def test_rejects_root_after_normalisation(self):
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/.."}}  # abspath -> "/home" not "/"
        # "/home/u/.." normalises to "/home", which is allowed; a value that
        # normalises to "/" (e.g. "/..") is rejected.
        cfg_root = {"anc": {"ANC_INSTALL_PATH": "/.."}}
        with self.assertRaises(ValueError):
            anc_lib.resolve_anc_install_prefix(cfg_root, "tar")
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "tar"), "/home")

    def test_deb_ignores_unsafe_install_path(self):
        # deb/rpm never read ANC_INSTALL_PATH, so an unsafe value there is moot.
        cfg = {"anc": {"ANC_INSTALL_PATH": "/home/u/a$b"}}
        self.assertEqual(anc_lib.resolve_anc_install_prefix(cfg, "deb"), anc_lib.ANC_TOOLS_PREFIX)


class TestSedReplacementSafe(unittest.TestCase):
    '''_sed_replacement_safe escapes sed-replacement metacharacters (# & \\).'''

    def test_escapes_delimiter_and_ampersand(self):
        self.assertEqual(anc_lib._sed_replacement_safe("/home/a#b&c"), "/home/a\\#b\\&c")

    def test_escapes_backslash_first(self):
        self.assertEqual(anc_lib._sed_replacement_safe("a\\b"), "a\\\\b")

    def test_plain_value_unchanged(self):
        self.assertEqual(anc_lib._sed_replacement_safe("/home/u/anc"), "/home/u/anc")


class TestRmRfSinkIsSingleQuoted(unittest.TestCase):
    '''The top-level cleanup loop single-quotes the (untrusted) prefix so a
    double-quoted expansion can never command-substitute or mis-target.'''

    CLUSTER = {"node_dict": {"node1": {}}, "username": "u", "priv_key_file": "k"}

    def _run_direct_tar(self, install_path):
        cfg = {"anc": {"anc_release_url": "http://x/anc-1.5.5-x86_64.tar.gz", "ANC_INSTALL_PATH": install_path}}
        orch = _RecordingOrch({"node1": "ANC_INSTALL_SUCCESS"})
        with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "_validate_exe_paths"):
            anc_lib._install_anc_tar_direct(orch, self.CLUSTER, cfg)
        return orch.cmd

    def test_prefix_single_quoted_name_double_quoted(self):
        cmd = self._run_direct_tar("/home/u/anc")
        # prefix single-quoted, archive-derived $name double-quoted.
        self.assertIn("rm -rf '/home/u/anc'/\"$name\"", cmd)
        # The old double-quoted "{prefix}/$name" form must be gone.
        self.assertNotIn('rm -rf "/home/u/anc/$name"', cmd)


class TestPerUserTmpNamespacing(unittest.TestCase):
    '''Remote temp paths are namespaced under /tmp/<user> to avoid cross-user
    ownership collisions on shared nodes.'''

    def test_remote_user_tmp(self):
        self.assertEqual(anc_lib._remote_user_tmp("alice"), f"{TMP}/alice")

    def test_remote_user_tmp_sanitizes(self):
        # A user value with a path separator collapses to one safe component.
        self.assertEqual(anc_lib._remote_user_tmp("a/b"), f"{TMP}/a_b")

    def test_validate_exe_paths_uses_per_user_tmp(self):
        cluster = {"node_dict": {"node1": {}}, "username": "alice", "priv_key_file": "k"}
        cmds = []

        class FakeAll:
            def upload_file(self, local, remote):
                cmds.append(f"UPLOAD {remote}")

        class FakeOrch:
            # ANC broadcasts the validator script via orch.all.upload_file(...).
            all = FakeAll()

            def exec(self, cmd, timeout=None):  # noqa: ARG002
                cmds.append(cmd)
                return {"node1": "VALIDATION_SUCCESS"}

        with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib.globals, "error_list", []):
            anc_lib._validate_exe_paths(FakeOrch(), cluster, "/opt/amdtools/anc/content")

        joined = "\n".join(cmds)
        self.assertIn("mkdir -p '/tmp/alice'", joined)
        self.assertIn(f"{TMP}/alice/validate_exe_paths.py", joined)

    def test_run_anc_groups_quiet_uses_per_user_tmp(self):
        anc_lib._ANC_INSTALL_PATHS = anc_lib.AncPaths("/opt/amdtools", "/opt/amdtools/anc", "/opt/amdtools/anc/anc.py")
        self.addCleanup(setattr, anc_lib, "_ANC_INSTALL_PATHS", None)
        cluster = {"node_dict": {"node1": {}}, "username": "bob", "priv_key_file": "k"}
        cfg = {"anc": {"print_all_to_console": "False"}}
        captured = {}

        class FakeOrch:
            def exec(self, cmd, inactivity_timeout=None):  # noqa: ARG002
                captured["cmd"] = cmd
                return {}

        with _patch_run_dir("/ws/cvs_runs/1"):
            with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "update_test_result"):
                anc_lib.run_anc_groups(FakeOrch(), cluster, cfg, ["cpu_content_check"], "test_cpu_content_check")

        self.assertIn(f"{TMP}/bob/anc_run_$$.out", captured["cmd"])
        self.assertIn("mkdir -p '/tmp/bob'", captured["cmd"])


class TestValidateClusterUsername(unittest.TestCase):
    '''validate_cluster_username rejects usernames unsafe for shell interpolation.'''

    def test_clean_username_ok(self):
        self.assertIsNone(anc_lib.validate_cluster_username({"username": "testuser"}))

    def test_missing_or_blank_is_deferred(self):
        self.assertIsNone(anc_lib.validate_cluster_username({}))
        self.assertIsNone(anc_lib.validate_cluster_username({"username": "  "}))

    def test_rejects_space(self):
        self.assertIsNotNone(anc_lib.validate_cluster_username({"username": "a b"}))

    def test_rejects_command_injection(self):
        problem = anc_lib.validate_cluster_username({"username": "x; rm -rf /root"})
        self.assertIsNotNone(problem)


class TestTarCleanupFiltersDotDot(unittest.TestCase):
    '''Both tar installers filter '.'/'..' from the top-level cleanup list.'''

    CLUSTER = {"node_dict": {"node1": {}}, "username": "u", "priv_key_file": "k"}

    def _cmd(self, installer, url):
        cfg = {"anc": {"anc_release_url": url, "ANC_INSTALL_PATH": ""}}
        orch = _RecordingOrch({"node1": "ANC_INSTALL_SUCCESS"})
        with patch.object(anc_lib, "print_test_output"), patch.object(anc_lib, "_validate_exe_paths"):
            installer(orch, self.CLUSTER, cfg)
        return orch.cmd

    def test_direct_tar_filters_and_guards(self):
        cmd = self._cmd(anc_lib._install_anc_tar_direct, "http://x/anc-1.5.5-x86_64.tar.gz")
        # tops filter drops '.' and '..'
        self.assertIn("grep -vE '^([.]{1,2})?$'", cmd)
        # per-name defensive guard against a path-separator/dot component
        self.assertIn('case "$name" in */*|.|..) continue;; esac', cmd)

    def test_legacy_tar_filters_and_guards(self):
        cmd = self._cmd(anc_lib._install_anc_tar, "http://x/anc-1.4.9-tar-linux-x64.tar.gz")
        self.assertIn("grep -vE '^([.]{1,2})?$'", cmd)
        self.assertIn('case "$name" in */*|.|..) continue;; esac', cmd)


class TestChownArgumentQuoted(unittest.TestCase):
    '''_pull_log_dir single-quotes the chown user argument (defense in depth).'''

    def test_chown_user_single_quoted(self):
        captured = {}

        class FakeOrch:
            def exec(self, cmd, hosts=None, timeout=None):  # noqa: ARG002
                captured.setdefault("first", cmd)
                captured.setdefault("hosts", hosts)
                return {}

            def download_file(self, remote, local, hosts=None):  # noqa: ARG002
                return {}

        # download_file returns {} so _pull_log_dir bails after the archive_cmd;
        # we only care that the archive command quotes the user and is scoped to
        # the single host.
        anc_lib._pull_log_dir(FakeOrch(), "node1", "alice", "/root/logs/run1", f"{TMP}/dest")
        self.assertIn("sudo chown 'alice'", captured["first"])
        self.assertEqual(captured["hosts"], ["node1"])


class TestInstallAncVersionGating(unittest.TestCase):
    '''install_anc: the strict/normal decision table over installed version, URL
    and anc_version -- when to proceed, install/upgrade, or fail.'''

    CLUSTER = {"node_dict": {"node1": {}}, "username": "u", "priv_key_file": "k"}
    URL = "http://x/anc-1.5.5-x86_64.tar.gz"  # a direct tar.gz -> _install_anc_tar_direct

    def setUp(self):
        p = patch.object(anc_lib.globals, "error_list", [])
        p.start()
        self.addCleanup(p.stop)

    def _cfg(self, version=None, url=URL):
        return {
            "anc": {
                "anc_release_url": url,
                "anc_version": version,
                "ANC_INSTALL_PATH": "",
            }
        }

    @staticmethod
    def _content(version):
        return f"  anc-release-rack-nda    {version}   Rack NDA Release\n" if version else ""

    def _orch(self, state):
        content = self._content

        class FakeOrch:
            def exec(self, cmd, timeout=None):
                return {host: content(ver) for host, ver in state.items()}

        return FakeOrch()

    def _run(self, state, cfg, strict=False):
        '''Run install_anc against a mutable node-version state, patching reporting
        and the direct-tar sub-installer; returns (installer_mock, fail_test_mock).'''
        with (
            patch.object(anc_lib, "print_test_output"),
            patch.object(anc_lib, "update_test_result"),
            patch.object(anc_lib, "_install_anc_tar_direct") as installer,
            patch.object(anc_lib, "fail_test") as ft,
        ):
            anc_lib.install_anc(self._orch(state), self.CLUSTER, cfg, strict=strict)
        return installer, ft

    # --- all installed, no upgrade needed ----------------------------------

    def test_precheck_skip_when_installed_satisfies(self):
        # node already runs 1.6.0 (>= requested 1.5.5): proceed, no installer call.
        installer, ft = self._run({"node1": "1.6.0"}, self._cfg("1.5.5"))
        installer.assert_not_called()
        ft.assert_not_called()

    def test_all_installed_no_version_proceeds(self):
        # ANC present, no anc_version configured: proceed with the installed one.
        for strict in (False, True):
            installer, ft = self._run({"node1": "1.4.2"}, self._cfg(version=None), strict=strict)
            installer.assert_not_called()
            ft.assert_not_called()

    def test_mixed_cluster_does_not_skip_all_or_nothing(self):
        # node1 satisfies (1.6.0) but node2 is below (1.5.4): installer runs for
        # the whole set, then the post-verify passes once node2 is bumped.
        cluster = {"node_dict": {"node1": {}, "node2": {}}, "username": "u", "priv_key_file": "k"}
        state = {"node1": "1.6.0", "node2": "1.5.4"}

        def do_install(*args, **kwargs):
            state["node2"] = "1.5.5"

        with (
            patch.object(anc_lib, "print_test_output"),
            patch.object(anc_lib, "update_test_result"),
            patch.object(anc_lib, "_install_anc_tar_direct", side_effect=do_install) as installer,
            patch.object(anc_lib, "fail_test") as ft,
        ):
            anc_lib.install_anc(self._orch(state), cluster, self._cfg("1.5.5"))
        installer.assert_called_once()
        ft.assert_not_called()

    # --- absent ANC ---------------------------------------------------------

    def test_absent_with_url_installs(self):
        # ANC missing but a URL is present: install from it (both modes).
        for strict in (False, True):
            state = {"node1": None}

            def do_install(*args, **kwargs):
                state["node1"] = "1.5.5"

            with (
                patch.object(anc_lib, "print_test_output"),
                patch.object(anc_lib, "update_test_result"),
                patch.object(anc_lib, "_install_anc_tar_direct", side_effect=do_install) as installer,
                patch.object(anc_lib, "fail_test") as ft,
            ):
                anc_lib.install_anc(self._orch(state), self.CLUSTER, self._cfg("1.5.5"), strict=strict)
            installer.assert_called_once()
            ft.assert_not_called()

    def test_absent_without_url_fails_both_modes(self):
        # ANC missing and no URL to install from: fail in both modes.
        for strict in (False, True):
            installer, ft = self._run({"node1": None}, self._cfg(version=None, url=""), strict=strict)
            installer.assert_not_called()
            ft.assert_called_once()
            self.assertIn("node1", ft.call_args[0][0])

    def test_absent_strict_url_too_old_fails_before_install(self):
        # strict install: URL (1.5.5) too old for requested 1.6.0 -> fail, no install.
        installer, ft = self._run({"node1": None}, self._cfg("1.6.0"), strict=True)
        installer.assert_not_called()
        ft.assert_called_once()

    def test_post_verify_fails_when_still_below(self):
        state = {"node1": None}  # absent; installer leaves it below the target

        def do_install(*args, **kwargs):
            state["node1"] = "1.5.4"

        with (
            patch.object(anc_lib, "print_test_output"),
            patch.object(anc_lib, "update_test_result"),
            patch.object(anc_lib, "_install_anc_tar_direct", side_effect=do_install),
            patch.object(anc_lib, "fail_test") as ft,
        ):
            anc_lib.install_anc(self._orch(state), self.CLUSTER, self._cfg("1.5.5"))
        ft.assert_called_once()
        self.assertIn("node1", ft.call_args[0][0])

    # --- installed but below anc_version, upgrade impossible ----------------

    def test_below_version_url_new_enough_upgrades(self):
        # installed 1.5.0 < 1.5.5, URL is 1.5.5: upgrade from URL.
        state = {"node1": "1.5.0"}

        def do_install(*args, **kwargs):
            state["node1"] = "1.5.5"

        with (
            patch.object(anc_lib, "print_test_output"),
            patch.object(anc_lib, "update_test_result"),
            patch.object(anc_lib, "_install_anc_tar_direct", side_effect=do_install) as installer,
            patch.object(anc_lib, "fail_test") as ft,
        ):
            anc_lib.install_anc(self._orch(state), self.CLUSTER, self._cfg("1.5.5"))
        installer.assert_called_once()
        ft.assert_not_called()

    def test_below_version_url_too_old_strict_fails_normal_proceeds(self):
        # installed 1.5.0 < requested 1.6.0, URL (1.5.5) too old to upgrade.
        installer, ft = self._run({"node1": "1.5.0"}, self._cfg("1.6.0"), strict=False)
        installer.assert_not_called()
        ft.assert_not_called()  # normal: proceed with installed version

        installer, ft = self._run({"node1": "1.5.0"}, self._cfg("1.6.0"), strict=True)
        installer.assert_not_called()
        ft.assert_called_once()  # strict: fail

    def test_below_version_no_url_strict_fails_normal_proceeds(self):
        # installed 1.5.0 < requested 1.6.0, no URL at all.
        installer, ft = self._run({"node1": "1.5.0"}, self._cfg("1.6.0", url=""), strict=False)
        installer.assert_not_called()
        ft.assert_not_called()  # normal: proceed with installed version

        installer, ft = self._run({"node1": "1.5.0"}, self._cfg("1.6.0", url=""), strict=True)
        installer.assert_not_called()
        ft.assert_called_once()  # strict: fail

    def test_invalid_configured_version_fails(self):
        # anc_version is validated where it is compared; a bad token fails the test.
        installer, ft = self._run({"node1": "1.5.5"}, self._cfg("garbage"))
        installer.assert_not_called()
        ft.assert_called_once()
        self.assertIn("not a valid ANC version", ft.call_args[0][0])

    # --- fail-fast guards before any node decision --------------------------

    def test_empty_node_dict_fails_not_silent_pass(self):
        # No expected nodes must fail, never fall through to a silent pass.
        cluster = {"node_dict": {}, "username": "u", "priv_key_file": "k"}
        with (
            patch.object(anc_lib, "print_test_output"),
            patch.object(anc_lib, "update_test_result"),
            patch.object(anc_lib, "_install_anc_tar_direct") as installer,
            patch.object(anc_lib, "fail_test") as ft,
        ):
            anc_lib.install_anc(self._orch({}), cluster, self._cfg("1.5.5"))
        installer.assert_not_called()
        ft.assert_called_once()
        self.assertIn("no expected nodes", ft.call_args[0][0])

    def test_unsafe_username_fails_before_shell_interpolation(self):
        # The username reaches remote shell commands (sudo chown in the log pull),
        # so an unsafe value is rejected before any node work.
        cluster = {"node_dict": {"node1": {}}, "username": "x; rm -rf /root", "priv_key_file": "k"}
        with (
            patch.object(anc_lib, "print_test_output"),
            patch.object(anc_lib, "update_test_result"),
            patch.object(anc_lib, "_install_anc_tar_direct") as installer,
            patch.object(anc_lib, "fail_test") as ft,
        ):
            anc_lib.install_anc(self._orch({"node1": "1.5.5"}), cluster, self._cfg("1.5.5"))
        installer.assert_not_called()
        ft.assert_called_once()
        self.assertIn("username", ft.call_args[0][0])


class TestSafeTarExtract(unittest.TestCase):
    '''_safe_tar_extract: only regular files/dirs within dest; links/devices rejected.'''

    def test_extracts_safe_member(self):
        import tarfile as _tar
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            payload = os.path.join(root, "payload")
            with open(payload, "w") as fh:
                fh.write("x")
            tar_path = os.path.join(root, "a.tar")
            with _tar.open(tar_path, "w") as tf:
                tf.add(payload, arcname="logs/console.log")
            dest = os.path.join(root, "dest")
            os.makedirs(dest)
            with _tar.open(tar_path) as tf:
                anc_lib._safe_tar_extract(tf, dest)
            self.assertTrue(os.path.isfile(os.path.join(dest, "logs", "console.log")))

    def test_rejects_parent_traversal(self):
        import tarfile as _tar
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            payload = os.path.join(root, "payload")
            with open(payload, "w") as fh:
                fh.write("x")
            tar_path = os.path.join(root, "a.tar")
            with _tar.open(tar_path, "w") as tf:
                tf.add(payload, arcname="../escape.txt")
            dest = os.path.join(root, "dest")
            os.makedirs(dest)
            with _tar.open(tar_path) as tf:
                with self.assertRaises(_tar.TarError):
                    anc_lib._safe_tar_extract(tf, dest)
            self.assertFalse(os.path.exists(os.path.join(root, "escape.txt")))

    def test_rejects_links_and_special_files(self):
        import tarfile as _tar
        import tempfile

        for type_const, linkname in (
            (_tar.SYMTYPE, "/etc/passwd"),
            (_tar.SYMTYPE, "../out"),
            (_tar.LNKTYPE, "../out"),
            (_tar.FIFOTYPE, None),
            (_tar.CHRTYPE, None),
            (_tar.BLKTYPE, None),
        ):
            with self.subTest(type=type_const):
                with tempfile.TemporaryDirectory() as root:
                    tar_path = os.path.join(root, "a.tar")
                    with _tar.open(tar_path, "w") as tf:
                        info = _tar.TarInfo("member")
                        info.type = type_const
                        if linkname is not None:
                            info.linkname = linkname
                        tf.addfile(info)
                    dest = os.path.join(root, "dest")
                    os.makedirs(dest)
                    with _tar.open(tar_path) as tf:
                        with self.assertRaises(_tar.TarError):
                            anc_lib._safe_tar_extract(tf, dest)

    def test_rejects_write_through_preexisting_symlink(self):
        # dest_dir is created with exist_ok=True, so it may already contain a
        # symlink. A regular member "logs/pwn.txt" whose parent "logs" is a
        # pre-existing symlink out of dest must be rejected (realpath resolves
        # the link); a lexical check would let it write outside.
        import tarfile as _tar
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            outside = os.path.join(root, "outside")
            os.makedirs(outside)
            dest = os.path.join(root, "dest")
            os.makedirs(dest)
            os.symlink(outside, os.path.join(dest, "logs"))  # dest/logs -> /outside

            payload = os.path.join(root, "payload")
            with open(payload, "w") as fh:
                fh.write("x")
            tar_path = os.path.join(root, "a.tar")
            with _tar.open(tar_path, "w") as tf:
                tf.add(payload, arcname="logs/pwn.txt")

            with _tar.open(tar_path) as tf:
                with self.assertRaises(_tar.TarError):
                    anc_lib._safe_tar_extract(tf, dest)
            self.assertFalse(os.path.exists(os.path.join(outside, "pwn.txt")))


if __name__ == "__main__":
    unittest.main()
