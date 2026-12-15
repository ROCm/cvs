"""Unit tests for Primus auto_setup preflight helper."""

import os
import shlex
import stat
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.unittests.support import run_trusted

from cvs.lib.preflight.primus_setup import (
    PrimusSetup,
    build_primus_clone_or_update_command,
    build_primus_venv_install_command,
    build_primus_verify_command,
    build_wait_for_shared_primus_command,
    parse_setup_output,
    rocm_major_minor_from_index_url,
    _create_venv_shell,
    _numpy_install_shell,
    _resolve_setting_from_sections,
    _NUMPY_READY_MARKER,
    _SETUP_OK_MARKER,
    _setup_fail_marker_path,
    _VENV_PYTHON_UNUSABLE_MARKER,
    _torch_hip_check_script,
    _torch_hip_match_shell,
    _torch_reinstall_shell,
    _venv_root_from_activate,
    _with_setup_lock,
)
from cvs.lib.preflight.node_smoke import (
    LEGACY_NODE_SMOKE_SECTION,
    NODE_SMOKE_TIER1_SECTION,
)


class TestPrimusSetupConfigResolution(unittest.TestCase):
    def test_resolve_setting_from_tier1_section(self):
        cfg = {
            "node_smoke_tier1": {
                "primus_dir": "/home/user/Primus",
                "venv_activate": "/home/user/envs/preflight/.venv/bin/activate",
            }
        }
        setup = PrimusSetup(None, ["node1"], cfg)
        self.assertEqual(setup.primus_dir, "/home/user/Primus")
        self.assertEqual(setup.venv_activate, "/home/user/envs/preflight/.venv/bin/activate")

    def test_resolve_setting_falls_back_to_legacy_node_smoke(self):
        cfg = {
            "node_smoke": {
                "primus_dir": "/legacy/Primus",
                "venv_activate": "/legacy/.venv/bin/activate",
            }
        }
        setup = PrimusSetup(None, ["node1"], cfg)
        self.assertEqual(setup.primus_dir, "/legacy/Primus")
        self.assertEqual(setup.venv_activate, "/legacy/.venv/bin/activate")

    def test_primus_setup_loads_python_setting(self):
        cfg = {
            "node_smoke_tier1": {
                "primus_dir": "/home/user/Primus",
                "venv_activate": "/home/user/.venv/bin/activate",
                "python": "python3.11",
            }
        }
        setup = PrimusSetup(None, ["node1"], cfg)
        self.assertEqual(setup.python_interpreter, "python3.11")

    def test_primus_setup_python_defaults_to_python3(self):
        cfg = {
            "node_smoke_tier1": {
                "primus_dir": "/home/user/Primus",
                "venv_activate": "/home/user/.venv/bin/activate",
            }
        }
        setup = PrimusSetup(None, ["node1"], cfg)
        self.assertEqual(setup.python_interpreter, "python3")

    def test_tier1_wins_over_legacy_when_both_present(self):
        cfg = {
            "node_smoke_tier1": {"primus_dir": "/tier1/Primus"},
            "node_smoke": {"primus_dir": "/legacy/Primus"},
        }
        value = _resolve_setting_from_sections(
            cfg,
            (NODE_SMOKE_TIER1_SECTION, LEGACY_NODE_SMOKE_SECTION),
            "primus_dir",
            "",
        )
        self.assertEqual(value, "/tier1/Primus")


class TestPrimusSetupCommands(unittest.TestCase):
    def test_clone_command_uses_branch_single_branch(self):
        cmd = build_primus_clone_or_update_command(
            primus_dir="/home/user/Primus",
            git_url="https://github.com/AMD-AIG-AIMA/Primus.git",
            git_branch="dev/preflight-direct-test",
            recurse_submodules=False,
        )
        self.assertIn("--branch dev/preflight-direct-test", cmd)
        self.assertIn("--single-branch", cmd)
        self.assertNotIn("--recurse-submodules", cmd)
        self.assertIn("git fetch origin", cmd)

    def test_clone_with_submodules_when_enabled(self):
        cmd = build_primus_clone_or_update_command(
            primus_dir="/home/user/Primus",
            git_url="https://github.com/AMD-AIG-AIMA/Primus.git",
            git_branch="dev/preflight-direct-test",
            recurse_submodules=True,
        )
        self.assertIn("--recurse-submodules", cmd)

    def test_force_reclone_removes_existing(self):
        cmd = build_primus_clone_or_update_command(
            primus_dir="/home/user/Primus",
            git_url="https://github.com/AMD-AIG-AIMA/Primus.git",
            git_branch="dev/preflight-direct-test",
            force_reclone=True,
        )
        self.assertIn("rm -rf", cmd)

    def test_clone_removes_broken_partial_directory(self):
        cmd = build_primus_clone_or_update_command(
            primus_dir="/home/user/Primus",
            git_url="https://github.com/AMD-AIG-AIMA/Primus.git",
            git_branch="dev/preflight-direct-test",
        )
        self.assertIn("[ ! -d /home/user/Primus/.git ]", cmd)
        self.assertIn("rm -rf /home/user/Primus", cmd)

    def test_wait_for_shared_primus_polls(self):
        cmd = build_wait_for_shared_primus_command(
            primus_dir="/home/user/Primus",
            venv_activate="/home/user/envs/preflight/.venv/bin/activate",
            max_wait=60,
        )
        self.assertIn("runner/primus-cli", cmd)
        self.assertIn("import torch", cmd)
        self.assertIn("while [ $i -lt 12 ]", cmd)
        self.assertIn("CVS_PRIMUS_SETUP_OK", cmd)
        self.assertNotIn("bash -c", cmd)

    def test_wait_command_checks_fail_marker(self):
        cmd = build_wait_for_shared_primus_command(
            primus_dir="/home/user/Primus",
            venv_activate="/home/user/envs/preflight/.venv/bin/activate",
            max_wait=60,
        )
        self.assertIn(".cvs_primus_setup.failed", cmd)
        self.assertIn("fatal: leader setup failed", cmd)
        run_trusted(["bash", "-n", "-c", cmd], check=True)

    def test_follower_exits_immediately_on_fail_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            primus_dir = os.path.join(tmp, "Primus")
            activate = os.path.join(tmp, ".venv", "bin", "activate")
            fail_marker = _setup_fail_marker_path(primus_dir)
            open(fail_marker, "w").close()
            cmd = build_wait_for_shared_primus_command(
                primus_dir=primus_dir,
                venv_activate=activate,
                poll_interval=1,
                max_wait=30,
            )
            result = run_trusted(["bash", "-c", cmd], capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("fatal: leader setup failed", result.stdout + result.stderr)

    def test_venv_minimal_installs_torch_not_editable(self):
        activate = "/home/user/envs/preflight/.venv/bin/activate"
        cmd = build_primus_venv_install_command(
            primus_dir="/home/user/Primus",
            venv_activate=activate,
            pip_install_mode="minimal",
        )
        self.assertEqual(_venv_root_from_activate(activate), "/home/user/envs/preflight/.venv")
        self.assertIn("python3 -m venv", cmd)
        self.assertIn("pip install torch", cmd)
        self.assertNotIn("pip install -e .", cmd)
        self.assertIn("runner/primus-cli", cmd)
        self.assertIn("import torch", cmd)
        self.assertNotIn('if ! python -c "import torch"', cmd)
        self.assertIn("https://download.pytorch.org/whl/rocm7.2", cmd)
        self.assertIn(shlex.quote(_torch_hip_check_script("7.2")), cmd)

    def test_minimal_install_replaces_importable_incompatible_torch(self):
        index = "https://download.pytorch.org/whl/rocm7.2"
        activate = "/home/user/envs/preflight/.venv/bin/activate"
        cmd = build_primus_venv_install_command(
            primus_dir="/home/user/Primus",
            venv_activate=activate,
            pip_install_mode="minimal",
            torch_pip_index_url=index,
        )
        self.assertEqual(rocm_major_minor_from_index_url(index), "7.2")
        self.assertIn(shlex.quote(_torch_hip_check_script("7.2")), cmd)
        self.assertIn("pip uninstall -y torch", cmd)
        self.assertLess(cmd.index("if !"), cmd.index("pip uninstall -y torch"))
        self.assertNotIn('if ! python -c "import torch"', cmd)
        run_trusted(["bash", "-n", "-c", cmd], check=True)

    def test_reinstall_group_does_not_run_after_failed_prefix(self):
        python_q = shlex.quote("/nonexistent/cvs-primus-python")
        reinstall = _torch_reinstall_shell(python_q, shlex.quote("https://example.invalid/simple"))
        script = f"false && {reinstall} && echo SHOULD_NOT_RUN"
        result = run_trusted(["bash", "-c", script], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("SHOULD_NOT_RUN", result.stdout)
        self.assertNotIn("cvs-primus-python", result.stdout + result.stderr)

    def test_index_without_rocm_token_skips_reinstall_when_torch_imports(self):
        activate = "/home/user/envs/preflight/.venv/bin/activate"
        cmd = build_primus_venv_install_command(
            primus_dir="/home/user/Primus",
            venv_activate=activate,
            pip_install_mode="minimal",
            torch_pip_index_url="https://example.invalid/simple",
        )
        python_q = shlex.quote(os.path.join("/home/user/envs/preflight/.venv", "bin", "python"))
        ready = f"{python_q} -c {shlex.quote('import torch')}"
        self.assertIn(ready, cmd)
        self.assertLess(cmd.index("if !"), cmd.index("pip uninstall -y torch"))
        self.assertNotIn("torch.version", cmd)
        run_trusted(["bash", "-n", "-c", cmd], check=True)

    def test_minimal_install_adds_and_verifies_numpy(self):
        cmd = build_primus_venv_install_command(
            primus_dir="/home/user/Primus",
            venv_activate="/home/user/envs/preflight/.venv/bin/activate",
            pip_install_mode="minimal",
        )
        python_q = "/home/user/envs/preflight/.venv/bin/python"
        self.assertIn(f"{python_q} -m pip install numpy", cmd)
        self.assertLess(cmd.index("pip install torch"), cmd.index("pip install numpy"))
        self.assertLess(cmd.index("pip install numpy"), cmd.index("numpy is not importable"))
        run_trusted(["bash", "-n", "-c", cmd], check=True)

    def test_skip_and_requirements_modes_do_not_install_numpy(self):
        for mode in ("skip", "requirements"):
            cmd = build_primus_venv_install_command(
                primus_dir="/home/user/Primus",
                venv_activate="/home/user/envs/preflight/.venv/bin/activate",
                pip_install_mode=mode,
            )
            self.assertNotIn("numpy", cmd)

    def test_verify_requires_numpy_only_when_asked(self):
        kwargs = {
            "primus_dir": "/home/user/Primus",
            "venv_activate": "/home/user/envs/preflight/.venv/bin/activate",
        }
        for index in ("", "https://download.pytorch.org/whl/rocm7.2"):
            self.assertNotIn("numpy", build_primus_verify_command(torch_pip_index_url=index, **kwargs))
            required = build_primus_verify_command(torch_pip_index_url=index, require_numpy=True, **kwargs)
            self.assertIn("import numpy", required)
            run_trusted(["bash", "-n", "-c", required], check=True)

    def test_follower_waits_for_numpy_when_required(self):
        kwargs = {
            "primus_dir": "/home/user/Primus",
            "venv_activate": "/home/user/envs/preflight/.venv/bin/activate",
            "max_wait": 60,
        }
        self.assertNotIn("numpy", build_wait_for_shared_primus_command(**kwargs))
        for index in ("", "https://download.pytorch.org/whl/rocm7.2"):
            cmd = build_wait_for_shared_primus_command(torch_pip_index_url=index, require_numpy=True, **kwargs)
            self.assertIn("import numpy", cmd)
            self.assertNotIn("bash -c", cmd)
            run_trusted(["bash", "-n", "-c", cmd], check=True)

    def test_venv_python_is_used_to_create_venv(self):
        cmd = build_primus_venv_install_command(
            primus_dir="/home/user/Primus",
            venv_activate="/home/user/envs/preflight/.venv/bin/activate",
            venv_python="/opt/py 3.12/bin/python3.12",
        )
        self.assertIn("'/opt/py 3.12/bin/python3.12' -m venv /home/user/envs/preflight/.venv", cmd)
        self.assertNotIn("python3 -m venv", cmd)
        run_trusted(["bash", "-n", "-c", cmd], check=True)

    def test_venv_python_setting_is_resolved(self):
        cfg = {"node_smoke_tier1": {"venv_python": " python3.12 "}}
        self.assertEqual(PrimusSetup(None, ["node1"], cfg).venv_python, "python3.12")
        self.assertEqual(PrimusSetup(None, ["node1"], {}).venv_python, "")

    def test_skip_mode_does_not_reinstall_torch(self):
        cmd = build_primus_venv_install_command(
            primus_dir="/home/user/Primus",
            venv_activate="/home/user/envs/preflight/.venv/bin/activate",
            pip_install_mode="skip",
            torch_pip_index_url="https://download.pytorch.org/whl/rocm7.2",
        )
        self.assertNotIn("pip uninstall", cmd)
        self.assertNotIn("pip install torch", cmd)

    def test_wait_requires_matching_hip_when_index_encodes_rocm(self):
        cmd = build_wait_for_shared_primus_command(
            primus_dir="/home/user/Primus",
            venv_activate="/home/user/envs/preflight/.venv/bin/activate",
            max_wait=60,
            torch_pip_index_url="https://download.pytorch.org/whl/rocm7.2",
        )
        self.assertIn(shlex.quote(_torch_hip_check_script("7.2")), cmd)
        self.assertNotIn('python -c "import torch"', cmd)
        self.assertNotIn("bash -c", cmd)
        run_trusted(["bash", "-n", "-c", cmd], check=True)

    def test_venv_install_uses_custom_interpreter(self):
        cmd = build_primus_venv_install_command(
            primus_dir="/home/user/Primus",
            venv_activate="/home/user/envs/preflight/.venv/bin/activate",
            python_interpreter="python3.11",
        )
        self.assertIn("python3.11", cmd)
        self.assertIn("-m venv", cmd)
        self.assertNotIn("python3 -m venv", cmd)

    def test_pathspec_error_is_git_not_pip(self):
        parsed = parse_setup_output(
            "error: pathspec 'dev/preflight-direct-test' did not match any file(s) known to git\n"
        )
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("git", parsed["errors"][0])

    def test_pip_error_not_classified_as_git_error(self):
        parsed = parse_setup_output(
            "Already on 'dev/preflight-direct-test'\n"
            "ERROR: file:///home/user%40example.com/Primus does not appear to be a Python project\n"
        )
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("pip", parsed["errors"][0])


class TestLeaderFailureMarker(unittest.TestCase):
    def test_leader_writes_fail_marker_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            primus_dir = os.path.join(tmp, "Primus")
            fail_marker = _setup_fail_marker_path(primus_dir)
            cmd = _with_setup_lock(primus_dir, "exit 1")
            run_trusted(["bash", "-c", cmd], capture_output=True, text=True, check=False)
            self.assertTrue(os.path.exists(fail_marker))

    def test_leader_does_not_write_fail_marker_on_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            primus_dir = os.path.join(tmp, "Primus")
            fail_marker = _setup_fail_marker_path(primus_dir)
            cmd = _with_setup_lock(primus_dir, f"mkdir -p {shlex.quote(primus_dir)}")
            run_trusted(["bash", "-c", cmd], check=True)
            self.assertFalse(os.path.exists(fail_marker))

    def test_leader_cleans_stale_fail_marker_before_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            primus_dir = os.path.join(tmp, "Primus")
            fail_marker = _setup_fail_marker_path(primus_dir)
            open(fail_marker, "w").close()
            cmd = _with_setup_lock(primus_dir, f"mkdir -p {shlex.quote(primus_dir)}")
            run_trusted(["bash", "-c", cmd], check=True)
            self.assertFalse(os.path.exists(fail_marker))


def _write_fake_python(path, version):
    """Bash stand-in for an interpreter: prints ``version`` for ``-c`` and builds a venv for ``-m venv``."""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(
            textwrap.dedent(
                f"""\
                #!/bin/bash
                if [ "$1" = "-c" ]; then echo {version}; exit 0; fi
                if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
                    mkdir -p "$3/bin" && touch "$3/bin/activate" && cp "$0" "$3/bin/python"
                    exit 0
                fi
                exit 1
                """
            )
        )
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


class TestCreateVenvShell(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
        self.venv_root = os.path.join(self.tmp, "envs", ".venv")
        self.activate = os.path.join(self.venv_root, "bin", "activate")

    def _make_existing_venv(self, version):
        os.makedirs(os.path.join(self.venv_root, "bin"))
        open(self.activate, "w", encoding="utf-8").close()
        _write_fake_python(os.path.join(self.venv_root, "bin", "python"), version)

    def _venv_version(self):
        proc = run_trusted(
            [os.path.join(self.venv_root, "bin", "python"), "-c", "x"], capture_output=True, text=True, check=True
        )
        return proc.stdout.strip()

    def _run(self, venv_python):
        cmd = _create_venv_shell(venv_activate=self.activate, venv_python=venv_python)
        return run_trusted(["bash", "-c", f"{cmd} && echo DONE"], capture_output=True, text=True, check=False)

    def test_missing_venv_is_created_by_venv_python(self):
        newer = os.path.join(self.tmp, "python3.12")
        _write_fake_python(newer, "3.12")
        proc = self._run(newer)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self._venv_version(), "3.12")

    def test_venv_from_older_python_is_recreated(self):
        self._make_existing_venv("3.9")
        newer = os.path.join(self.tmp, "python3.12")
        _write_fake_python(newer, "3.12")
        proc = self._run(newer)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self._venv_version(), "3.12")

    def test_matching_venv_is_kept(self):
        self._make_existing_venv("3.12")
        marker = os.path.join(self.venv_root, "keep")
        open(marker, "w", encoding="utf-8").close()
        newer = os.path.join(self.tmp, "python3.12")
        _write_fake_python(newer, "3.12")
        proc = self._run(newer)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(os.path.exists(marker))

    def test_unusable_venv_python_does_not_delete_venv(self):
        self._make_existing_venv("3.9")
        proc = self._run(os.path.join(self.tmp, "missing-python"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self._venv_version(), "3.9")

    def test_unusable_venv_python_emits_warning_marker(self):
        self._make_existing_venv("3.9")
        proc = self._run(os.path.join(self.tmp, "missing-python"))
        self.assertIn(_VENV_PYTHON_UNUSABLE_MARKER, proc.stdout)

    def test_usable_venv_python_emits_no_warning_marker(self):
        self._make_existing_venv("3.9")
        newer = os.path.join(self.tmp, "python3.12")
        _write_fake_python(newer, "3.12")
        proc = self._run(newer)
        self.assertNotIn(_VENV_PYTHON_UNUSABLE_MARKER, proc.stdout)

    def test_without_venv_python_emits_no_warning_marker(self):
        self._make_existing_venv("3.12")
        proc = self._run("")
        self.assertNotIn(_VENV_PYTHON_UNUSABLE_MARKER, proc.stdout)

    def test_without_venv_python_existing_venv_is_kept(self):
        self._make_existing_venv("3.12")
        marker = os.path.join(self.venv_root, "keep")
        open(marker, "w", encoding="utf-8").close()
        proc = self._run("")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(os.path.exists(marker))

    def test_without_venv_python_uses_python3(self):
        cmd = _create_venv_shell(venv_activate=self.activate, venv_python="")
        self.assertIn("python3 -m venv", cmd)
        self.assertNotIn("rm -rf", cmd)


class TestFollowerWaitNumpyMarker(unittest.TestCase):
    def _run_wait(self, require_numpy):
        with tempfile.TemporaryDirectory() as tmp:
            primus_dir = os.path.join(tmp, "Primus")
            os.makedirs(os.path.join(primus_dir, "runner"))
            open(os.path.join(primus_dir, "runner", "primus-cli"), "w", encoding="utf-8").close()
            venv_bin = os.path.join(tmp, "venv", "bin")
            os.makedirs(venv_bin)
            activate = os.path.join(venv_bin, "activate")
            open(activate, "w", encoding="utf-8").close()
            python_path = os.path.join(venv_bin, "python")
            with open(python_path, "w", encoding="utf-8") as handle:
                handle.write("#!/bin/bash\nexit 0\n")
            os.chmod(python_path, os.stat(python_path).st_mode | stat.S_IEXEC)
            cmd = build_wait_for_shared_primus_command(
                primus_dir=primus_dir,
                venv_activate=activate,
                poll_interval=1,
                max_wait=2,
                torch_pip_index_url="https://download.pytorch.org/whl/rocm7.2",
                require_numpy=require_numpy,
            )
            return run_trusted(["bash", "-c", cmd], capture_output=True, text=True, check=False)

    def test_numpy_detection_is_reported_before_ok_marker(self):
        proc = self._run_wait(require_numpy=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(_NUMPY_READY_MARKER, proc.stdout)
        self.assertLess(proc.stdout.index(_NUMPY_READY_MARKER), proc.stdout.index(_SETUP_OK_MARKER))

    def test_no_numpy_report_when_numpy_not_required(self):
        proc = self._run_wait(require_numpy=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn(_NUMPY_READY_MARKER, proc.stdout)
        self.assertIn(_SETUP_OK_MARKER, proc.stdout)


class TestRunLogsSetupNotes(unittest.TestCase):
    def _run_setup(self, outputs):
        cfg = {
            "node_smoke_tier1": {
                "primus_dir": "/home/user/Primus",
                "venv_activate": "/home/user/envs/preflight/.venv/bin/activate",
                "venv_python": "/opt/py/bin/python3.12",
            }
        }
        orch = mock.MagicMock()
        orch.all.reachable_hosts = list(outputs)
        orch.all.exec_cmd_list.return_value = outputs
        with mock.patch("cvs.lib.preflight.base.log") as log:
            result = PrimusSetup(orch, list(outputs), cfg).run()
        return result, log

    def test_unusable_venv_python_is_warned_on_passing_node(self):
        result, log = self._run_setup({"node1": f"{_VENV_PYTHON_UNUSABLE_MARKER}\n{_SETUP_OK_MARKER}\n"})
        self.assertEqual(result["status"], "PASS")
        log.warning.assert_called_once()
        message = log.warning.call_args.args[0]
        self.assertIn("node1", message)
        self.assertIn("/opt/py/bin/python3.12", message)

    def test_no_warning_when_venv_python_is_usable(self):
        _, log = self._run_setup({"node1": f"{_SETUP_OK_MARKER}\n"})
        log.warning.assert_not_called()

    def test_numpy_detection_is_logged_for_follower(self):
        result, log = self._run_setup(
            {
                "node1": f"{_SETUP_OK_MARKER}\n",
                "node2": f"{_NUMPY_READY_MARKER}\n{_SETUP_OK_MARKER}\n",
            }
        )
        self.assertEqual(result["status"], "PASS")
        numpy_logs = [c.args[0] for c in log.info.call_args_list if "numpy detected" in c.args[0]]
        self.assertEqual(len(numpy_logs), 1)
        self.assertIn("node2", numpy_logs[0])


class TestNumpyInstallShell(unittest.TestCase):
    def _run(self, numpy_importable):
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "calls.log")
            python_path = os.path.join(tmp, "python")
            with open(python_path, "w", encoding="utf-8") as handle:
                handle.write(
                    textwrap.dedent(
                        f"""\
                        #!/bin/bash
                        if [ "$1" = "-c" ]; then {"exit 0" if numpy_importable else "exit 1"}; fi
                        echo "$@" >> {shlex.quote(log)}
                        """
                    )
                )
            os.chmod(python_path, os.stat(python_path).st_mode | stat.S_IEXEC)
            proc = run_trusted(
                ["bash", "-c", _numpy_install_shell(shlex.quote(python_path))], capture_output=True, text=True
            )
            calls = ""
            if os.path.exists(log):
                with open(log, encoding="utf-8") as handle:
                    calls = handle.read()
        return proc.returncode, calls

    def test_installs_numpy_when_import_fails(self):
        returncode, calls = self._run(numpy_importable=False)
        self.assertEqual(returncode, 0)
        self.assertIn("-m pip install numpy", calls)

    def test_skips_install_when_numpy_imports(self):
        returncode, calls = self._run(numpy_importable=True)
        self.assertEqual(returncode, 0)
        self.assertEqual(calls, "")


class TestTorchHipCheckScript(unittest.TestCase):
    def _run(self, hip=None, *, block_torch=False):
        script = _torch_hip_check_script("7.2")
        if block_torch:
            prelude = (
                "import builtins\n"
                "_real = builtins.__import__\n"
                "def _block(name, *args, **kwargs):\n"
                "    if name == 'torch' or name.startswith('torch.'):\n"
                "        raise ModuleNotFoundError(name)\n"
                "    return _real(name, *args, **kwargs)\n"
                "builtins.__import__ = _block\n"
            )
        else:
            prelude = (
                "import sys, types\n"
                "mod = types.ModuleType('torch')\n"
                f"mod.version = types.SimpleNamespace(hip={hip!r})\n"
                "sys.modules['torch'] = mod\n"
            )
        proc = run_trusted(
            [sys.executable, "-c", prelude + script],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode

    def test_importable_rocm64_wheel_does_not_match_rocm72_index(self):
        self.assertNotEqual(self._run("6.4.43484-aaa"), 0)

    def test_matching_hip_major_minor_is_accepted(self):
        self.assertEqual(self._run("7.2.25424"), 0)

    def test_cpu_or_cuda_wheel_with_no_hip_is_replaced(self):
        self.assertNotEqual(self._run(None), 0)

    def test_missing_torch_fails_the_check(self):
        self.assertNotEqual(self._run(block_torch=True), 0)

    def test_shell_check_rejects_importable_incompatible_wheel(self):
        self.assertNotEqual(self._shell_check("6.4.43484-aaa"), 0)
        self.assertEqual(self._shell_check("7.2.25424"), 0)
        self.assertNotEqual(self._shell_check(None), 0)

    def _shell_check(self, hip):
        with tempfile.TemporaryDirectory() as tmp:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            python_path = os.path.join(bindir, "python")
            with open(python_path, "w", encoding="utf-8") as handle:
                handle.write(
                    textwrap.dedent(
                        f"""\
                        #!{sys.executable}
                        import sys
                        import types
                        mod = types.ModuleType("torch")
                        mod.version = types.SimpleNamespace(hip={hip!r})
                        sys.modules["torch"] = mod
                        if len(sys.argv) > 2 and sys.argv[1] == "-c":
                            exec(sys.argv[2])
                        """
                    )
                )
            os.chmod(python_path, os.stat(python_path).st_mode | stat.S_IEXEC)
            cmd = _torch_hip_match_shell(shlex.quote(python_path), "7.2")
            proc = run_trusted(["bash", "-c", cmd], capture_output=True, text=True, check=False)
        return proc.returncode


class TestParseSetupOutput(unittest.TestCase):
    def test_git_fatal_fails(self):
        parsed = parse_setup_output("Cloning...\nfatal: repository not found\n")
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("git", parsed["errors"][0])

    def test_git_lock_config_suggests_shared_install(self):
        parsed = parse_setup_output(
            "error: could not lock config file /home/user/Primus/.git/config: No such file or directory\n"
            "fatal: could not set 'core.repositoryformatversion' to '0'\n"
        )
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("shared_install", parsed["errors"][0])

    def test_bash_lock_redirect_error_fails(self):
        parsed = parse_setup_output(
            "bash: line 1: /home/user/Primus/.cvs_primus_setup.lock: No such file or directory\n"
        )
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("shell error", parsed["errors"][0])

    def test_no_matching_torch_wheel_points_at_venv_python(self):
        parsed = parse_setup_output(
            "ERROR: Could not find a version that satisfies the requirement torch (from versions: none)\n"
            "ERROR: No matching distribution found for torch\n"
        )
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("pip install failed", parsed["errors"][0])
        self.assertIn("venv_python", parsed["errors"][0])

    def test_clean_output_passes_with_marker(self):
        parsed = parse_setup_output("Successfully installed torch\nCVS_PRIMUS_SETUP_OK\n")
        self.assertEqual(parsed["status"], "PASS")

    def test_pip_dependency_warning_with_marker_passes(self):
        parsed = parse_setup_output(
            "Successfully installed torch-2.14.1+rocm7.2\n"
            "ERROR: pip's dependency resolver does not currently take into account all the packages "
            "that are installed. This behaviour is the source of the following dependency conflicts.\n"
            "torchvision 0.24.1+rocm6.4 requires torch==2.9.1, but you have torch 2.14.1+rocm7.2 "
            "which is incompatible.\n"
            "CVS_PRIMUS_SETUP_OK\n"
        )
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["errors"], [])

    def test_output_without_marker_fails(self):
        parsed = parse_setup_output("Successfully installed torch\n")
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("did not report success", parsed["errors"][0])

    def test_empty_output_fails(self):
        parsed = parse_setup_output("")
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("empty setup output", parsed["errors"][0])

    def test_leader_failed_message_parsed_correctly(self):
        parsed = parse_setup_output("fatal: leader setup failed\n")
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("leader", parsed["errors"][0])


if __name__ == "__main__":
    unittest.main()
