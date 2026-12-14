'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

# Unit tests for cvs/core/runtimes/docker.py: DockerRuntime.setup_containers
# command-rendering invariants. Mocks the orchestrator's Pssh handle so we can
# capture the rendered `docker run` command without touching SSH or docker.
#
# Pinned invariants:
#   - User-supplied runtime.args.volumes must NOT be double-listed.
#   - --gpus all must NEVER be emitted: CVS is AMD-only and AMD GPU access
#     comes from the auto-injected --device /dev/kfd /dev/dri in
#     DEFAULT_CONTAINER_ARGS. The flag is NVIDIA/CDI-specific and breaks
#     AMD-only docker without the AMD container toolkit.
#   - Every privileged command is built from a single deterministic
#     orchestrator.sudo_prefix() prefix -- never the old `cmd || sudo -n cmd`
#     retry, which double-runs the caller's payload whenever it fails for any
#     reason (not just permission-denied).

import shlex
import unittest
from unittest.mock import MagicMock, patch

from cvs.core.orchestrators.baremetal import BaremetalOrchestrator
from cvs.core.orchestrators.factory import OrchestratorConfig
from cvs.core.runtimes.docker import DockerRuntime
from cvs.unittests.support import FAKE_CRED, TMP


def _make_runtime(captured, sudo_prefix=""):
    """DockerRuntime wired to a MagicMock orchestrator that captures the
    `docker run` cmd string into the supplied list."""

    def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
        # The first call DockerRuntime.setup_containers makes is `docker rm -f`
        # for a stale container; the second is the actual `docker run`. We only
        # care about the run cmd.
        if "docker run" in cmd:
            captured.append(cmd)
        # Mock a successful detailed result so setup_containers returns True.
        return {"host1": {"output": "", "exit_code": 0}}

    orchestrator = MagicMock()
    orchestrator.hosts = ["host1"]
    orchestrator.all.exec.side_effect = _fake_exec
    orchestrator.sudo_prefix.return_value = sudo_prefix

    log = MagicMock()
    return DockerRuntime(log, orchestrator)


def _container_config(image="img:test", lifetime="per_run", extra_runtime_args=None, **extra):
    """Minimal container config dict for setup_containers.

    lifetime is carried for parity with a real config block, but the runtime never
    reads it: lifecycle policy is resolved and branched on by the orchestrator,
    which only calls runtime.setup_containers on start paths. The runtime is
    policy-free, so the value here has no effect on its behavior.
    """
    cfg = {
        "image": image,
        "name": "cvs_iter_test",
        "lifetime": lifetime,
        "runtime": {"name": "docker", "args": dict(extra_runtime_args or {})},
    }
    cfg.update(extra)
    return cfg


class TestDockerRuntimeSetupContainers(unittest.TestCase):
    def test_setup_containers_always_proceeds(self):
        # The legacy `if not launch: return True` short-circuit was removed. The
        # orchestrator only calls runtime.setup_containers on start paths, so the
        # runtime must always render a `docker run` when invoked.
        captured = []
        rt = _make_runtime(captured)
        result = rt.setup_containers(
            container_config=_container_config(),
            container_name="cvs_iter_test",
            volumes=["/home/u:/workspace"],
        )
        self.assertTrue(result)
        self.assertEqual(len(captured), 1)
        self.assertIn("docker run", captured[0])

    def test_user_volume_listed_once(self):
        # With runtime.args.volumes=['/foo:/bar'] AND positional volumes that
        # already include '/foo:/bar' (mirroring what
        # ContainerOrchestrator.get_volumes() produces), the rendered docker
        # run cmd must contain '-v /foo:/bar' EXACTLY ONCE -- vol_args is the
        # single source of truth; _build_runtime_args must not re-emit it.
        captured = []
        rt = _make_runtime(captured)
        cfg = _container_config(extra_runtime_args={"volumes": ["/foo:/bar"]})

        rt.setup_containers(
            container_config=cfg,
            container_name="cvs_iter_test",
            volumes=["/home/u:/workspace", "/home/u/.ssh:/host_ssh", "/foo:/bar"],
        )

        self.assertEqual(len(captured), 1, f"Expected 1 docker run cmd, got: {captured}")
        cmd = captured[0]
        self.assertEqual(
            cmd.count("-v /foo:/bar"),
            1,
            f"User volume '/foo:/bar' must appear exactly once in:\n{cmd}",
        )

    def test_user_runtime_arg_sets_docker_user_flag(self):
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args={"user": "root"}),
            container_name="cvs_iter_test",
        )
        self.assertEqual(shlex.split(captured[0]).count("--user"), 1)
        self.assertIn("--user root", captured[0])

    def test_shm_size_runtime_arg_sets_docker_flag(self):
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args={"shm_size": "17G"}),
            container_name="cvs_iter_test",
        )
        tokens = shlex.split(captured[0])
        self.assertEqual(tokens.count("--shm-size"), 1)
        self.assertIn("17G", tokens)

    def test_shm_size_runtime_arg_with_spaces_is_quoted(self):
        # A value with no special characters (like "17G") round-trips even
        # without quoting, so it can't prove shlex.quote() is actually called --
        # a value containing a space must still render as one shell token.
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args={"shm_size": "17 G"}),
            container_name="cvs_iter_test",
        )
        tokens = shlex.split(captured[0])
        self.assertIn("17 G", tokens)
        self.assertNotIn("G", tokens)

    def test_shm_size_runtime_arg_is_opt_in(self):
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args={}),
            container_name="cvs_iter_test",
        )
        self.assertNotIn("--shm-size", shlex.split(captured[0]))

    def test_user_runtime_arg_is_opt_in(self):
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args={}),
            container_name="cvs_iter_test",
        )
        self.assertNotIn("--user", shlex.split(captured[0]))

    def test_user_runtime_arg_accepts_uid_zero(self):
        # user=0 (root's numeric UID) is falsy in Python; a bare `if user:`
        # would silently drop it, so this pins `if user is not None:`.
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args={"user": 0}),
            container_name="cvs_iter_test",
        )
        self.assertEqual(shlex.split(captured[0]).count("--user"), 1)
        self.assertIn("--user 0", captured[0])

    def _run_tokens(self, runtime_args):
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args=runtime_args),
            container_name="cvs_iter_test",
        )
        return shlex.split(captured[0])

    def test_entrypoint_runtime_arg_is_opt_in(self):
        tokens = self._run_tokens({})
        self.assertNotIn("--entrypoint", tokens)
        self.assertEqual(tokens[-3:], ["img:test", "sleep", "infinity"])

    def test_empty_entrypoint_clears_image_entrypoint(self):
        # An image whose ENTRYPOINT is a server swallows `sleep infinity` as its
        # arguments; `--entrypoint ''` resets it, so "" must not be dropped as falsy.
        tokens = self._run_tokens({"entrypoint": ""})
        index = tokens.index("--entrypoint")
        self.assertEqual(tokens[index + 1], "")
        self.assertLess(index, tokens.index("img:test"))
        self.assertEqual(tokens[-3:], ["img:test", "sleep", "infinity"])

    def test_entrypoint_runtime_arg_sets_docker_flag(self):
        tokens = self._run_tokens({"entrypoint": "/usr/bin/env"})
        self.assertEqual(tokens.count("--entrypoint"), 1)
        self.assertEqual(tokens[tokens.index("--entrypoint") + 1], "/usr/bin/env")

    def test_entrypoint_with_shell_metacharacters_is_one_token(self):
        tokens = self._run_tokens({"entrypoint": "/bin/x; touch /tmp/pwned"})
        self.assertEqual(tokens[tokens.index("--entrypoint") + 1], "/bin/x; touch /tmp/pwned")
        self.assertNotIn("touch", tokens)

    def test_env_runtime_args_render_every_entry(self):
        # runtime.args.env is a dict; iterating it directly yields keys only,
        # so this pins the `.items()` fix and covers more than one entry.
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args={"env": {"FOO": "bar", "BAZ": "qux"}}),
            container_name="cvs_iter_test",
        )
        cmd = captured[0]
        self.assertIn("-e FOO=bar", cmd)
        self.assertIn("-e BAZ=qux", cmd)

    def test_env_values_with_spaces_are_quoted(self):
        # A config value containing a space must not be split into separate
        # shell tokens: {"A": "a b"} must render as one -e argument, not
        # '-e A=a' followed by a bare 'b' token.
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(env={"A": "a b"}),
            container_name="cvs_iter_test",
        )
        cmd = captured[0]
        tokens = shlex.split(cmd)
        self.assertIn("A=a b", tokens)
        self.assertNotIn("b", tokens)

    def test_env_values_with_shell_metacharacters_do_not_execute(self):
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(env={"A": "$(touch /tmp/pwned)"}),
            container_name="cvs_iter_test",
        )
        cmd = captured[0]
        tokens = shlex.split(cmd)
        self.assertIn("A=$(touch /tmp/pwned)", tokens)

    def test_volume_values_with_spaces_are_quoted(self):
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(),
            container_name="cvs_iter_test",
            volumes=["/home/u ser:/workspace"],
        )
        cmd = captured[0]
        tokens = shlex.split(cmd)
        self.assertIn("/home/u ser:/workspace", tokens)

    def test_runtime_args_devices_with_spaces_are_quoted(self):
        captured = []
        rt = _make_runtime(captured)
        rt.setup_containers(
            container_config=_container_config(extra_runtime_args={"devices": ["/dev/my dev"]}),
            container_name="cvs_iter_test",
        )
        cmd = captured[0]
        tokens = shlex.split(cmd)
        self.assertIn("/dev/my dev", tokens)

    def test_last_setup_error_records_image_and_hosts_on_startup_failure(self):
        # A failed `docker run` must leave enough detail behind (image, failed
        # hosts, reason) for a caller to build a useful failure message instead
        # of the generic "container setup failed".
        def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
            if "docker run" in cmd:
                return {"host1": {"output": "", "exit_code": 0}, "host2": {"output": "no space left", "exit_code": 1}}
            return {"host1": {"output": "", "exit_code": 0}, "host2": {"output": "", "exit_code": 0}}

        orchestrator = MagicMock()
        orchestrator.hosts = ["host1", "host2"]
        orchestrator.all.exec.side_effect = _fake_exec
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        result = rt.setup_containers(container_config=_container_config(), container_name="cvs_iter_test")

        self.assertFalse(result)
        self.assertEqual(rt.last_setup_error["image"], "img:test")
        self.assertEqual(rt.last_setup_error["failed_hosts"], ["host2"])
        self.assertIn("container startup failed", rt.last_setup_error["reason"])

    def test_last_setup_error_records_image_pull_failure(self):
        def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
            if "docker pull" in cmd:
                return {"host1": {"output": "manifest unknown", "exit_code": 1}}
            if "docker images" in cmd:
                return {"host1": {"output": "", "exit_code": 1}}
            return {"host1": {"output": "", "exit_code": 0}}

        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.all.exec.side_effect = _fake_exec
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        result = rt.setup_containers(container_config=_container_config(), container_name="cvs_iter_test")

        self.assertFalse(result)
        self.assertEqual(rt.last_setup_error["failed_hosts"], ["host1"])
        self.assertIn("image pull failed", rt.last_setup_error["reason"])

    def test_last_setup_error_cleared_on_success(self):
        captured = []
        rt = _make_runtime(captured)
        rt.last_setup_error = {"image": "stale", "failed_hosts": ["host1"], "reason": "stale"}
        result = rt.setup_containers(container_config=_container_config(), container_name="cvs_iter_test")
        self.assertTrue(result)
        self.assertIsNone(rt.last_setup_error)

    def test_cmd_never_contains_gpus_all(self):
        # CVS is AMD-only. The rendered docker run cmd must never contain
        # '--gpus all', regardless of any container_config knob a future caller
        # might re-introduce. Asserts in three scenarios:
        #   1. minimal config, no GPU-related keys
        #   2. legacy config that sets gpu_passthrough=True (must be ignored)
        #   3. config with extra runtime args
        # AMD GPU access is provided by --device /dev/kfd /dev/dri via
        # DEFAULT_CONTAINER_ARGS -- not by --gpus all.
        for label, cfg in [
            ("minimal", _container_config()),
            ("legacy_gpu_passthrough_true", _container_config(gpu_passthrough=True)),
            ("with_extra_runtime_args", _container_config(extra_runtime_args={"network": "host"})),
        ]:
            with self.subTest(scenario=label):
                captured = []
                rt = _make_runtime(captured)
                rt.setup_containers(
                    container_config=cfg,
                    container_name="cvs_iter_test",
                    volumes=["/home/u:/workspace"],
                )
                self.assertEqual(len(captured), 1)
                self.assertNotIn(
                    "--gpus all",
                    captured[0],
                    f"[{label}] '--gpus all' must never appear in docker cmd:\n{captured[0]}",
                )

    def _run_missing_image_setup(self, sudo_prefix):
        """setup_containers with the image absent, returning every rendered cmd."""
        calls = []

        def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
            calls.append(cmd)
            if "docker images" in cmd and "grep" in cmd:
                return {"host1": {"output": "", "exit_code": 1}}
            return {"host1": {"output": "", "exit_code": 0}}

        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.all.exec.side_effect = _fake_exec
        orchestrator.sudo_prefix.return_value = sudo_prefix
        rt = DockerRuntime(MagicMock(), orchestrator)

        result = rt.setup_containers(
            container_config=_container_config(),
            container_name="cvs_iter_test",
            volumes=["/home/u:/workspace"],
        )
        return result, calls

    def test_pulls_image_when_missing_before_run(self):
        result, calls = self._run_missing_image_setup("sudo -n ")

        self.assertTrue(result)
        self.assertTrue(any("docker pull" in c for c in calls))
        self.assertTrue(any(c.startswith("sudo -n docker run") for c in calls))

    def test_pull_uses_sudo_prefix_not_hardcoded_sudo(self):
        """The pull must carry the same prefix as every other docker call.

        A hardcoded `sudo docker pull` pulls as root while registry_login --
        which honors sudo_prefix() -- authenticated as the SSH user, so root
        reads an empty /root/.docker/config.json and a private image fails with
        "pull access denied" on any cluster without passwordless sudo. Bare
        `sudo` also loses the `-n`, so a password prompt blocks until timeout.
        """
        for sudo_prefix in ("", "sudo -n "):
            with self.subTest(sudo_prefix=sudo_prefix or "<none>"):
                _, calls = self._run_missing_image_setup(sudo_prefix)

                pulls = [c for c in calls if "docker pull" in c]
                self.assertEqual(len(pulls), 1, f"expected exactly one pull, got: {pulls}")
                self.assertEqual(pulls[0], f"{sudo_prefix}docker pull {shlex.quote('img:test')}")
                self.assertNotIn(
                    "sudo docker pull",
                    pulls[0],
                    "pull must use sudo_prefix(), never a hardcoded unconditional `sudo`",
                )


class TestDockerRuntimeRegistryLogin(unittest.TestCase):
    def test_registry_login_requires_username_and_password_file(self):
        captured = []
        rt = _make_runtime(captured)
        self.assertFalse(rt.registry_login({}))
        self.assertFalse(rt.registry_login({"username": "u"}))
        self.assertFalse(rt.registry_login({"password_file": f"{TMP}/pw"}))

    def test_registry_login_sudo_prefix_covers_entire_pipeline(self):
        # Regression test: `docker login` is the SECOND stage of the
        # `cat pwfile | docker login ...` pipe. The whole pipeline is wrapped
        # in `sh -c '...'` so a single sudo_prefix() prefix governs all of it,
        # never just the first token of the pipe.
        login_cmds = []

        def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
            login_cmds.append(cmd)
            return {"host1": {"output": "", "exit_code": 0}}

        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.all.exec.side_effect = _fake_exec
        orchestrator.sudo_prefix.return_value = "sudo -n "
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.registry_login({"username": "u", "password_file": f"{TMP}/pw"})

        self.assertEqual(len(login_cmds), 1)
        cmd = login_cmds[0]
        self.assertNotIn("||", cmd, f"must not use the old fallback form: {cmd!r}")
        # The pipeline must be wrapped as a single command (`sh -c '...'`)
        # immediately after `sudo -n`, so sudo governs the whole pipeline --
        # not `sudo -n cat ... | docker login ...` with docker login left as a
        # trailing, unprivileged pipe stage outside sudo's reach.
        self.assertRegex(cmd, r"^sudo -n (sh|bash) -c ")

    def test_registry_login_pipes_password_file_via_stdin_not_command_line(self):
        # The password/token must never appear as a --password flag: only the
        # *path* to the credential file appears in the rendered command, piped
        # into `docker login --password-stdin`.
        login_cmds = []

        def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
            login_cmds.append(cmd)
            return {"host1": {"output": "", "exit_code": 0}}

        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.all.exec.side_effect = _fake_exec
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        cred_file = "/home/myuser/.docker_token"
        result = rt.registry_login({"username": "myuser", "password_file": cred_file})

        self.assertTrue(result)
        self.assertEqual(len(login_cmds), 1)
        cmd = login_cmds[0]
        self.assertIn(f"cat {cred_file}", cmd)
        self.assertIn("--password-stdin", cmd)
        self.assertIn("--username myuser", cmd)
        self.assertNotIn("--password ", cmd)

    def test_registry_login_reports_failure_on_bad_exit_code(self):
        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.all.exec.return_value = {"host1": {"output": "", "exit_code": 1}}
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        self.assertFalse(rt.registry_login({"username": "u", "password_file": f"{TMP}/pw"}))

    def test_setup_containers_logs_in_before_pull_when_registry_configured(self):
        calls = []

        def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
            calls.append(cmd)
            if "docker images" in cmd and "grep" in cmd:
                return {"host1": {"output": "", "exit_code": 1}}
            return {"host1": {"output": "", "exit_code": 0}}

        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.all.exec.side_effect = _fake_exec
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        cfg = _container_config(
            image="rocm/ufb-private:latest",
            extra_runtime_args={"registry": {"username": "myuser", "password_file": f"{TMP}/token"}},
        )
        result = rt.setup_containers(container_config=cfg, container_name="cvs_iter_test", volumes=[])

        self.assertTrue(result)
        login_calls = [c for c in calls if "docker login" in c]
        pull_calls = [c for c in calls if "docker pull" in c]
        run_calls = [c for c in calls if "docker run" in c]
        self.assertEqual(len(login_calls), 1)
        self.assertEqual(len(pull_calls), 1)
        self.assertEqual(len(run_calls), 1)
        # Login must happen before the run that needs the pull.
        self.assertLess(calls.index(login_calls[0]), calls.index(run_calls[0]))

    def test_setup_containers_skips_pull_and_login_when_image_present(self):
        """Regression for AIMVT-443: pre-loaded images must not hit the registry or pull."""
        calls = []

        def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
            calls.append(cmd)
            if "docker images" in cmd and "grep" in cmd:
                return {"host1": {"output": "", "exit_code": 0}}
            return {"host1": {"output": "", "exit_code": 0}}

        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.all.exec.side_effect = _fake_exec
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        cfg = _container_config(
            image="rocm/ufb-private:latest",
            extra_runtime_args={"registry": {"username": "myuser", "password_file": f"{TMP}/token"}},
        )
        result = rt.setup_containers(container_config=cfg, container_name="cvs_iter_test", volumes=[])

        self.assertTrue(result)
        self.assertFalse(any("docker pull" in c for c in calls))
        self.assertFalse(any("docker login" in c for c in calls))
        self.assertTrue(any("docker run" in c for c in calls))

    def test_setup_containers_skips_login_when_image_tar_present(self):
        # A tar load never needs a registry pull, so no login should be attempted
        # even if 'registry' is configured (e.g. left over from another profile).
        calls = []

        def _fake_exec(cmd, timeout=None, detailed=False, print_console=True):
            calls.append(cmd)
            return {"host1": {"output": "", "exit_code": 0}}

        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.all.exec.side_effect = _fake_exec
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        cfg = _container_config(
            extra_runtime_args={"registry": {"username": "myuser", "password_file": f"{TMP}/token"}},
            image_tar=f"{TMP}/image.tar",
        )
        rt.setup_containers(container_config=cfg, container_name="cvs_iter_test", volumes=[])

        self.assertFalse(any("docker login" in c for c in calls))


class TestDockerRuntimeExecCmdList(unittest.TestCase):
    def test_exec_cmd_list_uses_sudo_prefix_not_unconditional_sudo(self):
        # exec_cmd_list must build every rendered command from a single
        # sudo_prefix() read (not one probe per list item -- sudo_prefix() is a
        # cached property read, not a per-call probe), never an unconditional
        # `sudo docker exec ...` and never the old `cmd || sudo -n cmd` retry.
        for label, sudo_prefix in [("no_sudo", ""), ("passwordless_sudo", "sudo -n ")]:
            with self.subTest(scenario=label):
                orchestrator = MagicMock()
                orchestrator.hosts = ["host1", "host2"]
                orchestrator.all.exec_cmd_list.return_value = {
                    "host1": {"output": "", "exit_code": 0},
                    "host2": {"output": "", "exit_code": 0},
                }
                orchestrator.sudo_prefix.return_value = sudo_prefix
                rt = DockerRuntime(MagicMock(), orchestrator)

                rt.exec_cmd_list("cvs_iter_test", ["echo one", "echo two"], timeout=None)

                rendered = orchestrator.all.exec_cmd_list.call_args[0][0]
                self.assertEqual(len(rendered), 2)
                for cmd in rendered:
                    self.assertNotIn("||", cmd, f"[{label}] must not use the old fallback form: {cmd!r}")
                    self.assertEqual(
                        cmd, f"{sudo_prefix}docker exec cvs_iter_test bash -c {cmd.split('bash -c ', 1)[1]}"
                    )
                    self.assertTrue(cmd.startswith(f"{sudo_prefix}docker exec cvs_iter_test bash -c "))

    def test_exec_cmd_list_reads_sudo_prefix_once_not_per_item(self):
        # sudo_prefix() is now a cached probe-once read, not a per-command
        # retry -- rendering a list of N commands must call it once, not N
        # times, to prove the migration didn't reintroduce a per-item probe.
        orchestrator = MagicMock()
        orchestrator.hosts = ["host1", "host2"]
        orchestrator.all.exec_cmd_list.return_value = {
            "host1": {"output": "", "exit_code": 0},
            "host2": {"output": "", "exit_code": 0},
        }
        orchestrator.sudo_prefix.return_value = "sudo -n "
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec_cmd_list("cvs_iter_test", ["echo one", "echo two", "echo three"], timeout=None)

        orchestrator.sudo_prefix.assert_called_once()


class TestDockerRuntimeExec(unittest.TestCase):
    def test_exec_uses_sudo_prefix(self):
        # exec() must render its command from a single sudo_prefix() prefix,
        # never the old `cmd || sudo -n cmd` retry -- a plain, un-sudo'd
        # `docker exec` would fail outright on hosts where the SSH user isn't
        # in the docker group.
        for label, sudo_prefix in [("no_sudo", ""), ("passwordless_sudo", "sudo -n ")]:
            with self.subTest(scenario=label):
                orchestrator = MagicMock()
                orchestrator.all.exec.return_value = {"host1": {"output": "", "exit_code": 0}}
                orchestrator.sudo_prefix.return_value = sudo_prefix
                rt = DockerRuntime(MagicMock(), orchestrator)

                rt.exec("cvs_iter_test", "echo hi")

                rendered = orchestrator.all.exec.call_args[0][0]
                self.assertNotIn("||", rendered, f"[{label}] must not use the old fallback form: {rendered!r}")
                self.assertEqual(rendered, f"{sudo_prefix}docker exec cvs_iter_test bash -c 'echo hi'")

    def test_exec_with_hosts_subset_uses_sudo_prefix(self):
        orchestrator = MagicMock()
        orchestrator.sudo_prefix.return_value = "sudo -n "
        mock_pssh = MagicMock()
        mock_pssh.exec.return_value = {"host1": {"output": "", "exit_code": 0}}
        orchestrator._phandle.return_value = mock_pssh
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec("cvs_iter_test", "echo hi", hosts=["host1"])

        orchestrator._phandle.assert_called_once_with(["host1"])
        rendered = mock_pssh.exec.call_args[0][0]
        self.assertNotIn("||", rendered, f"must not use the old fallback form: {rendered!r}")
        self.assertTrue(rendered.startswith("sudo -n docker exec cvs_iter_test bash -c "))

    def test_exec_on_head_uses_sudo_prefix(self):
        orchestrator = MagicMock()
        orchestrator.head.exec.return_value = {"output": "", "exit_code": 0}
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec_on_head("cvs_iter_test", "echo hi")

        rendered = orchestrator.head.exec.call_args[0][0]
        self.assertNotIn("||", rendered, f"must not use the old fallback form: {rendered!r}")
        self.assertTrue(rendered.startswith("docker exec cvs_iter_test bash -c "))


class TestDockerRuntimeExecPrintConsole(unittest.TestCase):
    """print_console must survive the runtime layer.

    DockerRuntime sits between ContainerOrchestrator and Pssh. It previously
    dropped print_console on all three exec paths, so a caller asking for a
    quiet bulk read still got every line logged -- 486 MB of amd-smi JSON in
    one observed vLLM run. A dropped kwarg fails silently, hence these pins.
    """

    def test_exec_forwards_print_console_false(self):
        orchestrator = MagicMock()
        orchestrator.all.exec.return_value = {"host1": ""}
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec("cvs_iter_test", "cat /tmp/huge", print_console=False)

        self.assertIs(orchestrator.all.exec.call_args.kwargs["print_console"], False)

    def test_exec_with_hosts_subset_forwards_print_console_false(self):
        orchestrator = MagicMock()
        orchestrator.sudo_prefix.return_value = ""
        mock_pssh = MagicMock()
        mock_pssh.exec.return_value = {"host1": ""}
        orchestrator._phandle.return_value = mock_pssh
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec("cvs_iter_test", "cat /tmp/huge", hosts=["host1"], print_console=False)

        self.assertIs(mock_pssh.exec.call_args.kwargs["print_console"], False)

    def test_exec_on_head_forwards_print_console_false(self):
        orchestrator = MagicMock()
        orchestrator.head.exec.return_value = {"host1": ""}
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec_on_head("cvs_iter_test", "cat /tmp/huge", print_console=False)

        self.assertIs(orchestrator.head.exec.call_args.kwargs["print_console"], False)

    def test_exec_on_head_accepts_and_forwards_detailed(self):
        """BaremetalOrchestrator.build_mpi_cmd calls exec_on_head(detailed=True).

        The container path lacked the parameter entirely, so that call raised
        TypeError for any container-orchestrated MPI job. Pinned here because
        distribute_using_mpi has no in-tree caller to catch it.
        """
        orchestrator = MagicMock()
        orchestrator.head.exec.return_value = {"host1": {"output": "", "exit_code": 0}}
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec_on_head("cvs_iter_test", "echo hi", detailed=True)

        self.assertIs(orchestrator.head.exec.call_args.kwargs["detailed"], True)

    def test_default_stays_verbose(self):
        """Omitting the kwarg must keep the historical logging behavior."""
        orchestrator = MagicMock()
        orchestrator.all.exec.return_value = {"host1": ""}
        orchestrator.sudo_prefix.return_value = ""
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec("cvs_iter_test", "echo hi")

        self.assertIs(orchestrator.all.exec.call_args.kwargs["print_console"], True)


class TestDockerRuntimeSudoProbeCachedAcrossCalls(unittest.TestCase):
    """Regression test for the bug being fixed: with a REAL BaremetalOrchestrator
    (not a bare MagicMock) as DockerRuntime's orchestrator, the underlying
    passwordless-sudo probe must fire once total across multiple exec-family
    calls, not once per call."""

    @patch("cvs.core.orchestrators.baremetal.MultiProcessParallelHandle")
    def test_sudo_probe_fires_once_across_exec_and_exec_on_head(self, mock_pssh):
        pssh_instance = MagicMock()
        pssh_instance.exec.return_value = {"10.0.0.1": "0", "10.0.0.2": "0"}
        mock_pssh.return_value = pssh_instance

        config = OrchestratorConfig(
            orchestrator="baremetal",
            node_dict={"10.0.0.1": {}, "10.0.0.2": {}},
            username="testuser",
            priv_key_file="/dev/null",
            password=None,
            head_node_dict={"mgmt_ip": "10.0.0.1"},
            container={},
        )
        orchestrator = BaremetalOrchestrator(MagicMock(), config)
        rt = DockerRuntime(MagicMock(), orchestrator)

        rt.exec("cvs_iter_test", "echo hi")
        rt.exec_on_head("cvs_iter_test", "echo hi")

        probe_calls = [
            c for c in pssh_instance.exec.call_args_list if c[0] and c[0][0] == "sudo -n true >/dev/null 2>&1; echo $?"
        ]
        self.assertEqual(len(probe_calls), 1, f"probe must fire once total, calls: {pssh_instance.exec.call_args_list}")


class TestDockerRuntimeExecSubsetHandleCleanup(unittest.TestCase):
    """The host-subset branch builds a throwaway Pssh; it must be destroyed.

    Mirrors BaremetalOrchestrator.exec: without an explicit teardown a
    timed-out exec leaves its sshd session open on the target host.
    """

    def _make_runtime(self):
        orchestrator = MagicMock()
        orchestrator.hosts = ["host1"]
        orchestrator.log = MagicMock()
        orchestrator.user = "u"
        orchestrator.password = None
        orchestrator.pkey = None
        orchestrator.stop_on_errors = False
        orchestrator.sudo_prefix.return_value = ""
        return DockerRuntime(MagicMock(), orchestrator), orchestrator

    def test_exec_destroys_subset_handle(self):
        for label, side_effect in (("returns", None), ("raises", RuntimeError("timed out"))):
            with self.subTest(label):
                rt, orch = self._make_runtime()
                mock_pssh = MagicMock()
                mock_pssh.exec.side_effect = side_effect
                mock_pssh.exec.return_value = {"host1": {"output": "", "exit_code": 0}}
                orch._phandle.return_value = mock_pssh

                if side_effect is None:
                    rt.exec("cvs_iter_test", "echo hi", hosts=["host1"])
                else:
                    with self.assertRaises(RuntimeError):
                        rt.exec("cvs_iter_test", "sleep 300", hosts=["host1"], timeout=1)

                mock_pssh.destroy_clients.assert_called_once_with()


class TestDockerRuntimeStartCommandRedaction(unittest.TestCase):
    """The logged `docker run` masks secret env values; the executed command keeps them."""

    def test_start_command_log(self):
        captured = []
        rt = _make_runtime(captured)
        environment = {"HF_TOKEN": FAKE_CRED, "WANDB_API_KEY": f"{FAKE_CRED} x"}
        rt.setup_containers(_container_config(), "cvs_iter_test", environment=environment)

        self.assertIn(f"-e HF_TOKEN={FAKE_CRED} -e 'WANDB_API_KEY={FAKE_CRED} x'", captured[0])
        logged = [str(c.args[0]) for c in rt.log.debug.call_args_list if "Container start command" in str(c.args[0])]
        self.assertNotIn(FAKE_CRED, logged[0])
        self.assertIn("-e HF_TOKEN=<redacted> -e 'WANDB_API_KEY=<redacted>'", logged[0])


if __name__ == "__main__":
    unittest.main()
