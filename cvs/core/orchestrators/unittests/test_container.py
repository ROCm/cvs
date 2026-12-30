'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

# Unit tests for cvs/core/orchestrators/container.py: ContainerOrchestrator construction
# (incl. SSH port override and runtime wiring), the setup_containers / teardown_containers
# lifetime branching inherited by the rvs_cvs.py orch fixture, and device passthrough
# (the default devices plus the per-host InfiniBand expansion). Mocks Pssh and
# RuntimeFactory so tests run with no SSH or container runtime; the InfiniBand expansion
# runs in a local shell against temporary directories.
#
# The per-lifetime setup/teardown behavior is pinned here so any future change to the
# no_launch / per_run / persistent contract has a loud canary. Pssh + RuntimeFactory are
# patched once in setUp (not per method); _make() returns a fresh orch + runtime mock.

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from cvs.core.orchestrators.factory import OrchestratorConfig, _resolve_container_lifetime
from cvs.core.orchestrators.baremetal import BaremetalOrchestrator
from cvs.core.orchestrators.container import ContainerOrchestrator, covered_by_ib_expansion, ib_device_expansion
from cvs.unittests.support import FAKE_CRED, run_trusted


# Reusable runtime.is_running fixtures (two-host cluster).
_RUNNING = {
    "10.0.0.1": {"running": True, "exit_code": 0, "name": "cvs_iter_test"},
    "10.0.0.2": {"running": True, "exit_code": 0, "name": "cvs_iter_test"},
}
_NOT_RUNNING = {
    "10.0.0.1": {"running": False, "exit_code": 0, "name": ""},
    "10.0.0.2": {"running": False, "exit_code": 0, "name": ""},
}
# Probe itself failed on every host (non-zero exit: SSH/sudo/docker error or
# timeout). 'running' is False but it is NOT trustworthy -- state is unknown.
_PROBE_FAILED = {
    "10.0.0.1": {"running": False, "exit_code": 1, "name": ""},
    "10.0.0.2": {"running": False, "exit_code": -1, "name": ""},
}
# Container up on one host; probe aborted (SSH timeout, exit_code -1) on the
# other. The aborted host must be treated as unknown, never as "absent".
_RUNNING_PLUS_PROBE_FAILED = {
    "10.0.0.1": {"running": True, "exit_code": 0, "name": "cvs_iter_test"},
    "10.0.0.2": {"running": False, "exit_code": -1, "name": ""},
}


def _make_orch_config(lifetime="per_run", runtime_args=None):
    """Minimal OrchestratorConfig that satisfies ContainerOrchestrator.__init__
    without touching disk or SSH."""
    return OrchestratorConfig(
        orchestrator="container",
        node_dict={"10.0.0.1": {}, "10.0.0.2": {}},
        username="testuser",
        priv_key_file="/dev/null",
        password=None,
        head_node_dict={"mgmt_ip": "10.0.0.1"},
        container={
            "lifetime": lifetime,
            "image": "rocm/cvs:test",
            "name": "cvs_iter_test",
            "runtime": {"name": "docker", "args": dict(runtime_args or {})},
        },
    )


def _shell_words(shell, expansion):
    """The words *shell* produces for *expansion* left unquoted, as in the `docker run` line."""
    script = f'set -- {expansion}; [ "$#" -eq 0 ] || printf "%s\\n" "$@"'
    result = run_trusted([shell, "-c", script], capture_output=True, text=True, check=True)
    return result.stdout.splitlines()


class TestContainerOrchestrator(unittest.TestCase):
    def setUp(self):
        # Patch SSH transport + runtime factory for every test (replaces the
        # per-method @patch decorators). Mocks are torn down via addCleanup.
        p_pssh = patch("cvs.core.orchestrators.baremetal.MultiProcessParallelHandle")
        p_rf = patch("cvs.core.orchestrators.container.RuntimeFactory")
        self.mock_pssh = p_pssh.start()
        self.mock_rf = p_rf.start()
        self.addCleanup(p_pssh.stop)
        self.addCleanup(p_rf.stop)

    def _make(self, lifetime="per_run", runtime_args=None):
        cfg = _make_orch_config(lifetime=lifetime, runtime_args=runtime_args)
        runtime = MagicMock(name="docker_runtime")
        self.mock_rf.create.return_value = runtime
        orch = ContainerOrchestrator(MagicMock(), cfg)
        return orch, runtime

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def test_distribute_using_mpi_logs_masked_command(self):
        orch, runtime = self._make()
        orch.container_id = "cvs_iter_test"
        cmd = f"mpirun -x HF_TOKEN={FAKE_CRED} hostname"
        with patch.object(BaremetalOrchestrator, "build_mpi_cmd", return_value=cmd):
            orch.distribute_using_mpi("hostname", ["10.0.0.1"], 1, {"HF_TOKEN": FAKE_CRED}, "/opt/ompi")
        self.assertEqual(runtime.exec_on_head.call_args.args[1], cmd)
        logged = [c.args[0] for c in orch.log.debug.call_args_list if str(c.args[0]).startswith("MPI command: ")]
        self.assertEqual(logged, ["MPI command: mpirun -x HF_TOKEN=<redacted> hostname"])

    # exec guards: no container registered

    def test_exec_methods_raise_without_container(self):
        orch, runtime = self._make()
        self.assertIsNone(orch.container_id)
        calls = (
            ("exec", lambda: orch.exec("hostname")),
            ("exec_cmd_list", lambda: orch.exec_cmd_list(["hostname", "hostname"])),
            ("exec_on_head", lambda: orch.exec_on_head("hostname")),
        )
        for name, call in calls:
            with self.subTest(method=name):
                with self.assertRaisesRegex(RuntimeError, r"No containers running\. Call setup_containers\(\) first\."):
                    call()
        runtime.exec.assert_not_called()
        runtime.exec_cmd_list.assert_not_called()
        runtime.exec_on_head.assert_not_called()

    def test_a_failed_teardown_keeps_the_container_id_for_a_retry(self):
        orch, runtime = self._make(lifetime="per_run")
        orch.container_id = "cvs_iter_test"
        runtime.teardown_containers.return_value = False
        self.assertFalse(orch.teardown_containers())
        self.assertEqual(orch.container_id, "cvs_iter_test")
        runtime.teardown_containers.return_value = True
        self.assertTrue(orch.teardown_containers())
        self.assertIsNone(orch.container_id)
        self.assertEqual(runtime.teardown_containers.call_args_list[-1].args, ("cvs_iter_test",))

    def test_exec_on_head_raises_after_teardown(self):
        orch, runtime = self._make(lifetime="per_run")
        orch.container_id = "cvs_iter_test"
        runtime.teardown_containers.return_value = True
        self.assertTrue(orch.teardown_containers())
        with self.assertRaises(RuntimeError):
            orch.exec_on_head("hostname")
        runtime.exec_on_head.assert_not_called()

    def test_distribute_using_mpi_raises_without_container(self):
        orch, runtime = self._make()
        with patch.object(BaremetalOrchestrator, "build_mpi_cmd", return_value="mpirun hostname"):
            with self.assertRaises(RuntimeError):
                orch.distribute_using_mpi("hostname", ["10.0.0.1"], 1, {}, "/opt/ompi")
        runtime.exec_on_head.assert_not_called()

    def test_distribute_using_mpi_releases_mpi_hostfiles(self):
        for should_fail in (False, True):
            with self.subTest(should_fail=should_fail):
                orch, _ = self._make()
                with patch.object(BaremetalOrchestrator, "build_mpi_cmd", return_value="mpirun x"):
                    with patch.object(orch, "release_mpi_hostfiles") as release:
                        with patch.object(orch, "exec_on_head") as run:
                            if should_fail:
                                run.side_effect = RuntimeError("mpirun failed")
                                with self.assertRaisesRegex(RuntimeError, "mpirun failed"):
                                    orch.distribute_using_mpi("hostname", ["10.0.0.1"], 1, {}, "/opt/ompi")
                            else:
                                orch.distribute_using_mpi("hostname", ["10.0.0.1"], 1, {}, "/opt/ompi")
                        release.assert_called_once_with()

    def test_init_creates_runtime_via_factory(self):
        orch, runtime = self._make()
        self.assertIs(orch.runtime, runtime)
        # docker is the default runtime when container.runtime.name == "docker".
        self.mock_rf.create.assert_called_once()
        self.assertEqual(self.mock_rf.create.call_args[0][0], "docker")

    def test_init_sets_orchestrator_type(self):
        orch, _ = self._make()
        self.assertEqual(orch.orchestrator_type, "container")

    def test_init_overrides_ssh_port_to_container_sshd(self):
        orch, _ = self._make()
        self.assertEqual(orch.ssh_port, 2224)

    def test_init_does_not_pass_host_key_path_to_container_sshd(self):
        orch, _ = self._make()
        self.assertIsNone(orch.ssh_identity_file)

    def test_mpirun_launches_from_the_head_container_even_when_head_node_dict_names_another_host(self):
        cfg = _make_orch_config()
        cfg.head_node_dict = {"mgmt_ip": "10.0.9.9"}
        self.mock_rf.create.return_value = MagicMock(name="docker_runtime")
        orch = ContainerOrchestrator(MagicMock(), cfg)
        self.assertEqual(orch.mpi_launch_node, "10.0.0.1")
        orch.container_id = "cvs_iter_test"
        orch.exec_on_launch("mpirun x", timeout=500)
        orch.runtime.exec_on_head.assert_called_once()
        self.assertEqual(orch.runtime.exec_on_head.call_args.args[1], "mpirun x")

    def test_init_requires_container_config(self):
        # ContainerOrchestrator raises if 'container' config is empty.
        cfg = OrchestratorConfig(
            orchestrator="container",
            node_dict={"10.0.0.1": {}},
            username="testuser",
            priv_key_file="/dev/null",
            container={},
        )
        with self.assertRaises(ValueError):
            ContainerOrchestrator(MagicMock(), cfg)

    # ------------------------------------------------------------------
    # setup_containers lifetime branching
    # ------------------------------------------------------------------

    def test_setup_containers_per_run_delegates_to_runtime(self):
        orch, runtime = self._make(lifetime="per_run")
        runtime.setup_containers.return_value = True
        self.assertTrue(orch.setup_containers())
        runtime.setup_containers.assert_called_once()

    def test_setup_containers_no_launch_verifies_only(self):
        # no_launch never starts a container; it verifies and sets container_id.
        orch, runtime = self._make(lifetime="no_launch")
        runtime.is_running.return_value = _RUNNING
        self.assertTrue(orch.setup_containers())
        runtime.setup_containers.assert_not_called()
        self.assertEqual(orch.container_id, "cvs_iter_test")

    def test_setup_containers_no_launch_not_running_fails(self):
        # no_launch + container not actually running -> verification fails; nothing
        # is launched.
        orch, runtime = self._make(lifetime="no_launch")
        runtime.is_running.return_value = {
            "10.0.0.1": {"running": False, "exit_code": 0, "name": ""},
        }
        self.assertFalse(orch.setup_containers())
        runtime.setup_containers.assert_not_called()

    def test_setup_containers_persistent_attaches_when_running(self):
        orch, runtime = self._make(lifetime="persistent")
        runtime.is_running.return_value = _RUNNING
        self.assertTrue(orch.setup_containers())
        # Attach path: no new container started.
        runtime.setup_containers.assert_not_called()
        self.assertEqual(orch.container_id, "cvs_iter_test")

    def test_setup_containers_persistent_starts_when_not_running(self):
        orch, runtime = self._make(lifetime="persistent")
        runtime.is_running.return_value = _NOT_RUNNING
        runtime.setup_containers.return_value = True
        self.assertTrue(orch.setup_containers())
        runtime.setup_containers.assert_called_once()

    def test_setup_containers_persistent_partial_running_refuses(self):
        # Running on some hosts but not all must NOT auto-relaunch (that would
        # force-remove and rebuild the still-running hosts, destroying their
        # overlay). It fails loudly and starts nothing.
        orch, runtime = self._make(lifetime="persistent")
        runtime.is_running.return_value = {
            "10.0.0.1": {"running": True, "exit_code": 0, "name": "cvs_iter_test"},
            "10.0.0.2": {"running": False, "exit_code": 0, "name": ""},
        }
        self.assertFalse(orch.setup_containers())
        runtime.setup_containers.assert_not_called()

    def test_setup_containers_persistent_probe_failed_refuses_and_does_not_launch(self):
        # Probe failed on every host (non-zero exit). The container's true state
        # is unknown -- treating it as "absent" and cold-starting would force-remove
        # a possibly-running container and destroy its overlay. Refuse, launch nothing.
        orch, runtime = self._make(lifetime="persistent")
        runtime.is_running.return_value = _PROBE_FAILED
        self.assertFalse(orch.setup_containers())
        runtime.setup_containers.assert_not_called()

    def test_setup_containers_persistent_running_plus_probe_failed_refuses(self):
        # Up on one host, probe aborted on the other. The aborted host must not be
        # bucketed as "absent" (which would trip the partial-relaunch path); an
        # untrustworthy probe is its own hard stop. Nothing is launched.
        orch, runtime = self._make(lifetime="persistent")
        runtime.is_running.return_value = _RUNNING_PLUS_PROBE_FAILED
        self.assertFalse(orch.setup_containers())
        runtime.setup_containers.assert_not_called()

    def test_setup_containers_persistent_host_dropped_from_status_refuses(self):
        # A host expected by node_dict is absent from is_running's result entirely
        # (pruned as unreachable by an earlier command). It must surface as a probe
        # failure, not be silently ignored into a false "running on all" attach.
        orch, runtime = self._make(lifetime="persistent")
        runtime.is_running.return_value = {
            "10.0.0.1": {"running": True, "exit_code": 0, "name": "cvs_iter_test"},
            # 10.0.0.2 missing
        }
        self.assertFalse(orch.setup_containers())
        runtime.setup_containers.assert_not_called()
        self.assertIsNone(orch.container_id)

    def test_partition_by_status_three_buckets(self):
        # Direct test of the shared partition helper: one host per bucket.
        orch, _ = self._make(lifetime="persistent")
        orch.hosts = ["h_run", "h_absent", "h_failed"]
        status = {
            "h_run": {"running": True, "exit_code": 0, "name": "cvs_iter_test"},
            "h_absent": {"running": False, "exit_code": 0, "name": ""},
            "h_failed": {"running": False, "exit_code": 1, "name": ""},
        }
        running, absent, probe_failed = orch._partition_by_status(status)
        self.assertEqual(running, ["h_run"])
        self.assertEqual(absent, ["h_absent"])
        self.assertEqual(probe_failed, ["h_failed"])

    def test_partition_by_status_missing_host_is_probe_failed(self):
        # A host expected in self.hosts but absent from status -> probe_failed.
        orch, _ = self._make(lifetime="persistent")
        orch.hosts = ["h_run", "h_gone"]
        status = {"h_run": {"running": True, "exit_code": 0, "name": "cvs_iter_test"}}
        running, absent, probe_failed = orch._partition_by_status(status)
        self.assertEqual(running, ["h_run"])
        self.assertEqual(absent, [])
        self.assertEqual(probe_failed, ["h_gone"])

    # ------------------------------------------------------------------
    # device passthrough
    # ------------------------------------------------------------------

    def test_get_devices_defaults_omit_infiniband(self):
        # A default /dev/infiniband reaches docker even on hosts without RDMA,
        # where a non-privileged container then fails to start on the missing path.
        orch, _ = self._make()
        self.assertEqual(orch.get_devices(), ["/dev/kfd", "/dev/dri"])

    def test_get_devices_appends_configured_devices_without_accumulating(self):
        # Configured devices follow the defaults, and the defaults are copied:
        # extending them in place would repeat devices on every later call.
        orch, _ = self._make(runtime_args={"devices": ["/dev/fuse"]})
        expected = ["/dev/kfd", "/dev/dri", "/dev/fuse"]
        self.assertEqual(orch.get_devices(), expected)
        self.assertEqual(orch.get_devices(), expected)

    def test_get_devices_leaves_configured_infiniband_entries_to_the_expansion(self):
        # The shipped distributed samples list these; as plain --device flags they
        # fail a non-privileged launch on a host without /dev/infiniband.
        devices = [
            "/dev/infiniband",
            "/dev/fuse",
            "/dev/infiniband/rdma_cm",
            "/dev/infiniband/uverbs0:/dev/infiniband/uverbs0",
        ]
        orch, _ = self._make(runtime_args={"devices": devices})
        self.assertEqual(orch.get_devices(), ["/dev/kfd", "/dev/dri", "/dev/fuse"])

    def test_launch_adds_infiniband_only_through_guarded_expansion(self):
        # With /dev/infiniband out of the defaults, the per-host expansion is the
        # only path for IB device nodes; it must still be passed, and guarded.
        orch, runtime = self._make(lifetime="per_run")
        runtime.setup_containers.return_value = True
        self.assertTrue(orch.setup_containers())
        kwargs = runtime.setup_containers.call_args.kwargs
        self.assertEqual(kwargs["devices"], ["/dev/kfd", "/dev/dri"])
        self.assertEqual(kwargs["device_expansion"], ib_device_expansion("/dev/infiniband"))

    # ------------------------------------------------------------------
    # setup_sshd single-node guard
    # ------------------------------------------------------------------

    @patch("cvs.core.orchestrators.container.is_managed_compute", return_value=False)
    def test_setup_sshd_single_node_skips_and_returns_true(self, _managed):
        # The in-container sshd is only needed for multinode MPI. On a single-host
        # cluster setup_sshd must short-circuit: no exec into the container, no
        # dependency on the image shipping /usr/sbin/sshd.
        orch, runtime = self._make(lifetime="per_run")
        orch.hosts = ["10.0.0.1"]
        orch.container_id = "cvs_iter_test"
        self.assertTrue(orch.setup_sshd())
        runtime.exec.assert_not_called()

    def test_setup_sshd_requires_container_even_single_node(self):
        # The container_id precondition is checked BEFORE the single-node guard,
        # so a single-node orch with no running container still raises rather than
        # silently returning True.
        orch, _ = self._make(lifetime="per_run")
        orch.hosts = ["10.0.0.1"]
        self.assertIsNone(orch.container_id)
        with self.assertRaises(RuntimeError):
            orch.setup_sshd()

    @patch("time.sleep", lambda *_a, **_k: None)
    @patch("cvs.core.orchestrators.container.is_managed_compute", return_value=False)
    def test_setup_sshd_multinode_attempts_setup(self, _managed):
        # The guard must NOT skip a genuine multinode run: every setup command and
        # the final validation probe are exec'd into the container.
        orch, runtime = self._make(lifetime="per_run")
        orch.container_id = "cvs_iter_test"
        runtime.exec.return_value = {
            "10.0.0.1": {"exit_code": 0, "stdout": "OK\n"},
            "10.0.0.2": {"exit_code": 0, "stdout": "OK\n"},
        }
        self.assertTrue(orch.setup_sshd())
        self.assertTrue(runtime.exec.called)

    @patch("cvs.core.orchestrators.container.is_managed_compute", return_value=True)
    def test_setup_sshd_managed_run_skips(self, _managed):
        orch, runtime = self._make(lifetime="per_run")
        orch.container_id = "cvs_iter_test"
        self.assertTrue(orch.setup_sshd())
        runtime.exec.assert_not_called()

    def test_sshd_port_listen_probe_falls_back_to_dev_tcp(self):
        cmd = __import__(
            "cvs.core.orchestrators.container", fromlist=["sshd_port_listen_probe_cmd"]
        ).sshd_port_listen_probe_cmd(2224)
        self.assertIn("/dev/tcp/127.0.0.1/2224", cmd)
        ok = __import__("cvs.core.orchestrators.container", fromlist=["sshd_port_listen_ok"]).sshd_port_listen_ok
        self.assertTrue(ok({"stdout": "OK\n"}))
        self.assertTrue(ok({"output": "OK\n"}))
        self.assertFalse(ok({"stdout": "NO\n"}))

    # ------------------------------------------------------------------
    # teardown_containers lifetime branching
    # ------------------------------------------------------------------

    def test_teardown_containers_short_circuits_when_lifetime_no_launch(self):
        # no_launch means CVS did not launch the container; teardown is a no-op.
        orch, runtime = self._make(lifetime="no_launch")
        orch.container_id = "test_container"
        self.assertTrue(orch.teardown_containers())
        runtime.teardown_containers.assert_not_called()

    def test_teardown_containers_persistent_is_noop(self):
        # persistent leaves the container running for the next run.
        orch, runtime = self._make(lifetime="persistent")
        orch.container_id = "test_container"
        self.assertTrue(orch.teardown_containers())
        runtime.teardown_containers.assert_not_called()

    def test_teardown_containers_calls_runtime_when_lifetime_per_run(self):
        # per_run means CVS owns the container lifecycle; teardown delegates to runtime.
        orch, runtime = self._make(lifetime="per_run")
        orch.container_id = "test_container"
        runtime.teardown_containers.return_value = True
        self.assertTrue(orch.teardown_containers())
        runtime.teardown_containers.assert_called_once_with("test_container")
        # container_id cleared on successful teardown.
        self.assertIsNone(orch.container_id)

    def test_teardown_containers_short_circuits_when_no_container_id(self):
        # container_id stays None when setup never ran; per_run teardown is a no-op
        # since there is nothing to tear down.
        orch, runtime = self._make(lifetime="per_run")
        self.assertIsNone(orch.container_id)
        self.assertTrue(orch.teardown_containers())
        runtime.teardown_containers.assert_not_called()


class TestContainerOrchestratorRequiresContainerDocker(unittest.TestCase):
    """The real DockerRuntime must never receive a None container name, so no
    docker exec reaches the head node or any host without a registered container.
    """

    def setUp(self):
        p_pssh = patch("cvs.core.orchestrators.baremetal.MultiProcessParallelHandle")
        self.mock_pssh = p_pssh.start()
        self.addCleanup(p_pssh.stop)
        self.ssh = self.mock_pssh.return_value
        self.ssh.exec.return_value = {"10.0.0.1": "1", "10.0.0.2": "1"}
        self.ssh.exec_cmd_list.return_value = {}
        self.orch = ContainerOrchestrator(MagicMock(), _make_orch_config())
        self.assertIs(self.orch.head, self.ssh)
        self.assertIs(self.orch.all, self.ssh)

    def _docker_cmds_sent(self):
        return [
            c.args[0]
            for m in (self.ssh.exec, self.ssh.exec_cmd_list)
            for c in m.call_args_list
            if c.args and "docker exec" in str(c.args[0])
        ]

    def test_exec_on_head_sends_nothing_without_container(self):
        with self.assertRaisesRegex(RuntimeError, "No containers running"):
            self.orch.exec_on_head("hostname")
        self.assertEqual(self._docker_cmds_sent(), [])

    def test_exec_and_exec_cmd_list_send_nothing_without_container(self):
        calls = (
            ("exec", lambda: self.orch.exec("hostname")),
            ("exec_cmd_list", lambda: self.orch.exec_cmd_list(["hostname"] * 2)),
        )
        for name, call in calls:
            with self.subTest(method=name):
                with self.assertRaisesRegex(RuntimeError, "No containers running"):
                    call()
        self.assertEqual(self._docker_cmds_sent(), [])


class TestContainerOrchestratorExecForwarding(unittest.TestCase):
    """print_console / detailed must survive the orchestrator -> runtime hop.

    Mirrors the forwarding pins in test_baremetal.py, but for the container
    path -- which is the one the vLLM suite actually runs on, and the one that
    previously dropped both kwargs. A dropped kwarg here is silent: the command
    still succeeds, it just logs hundreds of MB again.

    Asserted by keyword rather than positionally so the pin keeps holding if
    the runtime signature gains a parameter.
    """

    def setUp(self):
        p_pssh = patch("cvs.core.orchestrators.baremetal.MultiProcessParallelHandle")
        p_rf = patch("cvs.core.orchestrators.container.RuntimeFactory")
        self.mock_pssh = p_pssh.start()
        self.mock_rf = p_rf.start()
        self.addCleanup(p_pssh.stop)
        self.addCleanup(p_rf.stop)
        self.runtime = MagicMock(name="docker_runtime")
        self.mock_rf.create.return_value = self.runtime
        self.orch = ContainerOrchestrator(MagicMock(), _make_orch_config())
        # exec()/exec_on_head() raise unless a container is registered.
        self.orch.container_id = "cvs_iter_test"

    def _kwarg(self, call, name, position):
        """Read an argument passed either by keyword or positionally.

        Fails the test (rather than raising IndexError) when the argument was
        not forwarded at all, so a dropped kwarg reads as the assertion it is.
        """
        if name in call.kwargs:
            return call.kwargs[name]
        if position >= len(call.args):
            self.fail(f"{name!r} was not forwarded to the runtime (call was {call})")
        return call.args[position]

    def test_exec_forwards_print_console_false_to_runtime(self):
        self.orch.exec("cat /tmp/huge", print_console=False)
        self.assertIs(self._kwarg(self.runtime.exec.call_args, "print_console", 5), False)

    def test_exec_defaults_print_console_true(self):
        self.orch.exec("ls")
        self.assertIs(self._kwarg(self.runtime.exec.call_args, "print_console", 5), True)

    def test_exec_forwards_detailed_to_runtime(self):
        self.orch.exec("ls", detailed=True)
        self.assertIs(self._kwarg(self.runtime.exec.call_args, "detailed", 4), True)

    @patch("cvs.core.orchestrators.baremetal.BaremetalOrchestrator.exec")
    def test_exec_on_host_bypasses_container_runtime(self, host_exec):
        host_exec.return_value = {"10.0.0.2": "ok"}

        result = self.orch.exec_on_host("date", hosts=["10.0.0.2"], timeout=5)

        host_exec.assert_called_once_with(
            "date",
            hosts=["10.0.0.2"],
            timeout=5,
            detailed=False,
            print_console=True,
        )
        self.runtime.exec.assert_not_called()
        self.assertEqual(result, {"10.0.0.2": "ok"})

    def test_exec_cmd_list_runs_inside_the_container_not_on_the_host(self):
        # BaremetalOrchestrator.exec_cmd_list is inherited, so losing this override
        # would silently run the commands on the hosts instead of raising.
        result = self.orch.exec_cmd_list(["echo a", "echo b"], timeout=7, print_console=False)

        call = self.runtime.exec_cmd_list.call_args
        self.assertEqual(call.args[:2], ("cvs_iter_test", ["echo a", "echo b"]))
        self.assertEqual(self._kwarg(call, "timeout", 2), 7)
        self.assertIs(self._kwarg(call, "print_console", 3), False)
        self.orch.all.exec_cmd_list.assert_not_called()
        self.assertIs(result, self.runtime.exec_cmd_list.return_value)

    def test_exec_on_head_forwards_print_console_false_to_runtime(self):
        self.orch.exec_on_head("cat /tmp/huge", print_console=False)
        self.assertIs(self._kwarg(self.runtime.exec_on_head.call_args, "print_console", 4), False)

    def test_exec_on_head_defaults_print_console_true(self):
        self.orch.exec_on_head("hostname")
        self.assertIs(self._kwarg(self.runtime.exec_on_head.call_args, "print_console", 4), True)

    def test_exec_on_head_forwards_detailed_to_runtime(self):
        # build_mpi_cmd calls exec_on_head(detailed=True); pinned so the
        # container path cannot regress it independently of baremetal.
        self.orch.exec_on_head("hostname", detailed=True)
        self.assertIs(self._kwarg(self.runtime.exec_on_head.call_args, "detailed", 3), True)


class TestDefaultExclusions(unittest.TestCase):
    """runtime.args.exclude_default_* drop hardcoded defaults a site policy denies."""

    def setUp(self):
        for target in (
            "cvs.core.orchestrators.baremetal.MultiProcessParallelHandle",
            "cvs.core.orchestrators.container.RuntimeFactory",
        ):
            p = patch(target)
            p.start()
            self.addCleanup(p.stop)

    def _orch(self, runtime_args=None):
        return ContainerOrchestrator(MagicMock(), _make_orch_config(runtime_args=runtime_args))

    def test_defaults_unchanged_without_exclusions(self):
        orch = self._orch({"cap_add": ["NET_ADMIN"]})
        self.assertEqual(orch.get_capabilities(), ["SYS_PTRACE", "IPC_LOCK", "SYS_ADMIN", "NET_ADMIN"])
        self.assertIn("apparmor=unconfined", orch.get_security_opts())

    def test_exclude_default_caps(self):
        orch = self._orch({"exclude_default_caps": ["SYS_ADMIN"], "cap_add": ["NET_ADMIN"]})
        self.assertEqual(orch.get_capabilities(), ["SYS_PTRACE", "IPC_LOCK", "NET_ADMIN"])

    def test_exclude_default_caps_does_not_drop_explicit_cap_add(self):
        orch = self._orch({"exclude_default_caps": ["SYS_ADMIN"], "cap_add": ["SYS_ADMIN"]})
        self.assertEqual(orch.get_capabilities().count("SYS_ADMIN"), 1)

    def test_exclude_default_security_opts(self):
        orch = self._orch({"exclude_default_security_opts": ["apparmor=unconfined"], "security_opt": ["label=disable"]})
        self.assertEqual(orch.get_security_opts(), ["seccomp=unconfined", "label=disable"])


class TestHostSshMount(unittest.TestCase):
    """runtime.args.mount_host_ssh=false keeps the operator's SSH keys out of the container."""

    def setUp(self):
        for target in (
            "cvs.core.orchestrators.baremetal.MultiProcessParallelHandle",
            "cvs.core.orchestrators.container.RuntimeFactory",
        ):
            p = patch(target)
            p.start()
            self.addCleanup(p.stop)

    def _volumes(self, **runtime_args):
        return ContainerOrchestrator(MagicMock(), _make_orch_config(runtime_args=runtime_args)).get_volumes()

    def test_the_ssh_directory_is_mounted_by_default(self):
        volumes = self._volumes(volumes=["/data:/data:ro"])
        self.assertEqual(len([v for v in volumes if v.endswith(":/host_ssh")]), 1)
        self.assertIn("/data:/data:ro", volumes)

    def test_the_ssh_directory_can_be_left_out_and_explicit_volumes_stay(self):
        self.assertEqual(
            self._volumes(mount_host_ssh=False, volumes=["/data:/data:ro", "/logs:/logs"]),
            ["/data:/data:ro", "/logs:/logs"],
        )

    def test_an_explicit_true_keeps_the_multinode_mount(self):
        self.assertTrue(any(v.endswith(":/host_ssh") for v in self._volumes(mount_host_ssh=True)))

    def test_a_string_false_is_rejected_instead_of_mounting_the_keys(self):
        for value in ("false", "0", 0, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "must be a JSON boolean"):
                self._volumes(mount_host_ssh=value)


class TestInfinibandDeviceExpansion(unittest.TestCase):
    """ib_device_expansion() as the host shell expands it in the `docker run` line.

    Runs under bash and under sh (dash on Ubuntu) against temporary directories,
    so the result never depends on whether the test machine has /dev/infiniband.
    Symlinks to /dev/null stand in for device nodes (``[ -c ]`` follows symlinks),
    since creating real device nodes needs root.
    """

    SHELLS = ("bash", "sh")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dev_dir = tmp.name

    def test_missing_dir_expands_to_nothing(self):
        # Unguarded, the unmatched glob stays literal and docker receives
        # `--device <dir>/*:<dir>/*`, a path that does not exist.
        missing = os.path.join(self.dev_dir, "infiniband")
        for shell in self.SHELLS:
            with self.subTest(shell=shell):
                self.assertEqual(_shell_words(shell, ib_device_expansion(missing)), [])

    def test_empty_dir_expands_to_nothing(self):
        # A `-v /dev/infiniband:/dev/infiniband` mount makes docker create the
        # directory, empty, on a host without RDMA.
        for shell in self.SHELLS:
            with self.subTest(shell=shell):
                self.assertEqual(_shell_words(shell, ib_device_expansion(self.dev_dir)), [])

    def test_each_entry_becomes_one_device_flag(self):
        paths = [os.path.join(self.dev_dir, name) for name in ("rdma_cm", "umad0", "uverbs0")]
        for path in paths:
            os.symlink("/dev/null", path)
        for shell in self.SHELLS:
            with self.subTest(shell=shell):
                words = _shell_words(shell, ib_device_expansion(self.dev_dir))
                self.assertEqual(words[0::2], ["--device"] * len(paths))
                self.assertCountEqual(words[1::2], [f"{path}:{path}" for path in paths])

    def test_non_device_entries_are_skipped(self):
        # /dev/infiniband holds by-ibdev/ and by-path/ directories next to the device
        # nodes; docker rejects them with "not a device node".
        device = os.path.join(self.dev_dir, "uverbs0")
        os.symlink("/dev/null", device)
        os.mkdir(os.path.join(self.dev_dir, "by-ibdev"))
        open(os.path.join(self.dev_dir, "regular"), "w").close()
        for shell in self.SHELLS:
            with self.subTest(shell=shell):
                words = _shell_words(shell, ib_device_expansion(self.dev_dir))
                self.assertEqual(words, ["--device", f"{device}:{device}"])


class TestCoveredByIbExpansion(unittest.TestCase):
    """Only entries the expansion passes identically may be dropped from --device."""

    def test_rows(self):
        rows = [
            ("/dev/infiniband", True),
            ("/dev/infiniband/rdma_cm", True),
            ("/dev/infiniband/uverbs0:/dev/infiniband/uverbs0", True),
            # The expansion maps each node to the same path with default permissions.
            ("/dev/infiniband/uverbs0:/dev/uverbs0", False),
            ("/dev/infiniband/rdma_cm:/dev/infiniband/rdma_cm:r", False),
            # It covers only direct entries of /dev/infiniband.
            ("/dev/infiniband/by-ibdev/ionic_0", False),
            ("/dev/infiniband_extra", False),
            ("/dev/kfd", False),
        ]
        for device, expected in rows:
            with self.subTest(device=device):
                self.assertIs(covered_by_ib_expansion(device), expected)


class TestResolveContainerLifetime(unittest.TestCase):
    """One assertion per row of the lifetime resolution table."""

    def test_enabled_present_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _resolve_container_lifetime({"enabled": True, "image": "x"})
        self.assertIn("enabled", str(ctx.exception))

    def test_enabled_false_also_raises(self):
        # Any value of the removed field is a hard error, including False.
        with self.assertRaises(ValueError):
            _resolve_container_lifetime({"enabled": False, "image": "x"})

    def test_explicit_lifetime_kept(self):
        out = _resolve_container_lifetime({"lifetime": "persistent", "image": "x"})
        self.assertEqual(out["lifetime"], "persistent")

    def test_invalid_lifetime_raises(self):
        with self.assertRaises(ValueError):
            _resolve_container_lifetime({"lifetime": "forever", "image": "x"})

    def test_launch_present_raises(self):
        # launch is a removed field: any value is a hard error (no silent mapping).
        with self.assertRaises(ValueError) as ctx:
            _resolve_container_lifetime({"launch": True, "image": "x"})
        self.assertIn("launch", str(ctx.exception))

    def test_launch_false_also_raises(self):
        with self.assertRaises(ValueError):
            _resolve_container_lifetime({"launch": False, "image": "x"})

    def test_launch_alongside_lifetime_raises(self):
        # A stale launch flag next to an explicit lifetime must fail loudly rather
        # than being silently retained/ignored.
        with self.assertRaises(ValueError):
            _resolve_container_lifetime({"lifetime": "per_run", "launch": True, "image": "x"})

    def test_no_policy_keys_defaults_to_per_run(self):
        out = _resolve_container_lifetime({"image": "x"})
        self.assertEqual(out["lifetime"], "per_run")

    def test_empty_block_untouched(self):
        # Baremetal path: empty container block stays empty (no lifetime injected).
        self.assertEqual(_resolve_container_lifetime({}), {})

    @patch("cvs.core.orchestrators.baremetal.MultiProcessParallelHandle")
    def test_orchestratorconfig_init_rejects_launch(self, _mock_pssh):
        # Direct construction routes through __init__ -> the same helper, so a
        # legacy launch flag is rejected identically to from_configs.
        with self.assertRaises(ValueError):
            OrchestratorConfig(
                orchestrator="container",
                node_dict={"1.1.1.1": {}},
                username="u",
                priv_key_file="/dev/null",
                container={"launch": True, "image": "x"},
            )


class TestContainerNames(unittest.TestCase):
    def test_configured_name_is_made_valid_for_docker(self):
        log = MagicMock()
        name = ContainerOrchestrator.get_container_name({"name": "first.last+team@example.com_aorta"}, "img:1", log)
        self.assertEqual(name, "first.last_team_example.com_aorta")
        log.info.assert_called_once()
        ContainerOrchestrator.get_container_name({"name": "already_valid"}, "img:1", log)
        log.info.assert_called_once()

    def test_default_name_uses_the_user_and_image(self):
        with patch("cvs.core.orchestrators.container.getpass.getuser", return_value="first.last+team@example.com"):
            name = ContainerOrchestrator.get_container_name({}, "rocm/pytorch:v1")
        self.assertEqual(name, "first.last_team_example.com_rocm_pytorch_v1")

    def test_leading_character_is_alphanumeric(self):
        self.assertEqual(ContainerOrchestrator.valid_container_name("-x"), "cvs_-x")
        self.assertEqual(ContainerOrchestrator.valid_container_name("ok-name.1"), "ok-name.1")
        self.assertEqual(ContainerOrchestrator.valid_container_name("x"), "cvs_x")


if __name__ == "__main__":
    unittest.main()
