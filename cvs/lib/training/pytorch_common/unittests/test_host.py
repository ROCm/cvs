import base64
import gzip
import shlex
import subprocess  # nosec B404 # runs the generated shell commands in a temp dir
import tempfile
import unittest
from pathlib import Path

from cvs.lib import verify_lib
from cvs.lib.training.pytorch_common import host, stop_run


class FakeOrchestrator:
    def __init__(self, response=None, hosts=("node0",)):
        self.hosts = list(hosts)
        self.response = response or {"node0": {"exit_code": 0, "output": ""}}
        self.commands = []
        self.all = self

    def exec(self, command, **kwargs):
        self.commands.append((command, kwargs))
        return self.response


class TestOutputs(unittest.TestCase):
    def test_output_text_reads_output_stdout_or_a_bare_string(self):
        self.assertEqual(host.output_text({"output": "a"}), "a")
        self.assertEqual(host.output_text({"stdout": "b"}), "b")
        self.assertEqual(host.output_text("c"), "c")
        self.assertEqual(host.output_text(None), "")

    def test_marker_payload_returns_the_first_matching_line(self):
        self.assertEqual(host.marker_payload("x\nMARK {1}\nMARK {2}", "MARK "), "{1}")
        self.assertIsNone(host.marker_payload("x", "MARK "))

    def test_normalized_hardware_name_drops_punctuation_and_case(self):
        self.assertEqual(host.normalized_hardware_name("AMD Instinct mi325x"), "AMDINSTINCTMI325X")

    def test_exit_status_round_trip(self):
        command = host.reporting_exit_status("torchrun x")
        self.assertEqual(command, f"( torchrun x ); echo {host.EXIT_STATUS}$?")
        parsed = host.with_exit_status(f"log line\n{host.EXIT_STATUS}3\n")
        self.assertEqual(parsed, {"output": "log line\n\n", "exit_code": 3})
        self.assertIsNone(host.with_exit_status("killed")["exit_code"])


class TestRequireSuccess(unittest.TestCase):
    def test_every_host_must_report_exit_zero(self):
        host.require_success({"a": {"exit_code": 0}, "b": {"exit_code": 0}}, ["a", "b"], "run")

    def test_a_missing_host_fails(self):
        with self.assertRaisesRegex(RuntimeError, r"missing=\['b'\]"):
            host.require_success({"a": {"exit_code": 0}}, ["a", "b"], "run")

    def test_bare_strings_and_missing_exit_codes_fail(self):
        for reply in ("ok", {"output": "ok"}, {"exit_code": 1, "output": "boom"}):
            with self.subTest(reply=reply), self.assertRaisesRegex(RuntimeError, "run failed"):
                host.require_success({"a": reply}, ["a"], "run")

    def test_no_result_fails(self):
        with self.assertRaisesRegex(RuntimeError, "returned no host results"):
            host.require_success({}, ["a"], "run")


class TestCommands(unittest.TestCase):
    def test_write_file_command_round_trips_the_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "x.py"
            source.write_text("print('hi')\n")
            command = host.write_file_command(source, "/tmp/a b.py")  # nosec B108 # target path string only
        parts = shlex.split(command)
        self.assertEqual(parts[-1], "/tmp/a b.py")  # nosec B108 # target path string only
        self.assertEqual(gzip.decompress(base64.b64decode(parts[2])).decode(), "print('hi')\n")

    def test_claimed_dir_is_removed_only_with_its_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/stage dir"
            subprocess.run(["sh", "-c", host.claim_dir_command(path, "tok-a")], check=True)  # nosec B603 B607 # fixed shell built from test strings
            self.assertEqual(Path(path, ".owner").read_text(), "tok-a")
            refused = subprocess.run(["sh", "-c", host.claim_dir_command(path, "tok-b")], capture_output=True)  # nosec B603 B607 # fixed shell built from test strings
            self.assertNotEqual(refused.returncode, 0)
            subprocess.run(["sh", "-c", host.remove_owned_dir_command(path, "tok-b")], check=True)  # nosec B603 B607 # fixed shell built from test strings
            self.assertTrue(Path(path).is_dir())
            subprocess.run(["sh", "-c", host.remove_owned_dir_command(path, "tok-a")], check=True)  # nosec B603 B607 # fixed shell built from test strings
            self.assertFalse(Path(path).exists())

    def test_stop_run_command_ships_the_stopper_source(self):
        command = host.stop_run_command("CVS_RUN", "run-1")
        source = Path(stop_run.__file__).read_text()
        self.assertEqual(command, f"python3 -c {shlex.quote(source)} CVS_RUN run-1")

    def test_rdma_device_names_strips_ports_and_exact_match(self):
        self.assertEqual(host.rdma_device_names("=mlx5_0:1,mlx5_1", "X"), ["mlx5_0", "mlx5_1"])

    def test_rdma_device_names_rejects_empty_exclusion_and_invalid_lists(self):
        for hca in ("", None, "^mlx5_0", "rdma0;rm -rf /"):
            with self.subTest(hca=hca), self.assertRaises(RuntimeError):
                host.rdma_device_names(hca, "X")

    def test_host_verbs_command_swaps_the_library_only_when_one_is_mounted(self):
        plain = host.host_verbs_command(["rdma0"])
        swapped = host.host_verbs_command(["rdma0", "rdma1"], "/opt/cvs-host/libibverbs.so.1")
        self.assertIn("CVS_RDMA_DEVICES=rdma0 CVS_HOST_LIBIBVERBS=''", plain)
        self.assertNotIn("os.replace", plain)
        self.assertIn("CVS_RDMA_DEVICES=rdma0,rdma1 CVS_HOST_LIBIBVERBS=/opt/cvs-host/libibverbs.so.1", swapped)
        self.assertIn("os.replace", swapped)


class TestImageIds(unittest.TestCase):
    def test_reads_the_image_id_for_every_host(self):
        orch = FakeOrchestrator(
            {
                "node0": {"exit_code": 0, "output": "sha256:aaa\n"},
                "node1": {"exit_code": 0, "output": "noise\nsha256:bbb\n"},
            }
        )
        orch.sudo_prefix = lambda: "sudo -n "
        self.assertEqual(host.image_ids(orch, "cvs/img:1"), {"node0": "sha256:aaa", "node1": "sha256:bbb"})
        self.assertEqual(orch.commands[-1][0], "sudo -n docker image inspect --format '{{.Id}}' cvs/img:1")

    def test_a_host_that_cannot_report_an_image_id_gets_an_empty_one(self):
        for reply in ({"exit_code": 1, "output": "No such image"}, "sha256:aaa\n", {"output": "sha256:aaa\n"}):
            orch = FakeOrchestrator({"node0": reply})
            orch.sudo_prefix = lambda: ""
            with self.subTest(reply=reply):
                self.assertEqual(host.image_ids(orch, "cvs/img:1"), {"node0": ""})


class TestBoundedHostHandle(unittest.TestCase):
    def test_dmesg_fragment_matches_the_shared_scan_command(self):
        self.assertIn(host.DMESG_SCAN, verify_lib._DMESG_ISO_CMD)

    def test_forces_noninteractive_sudo(self):
        orch = FakeOrchestrator({"node0": {"exit_code": 0, "output": "clean"}})
        output = host.BoundedHostHandle(orch, orch.hosts).exec("sudo dmesg --time-format iso -x", print_console=False)
        self.assertEqual(output, {"node0": "clean"})
        command, kwargs = orch.commands[-1]
        self.assertIn("sudo -n dmesg", command)
        self.assertIn("IPVS: .*no destination available", command)
        # Scheduler-managed runs execute host commands via /bin/sh (dash), which has no
        # `set -o pipefail`: the pipeline must be wrapped in an explicit bash.
        self.assertTrue(command.startswith("bash -c "), command)
        self.assertEqual(kwargs, {"timeout": 60, "detailed": True, "print_console": False})

    def test_other_commands_get_noninteractive_sudo(self):
        orch = FakeOrchestrator()
        host.BoundedHostHandle(orch, orch.hosts).exec("echo x | sudo tee /dev/kmsg")
        self.assertEqual(orch.commands[-1][0], "echo x | sudo -n tee /dev/kmsg")

    def test_rejects_remote_failure_and_missing_hosts(self):
        orch = FakeOrchestrator({"node0": {"exit_code": 1, "output": "denied"}})
        with self.assertRaisesRegex(RuntimeError, "denied"):
            host.BoundedHostHandle(orch, orch.hosts).exec("sudo dmesg")
        orch = FakeOrchestrator({"node0": {"exit_code": 0, "output": ""}}, hosts=("node0", "node1"))
        with self.assertRaisesRegex(RuntimeError, "node1"):
            host.BoundedHostHandle(orch, orch.hosts).exec("sudo dmesg")


if __name__ == "__main__":
    unittest.main()
