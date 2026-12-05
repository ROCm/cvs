"""Unit tests for the Primus process sweep shared by the Node Smoke tiers."""

import os
import re
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.primus_cleanup import build_primus_cleanup_command, cleanup_primus_processes

PRIMUS = "/home/testuser/INSTALL/Primus"

# Command lines observed on the nodes for Tier 1/2 (node_smoke) and Tier 3 (preflight).
LAUNCHED_BY_NODE_SMOKE_TIERS = (
    f"bash -c cd {PRIMUS} && export NNODES=2 && {PRIMUS}/runner/primus-cli direct -- preflight --host --gpu --network",
    f"bash {PRIMUS}/runner/primus-cli-direct.sh -- preflight --host --gpu --network --dump-path /d",
    "/venv/bin/python /venv/bin/torchrun --nproc_per_node 8 --nnodes 2 --node_rank 0 --master_addr n0 "
    "--master_port 1234 --local-ranks-filter 0 primus/cli/main.py preflight --host --gpu --network",
    "/venv/bin/python -u primus/cli/main.py preflight --host --gpu --network --dump-path /d",
    f"bash {PRIMUS}/runner/primus-cli-direct.sh --single -- node_smoke --dump-path /d --expected-gpus 8",
    "python3 primus/cli/main.py node_smoke --dump-path /d --expected-gpus 8",
    "/venv/bin/python3 -m primus.tools.preflight.node_smoke _per_gpu 2 --gemm-tflops-min 600.0",
)

UNRELATED = (
    f"bash {PRIMUS}/runner/primus-cli-direct.sh -- train pretrain --config x.yaml",
    "/venv/bin/python -u primus/cli/main.py train pretrain --config x.yaml",
    "/venv/bin/python /venv/bin/torchrun --nproc_per_node 8 --master_port 29500 train.py",
    "python /opt/other/app.py preflight",
    "/venv/bin/python3 -m primus.tools.other_tool --flag",
    "ssh -o BatchMode=yes node0 hostname",
)


def _patterns():
    return re.findall(r"pkill -9 -f '([^']+)'", build_primus_cleanup_command())


class TestBuildPrimusCleanupCommand(unittest.TestCase):
    def test_one_kill_per_pattern_and_never_fails(self):
        cmd = build_primus_cleanup_command()
        self.assertEqual(len(_patterns()), 3)
        self.assertTrue(cmd.endswith("; sleep 2; true"))

    def test_matches_every_process_the_node_smoke_tiers_start(self):
        for line in LAUNCHED_BY_NODE_SMOKE_TIERS:
            self.assertTrue(any(re.search(p, line) for p in _patterns()), line)

    def test_leaves_unrelated_processes_alone(self):
        for line in UNRELATED:
            self.assertFalse(any(re.search(p, line) for p in _patterns()), line)

    def test_does_not_match_its_own_shell(self):
        cmd = build_primus_cleanup_command()
        self.assertFalse(any(re.search(p, cmd) for p in _patterns()))


class TestCleanupPrimusProcesses(unittest.TestCase):
    def test_runs_sweep_on_every_host_with_a_bounded_timeout(self):
        handle = MagicMock()
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        handle.exec.assert_called_once_with(build_primus_cleanup_command(), timeout=60)
        warn.assert_not_called()

    def test_failure_is_reported_not_raised(self):
        handle = MagicMock()
        handle.exec.side_effect = RuntimeError("ssh down")
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        warn.assert_called_once()
        self.assertIn("ssh down", warn.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
