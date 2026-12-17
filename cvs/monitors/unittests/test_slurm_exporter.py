import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

_SCRIPT = Path(__file__).resolve().parents[1] / "metrics_exp" / "scripts" / "slurm_exporter.py"
_spec = importlib.util.spec_from_file_location("slurm_exporter", _SCRIPT)
slurm_exporter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(slurm_exporter)


def _sacct_line(job_id, end, state="COMPLETED"):
    return f"{job_id}|train|alice|{state}|00:01:00|0:0|{end}"


class TestCollectRecentJobs(unittest.TestCase):
    def test_cap_keeps_the_jobs_that_ended_last(self):
        # sacct lists jobs by job ID; job 1 ran longest and ended after all the others.
        lines = [_sacct_line(1, 1767398399)]
        lines += [_sacct_line(i, 1767312000 + 60 * i) for i in range(2, 252)]
        lines += [_sacct_line(252, "Unknown", state="SUSPENDED")]
        with patch.object(slurm_exporter, "_run", return_value="\n".join(lines)) as run:
            job_ids = {row["job_id"] for row in slurm_exporter.collect_recent_jobs()}

        cmd = run.call_args.args[0]
        self.assertIn("SLURM_TIME_FORMAT=%s", cmd)
        self.assertIn("--format=JobID,JobName,User,State,Elapsed,ExitCode,End", cmd)
        self.assertEqual(job_ids, {"1"} | {str(i) for i in range(53, 252)})


if __name__ == "__main__":
    unittest.main()
