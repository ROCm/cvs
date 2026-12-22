import os
import tempfile
import unittest

from cvs.k8s.apply import INTERRUPTED, ApplyError, apply_run, load_job

GOLDEN = os.path.join(os.path.dirname(__file__), "data", "health_2node.yaml")
JOB = "cvs-rvs-cvs-7f3a0b1c"


def _job(state=None, failed=None, message=""):
    status = {}
    if state:
        status["conditions"] = [{"type": state, "status": "True", "message": message}]
    if failed:
        status["failedIndexes"] = failed
    return {"status": status}


def _pod(index, phase="Running", code=None, message=None, waiting=None, unscheduled=None):
    cvs = {"name": "cvs", "state": {}}
    if code is not None:
        cvs["state"]["terminated"] = {"exitCode": code, **({"message": message} if message else {})}
    if waiting:
        cvs["state"]["waiting"] = {"reason": waiting, "message": "pull failed"}
    status = {"phase": phase, "containerStatuses": [cvs]}
    if unscheduled:
        status["conditions"] = [{"type": "PodScheduled", "status": "False", "message": unscheduled}]
    labels = {"batch.kubernetes.io/job-completion-index": str(index)}
    return {"metadata": {"name": f"{JOB}-{index}-abcde", "labels": labels}, "status": status}


class FakeKubectl:
    def __init__(self, polls):
        self.polls = list(polls)
        self.commands, self.current = [], None

    def run(self, args, stdin=None):
        self.commands.append(args[0])
        return ""

    def get(self, kind, name=None, namespace=None, selector=None):
        if kind == "job":
            self.current = self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]
            return self.current[0]
        self.selector = selector
        return self.current[1]


def _apply(kubectl, keep=False, sleep=None):
    lines, sleeps = [], []
    code = apply_run(kubectl, GOLDEN, keep=keep, say=lines.append, sleep=sleep or sleeps.append)
    return code, lines, sleeps


class TestApply(unittest.TestCase):
    def test_complete_run_returns_leader_code_and_deletes(self):
        kubectl = FakeKubectl(
            [(_job(), [_pod(0), _pod(1)]), (_job("Complete"), [_pod(0, "Succeeded", 0), _pod(1, "Succeeded", 0)])]
        )
        code, lines, sleeps = _apply(kubectl)
        self.assertEqual((code, sleeps, kubectl.commands), (0, [5], ["apply", "delete"]))
        self.assertEqual(kubectl.selector, f"job-name={JOB}")
        self.assertIn("Job Complete:  (failed indexes: none; leader exited 0)", lines)
        self.assertEqual(lines[-1], f"Collect the results: cvs k8s-job collect-results {GOLDEN}")

    def test_failed_leader_exit_code_and_keep(self):
        kubectl = FakeKubectl([(_job("Failed", "0", "BackoffLimitExceeded"), [_pod(0, "Failed", 1), _pod(1)])])
        code, lines, _ = _apply(kubectl, keep=True)
        self.assertEqual((code, kubectl.commands), (1, ["apply"]))
        self.assertIn("Job Failed: BackoffLimitExceeded (failed indexes: 0; leader exited 1)", lines)

    def test_problems_surfaced_once(self):
        pending = [
            _pod(0, "Pending", unscheduled="0/4 nodes: insufficient amd.com/gpu"),
            _pod(1, waiting="ImagePullBackOff"),
        ]
        clash = [_pod(0, "Failed", 1, message="port 8470 on node gpu-b is held by another process"), _pod(1)]
        kubectl = FakeKubectl([(_job(), pending), (_job(), pending), (_job("Failed", "0"), clash)])
        _, lines, _ = _apply(kubectl)
        self.assertEqual(lines.count(f"{JOB}-0-abcde: not scheduled: 0/4 nodes: insufficient amd.com/gpu"), 1)
        self.assertIn(f"{JOB}-1-abcde: cvs: ImagePullBackOff: pull failed", lines)
        self.assertIn(f"{JOB}-0-abcde: cvs exited 1: port 8470 on node gpu-b is held by another process", lines)

    def test_ctrl_c_leaves_the_run(self):
        def interrupt(_):
            raise KeyboardInterrupt

        code, lines, _ = _apply(FakeKubectl([(_job(), [_pod(0)])]), sleep=interrupt)
        self.assertEqual(code, INTERRUPTED)
        self.assertIn(f"kubectl delete -f {GOLDEN}", lines[-1])

    def test_leader_missing(self):
        with self.assertRaisesRegex(ApplyError, "leader pod"):
            _apply(FakeKubectl([(_job("Complete"), [_pod(1, "Succeeded", 0)])]))


class TestLoadJob(unittest.TestCase):
    def test_only_a_generated_manifest(self):
        self.assertEqual(load_job(GOLDEN)["metadata"]["name"], JOB)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            handle.write("apiVersion: batch/v1\nkind: Job\nmetadata: {name: other}\n")
        self.addCleanup(os.remove, handle.name)
        with self.assertRaisesRegex(ApplyError, "not a manifest from cvs k8s-job generate"):
            load_job(handle.name)
        with self.assertRaisesRegex(ApplyError, "No such file"):
            load_job(handle.name + ".missing")


if __name__ == "__main__":
    unittest.main()
