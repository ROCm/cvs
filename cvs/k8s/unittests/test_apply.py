import os
import tempfile
import unittest

from cvs.k8s.apply import INTERRUPTED, ApplyError, apply_run, load_manifest, outcome
from cvs.k8s.discovery import DiscoveryError
from cvs.k8s.kubectl import KubectlError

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
    def __init__(self, polls, refused=None, gone=False):
        self.polls, self.refused, self.gone = list(polls), refused, gone
        self.commands, self.current = [], None

    def dry_run_create(self, obj):
        if self.refused:
            raise KubectlError(["create"], self.refused)

    def run(self, args, stdin=None):
        self.commands.append(args[0])
        return ""

    def get(self, kind, name=None, namespace=None, selector=None, **_):
        if kind == "job":
            if self.gone:
                raise KubectlError(["get"], 'Error from server (NotFound): jobs "x" not found')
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
        self.assertEqual(kubectl.selector, "cvs.amd.com/run=7f3a0b1c")
        self.assertIn("Job Complete: the tests ran and every pod exited normally", lines)
        self.assertIn("Results: cvs_runs/7f3a0b1c/ on NFS nfs.example.com:/export/shared", lines)

    def test_failed_leader_exit_code_and_keep(self):
        kubectl = FakeKubectl([(_job("Failed", "0"), [_pod(0, "Failed", 1), _pod(1, "Succeeded", 0)])])
        code, lines, _ = _apply(kubectl, keep=True)
        self.assertEqual((code, kubectl.commands), (1, ["apply"]))
        self.assertIn("Job Failed: the leader exited 1; the workers exited normally", lines)
        self.assertIn("Failed indexes: 0", lines)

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

    def test_refused_dry_run_applies_nothing(self):
        kubectl = FakeKubectl([(_job(), [])], refused="Error from server (Forbidden): denied")
        with self.assertRaisesRegex(DiscoveryError, "denied"):
            _apply(kubectl)
        self.assertEqual(kubectl.commands, [])

    def test_ctrl_c_leaves_the_run_and_prints_delete_commands(self):
        def interrupt(_):
            raise KeyboardInterrupt

        code, lines, _ = _apply(FakeKubectl([(_job(), [_pod(0)])]), sleep=interrupt)
        self.assertEqual(code, INTERRUPTED)
        self.assertIn(f"  kubectl delete -f {GOLDEN}", lines)
        self.assertIn("  kubectl delete job,service,configmap,networkpolicy -n cvs -l cvs.amd.com/run=7f3a0b1c", lines)

    def test_job_gone_or_leader_missing(self):
        with self.assertRaisesRegex(ApplyError, "is gone"):
            _apply(FakeKubectl([(_job(), [])], gone=True))
        with self.assertRaisesRegex(ApplyError, "leader pod"):
            _apply(FakeKubectl([(_job("Complete"), [_pod(1, "Succeeded", 0)])]))


class TestOutcome(unittest.TestCase):
    def test_each_job_outcome(self):
        cases = [
            (("Complete", None, 0), "Job Complete"),
            (("Failed", "1,3", 0), "worker indexes 1,3 died after testing started; the leader went on"),
            (("Failed", "0", 1), "the leader exited 1; the workers exited normally"),
            (("Failed", "0,2", 1), "the leader exited 1, and worker indexes 2 failed with it"),
        ]
        for args, text in cases:
            with self.subTest(args=args):
                self.assertIn(text, outcome(*args))
        self.assertEqual(outcome("Failed", None, 1, "DeadlineExceeded"), "Job Failed: DeadlineExceeded")


class TestLoadManifest(unittest.TestCase):
    def test_rejects_other_yaml(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            handle.write("apiVersion: batch/v1\nkind: Job\nmetadata: {name: other}\n")
        self.addCleanup(os.remove, handle.name)
        with self.assertRaisesRegex(ApplyError, "not a manifest from cvs k8s-job generate"):
            load_manifest(handle.name)
        with self.assertRaisesRegex(ApplyError, "No such file"):
            load_manifest(handle.name + ".missing")
        self.assertEqual(load_manifest(GOLDEN)[1]["metadata"]["name"], JOB)


if __name__ == "__main__":
    unittest.main()
