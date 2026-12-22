import json
import os
import tempfile
import unittest

from cvs.k8s.apply import INTERRUPTED, ApplyError, load_job
from cvs.k8s.collect import collect_results, collector_pod
from cvs.k8s.kubectl import KubectlError

GOLDEN = os.path.join(os.path.dirname(__file__), "data", "health_2node.yaml")
POD = "cvs-rvs-cvs-7f3a0b1c-collect"
SOURCE = "/cvs/workspace/cvs_runs/7f3a0b1c"


class FakeKubectl:
    def __init__(self, fail=None, error=None):
        self.fail, self.error, self.calls = fail, error, []

    def run(self, args, stdin=None, request_timeout="30s"):
        self.calls.append((args, request_timeout))
        if args[0] == "create":
            self.created = json.loads(stdin)
        if args[0] == self.fail:
            raise self.error
        return ""

    def verbs(self):
        return [args[0] for args, _ in self.calls]


class TestCollect(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = os.path.join(tmp.name, "results")

    def test_pod_mounts_the_workspace_read_only_on_the_run_nodes(self):
        spec = collector_pod(load_job(GOLDEN))["spec"]
        self.assertEqual(
            spec["containers"][0]["volumeMounts"],
            [{"name": "workspace", "mountPath": "/cvs/workspace", "readOnly": True}],
        )
        self.assertEqual([v["name"] for v in spec["volumes"]], ["workspace"])
        self.assertEqual(spec["nodeSelector"], {"example.com/role": "gpu"})
        self.assertNotIn("limits", spec["containers"][0]["resources"])
        self.assertNotIn("hostNetwork", spec)

    def test_copies_the_run_directory_and_deletes_the_pod(self):
        kubectl, lines = FakeKubectl(), []
        self.assertEqual(collect_results(kubectl, GOLDEN, self.directory, say=lines.append), 0)
        self.assertEqual(kubectl.verbs(), ["create", "wait", "cp", "delete"])
        self.assertEqual(kubectl.created["metadata"]["name"], POD)
        cp, timeout = kubectl.calls[2]
        self.assertEqual((cp[-2:], timeout), ([f"{POD}:{SOURCE}", self.directory], None))
        self.assertEqual(lines, [f"Copied {SOURCE} to {self.directory}/"])

    def test_failures_still_delete_the_pod(self):
        kubectl = FakeKubectl("cp", KubectlError(["cp"], "No such file or directory"))
        with self.assertRaisesRegex(KubectlError, "No such file"):
            collect_results(kubectl, GOLDEN, self.directory)
        self.assertEqual(kubectl.verbs()[-1], "delete")
        kubectl = FakeKubectl("wait", KeyboardInterrupt())
        self.assertEqual(collect_results(kubectl, GOLDEN, self.directory, say=lambda _: None), INTERRUPTED)
        self.assertEqual(kubectl.verbs(), ["create", "wait", "delete"])

    def test_existing_directory_refused(self):
        os.mkdir(self.directory)
        with self.assertRaisesRegex(ApplyError, "already exists"):
            collect_results(FakeKubectl(), GOLDEN, self.directory)


if __name__ == "__main__":
    unittest.main()
