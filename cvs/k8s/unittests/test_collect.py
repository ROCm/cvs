import json
import os
import tempfile
import unittest

import yaml

from cvs.k8s.apply import INTERRUPTED, ApplyError, load_manifest
from cvs.k8s.collect import COLLECT_LABEL, DEADLINE_SECONDS, collect_results, collector_pod, write_collector
from cvs.k8s.kubectl import KubectlError

GOLDEN = os.path.join(os.path.dirname(__file__), "data", "health_2node.yaml")
POD = "cvs-rvs-cvs-7f3a0b1c-collect"
SOURCE = "/cvs/workspace/cvs_runs/7f3a0b1c"


class FakeKubectl:
    def __init__(self, phases=("Running",), refuse=()):
        self.phases, self.refuse, self.calls = list(phases), refuse, []

    def run(self, args, stdin=None, request_timeout="30s"):
        self.calls.append((args[0], request_timeout))
        if args[0] == "create":
            self.created = json.loads(stdin)
        if args[0] == "cp":
            self.cp = args
        if args[0] in self.refuse:
            raise KubectlError(args, "command terminated with exit code 1")
        return ""

    def get(self, kind, name=None, namespace=None, **_):
        phase = self.phases.pop(0) if len(self.phases) > 1 else self.phases[0]
        if isinstance(phase, BaseException):
            raise phase
        return {"metadata": {"name": name}, "status": {"phase": phase}}

    def verbs(self):
        return [verb for verb, _ in self.calls]


class TestCollectorPod(unittest.TestCase):
    def test_pod_mounts_the_workspace_read_only_on_the_run_nodes(self):
        _, job = load_manifest(GOLDEN)
        pod = collector_pod(job)
        spec, container = pod["spec"], pod["spec"]["containers"][0]
        self.assertEqual(pod["metadata"], {"name": POD, "namespace": "cvs", "labels": {COLLECT_LABEL: "7f3a0b1c"}})
        self.assertEqual(container["image"], "registry.example.com/cvs:0.4.0")
        self.assertEqual(
            container["volumeMounts"], [{"name": "workspace", "mountPath": "/cvs/workspace", "readOnly": True}]
        )
        self.assertEqual(
            spec["volumes"], [{"name": "workspace", "nfs": {"server": "nfs.example.com", "path": "/export/shared"}}]
        )
        self.assertNotIn("limits", container["resources"])
        self.assertEqual(spec["nodeSelector"], {"example.com/role": "gpu"})
        self.assertEqual(spec["tolerations"][0]["key"], "amd.com/gpu")
        self.assertEqual(spec["imagePullSecrets"], [{"name": "regcred"}])
        self.assertEqual(spec["activeDeadlineSeconds"], DEADLINE_SECONDS)
        self.assertNotIn("hostNetwork", spec)
        self.assertNotIn("securityContext", container)

    def test_subpath_is_kept(self):
        _, job = load_manifest(GOLDEN)
        job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"][1]["subPath"] = "e24"
        self.assertEqual(collector_pod(job)["spec"]["containers"][0]["volumeMounts"][0]["subPath"], "e24")
        self.assertNotIn("subPath", job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"][0])


class TestCollectResults(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.target = os.path.join(self.tmp.name, "out")
        self.lines, self.sleeps = [], []

    def _collect(self, kubectl, target=None):
        return collect_results(kubectl, GOLDEN, target or self.target, say=self.lines.append, sleep=self.sleeps.append)

    def test_copies_then_deletes_the_pod(self):
        kubectl = FakeKubectl(["Pending", "Running"])
        self.assertEqual(self._collect(kubectl), 0)
        self.assertEqual(kubectl.verbs(), ["create", "exec", "cp", "delete"])
        self.assertEqual(kubectl.cp, ["cp", "-n", "cvs", "-c", "collect", f"{POD}:{SOURCE}", self.target])
        self.assertEqual(kubectl.calls[2], ("cp", None))
        self.assertEqual(self.sleeps, [2])
        self.assertIn(f"Copied cvs_runs/7f3a0b1c/ on NFS nfs.example.com:/export/shared to {self.target}/", self.lines)

    def test_existing_directory_is_refused_before_any_pod(self):
        kubectl = FakeKubectl()
        with self.assertRaisesRegex(ApplyError, "already exists"):
            self._collect(kubectl, self.tmp.name)
        self.assertEqual(kubectl.calls, [])

    def test_missing_run_directory_still_deletes_the_pod(self):
        kubectl = FakeKubectl(refuse=("exec",))
        with self.assertRaisesRegex(ApplyError, "there is no cvs_runs/7f3a0b1c/ on NFS"):
            self._collect(kubectl)
        self.assertEqual(kubectl.verbs(), ["create", "exec", "delete"])

    def test_pod_that_never_runs(self):
        kubectl = FakeKubectl(["Pending"])
        with self.assertRaisesRegex(ApplyError, "not running after 300 s"):
            self._collect(kubectl)
        self.assertEqual((len(self.sleeps), kubectl.verbs()), (150, ["create", "delete"]))
        with self.assertRaisesRegex(ApplyError, r"ended \(Failed\)"):
            self._collect(FakeKubectl(["Failed"]))

    def test_ctrl_c_deletes_the_pod(self):
        kubectl = FakeKubectl([KeyboardInterrupt()])
        self.assertEqual(self._collect(kubectl), INTERRUPTED)
        self.assertEqual(kubectl.verbs(), ["create", "delete"])


class TestWriteCollector(unittest.TestCase):
    def test_writes_the_pod_and_the_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, lines = os.path.join(tmp, "collect.yaml"), []
            write_collector(GOLDEN, output, say=lines.append)
            with open(output) as handle:
                self.assertEqual(yaml.safe_load(handle)["metadata"]["name"], POD)
            with self.assertRaisesRegex(ApplyError, "No such file"):
                write_collector(GOLDEN, os.path.join(tmp, "no", "x.yaml"))
        self.assertIn(f"Copy:      kubectl cp -n cvs -c collect {POD}:{SOURCE} 7f3a0b1c", lines)


if __name__ == "__main__":
    unittest.main()
