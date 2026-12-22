import unittest

from cvs.k8s.discovery import DiscoveryError, check_run, discover
from cvs.k8s.facts import GPUS_PER_NODE, NIC_RESOURCE, QUEUE, TOLERATIONS, ClusterFacts
from cvs.k8s.kubectl import KubectlError
from cvs.k8s.spec import RunSpec
from cvs.k8s.suites import Suite

GPU_TAINT = {"key": "amd.com/gpu", "value": "present", "effect": "NoSchedule"}
TOLERATION = {"key": "amd.com/gpu", "operator": "Equal", "value": "present", "effect": "NoSchedule"}
PREFLIGHT = Suite("preflight_checks", True, True)
QUEUES = "localqueues.kueue.x-k8s.io"


def _node(name, gpus=8, taints=(), extra=None):
    allocatable = {"cpu": "128", "amd.com/gpu": str(gpus)} if gpus else {"cpu": "16"}
    allocatable.update(extra if extra is not None else ({"rdma/rdma_ionic": "8"} if gpus else {}))
    return {
        "metadata": {"name": name, "labels": {"role": "gpu" if gpus else "cpu"}},
        "spec": {"taints": list(taints)},
        "status": {"allocatable": allocatable},
    }


class FakeKubectl:
    def __init__(self, objects=None, errors=None, version=(1, 33)):
        self.objects = {
            "nodes": [_node("gpu-a", taints=[GPU_TAINT]), _node("gpu-b", taints=[GPU_TAINT]), _node("cpu-a", gpus=0)],
            ("namespace", "cvs"): {"metadata": {"labels": {"pod-security.kubernetes.io/enforce": "privileged"}}},
        }
        self.objects.update(objects or {})
        self.errors = errors or {}
        self.version = version
        self.dry_run = None

    def _raise(self, key):
        if key in self.errors:
            raise KubectlError(["get", str(key)], self.errors[key])

    def server_version(self):
        self._raise("version")
        return self.version

    def get(self, kind, name=None, namespace=None, all_namespaces=False, field_selector=None):
        key = (kind, name) if name else kind
        self._raise(key)
        return self.objects.get(key, [])

    def dry_run_create(self, objects):
        self._raise("dry-run")
        self.dry_run = objects


def _spec(**overrides):
    args = dict(suite=PREFLIGHT, config={}, nodes=2, image="r/cvs:0.4.0", namespace="cvs", workspace="pvc=shared")
    args.update(overrides)
    return RunSpec(**args)


def _discover(kubectl=None, spec=None, facts=None):
    spec, facts = spec or _spec(), facts or ClusterFacts()
    warnings = discover(kubectl or FakeKubectl(), spec, facts)
    return spec, facts, warnings


class TestInference(unittest.TestCase):
    def test_infers_from_gpu_nodes_with_sources(self):
        transient = {"key": "node.kubernetes.io/unreachable", "effect": "NoExecute"}
        nodes = [_node("gpu-a", taints=[GPU_TAINT, transient]), _node("gpu-b", taints=[GPU_TAINT]), _node("cpu-a", 0)]
        kubectl = FakeKubectl({"nodes": nodes, QUEUES: [{"metadata": {"name": "team-a"}}]})
        spec, facts, warnings = _discover(kubectl)
        self.assertEqual(spec.tolerations, [TOLERATION])
        self.assertEqual(facts.source(TOLERATIONS), "taints shared by the 2 selected nodes")
        self.assertEqual((facts.value(GPUS_PER_NODE), facts.value(NIC_RESOURCE)), (8, "rdma/rdma_ionic"))
        self.assertEqual((facts.value(QUEUE), facts.source(QUEUE)), ("team-a", "the namespace's only LocalQueue"))
        self.assertEqual(warnings, [])

    def test_flags_win(self):
        facts = ClusterFacts()
        facts.set(NIC_RESOURCE, "amd.com/nic", "--nic-resource")
        facts.set(QUEUE, "mine", "--queue")
        kubectl = FakeKubectl(errors={QUEUES: "Forbidden"})
        spec, facts, _ = _discover(kubectl, _spec(tolerations=[{"key": "x", "operator": "Exists"}]), facts)
        self.assertEqual(spec.tolerations, [{"key": "x", "operator": "Exists"}])
        self.assertEqual((facts.value(NIC_RESOURCE), facts.value(QUEUE)), ("amd.com/nic", "mine"))

    def test_no_kueue(self):
        _, facts, _ = _discover(FakeKubectl(errors={QUEUES: "the server doesn't have a resource type"}))
        self.assertIsNone(facts.value(QUEUE))

    def test_too_few_nodes_with_free_gpus_warns(self):
        busy = {"spec": {"nodeName": "gpu-a", "containers": [{"resources": {"limits": {"amd.com/gpu": "1"}}}]}}
        _, _, warnings = _discover(FakeKubectl({"pods": [busy]}))
        self.assertEqual(warnings, ["only 1 selected nodes can take a pod now; the run needs 2, so some pods wait"])
        _, _, warnings = _discover(FakeKubectl(errors={"pods": "Forbidden"}))
        self.assertEqual(warnings, ["cannot check free GPUs: Forbidden"])


class TestStops(unittest.TestCase):
    def _stop(self, pattern, kubectl, spec=None):
        with self.assertRaisesRegex(DiscoveryError, pattern):
            _discover(kubectl, spec)

    def test_unreachable_or_old_api_server(self):
        self._stop("dial tcp", FakeKubectl(errors={"version": "dial tcp"}))
        self._stop("1.32; CVS needs 1.33", FakeKubectl(version=(1, 32)))

    def test_namespace_must_admit_privileged_pods(self):
        baseline = {"metadata": {"labels": {"pod-security.kubernetes.io/enforce": "baseline"}}}
        self._stop("enforce=baseline.*enforce=privileged", FakeKubectl({("namespace", "cvs"): baseline}))

    def test_forbidden_nodes_name_the_flags_unless_given(self):
        kubectl = FakeKubectl(errors={"nodes": "Forbidden"})
        self._stop("pass --toleration and --nic-resource instead", kubectl)
        facts = ClusterFacts()
        facts.set(NIC_RESOURCE, "amd.com/nic", "--nic-resource")
        _discover(kubectl, _spec(tolerations=[TOLERATION]), facts)

    def test_ambiguous_reads_name_the_flag(self):
        two_nics = [_node("gpu-a", extra={"rdma/a": "1", "amd.com/nic": "8"})]
        self._stop("several NIC resources .*--nic-resource", FakeKubectl({"nodes": two_nics}))
        mixed = [_node("gpu-a"), _node("gpu-b", gpus=4)]
        self._stop(r"found \[4, 8\]; use --node-selector", FakeKubectl({"nodes": mixed}))
        self._stop(r"found \[\]", FakeKubectl(), _spec(node_selector={"role": "cpu"}))
        queues = [{"metadata": {"name": "b"}}, {"metadata": {"name": "a"}}]
        self._stop(r"several Kueue LocalQueues \(a, b\); pass --queue", FakeKubectl({QUEUES: queues}))


class TestCheckRun(unittest.TestCase):
    JOB = {
        "kind": "Job",
        "metadata": {"name": "cvs-x", "namespace": "cvs"},
        "spec": {"template": {"metadata": {"labels": {"a": "b"}}, "spec": {"containers": []}}},
    }

    def _claim(self, *modes):
        return {("persistentvolumeclaim", "shared"): {"spec": {"accessModes": list(modes)}}}

    def test_objects_and_the_template_as_a_pod_are_dry_run(self):
        kubectl = FakeKubectl(self._claim("ReadWriteMany"))
        check_run(kubectl, _spec(), [{"kind": "ConfigMap"}, self.JOB])
        pod = kubectl.dry_run[-1]
        self.assertEqual([o["kind"] for o in kubectl.dry_run], ["ConfigMap", "Job", "Pod"])
        self.assertEqual((pod["metadata"]["name"], pod["metadata"]["labels"]), ("cvs-x-0", {"a": "b"}))

    def test_refusals_stop(self):
        with self.assertRaisesRegex(DiscoveryError, "--workspace pvc=shared is ReadWriteOnce"):
            check_run(FakeKubectl(self._claim("ReadWriteOnce")), _spec(), [self.JOB])
        check_run(FakeKubectl(self._claim("ReadWriteOnce")), _spec(nodes=1), [self.JOB])
        missing = FakeKubectl(errors={("persistentvolumeclaim", "shared"): "not found"})
        with self.assertRaisesRegex(DiscoveryError, "--workspace pvc=shared: not found"):
            check_run(missing, _spec(), [self.JOB])
        refused = FakeKubectl(self._claim("ReadWriteMany"), errors={"dry-run": "Warning: x\nviolates PodSecurity"})
        with self.assertRaisesRegex(DiscoveryError, "^the cluster refuses the run: violates PodSecurity$"):
            check_run(refused, _spec(), [self.JOB])


if __name__ == "__main__":
    unittest.main()
