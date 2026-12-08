import unittest

from cvs.k8s.discovery import DiscoveryError, discover
from cvs.k8s.facts import (
    GPUS_PER_NODE,
    LIMIT_RANGE,
    NETWORK_POLICY,
    NIC_RESOURCE,
    PRIVILEGED,
    QUEUE,
    QUOTA_REMAINING,
    TOLERATIONS,
    ClusterFacts,
)
from cvs.k8s.kubectl import KubectlError
from cvs.k8s.spec import RunSpec

GPU_TAINT = {"key": "amd.com/gpu", "value": "present", "effect": "NoSchedule"}
TOLERATION = {"key": "amd.com/gpu", "operator": "Equal", "value": "present", "effect": "NoSchedule"}


def _node(name, gpus=8, labels=None, taints=(), extra=None):
    allocatable = {"cpu": "128", "amd.com/gpu": str(gpus)} if gpus else {"cpu": "16"}
    allocatable.update(extra if extra is not None else ({"rdma/rdma_ionic": "8"} if gpus else {}))
    return {
        "metadata": {"name": name, "labels": dict(labels or {"role": "gpu" if gpus else "cpu"})},
        "spec": {"taints": list(taints)},
        "status": {"allocatable": allocatable},
    }


class FakeKubectl:
    def __init__(self, objects=None, errors=None, version=(1, 33), can=True):
        self.objects = {
            "nodes": [_node("gpu-a", taints=[GPU_TAINT]), _node("gpu-b", taints=[GPU_TAINT]), _node("cpu-a", gpus=0)],
            ("namespace", "cvs"): {"metadata": {"labels": {"pod-security.kubernetes.io/enforce": "privileged"}}},
        }
        self.objects.update(objects or {})
        self.errors = errors or {}
        self.version, self.can = version, can
        self.reads = []

    def _raise(self, key):
        if key in self.errors:
            raise KubectlError(["get", str(key)], self.errors[key])

    def server_version(self):
        self._raise("version")
        return self.version

    def get(self, kind, name=None, namespace=None):
        key = (kind, name) if name else kind
        self.reads.append(key)
        self._raise(key)
        return self.objects.get(key, [])

    def can_i(self, verb, resource, namespace):
        return self.can


def _spec(**overrides):
    args = dict(
        suite="preflight_checks", config={}, nodes=2, image="r/cvs:0.4.0", namespace="cvs", workspace="pvc=shared"
    )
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
        queues = [{"metadata": {"name": "team-a"}}]
        spec, facts, warnings = _discover(FakeKubectl({"nodes": nodes, "localqueues.kueue.x-k8s.io": queues}))
        self.assertEqual(spec.tolerations, [TOLERATION])
        self.assertEqual(facts.source(TOLERATIONS), "taints shared by the 2 GPU nodes")
        self.assertEqual((facts.value(GPUS_PER_NODE), facts.value(NIC_RESOURCE)), (8, "rdma/rdma_ionic"))
        self.assertEqual(facts.source(PRIVILEGED), "namespace label pod-security.kubernetes.io/enforce=privileged")
        self.assertEqual((facts.value(QUEUE), facts.value(NETWORK_POLICY)), ("team-a", True))
        self.assertEqual(warnings, [])

    def test_flags_win_and_skip_reads(self):
        facts = ClusterFacts()
        facts.set(PRIVILEGED, False, "--no-privileged")
        facts.set(NIC_RESOURCE, "amd.com/nic", "--nic-resource")
        kubectl = FakeKubectl(errors={("namespace", "cvs"): "Forbidden"})
        spec, facts, _ = _discover(kubectl, _spec(tolerations=[{"key": "x", "operator": "Exists"}]), facts)
        self.assertEqual(spec.tolerations, [{"key": "x", "operator": "Exists"}])
        self.assertEqual((facts.value(PRIVILEGED), facts.value(NIC_RESOURCE)), (False, "amd.com/nic"))
        self.assertNotIn(("namespace", "cvs"), kubectl.reads)

    def test_baseline_namespace_is_not_privileged(self):
        label = {"metadata": {"labels": {"pod-security.kubernetes.io/enforce": "baseline"}}}
        _, facts, _ = _discover(FakeKubectl({("namespace", "cvs"): label}))
        self.assertFalse(facts.value(PRIVILEGED))

    def test_limits_merge_and_quota_share(self):
        limit_ranges = [
            {"spec": {"limits": [{"type": "Container", "max": {"cpu": "64"}, "min": {"memory": "1Gi"}}]}},
            {"spec": {"limits": [{"type": "Container", "max": {"cpu": "32"}}, {"type": "Pod", "max": {"cpu": "1"}}]}},
        ]
        quota = {"metadata": {"name": "q"}, "status": {"hard": {"limits.cpu": "100"}, "used": {"limits.cpu": "36"}}}
        _, facts, _ = _discover(FakeKubectl({"limitranges": limit_ranges, "resourcequotas": [quota]}))
        self.assertEqual(facts.value(LIMIT_RANGE), {"max": {"cpu": "32"}, "min": {"memory": "1Gi"}})
        self.assertEqual(facts.value(QUOTA_REMAINING), {"cpu": "64000m"})

    def test_no_kueue_and_no_network_policy_right(self):
        kubectl = FakeKubectl(errors={"localqueues.kueue.x-k8s.io": "doesn't have a resource type"}, can=False)
        _, facts, warnings = _discover(kubectl)
        self.assertIsNone(facts.value(QUEUE))
        self.assertFalse(facts.value(NETWORK_POLICY))
        self.assertIn("NetworkPolicies", warnings[0])


class TestStops(unittest.TestCase):
    def _stop(self, pattern, kubectl, spec=None, facts=None):
        with self.assertRaisesRegex(DiscoveryError, pattern):
            _discover(kubectl, spec, facts)

    def test_unreachable_or_old_api_server(self):
        self._stop("cannot reach the Kubernetes API server: dial tcp", FakeKubectl(errors={"version": "dial tcp"}))
        self._stop("1.32; CVS needs 1.33", FakeKubectl(version=(1, 32)))

    def test_forbidden_nodes_name_the_flags(self):
        kubectl = FakeKubectl(errors={"nodes": "Forbidden"})
        self._stop("pass --toleration and --nic-resource instead", kubectl)
        facts = ClusterFacts()
        facts.set(NIC_RESOURCE, "amd.com/nic", "--nic-resource")
        _discover(kubectl, _spec(tolerations=[TOLERATION]), facts)

    def test_namespace_missing_or_forbidden(self):
        self._stop("no such namespace", FakeKubectl(errors={("namespace", "cvs"): "(NotFound) not found"}))
        self._stop("--privileged or --no-privileged", FakeKubectl(errors={("namespace", "cvs"): "(Forbidden)"}))

    def test_ambiguous_reads_name_the_flag(self):
        two_nics = [_node("gpu-a", extra={"rdma/a": "1", "amd.com/nic": "8"})]
        self._stop("several NIC resources .*--nic-resource", FakeKubectl({"nodes": two_nics}))
        mixed = [_node("gpu-a"), _node("gpu-b", gpus=4)]
        self._stop(r"different GPU counts \(4, 8\); narrow them with --node-selector", FakeKubectl({"nodes": mixed}))
        queues = [{"metadata": {"name": "b"}}, {"metadata": {"name": "a"}}]
        self._stop(
            r"several Kueue LocalQueues \(a, b\); pass --queue", FakeKubectl({"localqueues.kueue.x-k8s.io": queues})
        )

    def test_no_gpu_node_selected(self):
        self._stop("among the nodes --node-selector selects", FakeKubectl(), _spec(node_selector={"role": "cpu"}))

    def test_quota_used_up(self):
        quota = {
            "metadata": {"name": "q"},
            "status": {"hard": {"limits.memory": "1Gi"}, "used": {"limits.memory": "1Gi"}},
        }
        self._stop("ResourceQuota q: no limits.memory left", FakeKubectl({"resourcequotas": [quota]}))


if __name__ == "__main__":
    unittest.main()
