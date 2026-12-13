import os
import unittest

import yaml

from cvs.k8s.facts import GPUS_PER_NODE, NIC_RESOURCE, QUEUE, ClusterFacts
from cvs.k8s.manifest import ManifestError, build_manifest, dump_manifest
from cvs.k8s.naming import RunNames
from cvs.k8s.spec import RunSpec
from cvs.k8s.suites import Suite

GOLDEN = os.path.join(os.path.dirname(__file__), "data", "health_2node.yaml")
RUN_ID = "7f3a0b1c"
RVS = Suite("rvs_cvs", True, False)
IBPERF = Suite("ib_perf_bw_test", True, True)


def _spec(**overrides):
    args = dict(
        suite=RVS,
        config={"rvs": {"path": "/opt/rocm/bin"}},
        nodes=2,
        image="registry.example.com/cvs:0.4.0",
        namespace="cvs",
        workspace="nfs=nfs.example.com,export=/export/shared",
        node_selector={"example.com/role": "gpu"},
        tolerations=[{"key": "amd.com/gpu", "operator": "Equal", "value": "present", "effect": "NoSchedule"}],
        image_pull_secret="regcred",
    )
    args.update(overrides)
    return RunSpec(**args)


def _build(spec=None, facts=None):
    spec = spec or _spec()
    return build_manifest(spec, facts or ClusterFacts(), RunNames(spec.suite.name, spec.nodes, run_id=RUN_ID), "0.4.0")


def _pod(objects):
    return objects[2]["spec"]["template"]["spec"]


class TestManifest(unittest.TestCase):
    def test_matches_golden_file_and_loads_back(self):
        objects = _build()
        text = dump_manifest(objects)
        with open(GOLDEN) as golden:
            self.assertEqual(text, golden.read())
        self.assertEqual(list(yaml.safe_load_all(text)), objects)

    def test_ttl_infinity_writes_no_ttl(self):
        self.assertNotIn("ttlSecondsAfterFinished", _build(_spec(ttl="infinity"))[2]["spec"])

    def test_startup_probe_covers_the_node_wait_and_none_without_a_limit(self):
        cvs = _pod(_build(_spec(node_wait="5m", agent_port=9000)))["containers"][0]
        self.assertEqual(cvs["startupProbe"]["failureThreshold"], 100)
        self.assertEqual(cvs["startupProbe"]["httpGet"]["port"], 9000)
        self.assertNotIn("startupProbe", _pod(_build(_spec(node_wait="0")))["containers"][0])

    def test_gpu_limit_comes_from_facts_and_a_host_only_suite_requests_none(self):
        facts = ClusterFacts()
        facts.set(GPUS_PER_NODE, 4, "node allocatable")
        self.assertEqual(_pod(_build(facts=facts))["containers"][0]["resources"]["limits"], {"amd.com/gpu": 4})
        host_only = _spec(suite=RVS._replace(name="host_configs_cvs", gpus=False))
        self.assertNotIn("limits", _pod(_build(host_only))["containers"][0]["resources"])

    def test_workspace_volume_per_kind(self):
        cases = {
            "pvc=shared": {"persistentVolumeClaim": {"claimName": "shared"}},
            "hostpath=/shared/cvs": {"hostPath": {"path": "/shared/cvs", "type": "Directory"}},
            "nfs=srv,export=/x": {"nfs": {"server": "srv", "path": "/x"}},
        }
        for text, source in cases.items():
            with self.subTest(workspace=text):
                volumes = {v["name"]: v for v in _pod(_build(_spec(workspace=text)))["volumes"]}
                self.assertEqual(volumes["workspace"], dict(name="workspace", **source))

    def test_data_volume_mounts_with_subpath_and_readonly(self):
        pod = _pod(_build(_spec(data="pvc=models,subpath=llama,readonly")))
        self.assertIn({"name": "data", "persistentVolumeClaim": {"claimName": "models"}}, pod["volumes"])
        mount = {"name": "data", "mountPath": "/cvs/data", "subPath": "llama", "readOnly": True}
        self.assertIn(mount, pod["containers"][0]["volumeMounts"])

    def test_nodelist_pins_the_pods_to_the_listed_nodes(self):
        affinity = _pod(_build(_spec(nodes=None, nodelist="n1,n2")))["affinity"]["nodeAffinity"]
        term = affinity["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]
        self.assertEqual(
            term, {"matchExpressions": [{"key": "kubernetes.io/hostname", "operator": "In", "values": ["n1", "n2"]}]}
        )

    def test_suite_without_gpus_needs_a_node_selector_or_nodelist(self):
        host_only = RVS._replace(name="host_configs_cvs", gpus=False)
        with self.assertRaisesRegex(ManifestError, "add --node-selector"):
            _build(_spec(suite=host_only, node_selector=None))
        _build(_spec(suite=host_only, node_selector=None, nodes=None, nodelist="n1,n2"))

    def test_host_paths_none_mounts_no_host_path(self):
        pod = _pod(_build(_spec(host_paths="none")))
        self.assertFalse([v for v in pod["volumes"] if v["name"].startswith("host-")])
        self.assertTrue(pod["containers"][0]["securityContext"]["privileged"])

    def test_nic_suite_requests_the_nic_resource_and_needs_one(self):
        with self.assertRaisesRegex(ManifestError, "--nic-resource"):
            _build(_spec(suite=IBPERF))
        facts = ClusterFacts()
        facts.set(NIC_RESOURCE, "amd.com/nic", "--nic-resource")
        limits = _pod(_build(_spec(suite=IBPERF, nic_count=8), facts))["containers"][0]["resources"]["limits"]
        self.assertEqual(limits["amd.com/nic"], 8)

    def test_queue_labels_the_job(self):
        facts = ClusterFacts()
        facts.set(QUEUE, "gpu-queue", "--queue")
        self.assertEqual(_build(facts=facts)[2]["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "gpu-queue")
        self.assertNotIn("kueue.x-k8s.io/queue-name", _build()[2]["metadata"]["labels"])

    def test_optional_fields_left_out(self):
        pod = _pod(_build(_spec(node_selector=None, tolerations=None, image_pull_secret=None)))
        for key in ("nodeSelector", "tolerations", "imagePullSecrets"):
            self.assertNotIn(key, pod)


if __name__ == "__main__":
    unittest.main()
