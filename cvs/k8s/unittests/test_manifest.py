import json
import os
import unittest

import yaml

from cvs.k8s.facts import GPUS_PER_NODE, LIMIT_RANGE, NODE_LABELS, PRIVILEGED, ClusterFacts
from cvs.k8s.manifest import CONFIG_MAP_MAX_BYTES, ManifestError, build_manifest, dump_manifest
from cvs.k8s.naming import RunNames
from cvs.k8s.spec import HOST_PATHS, EnvScript, RunSpec

GOLDEN = os.path.join(os.path.dirname(__file__), "data", "health_2node.yaml")
RUN_ID = "7f3a0b1c"


def _spec(**overrides):
    args = dict(
        suite="rvs_cvs",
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
    return build_manifest(spec, facts or ClusterFacts(), RunNames(spec.suite, spec.nodes, run_id=RUN_ID), "0.4.0")


def _pod(objects):
    return objects[-1]["spec"]["template"]["spec"]


def _env(objects):
    return {e["name"]: e.get("value", e.get("valueFrom")) for e in _pod(objects)["containers"][0]["env"]}


class TestObjects(unittest.TestCase):
    def test_apply_order_and_shared_labels(self):
        objects = _build()
        self.assertEqual([o["kind"] for o in objects], ["ConfigMap", "Service", "NetworkPolicy", "Job"])
        for obj in objects:
            self.assertEqual(obj["metadata"]["labels"], {"cvs.amd.com/run": RUN_ID})
            self.assertEqual(obj["metadata"]["annotations"], {"cvs.amd.com/cli-version": "0.4.0"})
            self.assertEqual(obj["metadata"]["namespace"], "cvs")

    def test_one_indexed_job(self):
        job = _build()[-1]["spec"]
        self.assertEqual(job["completionMode"], "Indexed")
        self.assertEqual((job["completions"], job["parallelism"]), (2, 2))
        self.assertEqual((job["backoffLimitPerIndex"], job["maxFailedIndexes"]), (0, 1))
        self.assertEqual(job["ttlSecondsAfterFinished"], 60)

    def test_ttl_infinity_writes_no_ttl(self):
        self.assertNotIn("ttlSecondsAfterFinished", _build(_spec(ttl="infinity"))[-1]["spec"])

    def test_headless_service_selects_run(self):
        service = _build()[1]["spec"]
        self.assertEqual(service, {"clusterIP": "None", "selector": {"cvs.amd.com/run": RUN_ID}})

    def test_config_map_holds_config(self):
        self.assertEqual(json.loads(_build()[0]["data"]["config.json"]), {"rvs": {"path": "/opt/rocm/bin"}})


class TestPod(unittest.TestCase):
    def test_pod_security_fields(self):
        pod = _pod(_build())
        self.assertFalse(pod["automountServiceAccountToken"])
        self.assertFalse(pod["enableServiceLinks"])
        self.assertEqual(pod["restartPolicy"], "Never")
        self.assertEqual(pod["subdomain"], f"cvs-rvs-cvs-{RUN_ID}")

    def test_one_pod_per_node(self):
        rule = _pod(_build())["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
        self.assertEqual(
            rule,
            [{"topologyKey": "kubernetes.io/hostname", "labelSelector": {"matchLabels": {"cvs.amd.com/run": RUN_ID}}}],
        )

    def test_environment_matches_design(self):
        env = _env(_build())
        expected = "CVS_SCHEDULER CVS_WORLD_SIZE CVS_AGENT_PORT CVS_WORKSPACE CVS_NODE_WAIT CVS_K8S_HOSTS"
        expected += " CVS_K8S_JOB_ID CVS_K8S_NODE_NAME CVS_K8S_NODE_IP CVS_K8S_POD_NAME CVS_K8S_POD_IP"
        self.assertEqual(list(env), expected.split())
        self.assertEqual(env["CVS_SCHEDULER"], "kubernetes")
        self.assertEqual(env["CVS_K8S_HOSTS"].split(","), RunNames("rvs_cvs", 2, run_id=RUN_ID).host_names())
        self.assertEqual(env["CVS_K8S_JOB_ID"], {"fieldRef": {"fieldPath": "metadata.labels['cvs.amd.com/run']"}})

    def test_probes_follow_node_wait(self):
        cvs = _pod(_build(_spec(node_wait="5m", agent_port=9000)))["containers"][0]
        self.assertEqual(cvs["startupProbe"]["failureThreshold"], 100)
        self.assertEqual(cvs["startupProbe"]["httpGet"], {"path": "/healthz", "port": 9000})
        self.assertEqual(cvs["readinessProbe"]["httpGet"], {"path": "/readyz", "port": 9000})
        self.assertNotIn("livenessProbe", cvs)

    def test_no_startup_probe_without_node_wait_limit(self):
        cvs = _pod(_build(_spec(node_wait="0")))["containers"][0]
        self.assertNotIn("startupProbe", cvs)
        self.assertEqual(_env(_build(_spec(node_wait="0")))["CVS_NODE_WAIT"], "0")

    def test_requests_only_and_gpus_from_facts(self):
        facts = ClusterFacts()
        facts.set(GPUS_PER_NODE, 4, "node allocatable")
        resources = _pod(_build(facts=facts))["containers"][0]["resources"]
        self.assertEqual(resources, {"requests": {"cpu": "1", "memory": "2Gi"}, "limits": {"amd.com/gpu": 4}})

    def test_namespace_limits_set_cpu_count(self):
        facts = ClusterFacts()
        facts.set(LIMIT_RANGE, {"max": {"cpu": "32", "memory": "256Gi"}}, "LimitRange cvs-limits")
        objects = _build(facts=facts)
        self.assertEqual(_pod(objects)["containers"][0]["resources"]["limits"]["cpu"], "32")
        self.assertEqual(_env(objects)["CVS_CPU_COUNT"], "32")

    def test_host_only_suite_requests_no_gpus(self):
        resources = _pod(_build(_spec(suite="host_configs_cvs")))["containers"][0]["resources"]
        self.assertNotIn("limits", resources)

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

    def test_data_volume_subpath_and_readonly(self):
        spec = _spec(workspace="pvc=shared,subpath=team/cvs", data="pvc=models,readonly")
        pod = _pod(_build(spec))
        mounts = {m["name"]: m for m in pod["containers"][0]["volumeMounts"]}
        self.assertEqual(
            mounts["workspace"], {"name": "workspace", "mountPath": "/cvs/workspace", "subPath": "team/cvs"}
        )
        self.assertEqual(mounts["data"], {"name": "data", "mountPath": "/cvs/data", "readOnly": True})
        self.assertIn({"name": "data", "persistentVolumeClaim": {"claimName": "models"}}, pod["volumes"])

    def test_env_script_in_config_map_and_mounted(self):
        spec = _spec()
        spec.env_scripts = [EnvScript("ainic_env.sh", "export A=1\n")]
        objects = _build(spec)
        self.assertEqual(objects[0]["data"]["env-ainic_env.sh"], "export A=1\n")
        config = {v["name"]: v for v in _pod(objects)["volumes"]}["config"]["configMap"]
        self.assertEqual(
            config["items"],
            [{"key": "config.json", "path": "config.json"}, {"key": "env-ainic_env.sh", "path": "env/ainic_env.sh"}],
        )

    def test_config_map_size_limit(self):
        spec = _spec()
        spec.env_scripts = [EnvScript("big.sh", "x" * CONFIG_MAP_MAX_BYTES)]
        with self.assertRaisesRegex(ManifestError, "at most"):
            _build(spec)

    def test_optional_fields_left_out(self):
        pod = _pod(_build(_spec(node_selector=None, tolerations=None, image_pull_secret=None)))
        for key in ("nodeSelector", "tolerations", "imagePullSecrets"):
            self.assertNotIn(key, pod)


class TestHostProfile(unittest.TestCase):
    def test_privileged_on_host_network_with_host_paths(self):
        pod = _pod(_build())
        cvs = pod["containers"][0]
        self.assertEqual(cvs["securityContext"], {"privileged": True})
        self.assertEqual((pod["hostNetwork"], pod["dnsPolicy"]), (True, "ClusterFirstWithHostNet"))
        mounts = {m["mountPath"]: m for m in cvs["volumeMounts"] if m["name"].startswith("host-")}
        self.assertEqual(sorted(mounts), sorted(HOST_PATHS))
        self.assertTrue(all(m["readOnly"] for m in mounts.values()))
        self.assertIn({"name": "host-etc-os-release", "hostPath": {"path": "/etc/os-release"}}, pod["volumes"])

    def test_host_paths_subset_and_none(self):
        pod = _pod(_build(_spec(host_paths="/opt/rocm,/sys")))
        self.assertEqual(
            [v["name"] for v in pod["volumes"] if v["name"].startswith("host-")], ["host-sys", "host-opt-rocm"]
        )
        pod = _pod(_build(_spec(host_paths="none")))
        self.assertFalse([v for v in pod["volumes"] if "hostPath" in v and v["name"] != "workspace"])
        self.assertTrue(pod["hostNetwork"])

    def test_refused_where_privilege_is_not_admitted(self):
        facts = ClusterFacts()
        facts.set(PRIVILEGED, False, "--no-privileged")
        with self.assertRaisesRegex(ManifestError, "pod-security.kubernetes.io/enforce=privileged .*--no-privileged"):
            _build(facts=facts)


class TestNetwork(unittest.TestCase):
    def _facts(self, **values):
        facts = ClusterFacts()
        for name, value in values.items():
            facts.set(name, value, "test")
        return facts

    def test_nic_suite_requests_the_nic_resource(self):
        objects = _build(_spec(suite="preflight_checks", nic_count=2), self._facts(nic_resource="amd.com/nic"))
        limits = _pod(objects)["containers"][0]["resources"]["limits"]
        self.assertEqual(limits["amd.com/nic"], 2)
        self.assertNotIn(
            "amd.com/nic",
            _pod(_build(facts=self._facts(nic_resource="amd.com/nic")))["containers"][0]["resources"]["limits"],
        )

    def test_nic_suite_without_resource_names_the_flag(self):
        with self.assertRaisesRegex(ManifestError, "--nic-resource"):
            _build(_spec(suite="ib_perf_bw_test"))

    def test_network_policy_admits_only_the_run(self):
        policy = _build()[2]
        run = {"matchLabels": {"cvs.amd.com/run": RUN_ID}}
        self.assertEqual((policy["kind"], policy["metadata"]["name"]), ("NetworkPolicy", f"cvs-rvs-cvs-{RUN_ID}"))
        self.assertEqual(
            policy["spec"],
            {"podSelector": run, "policyTypes": ["Ingress"], "ingress": [{"from": [{"podSelector": run}]}]},
        )
        kinds = [o["kind"] for o in _build(facts=self._facts(network_policy=False))]
        self.assertEqual(kinds, ["ConfigMap", "Service", "Job"])

    def test_queue_label_on_the_job_only(self):
        objects = _build(facts=self._facts(queue="team-a"))
        self.assertEqual(objects[-1]["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "team-a")
        self.assertNotIn("kueue.x-k8s.io/queue-name", objects[-1]["spec"]["template"]["metadata"]["labels"])
        self.assertNotIn("kueue.x-k8s.io/queue-name", objects[0]["metadata"]["labels"])


class TestLayouts(unittest.TestCase):
    def test_scheduler_picks_nodes_by_default(self):
        self.assertNotIn("nodeAffinity", _pod(_build())["affinity"])

    def test_nodelist_pins_hostnames_next_to_selector(self):
        pod = _pod(_build(_spec(nodes=None, nodelist="gpu-a,gpu-b")))
        terms = pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        self.assertEqual(
            terms,
            [{"matchExpressions": [{"key": "kubernetes.io/hostname", "operator": "In", "values": ["gpu-a", "gpu-b"]}]}],
        )
        self.assertEqual(pod["nodeSelector"], {"example.com/role": "gpu"})
        self.assertIn("podAntiAffinity", pod["affinity"])

    def test_single_node(self):
        job = _build(_spec(nodes=None, nodelist="gpu-a"))[-1]["spec"]
        self.assertEqual((job["completions"], job["maxFailedIndexes"]), (1, 0))

    def test_names_do_not_depend_on_layout(self):
        pinned, counted = _spec(nodes=None, nodelist="gpu-b,gpu-a"), _spec()
        self.assertEqual(_env(_build(pinned))["CVS_K8S_HOSTS"], _env(_build(counted))["CVS_K8S_HOSTS"])

    def test_host_only_suite_with_nodes_needs_selector(self):
        with self.assertRaisesRegex(ManifestError, "--node-selector"):
            _build(_spec(suite="host_configs_cvs", node_selector=None))
        _build(_spec(suite="host_configs_cvs", node_selector=None, nodes=None, nodelist="gpu-a,gpu-b"))

    def test_nodelist_checked_against_node_labels(self):
        facts = ClusterFacts()
        facts.set(NODE_LABELS, {"gpu-a": {"example.com/role": "gpu"}, "cpu-a": {}}, "cluster")
        _build(_spec(nodes=None, nodelist="gpu-a"), facts)
        with self.assertRaisesRegex(ManifestError, "--nodelist cpu-a: .*example.com/role=gpu"):
            _build(_spec(nodes=None, nodelist="gpu-a,cpu-a"), facts)
        with self.assertRaisesRegex(ManifestError, "no such node"):
            _build(_spec(nodes=None, nodelist="gpu-z"), facts)


class TestRefusals(unittest.TestCase):
    def test_workload_suites_not_supported_yet(self):
        with self.assertRaisesRegex(ManifestError, "workload container"):
            _build(_spec(suite="rccl_perf"))

    def test_names_must_match_node_count(self):
        spec = _spec()
        with self.assertRaisesRegex(ManifestError, "3 nodes"):
            build_manifest(spec, ClusterFacts(), RunNames("rvs_cvs", 3, run_id=RUN_ID), "0.4.0")


class TestDump(unittest.TestCase):
    def test_round_trip(self):
        objects = _build()
        self.assertEqual(list(yaml.safe_load_all(dump_manifest(objects))), objects)

    def test_matches_golden_file(self):
        with open(GOLDEN) as golden:
            self.assertEqual(dump_manifest(_build()), golden.read())


if __name__ == "__main__":
    unittest.main()
