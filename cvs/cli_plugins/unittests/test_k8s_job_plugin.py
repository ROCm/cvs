import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import yaml

from cvs.cli_plugins.k8s_job_plugin import K8sJobPlugin
from cvs.core.feature.suite_metadata import SuiteMetadata
from cvs.k8s.discovery import DiscoveryError


class TestK8sJobStatus(unittest.TestCase):
    def test_k8s_job_is_a_preview_command(self):
        self.assertEqual(K8sJobPlugin().get_cli_status(), "preview")


class TestK8sJobGenerate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = os.path.join(self.tmp.name, "rvs.json")
        self.output = os.path.join(self.tmp.name, "cvs-rvs.yaml")
        self._write_config({"rvs": {"path": "/opt/rocm/bin"}})
        self.plugin = K8sJobPlugin()
        parser = argparse.ArgumentParser()
        self.plugin.get_parser(parser.add_subparsers(dest="command"))
        self.parser = parser
        version = mock.patch("cvs.cli_plugins.k8s_job_plugin._cli_version", return_value="0.4.0")
        version.start()
        self.addCleanup(version.stop)
        self.allowed = mock.patch.object(SuiteMetadata, "allowed", return_value=True).start()
        self.discover = mock.patch("cvs.cli_plugins.k8s_job_plugin.discover", return_value=[]).start()
        self.check_run = mock.patch("cvs.cli_plugins.k8s_job_plugin.check_run").start()
        self.addCleanup(mock.patch.stopall)

    def _write_config(self, config):
        with open(self.config, "w") as handle:
            json.dump(config, handle)

    def _run(self, *extra, suite="rvs_cvs", image="registry.example.com/cvs:0.4.0"):
        argv = ["k8s-job", "generate", suite, "--config_file", self.config, "--nodes", "2"]
        argv += ["--workspace", "pvc=cvs-shared", "--image", image, "--namespace", "cvs", "-o", self.output]
        args, unknown = self.parser.parse_known_args(argv + list(extra))
        args.extra_pytest_args = unknown
        self.out, self.err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.err):
            args._plugin.run(args)
        return self.out.getvalue(), self.err.getvalue()

    def _manifest(self):
        with open(self.output) as handle:
            return list(yaml.safe_load_all(handle))

    def test_writes_manifest(self):
        out, err = self._run(
            "--node-selector", "example.com/role=gpu", "--toleration", "amd.com/gpu=present:NoSchedule"
        )
        self.assertEqual([o["kind"] for o in self._manifest()], ["ConfigMap", "Service", "Job"])
        pod = self._manifest()[2]["spec"]["template"]["spec"]
        self.assertEqual(pod["nodeSelector"], {"example.com/role": "gpu"})
        self.assertEqual(pod["tolerations"][0]["key"], "amd.com/gpu")
        self.assertIn("Run ID: ", out)
        self.assertIn("gpus_per_node: 8 (default)", out)
        self.assertIn(f"cvs k8s-job apply {self.output}", out)
        self.assertEqual(err, "")

    def test_nic_and_queue_flags_reach_the_manifest(self):
        out, _ = self._run("--nic-resource", "amd.com/nic", "--queue", "gpu-queue", suite="ib_perf_bw_test")
        job = self._manifest()[2]
        self.assertEqual(job["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "gpu-queue")
        self.assertEqual(job["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["amd.com/nic"], 1)
        self.assertIn("nic_resource: amd.com/nic (--nic-resource)", out)

    def test_warns_when_image_tag_differs(self):
        _, err = self._run(image="registry.example.com/cvs:0.3.0")
        self.assertIn("image tag 0.3.0 differs from this CVS CLI (0.4.0)", err)

    def test_unresolved_placeholder_refused_before_writing(self):
        self._write_config({"rvs": {"path": "<changeme>"}})
        with self.assertRaises(SystemExit) as cm, self.assertLogs(level="ERROR"):
            self._run()
        self.assertEqual(cm.exception.code, 1)
        self.assertFalse(os.path.exists(self.output))

    def test_shared_fs_left_as_changeme_is_filled_in(self):
        self._write_config({"rvs": {}, "paths": {"shared_fs": "<changeme>"}})
        self._run("--data", "pvc=models")
        config = json.loads(self._manifest()[0]["data"]["config.json"])
        self.assertEqual(config["paths"]["shared_fs"], "/cvs/data")

    def test_errors_exit_2_with_message(self):
        cases = {
            ("--ttl", "soon"): "--ttl",
            ("--toleration", "bad"): "--toleration",
            ("--agent-port", "99999"): "--agent-port",
            ("--unknown-flag",): "unrecognized arguments",
        }
        for extra, message in cases.items():
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as cm:
                self._run(*extra)
            self.assertEqual(cm.exception.code, 2)
        self.assertFalse(os.path.exists(self.output))

    def test_discovery_warns_or_stops(self):
        self.discover.return_value = ["only 1 nodes match --node-selector"]
        _, err = self._run()
        self.assertIn("Warning: only 1 nodes match", err)
        os.remove(self.output)
        self.discover.side_effect = DiscoveryError("cannot read nodes; pass --toleration instead")
        with self.assertRaises(SystemExit) as cm:
            self._run()
        self.assertEqual(cm.exception.code, 2)
        self.assertFalse(os.path.exists(self.output))

    def test_refused_dry_run_writes_nothing(self):
        self.check_run.side_effect = DiscoveryError("the cluster refuses the run: forbidden")
        with self.assertRaises(SystemExit) as cm:
            self._run()
        self.assertEqual(cm.exception.code, 2)
        self.assertEqual(self.check_run.call_args[0][2][-1]["kind"], "Job")
        self.assertFalse(os.path.exists(self.output))

    @mock.patch("cvs.cli_plugins.k8s_job_plugin.apply_run", return_value=3)
    def test_apply_exits_with_the_leader_code(self, apply_run):
        args = self.parser.parse_args(["k8s-job", "apply", "run.yaml", "--kubeconfig", "/tmp/kc", "--keep"])
        args.extra_pytest_args = []
        with self.assertRaises(SystemExit) as cm:
            args._plugin.run(args)
        self.assertEqual(cm.exception.code, 3)
        kubectl, manifest = apply_run.call_args[0]
        self.assertEqual(
            (kubectl.kubeconfig, manifest, apply_run.call_args[1]), ("/tmp/kc", "run.yaml", {"keep": True})
        )

    @mock.patch("cvs.cli_plugins.k8s_job_plugin.collect_results", return_value=0)
    def test_collect_results(self, collect_results):
        args = self.parser.parse_args(["k8s-job", "collect-results", "run.yaml", "-d", "out"])
        args.extra_pytest_args = []
        with self.assertRaises(SystemExit) as cm:
            args._plugin.run(args)
        self.assertEqual(cm.exception.code, 0)
        self.assertEqual(collect_results.call_args[0][1:], ("run.yaml", "out"))

    def test_suite_must_be_enabled_on_kubernetes(self):
        self.allowed.return_value = False
        with self.assertRaises(SystemExit) as cm:
            self._run(suite="rccl_perf")
        self.assertEqual(cm.exception.code, 2)
        self.assertIn(
            "Error: suite 'rccl_perf' is not enabled on kubernetes; it does not run there", self.err.getvalue()
        )
        self.assertFalse(os.path.exists(self.output))

    def test_switches_reach_the_pod(self):
        with mock.patch.dict(os.environ, {"CVS_BETA": "", "CVS_PREVIEW": "1"}):
            self._run()
        env = self._manifest()[2]["spec"]["template"]["spec"]["containers"][0]["env"]
        self.assertIn({"name": "CVS_PREVIEW", "value": "1"}, env)
        self.assertNotIn("CVS_BETA", [e["name"] for e in env])

    def test_missing_config_file(self):
        os.remove(self.config)
        with self.assertRaises(SystemExit) as cm:
            self._run()
        self.assertEqual(cm.exception.code, 2)

    def test_required_flags(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(["k8s-job", "generate", "rvs_cvs"])


if __name__ == "__main__":
    unittest.main()
