import argparse
import contextlib
import io
import json
import os
import stat
import tempfile
import unittest
from unittest import mock

import yaml

import cvs.main as main
from cvs.cli_plugins.k8s_job_plugin import K8sJobPlugin
from cvs.k8s.discovery import DiscoveryError


class TestK8sJobStatus(unittest.TestCase):
    def _shown(self, env):
        with mock.patch.dict(os.environ, env):
            return "k8s-job" in [plugin.get_name() for plugin in main.discover_plugins()]

    def test_k8s_job_is_a_preview_command(self):
        self.assertEqual(K8sJobPlugin().get_cli_status(), "preview")
        self.assertTrue(self._shown({"CVS_BETA": "", "CVS_PREVIEW": "1"}))
        self.assertFalse(self._shown({"CVS_BETA": "1", "CVS_PREVIEW": ""}))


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
        discover = mock.patch("cvs.cli_plugins.k8s_job_plugin.discover", return_value=[])
        self.discover = discover.start()
        self.addCleanup(discover.stop)
        check_run = mock.patch("cvs.cli_plugins.k8s_job_plugin.check_run", return_value=[])
        self.check_run = check_run.start()
        self.addCleanup(check_run.stop)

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

    def test_writes_manifest_owner_only(self):
        out, err = self._run(
            "--node-selector", "example.com/role=gpu", "--toleration", "amd.com/gpu=present:NoSchedule"
        )
        self.assertEqual([o["kind"] for o in self._manifest()], ["ConfigMap", "Service", "NetworkPolicy", "Job"])
        self.assertEqual(stat.S_IMODE(os.stat(self.output).st_mode), 0o600)
        pod = self._manifest()[-1]["spec"]["template"]["spec"]
        self.assertEqual(pod["nodeSelector"], {"example.com/role": "gpu"})
        self.assertEqual(pod["tolerations"][0]["key"], "amd.com/gpu")
        self.assertIn("Run ID: ", out)
        self.assertIn("gpus_per_node: 8 (default)", out)
        self.assertIn(f"kubectl apply -f {self.output}", out)
        self.assertEqual(err, "")

    def test_warns_when_image_tag_differs(self):
        _, err = self._run(image="registry.example.com/cvs:0.3.0")
        self.assertIn("image tag 0.3.0 differs from this CVS CLI (0.4.0)", err)

    def test_unresolved_placeholder_refused_before_writing(self):
        self._write_config({"rvs": {"path": "<changeme>"}})
        with self.assertRaises(SystemExit) as cm, self.assertLogs(level="ERROR"):
            self._run()
        self.assertEqual(cm.exception.code, 1)
        self.assertFalse(os.path.exists(self.output))

    def test_no_privileged_refuses_host_suite_and_names_flag(self):
        with self.assertRaises(SystemExit) as cm:
            self._run("--no-privileged")
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("(source: --no-privileged)", self.err.getvalue())
        out, _ = self._run("--privileged", "--host-paths", "/sys")
        self.assertIn("privileged: True (--privileged)", out)

    def test_discovery_reads_the_given_kubeconfig_and_warns(self):
        self.discover.return_value = ["no NetworkPolicy right"]
        _, err = self._run("--kubeconfig", "/tmp/kc")
        kubectl, spec, facts = self.discover.call_args[0]
        self.assertEqual((kubectl.kubeconfig, spec.suite), ("/tmp/kc", "rvs_cvs"))
        self.assertIn("Warning: no NetworkPolicy right", err)
        _, _, _, objects = self.check_run.call_args[0]
        self.assertEqual(objects[-1]["kind"], "Job")
        os.remove(self.output)
        self.check_run.side_effect = DiscoveryError("the namespace refuses the run's pod: x")
        with self.assertRaises(SystemExit):
            self._run()
        self.assertFalse(os.path.exists(self.output))
        self.discover.side_effect = DiscoveryError("cannot reach the Kubernetes API server: x")
        with self.assertRaises(SystemExit) as cm:
            self._run()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("Error: cannot reach", self.err.getvalue())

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

    @mock.patch("cvs.cli_plugins.k8s_job_plugin.write_collector")
    @mock.patch("cvs.cli_plugins.k8s_job_plugin.collect_results", return_value=0)
    def test_collect_results_copies_or_writes_the_pod(self, collect_results, write_collector):
        args = self.parser.parse_args(["k8s-job", "collect-results", "--manifest", "run.yaml", "-d", "out"])
        args.extra_pytest_args = []
        with self.assertRaises(SystemExit) as cm:
            args._plugin.run(args)
        self.assertEqual(cm.exception.code, 0)
        self.assertEqual(collect_results.call_args[0][1:], ("run.yaml", "out"))
        args = self.parser.parse_args(["k8s-job", "collect-results", "--manifest", "run.yaml", "-o", "c.yaml"])
        args.extra_pytest_args = []
        args._plugin.run(args)
        write_collector.assert_called_once_with("run.yaml", "c.yaml")

    def test_network_flags(self):
        out, _ = self._run("--no-network-policy", "--queue", "team-a")
        job = self._manifest()[-1]
        self.assertEqual([o["kind"] for o in self._manifest()], ["ConfigMap", "Service", "Job"])
        self.assertEqual(job["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "team-a")
        self.assertIn("network_policy: False (--no-network-policy)", out)
        self._run("--nic-resource", "rdma/rdma_ionic", "--nic-count", "2", suite="preflight_checks")
        limits = self._manifest()[-1]["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]
        self.assertEqual(limits["rdma/rdma_ionic"], 2)
        with self.assertRaises(SystemExit):
            self._run("--nic-resource", "rdma_ionic", suite="preflight_checks")

    def test_data_fills_in_shared_fs(self):
        self._write_config({"paths": {"shared_fs": "<changeme>"}})
        self._run("--data", "pvc=models,readonly")
        shipped = json.loads(self._manifest()[0]["data"]["config.json"])
        self.assertEqual(shipped["paths"]["shared_fs"], "/cvs/data")

    def test_missing_env_script_stops_generate(self):
        missing = os.path.join(self.tmp.name, "env.sh")
        self._write_config({"rvs": {"env_source_script": missing}})
        with self.assertRaises(SystemExit) as cm:
            self._run()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn(f"env_source_script {missing}", self.err.getvalue())
        self.assertFalse(os.path.exists(self.output))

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
        with self.assertRaises(SystemExit) as cm:
            self._run(suite="install_rvs")
        self.assertEqual(cm.exception.code, 2)
        self.assertFalse(os.path.exists(self.output))

    def test_error_message_names_the_problem(self):
        with self.assertRaises(SystemExit):
            self._run(suite="rccl_perf")
        self.assertIn("Error: suite 'rccl_perf'", self.err.getvalue())

    def test_missing_config_file(self):
        os.remove(self.config)
        with self.assertRaises(SystemExit) as cm:
            self._run()
        self.assertEqual(cm.exception.code, 2)

    def test_required_flags(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(["k8s-job", "generate", "rvs_cvs"])

    def test_nodelist_instead_of_nodes(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self._run("--nodelist", "gpu-a,gpu-b")
        argv = ["k8s-job", "generate", "rvs_cvs", "--config_file", self.config, "--nodelist", "gpu-a,gpu-b"]
        argv += ["--workspace", "pvc=s", "--image", "r/cvs:0.4.0", "--namespace", "cvs", "-o", self.output]
        args = self.parser.parse_args(argv)
        args.extra_pytest_args = []
        with contextlib.redirect_stdout(io.StringIO()):
            args._plugin.run(args)
        self.assertEqual(self._manifest()[-1]["spec"]["completions"], 2)


if __name__ == "__main__":
    unittest.main()
