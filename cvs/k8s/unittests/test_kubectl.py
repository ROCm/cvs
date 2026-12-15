import json
import subprocess
import unittest
from unittest import mock

from cvs.k8s.kubectl import Kubectl, KubectlError


def _done(stdout="", stderr="", code=0):
    return subprocess.CompletedProcess([], code, stdout=stdout, stderr=stderr)


@mock.patch("cvs.k8s.kubectl.subprocess.run")
class TestKubectl(unittest.TestCase):
    def test_get_with_kubeconfig_and_namespace(self, run):
        run.return_value = _done(json.dumps({"items": [{"metadata": {"name": "n1"}}]}))
        self.assertEqual(Kubectl().get("nodes"), [{"metadata": {"name": "n1"}}])
        self.assertEqual(run.call_args[0][0], ["kubectl", "--request-timeout=30s", "get", "nodes", "-o", "json"])
        Kubectl("/tmp/kc").get("localqueues.kueue.x-k8s.io", namespace="cvs")
        self.assertEqual(
            run.call_args[0][0][2:],
            ["--kubeconfig", "/tmp/kc", "get", "localqueues.kueue.x-k8s.io", "-n", "cvs", "-o", "json"],
        )

    def test_get_across_namespaces_with_field_selector(self, run):
        run.return_value = _done(json.dumps({"items": []}))
        Kubectl().get("pods", all_namespaces=True, field_selector="status.phase!=Failed")
        self.assertEqual(
            run.call_args[0][0][2:], ["get", "pods", "-A", "--field-selector=status.phase!=Failed", "-o", "json"]
        )

    def test_no_request_timeout_for_streams(self, run):
        run.return_value = _done()
        Kubectl().run(["cp", "a", "b"], request_timeout=None)
        self.assertEqual(run.call_args[0][0], ["kubectl", "cp", "a", "b"])

    def test_errors_are_classified(self, run):
        run.return_value = _done(stderr='Error from server (Forbidden): nodes is forbidden: User "u"', code=1)
        with self.assertRaises(KubectlError) as cm:
            Kubectl().get("nodes")
        self.assertTrue(cm.exception.forbidden)
        self.assertFalse(cm.exception.no_such_type)
        run.return_value = _done(stderr='error: the server doesn\'t have a resource type "localqueues"', code=1)
        with self.assertRaises(KubectlError) as cm:
            Kubectl().get("localqueues.kueue.x-k8s.io", namespace="cvs")
        self.assertTrue(cm.exception.no_such_type)

    def test_missing_kubectl(self, run):
        run.side_effect = FileNotFoundError(2, "No such file or directory")
        with self.assertRaisesRegex(KubectlError, "cannot run kubectl"):
            Kubectl().server_version()

    def test_dry_run_sends_a_list_on_stdin(self, run):
        run.return_value = _done("pod/x created (server dry run)")
        Kubectl().dry_run_create([{"kind": "Pod"}])
        self.assertEqual(run.call_args[0][0][2:], ["create", "--dry-run=server", "-o", "name", "-f", "-"])
        self.assertEqual(json.loads(run.call_args[1]["input"])["items"], [{"kind": "Pod"}])

    def test_server_version(self, run):
        run.return_value = _done(json.dumps({"serverVersion": {"major": "1", "minor": "33+"}}))
        self.assertEqual(Kubectl().server_version(), (1, 33))


if __name__ == "__main__":
    unittest.main()
