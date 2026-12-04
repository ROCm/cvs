import json
import subprocess
import unittest
from unittest import mock

from cvs.k8s.kubectl import Kubectl, KubectlError


def _done(stdout="", stderr="", code=0):
    return subprocess.CompletedProcess([], code, stdout=stdout, stderr=stderr)


@mock.patch("cvs.k8s.kubectl.subprocess.run")
class TestKubectl(unittest.TestCase):
    def test_kubeconfig_only_when_given(self, run):
        run.return_value = _done(json.dumps({"items": [{"metadata": {"name": "n1"}}]}))
        self.assertEqual(Kubectl().get("nodes"), [{"metadata": {"name": "n1"}}])
        self.assertEqual(run.call_args[0][0], ["kubectl", "--request-timeout=30s", "get", "nodes", "-o", "json"])
        Kubectl("/tmp/kc").get("namespace", "cvs")
        self.assertEqual(run.call_args[0][0][2:6], ["--kubeconfig", "/tmp/kc", "get", "namespace"])

    def test_namespaced_get(self, run):
        run.return_value = _done(json.dumps({"items": []}))
        Kubectl().get("limitranges", namespace="cvs")
        self.assertEqual(run.call_args[0][0][2:], ["get", "limitranges", "-n", "cvs", "-o", "json"])

    def test_all_namespaces_and_field_selector(self, run):
        run.return_value = _done(json.dumps({"items": []}))
        Kubectl().get("pods", all_namespaces=True, field_selector="status.phase!=Failed")
        self.assertEqual(
            run.call_args[0][0][2:], ["get", "pods", "-A", "--field-selector=status.phase!=Failed", "-o", "json"]
        )

    def test_dry_run_sends_the_object_on_stdin(self, run):
        run.return_value = _done("pod/x\n")
        Kubectl().dry_run_create({"kind": "Pod"})
        self.assertEqual(run.call_args[0][0][2:], ["create", "--dry-run=server", "-o", "name", "-f", "-"])
        self.assertEqual(json.loads(run.call_args[1]["input"]), {"kind": "Pod"})

    def test_stream_without_request_timeout(self, run):
        run.return_value = _done()
        Kubectl().run(["cp", "p:/a", "b"], request_timeout=None)
        self.assertEqual(run.call_args[0][0], ["kubectl", "cp", "p:/a", "b"])

    def test_errors_are_classified(self, run):
        run.return_value = _done(stderr='Error from server (Forbidden): nodes is forbidden: User "u"', code=1)
        with self.assertRaises(KubectlError) as cm:
            Kubectl().get("nodes")
        self.assertTrue(cm.exception.forbidden)
        self.assertFalse(cm.exception.not_found)
        run.return_value = _done(stderr='Error from server (NotFound): namespaces "x" not found', code=1)
        with self.assertRaises(KubectlError) as cm:
            Kubectl().get("namespace", "x")
        self.assertTrue(cm.exception.not_found)
        run.return_value = _done(stderr='error: the server doesn\'t have a resource type "localqueues"', code=1)
        with self.assertRaises(KubectlError) as cm:
            Kubectl().get("localqueues.kueue.x-k8s.io", namespace="cvs")
        self.assertTrue(cm.exception.no_such_type)

    def test_missing_kubectl(self, run):
        run.side_effect = FileNotFoundError(2, "No such file or directory")
        with self.assertRaisesRegex(KubectlError, "cannot run kubectl"):
            Kubectl().server_version()

    def test_server_version(self, run):
        run.return_value = _done(json.dumps({"serverVersion": {"major": "1", "minor": "33+"}}))
        self.assertEqual(Kubectl().server_version(), (1, 33))

    def test_can_i(self, run):
        run.return_value = _done("yes\n")
        self.assertTrue(Kubectl().can_i("create", "networkpolicies", "cvs"))
        run.return_value = _done("no\n", code=1)
        self.assertFalse(Kubectl().can_i("create", "networkpolicies", "cvs"))
        run.return_value = _done("", "Unable to connect to the server", code=1)
        with self.assertRaisesRegex(KubectlError, "Unable to connect"):
            Kubectl().can_i("create", "networkpolicies", "cvs")


if __name__ == "__main__":
    unittest.main()
