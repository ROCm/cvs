'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import subprocess

REQUEST_TIMEOUT = "30s"


class KubectlError(RuntimeError):
    """A kubectl call that failed. The message is kubectl's own error text."""

    def __init__(self, args, message):
        super().__init__(f"kubectl {' '.join(args)}: {message}")
        self.detail = message

    @property
    def forbidden(self):
        return "forbidden" in self.detail.lower()

    @property
    def no_such_type(self):
        return "doesn't have a resource type" in self.detail


class Kubectl:
    """The only place CVS runs kubectl; without a kubeconfig, kubectl uses $KUBECONFIG, then ~/.kube/config."""

    def __init__(self, kubeconfig=None):
        self.kubeconfig = kubeconfig

    def run(self, args, stdin=None, request_timeout=REQUEST_TIMEOUT):
        """Run kubectl and return its stdout; raise KubectlError when it fails.

        request_timeout=None for a wait or a stream such as kubectl cp, which the timeout would cut short.
        """
        command = ["kubectl"] + ([f"--request-timeout={request_timeout}"] if request_timeout else [])
        if self.kubeconfig:
            command += ["--kubeconfig", self.kubeconfig]
        try:
            result = subprocess.run(command + list(args), input=stdin, capture_output=True, text=True, check=False)
        except OSError as exc:
            raise KubectlError(args, f"cannot run kubectl ({exc.strerror}); install it and put it on PATH") from None
        if result.returncode != 0:
            raise KubectlError(args, result.stderr.strip() or f"exit code {result.returncode}")
        return result.stdout

    def get(self, kind, name=None, namespace=None, all_namespaces=False, field_selector=None, selector=None):
        """`kubectl get` as parsed JSON: one object for a name, else the list's items."""
        args = ["get", kind] + ([name] if name else []) + (["-n", namespace] if namespace else [])
        args += (["-A"] if all_namespaces else []) + ([f"--field-selector={field_selector}"] if field_selector else [])
        args += [f"--selector={selector}"] if selector else []
        data = json.loads(self.run(args + ["-o", "json"]))
        return data if name else data.get("items", [])

    def dry_run_create(self, objects):
        """Server-side dry run with every admission check; raises KubectlError on rejection."""
        self.run(
            ["create", "--dry-run=server", "-o", "name", "-f", "-"],
            stdin=json.dumps({"apiVersion": "v1", "kind": "List", "items": objects}),
        )

    def server_version(self):
        """(major, minor) of the API server."""
        info = json.loads(self.run(["version", "-o", "json"]))["serverVersion"]
        return int(info["major"]), int("".join(c for c in info["minor"] if c.isdigit()))
