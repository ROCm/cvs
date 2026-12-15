'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import os

from cvs.k8s.apply import INTERRUPTED, ApplyError, load_job
from cvs.k8s.naming import RUN_LABEL

CONTAINER = "collect"
START_TIMEOUT = "300s"
# A forgotten collector holds no GPU, but should not live on.
DEADLINE_SECONDS = 3600


def _workspace_mount(job):
    return next(m for m in job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] if m["name"] == "workspace")


def collector_pod(job):
    """A pod with no GPU that mounts the run's workspace read-only, on the nodes the run could use."""
    run = job["spec"]["template"]["spec"]
    spec = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "activeDeadlineSeconds": DEADLINE_SECONDS,
        "containers": [
            {
                "name": CONTAINER,
                "image": run["containers"][0]["image"],
                "command": ["sleep", "infinity"],
                "resources": {"requests": {"cpu": "100m", "memory": "256Mi"}},
                "volumeMounts": [dict(_workspace_mount(job), readOnly=True)],
            }
        ],
        "volumes": [v for v in run["volumes"] if v["name"] == "workspace"],
    }
    spec.update((key, run[key]) for key in ("nodeSelector", "tolerations", "imagePullSecrets") if key in run)
    metadata = {"name": f"{job['metadata']['name']}-collect", "namespace": job["metadata"]["namespace"]}
    return {"apiVersion": "v1", "kind": "Pod", "metadata": metadata, "spec": spec}


def collect_results(kubectl, path, directory=None, say=print):
    """Copy <workspace>/cvs_runs/<run-id> to directory (default ./<run-id>); return the exit code."""
    job = load_job(path)
    run_id = job["metadata"]["labels"][RUN_LABEL]
    directory = directory or run_id
    if os.path.exists(directory):
        raise ApplyError(f"{directory} already exists; pass -d with a new directory")
    pod = collector_pod(job)
    name, namespace = pod["metadata"]["name"], pod["metadata"]["namespace"]
    source = f"{_workspace_mount(job)['mountPath']}/cvs_runs/{run_id}"
    kubectl.run(["create", "-f", "-"], stdin=json.dumps(pod))
    try:
        kubectl.run(
            ["wait", "-n", namespace, "--for=condition=Ready", f"pod/{name}", f"--timeout={START_TIMEOUT}"],
            request_timeout=None,
        )
        kubectl.run(["cp", "-n", namespace, "-c", CONTAINER, f"{name}:{source}", directory], request_timeout=None)
    except KeyboardInterrupt:
        say(f"Stopped; {directory} may be incomplete")
        return INTERRUPTED
    finally:
        kubectl.run(["delete", "pod", name, "-n", namespace, "--ignore-not-found", "--wait=false"])
    say(f"Copied {source} to {directory}/")
    return 0
