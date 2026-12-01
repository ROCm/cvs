'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import copy
import json
import os
import time

from cvs.k8s.apply import INTERRUPTED, ApplyError, load_manifest, pod_lines, results_location
from cvs.k8s.kubectl import KubectlError
from cvs.k8s.manifest import dump_manifest
from cvs.k8s.naming import RUN_LABEL

COLLECT_LABEL = "cvs.amd.com/collect"
CONTAINER = "collect"
POLL_SECONDS = 2
START_SECONDS = 300
# A forgotten collector holds no GPU, but should not live on.
DEADLINE_SECONDS = 3600


def run_directory(job):
    """The run directory inside a pod that mounts the workspace as the run did."""
    mount = _workspace_mount(job)
    return f"{mount['mountPath']}/cvs_runs/{job['metadata']['labels'][RUN_LABEL]}"


def _workspace_mount(job):
    return next(m for m in job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] if m["name"] == "workspace")


def collector_pod(job):
    """A pod with no GPU that mounts the run's workspace read-only, on the nodes the run could use."""
    run = job["spec"]["template"]["spec"]
    run_id = job["metadata"]["labels"][RUN_LABEL]
    mount = dict(copy.deepcopy(_workspace_mount(job)), readOnly=True)
    spec = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "enableServiceLinks": False,
        "activeDeadlineSeconds": DEADLINE_SECONDS,
        "terminationGracePeriodSeconds": 0,
        "containers": [
            {
                "name": CONTAINER,
                "image": run["containers"][0]["image"],
                "command": ["sleep", "infinity"],
                "resources": {"requests": {"cpu": "100m", "memory": "256Mi"}},
                "volumeMounts": [mount],
            }
        ],
        "volumes": [copy.deepcopy(v) for v in run["volumes"] if v["name"] == "workspace"],
    }
    for key in ("nodeSelector", "tolerations", "imagePullSecrets"):
        if key in run:
            spec[key] = copy.deepcopy(run[key])
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": f"{job['metadata']['name']}-collect",
            "namespace": job["metadata"]["namespace"],
            "labels": {COLLECT_LABEL: run_id},
        },
        "spec": spec,
    }


def _copy_command(pod, source, directory):
    meta = pod["metadata"]
    return ["cp", "-n", meta["namespace"], "-c", CONTAINER, f"{meta['name']}:{source}", directory]


def _wait_running(kubectl, pod, say, sleep):
    name, namespace = pod["metadata"]["name"], pod["metadata"]["namespace"]
    seen, waited = set(), 0
    while True:
        current = kubectl.get("pod", name, namespace=namespace)
        for line in pod_lines(current):
            if line not in seen:
                seen.add(line)
                say(line)
        phase = current.get("status", {}).get("phase")
        if phase == "Running":
            return
        if phase in ("Succeeded", "Failed"):
            raise ApplyError(f"collector pod {name} ended ({phase}) before the copy")
        if waited >= START_SECONDS:
            raise ApplyError(f"collector pod {name} is not running after {START_SECONDS} s")
        sleep(POLL_SECONDS)
        waited += POLL_SECONDS


def collect_results(kubectl, path, directory=None, say=print, sleep=time.sleep):
    """Copy the run directory from the workspace to <directory> (default ./<run-id>); return the exit code."""
    _, job = load_manifest(path)
    directory = directory or job["metadata"]["labels"][RUN_LABEL]
    if os.path.exists(directory):
        raise ApplyError(f"{directory} already exists; pass -d with a new directory")
    pod = collector_pod(job)
    name, namespace = pod["metadata"]["name"], pod["metadata"]["namespace"]
    source = run_directory(job)
    kubectl.run(["create", "-f", "-"], stdin=json.dumps(pod))
    try:
        _wait_running(kubectl, pod, say, sleep)
        try:
            kubectl.run(["exec", "-n", namespace, name, "-c", CONTAINER, "--", "test", "-d", source])
        except KubectlError:
            raise ApplyError(
                f"there is no {results_location(job)}: the run did not start, or its results were removed"
            ) from None
        kubectl.run(_copy_command(pod, source, directory), request_timeout=None)
    except KeyboardInterrupt:
        say(f"Stopped; {directory} may be incomplete")
        return INTERRUPTED
    finally:
        kubectl.run(["delete", "pod", name, "-n", namespace, "--ignore-not-found", "--wait=false"])
    say(f"Copied {results_location(job)} to {directory}/")
    return 0


def write_collector(path, output, directory=None, say=print):
    """Write the collector pod's manifest, for a user who runs the steps by hand."""
    _, job = load_manifest(path)
    pod = collector_pod(job)
    try:
        with open(output, "w") as handle:
            handle.write(dump_manifest([pod]))
    except OSError as exc:
        raise ApplyError(f"{output}: {exc.strerror}") from None
    meta = pod["metadata"]
    copy_args = _copy_command(pod, run_directory(job), directory or job["metadata"]["labels"][RUN_LABEL])
    say(f"Wrote {output}")
    say(f"Start it:  kubectl apply -f {output}")
    say(f"Wait:      kubectl wait -n {meta['namespace']} --for=condition=Ready pod/{meta['name']}")
    say(f"Copy:      kubectl {' '.join(copy_args)}")
    say(f"Delete it: kubectl delete -f {output}")
