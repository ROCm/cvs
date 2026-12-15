'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import time

import yaml

from cvs.k8s.naming import RUN_LABEL

POLL_SECONDS = 5
INDEX_LABEL = "batch.kubernetes.io/job-completion-index"
INTERRUPTED = 130
_WAITING_PROBLEMS = ("ErrImagePull", "ImagePullBackOff", "InvalidImageName", "CreateContainerConfigError")


class ApplyError(RuntimeError):
    """A manifest or run that apply cannot follow."""


def load_job(path):
    """The Job of a manifest written by cvs k8s-job generate."""
    try:
        with open(path) as handle:
            objects = [o for o in yaml.safe_load_all(handle) if o]
    except (OSError, yaml.YAMLError) as exc:
        raise ApplyError(f"{path}: {exc}") from None
    jobs = [o for o in objects if o.get("kind") == "Job" and RUN_LABEL in o.get("metadata", {}).get("labels", {})]
    if len(jobs) != 1:
        raise ApplyError(f"{path}: not a manifest from cvs k8s-job generate (expected one Job labelled {RUN_LABEL})")
    return jobs[0]


def _pod_lines(pod):
    name, status = pod["metadata"]["name"], pod.get("status", {})
    lines = [f"{name}: {status.get('phase', 'Unknown')}"]
    for condition in status.get("conditions", []):
        if condition.get("type") == "PodScheduled" and condition.get("status") == "False":
            lines.append(f"{name}: not scheduled: {condition.get('message', '')}")
    for container in status.get("containerStatuses", []):
        waiting, terminated = container["state"].get("waiting", {}), container["state"].get("terminated", {})
        if waiting.get("reason") in _WAITING_PROBLEMS:
            lines.append(f"{name}: {container['name']}: {waiting['reason']}: {waiting.get('message', '')}")
        if terminated.get("message"):
            lines.append(f"{name}: {container['name']} exited {terminated['exitCode']}: {terminated['message']}")
    return lines


def _finished(job):
    for condition in job.get("status", {}).get("conditions", []):
        if condition["type"] in ("Complete", "Failed") and condition["status"] == "True":
            return condition
    return None


def _leader_code(pods):
    for pod in pods:
        if pod["metadata"]["labels"].get(INDEX_LABEL) == "0":
            for container in pod["status"].get("containerStatuses", []):
                if container["name"] == "cvs" and "terminated" in container["state"]:
                    return int(container["state"]["terminated"]["exitCode"])
    raise ApplyError("the Job ended, but the leader pod (index 0) and its exit code are gone")


def apply_run(kubectl, path, keep=False, say=print, sleep=time.sleep):
    """Apply and follow one run; return pytest's exit code from the leader pod."""
    job = load_job(path)
    name, namespace = job["metadata"]["name"], job["metadata"]["namespace"]
    kubectl.run(["apply", "-f", path])
    say(f"Applied job {name}; following it, Ctrl-C to stop watching")
    seen = set()
    try:
        while True:
            current = kubectl.get("job", name, namespace=namespace)
            pods = kubectl.get("pods", namespace=namespace, selector=f"job-name={name}")
            for pod in sorted(pods, key=lambda p: p["metadata"]["name"]):
                for line in _pod_lines(pod):
                    if line not in seen:
                        seen.add(line)
                        say(line)
            finished = _finished(current)
            if finished:
                break
            sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        say(f"Stopped watching; the run goes on. Delete it with: kubectl delete -f {path}")
        return INTERRUPTED
    code = _leader_code(pods)
    failed = current["status"].get("failedIndexes", "none")
    say(f"Job {finished['type']}: {finished.get('message', '')} (failed indexes: {failed}; leader exited {code})")
    say(f"Collect the results: cvs k8s-job collect-results {path}")
    if keep:
        say(f"Kept the run (--keep); delete it with: kubectl delete -f {path}")
    else:
        kubectl.run(["delete", "-f", path, "--ignore-not-found", "--wait=false"])
    return code
