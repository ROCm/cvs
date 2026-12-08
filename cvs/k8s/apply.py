'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import time

import yaml

from cvs.k8s.discovery import dry_run_pod
from cvs.k8s.kubectl import KubectlError
from cvs.k8s.naming import RUN_LABEL

POLL_SECONDS = 5
INDEX_LABEL = "batch.kubernetes.io/job-completion-index"
INTERRUPTED = 130
_WAITING_PROBLEMS = ("ErrImagePull", "ImagePullBackOff", "InvalidImageName", "CreateContainerConfigError")


class ApplyError(RuntimeError):
    """A manifest or run that apply cannot follow."""


def load_manifest(path):
    """The objects of a manifest written by cvs k8s-job generate, and its Job."""
    try:
        with open(path) as handle:
            objects = [o for o in yaml.safe_load_all(handle) if o]
    except (OSError, yaml.YAMLError) as exc:
        raise ApplyError(f"{path}: {exc}") from None
    jobs = [o for o in objects if o.get("kind") == "Job" and RUN_LABEL in o.get("metadata", {}).get("labels", {})]
    if len(jobs) != 1:
        raise ApplyError(f"{path}: not a manifest from cvs k8s-job generate (expected one Job labelled {RUN_LABEL})")
    return objects, jobs[0]


def results_location(job):
    """Where the run directory is, from the user's side of the workspace volume."""
    pod = job["spec"]["template"]["spec"]
    volume = next(v for v in pod["volumes"] if v["name"] == "workspace")
    mount = next(m for m in pod["containers"][0]["volumeMounts"] if m["name"] == "workspace")
    if "persistentVolumeClaim" in volume:
        where = f"PVC {volume['persistentVolumeClaim']['claimName']}"
    elif "nfs" in volume:
        where = f"NFS {volume['nfs']['server']}:{volume['nfs']['path']}"
    else:
        where = f"host path {volume['hostPath']['path']}"
    below = f"{mount['subPath']}/" if mount.get("subPath") else ""
    return f"{below}cvs_runs/{job['metadata']['labels'][RUN_LABEL]}/ on {where}"


def outcome(state, failed_indexes, leader_code, reason=""):
    """One line on how the run ended (design section 6.5)."""
    failed = [i for i in (failed_indexes or "").split(",") if i]
    workers = [i for i in failed if i != "0"]
    if state == "Complete":
        return "Job Complete: the tests ran and every pod exited normally"
    if not failed:
        return f"Job Failed: {reason or 'no index failed'}"
    if "0" not in failed:
        return f"Job Failed: worker indexes {','.join(workers)} died after testing started; the leader went on without them"
    if not workers:
        return f"Job Failed: the leader exited {leader_code}; the workers exited normally"
    return f"Job Failed: the leader exited {leader_code}, and worker indexes {','.join(workers)} failed with it"


def _pod_lines(pod):
    name, status = pod["metadata"]["name"], pod.get("status", {})
    lines = [f"{name}: {status.get('phase', 'Unknown')}"]
    for condition in status.get("conditions", []):
        if condition.get("type") == "PodScheduled" and condition.get("status") == "False":
            lines.append(f"{name}: not scheduled: {condition.get('message', condition.get('reason', ''))}")
    for container in status.get("containerStatuses", []) + status.get("initContainerStatuses", []):
        state = container.get("state", {})
        waiting, terminated = state.get("waiting", {}), state.get("terminated", {})
        if waiting.get("reason") in _WAITING_PROBLEMS:
            lines.append(f"{name}: {container['name']}: {waiting['reason']}: {waiting.get('message', '')}")
        if terminated.get("message"):
            lines.append(f"{name}: {container['name']} exited {terminated.get('exitCode')}: {terminated['message']}")
    return lines


def _finished(job):
    """(Complete or Failed, the condition's message), or None while the Job runs."""
    for condition in job.get("status", {}).get("conditions", []):
        if condition.get("type") in ("Complete", "Failed") and condition.get("status") == "True":
            return condition["type"], condition.get("message", condition.get("reason", ""))
    return None


def _leader_code(pods):
    for pod in pods:
        if pod["metadata"].get("labels", {}).get(INDEX_LABEL) == "0":
            for container in pod.get("status", {}).get("containerStatuses", []):
                if container["name"] == "cvs" and "terminated" in container.get("state", {}):
                    return int(container["state"]["terminated"]["exitCode"])
    raise ApplyError("the Job ended, but the leader pod (index 0) and its exit code are gone")


def _watch(kubectl, job, say, sleep):
    name, namespace = job["metadata"]["name"], job["metadata"]["namespace"]
    selector = f"{RUN_LABEL}={job['metadata']['labels'][RUN_LABEL]}"
    seen = set()
    while True:
        try:
            current = kubectl.get("job", name, namespace=namespace)
        except KubectlError as exc:
            if exc.not_found:
                raise ApplyError(f"job {name} is gone before apply saw it finish") from None
            raise
        pods = kubectl.get("pods", namespace=namespace, selector=selector)
        for pod in sorted(pods, key=lambda p: p["metadata"]["name"]):
            for line in _pod_lines(pod):
                if line not in seen:
                    seen.add(line)
                    say(line)
        finished = _finished(current)
        if finished:
            return finished, current.get("status", {}).get("failedIndexes"), _leader_code(pods)
        sleep(POLL_SECONDS)


def apply_run(kubectl, path, keep=False, say=print, sleep=time.sleep):
    """Check, apply and follow one run; return pytest's exit code from the leader."""
    _, job = load_manifest(path)
    dry_run_pod(kubectl, job)
    kubectl.run(["apply", "-f", path])
    run_id = job["metadata"]["labels"][RUN_LABEL]
    say(f"Applied run {run_id} (job {job['metadata']['name']}); following it, Ctrl-C to stop watching")
    try:
        (state, reason), failed_indexes, code = _watch(kubectl, job, say, sleep)
    except KeyboardInterrupt:
        say("Stopped watching; the run goes on. Delete it with either of:")
        say(f"  kubectl delete -f {path}")
        say(
            f"  kubectl delete job,service,configmap,networkpolicy -n {job['metadata']['namespace']} -l {RUN_LABEL}={run_id}"
        )
        return INTERRUPTED
    say(outcome(state, failed_indexes, code, reason))
    say(f"Failed indexes: {failed_indexes or 'none'}")
    say(f"Results: {results_location(job)}")
    if keep:
        say(f"Kept the run (--keep); delete it with: kubectl delete -f {path}")
    else:
        kubectl.run(["delete", "-f", path, "--ignore-not-found", "--wait=false"])
    return code
