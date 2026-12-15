'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

from cvs.k8s.facts import GPUS_PER_NODE, NIC_RESOURCE, QUEUE, TOLERATIONS
from cvs.k8s.kubectl import KubectlError
from cvs.k8s.manifest import GPU_RESOURCE

MIN_SERVER_VERSION = (1, 33)
POD_SECURITY_LABEL = "pod-security.kubernetes.io/enforce"
LOCAL_QUEUES = "localqueues.kueue.x-k8s.io"
# Node-condition taints come and go with the node's state; tolerating them would hide a sick node.
_TRANSIENT_TAINT_PREFIX = "node.kubernetes.io/"


class DiscoveryError(ValueError):
    """A cluster read that generate cannot do without. The message names the flag to pass instead."""


def discover(kubectl, spec, facts):
    """Fill facts and spec.tolerations from the cluster, read-only; flags already in facts win. Returns warnings."""
    try:
        version = kubectl.server_version()
        namespace = kubectl.get("namespace", spec.namespace)
    except KubectlError as exc:
        raise DiscoveryError(str(exc)) from None
    if version < MIN_SERVER_VERSION:
        raise DiscoveryError(f"the cluster runs Kubernetes {version[0]}.{version[1]}; CVS needs 1.33 or later")
    level = namespace["metadata"].get("labels", {}).get(POD_SECURITY_LABEL, "privileged")
    if level != "privileged":
        raise DiscoveryError(
            f"namespace {spec.namespace} has {POD_SECURITY_LABEL}={level}; "
            f"suite {spec.suite.name!r} checks the host and needs a namespace labelled {POD_SECURITY_LABEL}=privileged"
        )
    warnings = _read_nodes(kubectl, spec, facts)
    if facts.is_default(QUEUE):
        _read_queue(kubectl, spec, facts)
    return warnings


def _matches(node, spec):
    if spec.nodelist:
        return node["metadata"]["name"] in spec.nodelist
    labels = node["metadata"].get("labels", {})
    return all(labels.get(k) == v for k, v in (spec.node_selector or {}).items())


def _allocatable(node):
    return node.get("status", {}).get("allocatable", {})


def _read_nodes(kubectl, spec, facts):
    infer_tolerations = not spec.tolerations
    infer_nic = spec.suite.nics and facts.is_default(NIC_RESOURCE)
    try:
        nodes = kubectl.get("nodes")
    except KubectlError as exc:
        flags = ["--toleration"] * infer_tolerations + ["--nic-resource"] * infer_nic
        if exc.forbidden and not flags:
            return []
        raise DiscoveryError(f"{exc}; pass {' and '.join(flags)} instead" if exc.forbidden else str(exc)) from None
    candidates = [n for n in nodes if _matches(n, spec)]
    gpu_nodes = [n for n in candidates if int(_allocatable(n).get(GPU_RESOURCE, 0)) > 0]
    narrow = "--nodelist" if spec.nodelist else "--node-selector"
    if spec.suite.gpus:
        counts = sorted({int(_allocatable(n)[GPU_RESOURCE]) for n in gpu_nodes})
        if len(counts) != 1:
            raise DiscoveryError(
                f"expected one {GPU_RESOURCE} count on the selected nodes, found {counts}; use {narrow}"
            )
        facts.set(GPUS_PER_NODE, counts[0], f"{GPU_RESOURCE} allocatable on {len(gpu_nodes)} nodes")
    pool = gpu_nodes or candidates
    if infer_tolerations and pool:
        _infer_tolerations(spec, pool, facts)
    if infer_nic:
        found = sorted({r for n in pool for r in _allocatable(n) if "rdma" in r or r.endswith("/nic")})
        if len(found) > 1:
            raise DiscoveryError(f"the nodes offer several NIC resources ({', '.join(found)}); pass --nic-resource")
        if found:
            facts.set(NIC_RESOURCE, found[0], "node allocatable")
    return _capacity_warnings(kubectl, spec, facts, pool)


def _gpu_requests(pod):
    resources = [c.get("resources", {}) for c in pod["spec"].get("containers", [])]
    return sum(
        int(r.get("requests", {}).get(GPU_RESOURCE) or r.get("limits", {}).get(GPU_RESOURCE) or 0) for r in resources
    )


def _capacity_warnings(kubectl, spec, facts, pool):
    """Advice only: busy GPUs may free up before the pods are scheduled."""
    need = facts.value(GPUS_PER_NODE) if spec.suite.gpus else 0
    used = {}
    if need:
        try:
            pods = kubectl.get(
                "pods", all_namespaces=True, field_selector="status.phase!=Succeeded,status.phase!=Failed"
            )
        except KubectlError as exc:
            return [f"cannot check free GPUs: {exc.detail}"]
        for pod in pods:
            node = pod["spec"].get("nodeName")
            used[node] = used.get(node, 0) + _gpu_requests(pod)
    free = [
        n
        for n in pool
        if not n.get("spec", {}).get("unschedulable")
        and int(_allocatable(n).get(GPU_RESOURCE, 0)) - used.get(n["metadata"]["name"], 0) >= need
    ]
    if len(free) >= spec.nodes:
        return []
    return [f"only {len(free)} selected nodes can take a pod now; the run needs {spec.nodes}, so some pods wait"]


def _taints(node):
    return {
        (t["key"], t.get("value"), t["effect"])
        for t in node.get("spec", {}).get("taints", [])
        if not t["key"].startswith(_TRANSIENT_TAINT_PREFIX) and t["effect"] != "PreferNoSchedule"
    }


def _infer_tolerations(spec, pool, facts):
    shared = sorted(set.intersection(*(_taints(n) for n in pool)), key=lambda t: (t[0], t[1] or "", t[2]))
    if not shared:
        return
    spec.tolerations = [
        {"key": k, "operator": "Equal", "value": v, "effect": e} if v else {"key": k, "operator": "Exists", "effect": e}
        for k, v, e in shared
    ]
    shown = ", ".join(f"{k}{'=' + v if v else ''}:{e}" for k, v, e in shared)
    facts.set(TOLERATIONS, shown, f"taints shared by the {len(pool)} selected nodes")


def _read_queue(kubectl, spec, facts):
    try:
        names = sorted(q["metadata"]["name"] for q in kubectl.get(LOCAL_QUEUES, namespace=spec.namespace))
    except KubectlError as exc:
        if exc.no_such_type:
            return
        raise DiscoveryError(f"{exc}; pass --queue") from None
    if len(names) > 1:
        raise DiscoveryError(
            f"namespace {spec.namespace} has several Kueue LocalQueues ({', '.join(names)}); pass --queue"
        )
    if names:
        facts.set(QUEUE, names[0], "the namespace's only LocalQueue")


def check_run(kubectl, spec, objects):
    """Before anything is applied: pvc claims exist, and the cluster admits the objects and the run's pod."""
    for flag, volume in (("--workspace", spec.workspace), ("--data", spec.data)):
        if volume and volume.kind == "pvc":
            _check_claim(kubectl, spec, flag, volume.value)
    job = objects[-1]
    template = job["spec"]["template"]
    metadata = dict(template["metadata"], name=f"{job['metadata']['name']}-0", namespace=job["metadata"]["namespace"])
    # A Job dry run admits pods that pod admission later refuses, so the template is also tried as a Pod.
    pod = {"apiVersion": "v1", "kind": "Pod", "metadata": metadata, "spec": template["spec"]}
    try:
        kubectl.dry_run_create(objects + [pod])
    except KubectlError as exc:
        reason = "\n".join(line for line in exc.detail.splitlines() if not line.startswith("Warning:"))
        raise DiscoveryError(f"the cluster refuses the run: {reason}") from None


def _check_claim(kubectl, spec, flag, claim):
    try:
        pvc = kubectl.get("persistentvolumeclaim", claim, namespace=spec.namespace)
    except KubectlError as exc:
        raise DiscoveryError(f"{flag} pvc={claim}: {exc.detail}") from None
    modes = pvc.get("status", {}).get("accessModes") or pvc["spec"].get("accessModes", [])
    if spec.nodes > 1 and "ReadWriteMany" not in modes:
        raise DiscoveryError(
            f"{flag} pvc={claim} is {', '.join(modes)}; every pod mounts it, so it must be ReadWriteMany"
        )
