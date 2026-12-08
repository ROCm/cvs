'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

from cvs.k8s import suites
from cvs.k8s.facts import (
    GPUS_PER_NODE,
    LIMIT_RANGE,
    NETWORK_POLICY,
    NIC_RESOURCE,
    NODE_LABELS,
    PRIVILEGED,
    QUEUE,
    QUOTA_REMAINING,
    TOLERATIONS,
)
from cvs.k8s.kubectl import KubectlError
from cvs.k8s.resources import GPU_RESOURCE, parse_quantity

MIN_SERVER_VERSION = (1, 33)
POD_SECURITY_LABEL = "pod-security.kubernetes.io/enforce"
LOCAL_QUEUES = "localqueues.kueue.x-k8s.io"
# Node-condition taints come and go with the node's state; tolerating them would hide a sick node.
_TRANSIENT_TAINT_PREFIX = "node.kubernetes.io/"


class DiscoveryError(ValueError):
    """A cluster read that generate cannot do without. The message names the flag to pass instead."""


def discover(kubectl, spec, facts):
    """Fill facts (and spec.tolerations) from the cluster, read-only. Flags already in facts win.

    Returns warnings to print. Raises DiscoveryError when a needed read is refused or ambiguous.
    """
    suite = suites.lookup(spec.suite)
    try:
        version = kubectl.server_version()
    except KubectlError as exc:
        raise DiscoveryError(f"cannot reach the Kubernetes API server: {exc.detail}") from None
    if version < MIN_SERVER_VERSION:
        raise DiscoveryError(f"the cluster runs Kubernetes {version[0]}.{version[1]}; CVS needs 1.33 or later")
    if facts.is_default(PRIVILEGED):
        _read_namespace(kubectl, spec, facts)
    _read_nodes(kubectl, spec, suite, facts)
    _read_limits(kubectl, spec, facts)
    if facts.is_default(QUEUE):
        _read_queue(kubectl, spec, facts)
    warnings = []
    if facts.is_default(NETWORK_POLICY):
        allowed = _can_i(kubectl, "create", "networkpolicies", spec.namespace)
        facts.set(NETWORK_POLICY, allowed, f"auth can-i create networkpolicies: {'yes' if allowed else 'no'}")
        if not allowed:
            warnings.append("you may not create NetworkPolicies here; the run's pods get no ingress policy")
    return warnings


def _forbidden(what, flags):
    return DiscoveryError(f"cannot read {what} (a cluster-wide read needs a ClusterRoleBinding); pass {flags} instead")


def _read_namespace(kubectl, spec, facts):
    try:
        namespace = kubectl.get("namespace", spec.namespace)
    except KubectlError as exc:
        if exc.not_found:
            raise DiscoveryError(f"--namespace {spec.namespace}: no such namespace") from None
        if exc.forbidden:
            raise _forbidden(f"namespace {spec.namespace}", "--privileged or --no-privileged") from None
        raise DiscoveryError(str(exc)) from None
    level = namespace.get("metadata", {}).get("labels", {}).get(POD_SECURITY_LABEL)
    if level is None:
        facts.set(PRIVILEGED, True, f"namespace has no {POD_SECURITY_LABEL} label")
    else:
        facts.set(PRIVILEGED, level == "privileged", f"namespace label {POD_SECURITY_LABEL}={level}")


def _matches(node, spec):
    if spec.nodelist:
        return node["metadata"]["name"] in spec.nodelist
    labels = node["metadata"].get("labels", {})
    return all(labels.get(k) == v for k, v in spec.node_selector.items())


def _gpus(node):
    return int(node.get("status", {}).get("allocatable", {}).get(GPU_RESOURCE, 0))


def _read_nodes(kubectl, spec, suite, facts):
    infer_tolerations = not spec.tolerations
    infer_nic = suites.uses_nics(suite, spec.nodes) and facts.is_default(NIC_RESOURCE)
    try:
        nodes = kubectl.get("nodes")
    except KubectlError as exc:
        if not exc.forbidden:
            raise DiscoveryError(str(exc)) from None
        if not (infer_tolerations or infer_nic):
            return
        flags = ["--toleration"] * infer_tolerations + ["--nic-resource"] * infer_nic
        raise _forbidden("nodes", " and ".join(flags)) from None
    facts.set(NODE_LABELS, {n["metadata"]["name"]: n["metadata"].get("labels", {}) for n in nodes}, "nodes")
    candidates = [n for n in nodes if _matches(n, spec)]
    gpu_nodes = [n for n in candidates if _gpus(n) > 0]
    narrow = "--nodelist" if spec.nodelist else "--node-selector"
    if suite.gpus:
        counts = sorted({_gpus(n) for n in gpu_nodes})
        if not counts:
            where = f" among the nodes {narrow} selects" if spec.nodelist or spec.node_selector else ""
            raise DiscoveryError(f"no node offers {GPU_RESOURCE}{where}")
        if len(counts) > 1:
            listed = ", ".join(map(str, counts))
            raise DiscoveryError(f"the GPU nodes have different GPU counts ({listed}); narrow them with {narrow}")
        facts.set(GPUS_PER_NODE, counts[0], f"{GPU_RESOURCE} allocatable on {len(gpu_nodes)} nodes")
    pool = gpu_nodes or candidates
    if infer_tolerations and pool:
        _infer_tolerations(spec, pool, facts)
    if infer_nic:
        found = sorted({r for n in pool for r in n.get("status", {}).get("allocatable", {}) if _is_nic(r)})
        if len(found) > 1:
            raise DiscoveryError(f"the GPU nodes offer several NIC resources ({', '.join(found)}); pass --nic-resource")
        if found:
            facts.set(NIC_RESOURCE, found[0], "node allocatable")


def _is_nic(resource):
    return "/" in resource and resource != GPU_RESOURCE and ("rdma" in resource or resource.endswith("/nic"))


def _taints(node):
    return {
        (t["key"], t.get("value"), t["effect"])
        for t in node.get("spec", {}).get("taints", [])
        if not t["key"].startswith(_TRANSIENT_TAINT_PREFIX) and t["effect"] != "PreferNoSchedule"
    }


def _infer_tolerations(spec, pool, facts):
    shared = set.intersection(*(_taints(n) for n in pool))
    tolerations = []
    for key, value, effect in sorted(shared, key=lambda t: (t[0], t[1] or "", t[2])):
        if value:
            tolerations.append({"key": key, "operator": "Equal", "value": value, "effect": effect})
        else:
            tolerations.append({"key": key, "operator": "Exists", "effect": effect})
    if tolerations:
        spec.tolerations = tolerations
        shown = ", ".join(f"{t['key']}{'=' + t['value'] if 'value' in t else ''}:{t['effect']}" for t in tolerations)
        facts.set(TOLERATIONS, shown, f"taints shared by the {len(pool)} GPU nodes")


def _namespaced(kubectl, kind, spec):
    try:
        return kubectl.get(kind, namespace=spec.namespace)
    except KubectlError as exc:
        raise DiscoveryError(f"cannot read {kind} in namespace {spec.namespace}: {exc.detail}") from None


def _read_limits(kubectl, spec, facts):
    container_items = [
        item
        for limit_range in _namespaced(kubectl, "limitranges", spec)
        for item in limit_range.get("spec", {}).get("limits", [])
        if item.get("type") == "Container"
    ]
    if container_items:
        merged = {key: {} for key in ("max", "default", "min")}
        for item in container_items:
            for key, pick in (("max", min), ("default", min), ("min", max)):
                for name, value in item.get(key, {}).items():
                    old = merged[key].get(name)
                    merged[key][name] = value if old is None else pick(old, value, key=parse_quantity)
        facts.set(LIMIT_RANGE, {k: v for k, v in merged.items() if v}, "LimitRange")
    remaining = {}
    for quota in _namespaced(kubectl, "resourcequotas", spec):
        hard, used = quota.get("status", {}).get("hard", {}), quota.get("status", {}).get("used", {})
        for name in ("cpu", "memory"):
            key = f"limits.{name}"
            if key in hard:
                left = parse_quantity(hard[key]) - parse_quantity(used.get(key, "0"))
                if left <= 0:
                    raise DiscoveryError(
                        f"ResourceQuota {quota['metadata']['name']}: no {key} left in {spec.namespace}"
                    )
                remaining[name] = min(left, remaining.get(name, left))
    if remaining:
        shown = {n: f"{int(v * 1000)}m" if n == "cpu" else str(int(v)) for n, v in remaining.items()}
        facts.set(QUOTA_REMAINING, shown, "ResourceQuota")


def _read_queue(kubectl, spec, facts):
    try:
        queues = kubectl.get(LOCAL_QUEUES, namespace=spec.namespace)
    except KubectlError as exc:
        if exc.no_such_type:
            return
        raise DiscoveryError(f"cannot read Kueue LocalQueues in {spec.namespace}: {exc.detail}; pass --queue") from None
    names = sorted(q["metadata"]["name"] for q in queues)
    if len(names) > 1:
        raise DiscoveryError(
            f"namespace {spec.namespace} has several Kueue LocalQueues ({', '.join(names)}); pass --queue"
        )
    if names:
        facts.set(QUEUE, names[0], "the namespace's only LocalQueue")


def check_run(kubectl, spec, facts, objects):
    """Checks on the built manifest, before anything is applied. Returns warnings; raises DiscoveryError."""
    suite = suites.lookup(spec.suite)
    kinds = {o["kind"].lower() + "s" for o in objects if o["kind"] != "NetworkPolicy"}
    missing = [k for k in sorted(kinds | {"pods"}) if not _can_i(kubectl, "create", k, spec.namespace)]
    if missing:
        raise DiscoveryError(
            f"you may not create {', '.join(missing)} in namespace {spec.namespace}; "
            "ask the cluster administrator for a RoleBinding that allows it"
        )
    for flag, volume in (("--workspace", spec.workspace), ("--data", spec.data)):
        if volume and volume.kind == "pvc":
            _check_claim(kubectl, spec, flag, volume.value)
    _dry_run_pod(kubectl, objects[-1])
    return _capacity_warnings(kubectl, spec, suite, facts)


def _check_claim(kubectl, spec, flag, claim):
    try:
        pvc = kubectl.get("persistentvolumeclaim", claim, namespace=spec.namespace)
    except KubectlError as exc:
        if exc.not_found:
            raise DiscoveryError(f"{flag} pvc={claim}: no such claim in namespace {spec.namespace}") from None
        raise DiscoveryError(str(exc)) from None
    modes = pvc.get("status", {}).get("accessModes") or pvc.get("spec", {}).get("accessModes", [])
    if spec.nodes > 1 and "ReadWriteMany" not in modes:
        raise DiscoveryError(
            f"{flag} pvc={claim} is {', '.join(modes) or 'without an access mode'}; "
            "every pod of a multinode run mounts it, so it must be ReadWriteMany"
        )


def _dry_run_pod(kubectl, job):
    """A Job dry run admits pods that pod admission later refuses, so the template is tried as a Pod."""
    template = job["spec"]["template"]
    metadata = dict(template["metadata"], name=f"{job['metadata']['name']}-0", namespace=job["metadata"]["namespace"])
    try:
        kubectl.dry_run_create({"apiVersion": "v1", "kind": "Pod", "metadata": metadata, "spec": template["spec"]})
    except KubectlError as exc:
        reason = "\n".join(line for line in exc.detail.splitlines() if not line.startswith("Warning:"))
        raise DiscoveryError(
            f"the namespace refuses the run's pod: {reason}\n"
            "The usual fixes are --node-selector, --host-paths, --no-privileged or another namespace."
        ) from None


def _tolerated(taint, tolerations):
    for t in tolerations:
        if t.get("key") not in (None, "", taint["key"]) or t.get("effect") not in (None, "", taint["effect"]):
            continue
        if t.get("operator") == "Exists" or t.get("value") == taint.get("value"):
            return True
    return False


def _gpu_requests(pod):
    total = 0
    for container in pod.get("spec", {}).get("containers", []):
        resources = container.get("resources", {})
        total += int(
            resources.get("requests", {}).get(GPU_RESOURCE) or resources.get("limits", {}).get(GPU_RESOURCE) or 0
        )
    return total


def _capacity_warnings(kubectl, spec, suite, facts):
    """Warn when fewer matching nodes are free now than the run needs. Advice only: GPUs may free up."""
    try:
        nodes = kubectl.get("nodes")
        pods = kubectl.get("pods", all_namespaces=True, field_selector="status.phase!=Succeeded,status.phase!=Failed")
    except KubectlError as exc:
        if exc.forbidden:
            return ["cannot list nodes and pods in all namespaces, so free capacity was not checked"]
        raise DiscoveryError(str(exc)) from None
    used = {}
    for pod in pods:
        node = pod.get("spec", {}).get("nodeName")
        if node:
            used[node] = used.get(node, 0) + _gpu_requests(pod)
    need = facts.value(GPUS_PER_NODE) if suite.gpus else 0
    free = [
        n
        for n in nodes
        if _matches(n, spec)
        and not n.get("spec", {}).get("unschedulable")
        and all(
            _tolerated(t, spec.tolerations)
            for t in n.get("spec", {}).get("taints", [])
            if t["effect"] != "PreferNoSchedule"
        )
        and _gpus(n) - used.get(n["metadata"]["name"], 0) >= need
    ]
    if len(free) >= spec.nodes:
        return []
    return [
        f"only {len(free)} matching nodes can take a pod now ({need} free GPUs each); the run needs {spec.nodes}, "
        "so some pods stay Pending until nodes free up"
    ]


def _can_i(kubectl, verb, resource, namespace):
    try:
        return kubectl.can_i(verb, resource, namespace)
    except KubectlError as exc:
        raise DiscoveryError(str(exc)) from None
