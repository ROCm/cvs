'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import math
import re

GPU_RESOURCE = "amd.com/gpu"
CVS_REQUESTS = {"cpu": "1", "memory": "2Gi"}

_SUFFIXES = {
    "m": 1e-3,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
    "Ki": 2**10,
    "Mi": 2**20,
    "Gi": 2**30,
    "Ti": 2**40,
}
_QUANTITY_RE = re.compile(r"^(\d+(?:\.\d+)?)(m|k|M|G|T|Ki|Mi|Gi|Ti)?$")


def parse_quantity(text):
    """Kubernetes quantity to a number: cores for CPU ('500m' -> 0.5), bytes for memory ('2Gi')."""
    match = _QUANTITY_RE.match(str(text).strip())
    if not match:
        raise ValueError(f"not a Kubernetes quantity: {text!r}")
    number, suffix = match.groups()
    return float(number) * _SUFFIXES.get(suffix, 1)


def _share(name, remaining, pods):
    per_pod = parse_quantity(remaining) / pods
    if name == "cpu":
        return f"{int(per_pod * 1000)}m"
    return f"{int(per_pod // 2**20)}Mi"


def cvs_resources(gpus, pods, limit_range=None, quota_remaining=None):
    """Return (resources, cpu_count) for the cvs container.

    By default only a small request is set, so the container can use the whole
    node. Limits are set only when the namespace requires them:

    - quota_remaining: {'cpu': ..., 'memory': ...} still free under a quota that
      requires limits. Each pod gets an equal share as its limit.
    - limit_range: the LimitRange's Container item ({'max', 'default', 'min'}).
      The limit is its max, else its default; a request below its min is raised.

    A request above its limit is lowered to the limit. cpu_count is the CPU
    limit in whole cores (at least 1) for CVS_CPU_COUNT, or None.
    """
    limit_range = limit_range or {}
    quota_remaining = quota_remaining or {}
    requests = dict(CVS_REQUESTS)
    limits = {}
    for name in ("cpu", "memory"):
        if name in quota_remaining:
            limits[name] = _share(name, quota_remaining[name], pods)
        elif name in limit_range.get("max", {}):
            limits[name] = limit_range["max"][name]
        elif name in limit_range.get("default", {}):
            limits[name] = limit_range["default"][name]
        minimum = limit_range.get("min", {}).get(name)
        if minimum is not None and parse_quantity(requests[name]) < parse_quantity(minimum):
            requests[name] = minimum
        if name in limits and parse_quantity(requests[name]) > parse_quantity(limits[name]):
            requests[name] = limits[name]
    if gpus:
        limits[GPU_RESOURCE] = gpus
    resources = {"requests": requests}
    if limits:
        resources["limits"] = limits
    cpu_count = None
    if "cpu" in limits:
        cpu_count = max(1, math.floor(parse_quantity(limits["cpu"])))
    return resources, cpu_count
