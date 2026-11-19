'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

GPU model and ROCm version of the nodes a suite ran on, for every Run Deck's run card.

They are read once per pytest session, through the cluster handle of the first test
that has one, so no suite needs a test of its own. Reading them never fails the run:
a value that cannot be read shows as "unknown".
'''

from collections import Counter

from cvs.lib import globals

log = globals.log

UNKNOWN = "unknown"
HANDLE_FIXTURES = ("orch", "phdl")
RUN_CARD_ROWS = (("GPU model", "gpu_model"), ("ROCm version", "rocm_version"))
_CONFIG_ATTR = "_cvs_platform"


def summarize(values):
    '''One value for the run card: the value every node shares, or each value with its node count.'''
    counts = Counter(value or UNKNOWN for value in values)
    if not counts:
        return UNKNOWN
    if len(counts) == 1:
        return next(iter(counts))
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join("%s (%d node%s)" % (value, count, "" if count == 1 else "s") for value, count in ordered)


def collect_platform(handle):
    '''``{"gpu_model": ..., "rocm_version": ...}`` across every node ``handle`` reaches.'''
    from cvs.lib.support_matrix.support_matrix_lib import detect_platform

    nodes = detect_platform(handle).values()
    return {
        "gpu_model": summarize((node.get("arch") or "").upper() for node in nodes),
        "rocm_version": summarize(node.get("rocm") for node in nodes),
    }


def record_platform_once(item):
    '''Read the platform through the cluster handle of ``item``, the first time a test in the session has one.'''
    config = item.config
    if hasattr(config, _CONFIG_ATTR):
        return
    funcargs = getattr(item, "funcargs", None) or {}
    handle = next((funcargs[name] for name in HANDLE_FIXTURES if name in funcargs), None)
    if handle is None or not hasattr(handle, "exec"):
        return
    setattr(config, _CONFIG_ATTR, {})
    try:
        platform = collect_platform(handle)
    except Exception as exc:
        log.warning("Could not read the GPU model and ROCm version for the Run Deck: %s", exc)
        setattr(config, _CONFIG_ATTR, {key: UNKNOWN for _label, key in RUN_CARD_ROWS})
        return
    log.info("Run Deck platform: GPU model %s, ROCm version %s", platform["gpu_model"], platform["rocm_version"])
    setattr(config, _CONFIG_ATTR, platform)


def add_platform_rows(rows, provenance):
    '''``rows`` plus the platform rows recorded in ``provenance`` that ``rows`` does not already show.'''
    rows = list(rows)
    shown = {row[0] for row in rows}
    for label, key in RUN_CARD_ROWS:
        if provenance.get(key) and label not in shown:
            rows.append((label, str(provenance[key]), False))
    return rows


def recorded_platform(config):
    '''The platform read in this session, or an empty dict when none was read.'''
    return dict(getattr(config, _CONFIG_ATTR, None) or {})
