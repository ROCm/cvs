'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import os

import cvs
from cvs.core import gpu_sku
from cvs.core.feature.status import enabled_switches, needed_switches
from cvs.core.orchestrators.factory import OrchestratorConfig
from cvs.core.scheduler import detect_scheduler, is_managed_compute
from cvs.lib.parallel.multiprocess_phandle import MultiProcessParallelHandle

GATE_SWITCH = "CVS_SUITE_GATE"
_OFF_VALUES = {"0", "off", "false", "no", "disable", "disabled"}
_PACKAGE_PARENT = os.path.dirname(os.path.dirname(cvs.__file__))


def gate_enabled():
    """False when CVS_SUITE_GATE turns the check off."""
    return os.environ.get(GATE_SWITCH, "").strip().lower() not in _OFF_VALUES


def _first_node_handle(cluster_file, log):
    config = OrchestratorConfig.from_configs(cluster_file)
    nodes = config.node_dict
    host = next(iter(nodes)) if isinstance(nodes, dict) else nodes[0].get("mgmt_ip")
    return MultiProcessParallelHandle(
        log,
        [host],
        user=config.get("username"),
        password=config.get("password"),
        pkey=config.get("priv_key_file"),
        host_key_check=False,
    )


def probe_platform(cluster_file, log):
    """(host, platform, ids): the GPU of this host inside a scheduler job step, else of the cluster file's first node.

    ``platform`` is None when the GPU cannot be identified; ``ids`` are its PCI IDs from gpu_sku.parse_asic.
    """
    if is_managed_compute():
        detected = gpu_sku.identify_local()
    else:
        handle = _first_node_handle(cluster_file, log)
        try:
            detected = gpu_sku.identify(handle)
        finally:
            handle.destroy_clients()
    host, facts = next(iter(detected.items()), (None, {}))
    return host, facts.get("sku"), {key: facts.get(key) for key in ("device_id", "subsystem_id")}


def _where(path):
    return os.path.relpath(path, _PACKAGE_PARENT) if path else "no metadata entry"


def refusal(metadata, suite, host, platform, scheduler, ids=None):
    """Why ``suite`` may not run on ``platform`` with ``scheduler``, or None when it may."""
    if platform is None:
        return f"cannot identify the GPU on {host or 'the first node'} ({gpu_sku.describe(ids or {})})"
    if platform not in metadata.platforms:
        return f"{platform} on {host} is not a known platform; known: {', '.join(metadata.platforms)}"
    parts = metadata.resolve(suite)
    p_status, p_source = parts["platforms"][platform]
    s_status, s_source = parts["schedulers"][scheduler]
    where = (
        f"{suite} is {p_status} on {platform} ({_where(p_source)}) and {s_status} on {scheduler} ({_where(s_source)})"
    )
    needed = needed_switches((p_status, s_status))
    if needed is None:
        return f"{where}; it does not run there"
    missing = sorted(needed - enabled_switches())
    if missing:
        return f"{where}; set {' '.join(f'{switch}=1' for switch in missing)} to run it"
    return None


def check_run(metadata, suite, cluster_file, log):
    """Return the error that refuses ``cvs run <suite>`` here, or None after printing why it may run.

    With CVS_SUITE_GATE off, a refusal is printed as a warning and None is returned.
    """
    scheduler = detect_scheduler().value
    try:
        host, platform, ids = probe_platform(cluster_file, log)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as e:
        host, platform, ids = None, None, None
        log.warning("suite gate: GPU probe failed: %s", e)
    reason = refusal(metadata, suite, host, platform, scheduler, ids)
    if reason is None:
        print(f"Suite gate: {suite} may run on {platform} with {scheduler}")
        return None
    if not gate_enabled():
        print(f"Warning: suite gate off ({GATE_SWITCH}): {reason}")
        return None
    return f"{reason}. Set {GATE_SWITCH}=OFF to run it anyway."
