'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Run record for suite reports: when a run started and finished, how long it took, and which nodes it used.
'''

import json
import time
from datetime import datetime, timezone

from _pytest.stash import StashKey

from cvs.lib import globals

log = globals.log

_RUN_START_KEY = StashKey()

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S UTC"


def mark_run_started(config, wall_clock=None, monotonic=None):
    """Remember the session start; the first call wins so a re-run hook cannot move it."""
    if _RUN_START_KEY in config.stash:
        return
    started = wall_clock if wall_clock is not None else datetime.now(timezone.utc)
    config.stash[_RUN_START_KEY] = (started, monotonic if monotonic is not None else time.monotonic())


def cluster_file_nodes(cluster_file):
    """Node names from the cluster file's node_dict, sorted; empty when the file is missing or unreadable."""
    if not cluster_file:
        return []
    try:
        with open(cluster_file, encoding="utf-8") as handle:
            node_dict = json.load(handle).get("node_dict") or {}
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("Run record: cannot read nodes from cluster file %s: %s", cluster_file, exc)
        return []
    return sorted(str(node) for node in node_dict) if isinstance(node_dict, dict) else []


def run_record_fields(config, cluster_file=None, wall_clock=None, monotonic=None, nodes=None):
    """Provenance fields for the run so far; call at publish time, which is the end of the run.

    Elapsed time uses the monotonic clock so a wall-clock step during a long run does not skew it.
    """
    fields = {}
    stash = getattr(config, "stash", None)
    start = stash.get(_RUN_START_KEY, None) if stash is not None else None
    if start is not None:
        started, started_mono = start
        finished = wall_clock if wall_clock is not None else datetime.now(timezone.utc)
        elapsed = max(0, int(round((monotonic if monotonic is not None else time.monotonic()) - started_mono)))
        fields["run_started_at"] = started.strftime(TIMESTAMP_FORMAT)
        fields["run_finished_at"] = finished.strftime(TIMESTAMP_FORMAT)
        fields["run_elapsed_s"] = str(elapsed)
    nodes = (
        [node for node in nodes.split(",") if node]
        if isinstance(nodes, str) and nodes
        else cluster_file_nodes(cluster_file)
    )
    if nodes:
        fields["run_nodes"] = ",".join(nodes)
        fields["run_node_count"] = str(len(nodes))
    return fields


def elapsed_text(seconds):
    """Render seconds as e.g. '2 h 03 min 05 s'; an unparseable value is returned unchanged."""
    try:
        total = int(seconds)
    except (TypeError, ValueError):
        return str(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min {secs:02d} s"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


_ROLE_NODE_ROWS = (("prefill_nodes", "Prefill nodes"), ("decode_nodes", "Decode nodes"))
_NODES_SHOWN = 8


def _split_nodes(value):
    return [node for node in str(value).split(",") if node]


def _nodes_text(nodes):
    shown = ", ".join(nodes[:_NODES_SHOWN])
    if len(nodes) > _NODES_SHOWN:
        shown += f", … +{len(nodes) - _NODES_SHOWN} more"
    return shown


def run_record_rows(provenance):
    """Run-card rows for the run record fields present in ``provenance``."""
    rows = []
    if provenance.get("run_started_at"):
        rows.append(("Started", str(provenance["run_started_at"]), False))
    if provenance.get("run_finished_at"):
        rows.append(("Finished", str(provenance["run_finished_at"]), False))
    if provenance.get("run_elapsed_s") not in (None, ""):
        rows.append(("Elapsed", elapsed_text(provenance["run_elapsed_s"]), False))
    if provenance.get("run_nodes"):
        nodes = _split_nodes(provenance["run_nodes"])
        rows.append(("Node set", f"{len(nodes)}: {_nodes_text(nodes)}", False))
    for key, label in _ROLE_NODE_ROWS:
        if provenance.get(key):
            rows.append((label, _nodes_text(_split_nodes(provenance[key])), False))
    return rows


__all__ = [
    "TIMESTAMP_FORMAT",
    "cluster_file_nodes",
    "elapsed_text",
    "mark_run_started",
    "run_record_fields",
    "run_record_rows",
]
