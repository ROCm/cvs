'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Unified SGLang run-card hook for all single / distributed / disagg suite stems.
'''

from __future__ import annotations

from typing import Any, List, Tuple

from cvs.lib.inference.sglang.sglang_common import as_node_list, resolve_server_node_list, wide_ep_enabled
from cvs.lib.report.rundeck.config_builder import provenance_link_rows, thresholds_run_card_row


def _format_nodes(raw: Any) -> str:
    if not raw:
        return "\u2014"
    hosts = as_node_list(raw)
    return ", ".join(hosts) if hosts else "\u2014"


def sglang_run_card_display(variant: Any, provenance: dict) -> List[Tuple[str, str, bool]]:
    """Topology-aware run card shared by every SGLang suite entry point."""
    bp = getattr(variant, "bp_dict", None) or {}
    inf = getattr(variant, "inference", None) or {}
    server_params = getattr(variant, "server_params", None)
    model = server_params.model if server_params is not None else variant.model.id
    rows: List[Tuple[str, str, bool]] = [
        ("Model", model, False),
        ("GPU", variant.gpu_arch, False),
    ]

    if inf.get("prefill_node_list") or inf.get("decode_node_list") or inf.get("proxy_router_node"):
        rows.extend(
            [
                ("Prefill nodes", _format_nodes(inf.get("prefill_node_list")), False),
                ("Decode nodes", _format_nodes(inf.get("decode_node_list")), False),
                ("Proxy router", _format_nodes(inf.get("proxy_router_node")), False),
                ("Benchmark node", _format_nodes(inf.get("benchmark_serv_node")), False),
            ]
        )
    else:
        server_nodes = inf.get("_execution_hosts") or inf.get("server_node_list") or []
        if not server_nodes:
            try:
                server_nodes = resolve_server_node_list(inf)
            except ValueError:
                server_nodes = []
        nnodes = inf.get("nnodes", 1)
        if nnodes not in (1, "1", None):
            bench = inf.get("benchmark_serv_node") or (server_nodes[0] if server_nodes else None)
            rows.extend(
                [
                    ("Server nodes", ", ".join(server_nodes) if server_nodes else "\u2014", False),
                    ("nnodes", str(nnodes), False),
                    ("Benchmark node", _format_nodes(bench), False),
                ]
            )
        else:
            hosts = inf.get("_execution_hosts") or inf.get("benchmark_serv_node")
            rows.append(("Benchmark node", _format_nodes(hosts), False))

    rows.append(("TP", str(bp.get("tensor_parallelism", "-")), False))
    if wide_ep_enabled(inf):
        rows.append(("EP", str(bp.get("expert_parallelism", "-")), False))
    else:
        rows.append(("PP", str(bp.get("pipeline_parallelism", "-")), False))
    rows.append(thresholds_run_card_row(variant))
    rows.extend(provenance_link_rows(provenance))
    return rows


__all__ = ["sglang_run_card_display"]
