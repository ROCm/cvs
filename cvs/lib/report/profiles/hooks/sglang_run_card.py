'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Unified SGLang run-card hook for all single / distributed / disagg suite stems.
'''

from __future__ import annotations

from typing import Any, List, Tuple

from cvs.lib.inference.sglang.sglang_common import as_node_list, assign_disagg_pd_roles
from cvs.lib.report.rundeck.config_builder import provenance_link_rows, thresholds_run_card_row


def _format_nodes(raw: Any) -> str:
    if not raw:
        return "\u2014"
    hosts = as_node_list(raw)
    return ", ".join(hosts) if hosts else "\u2014"


def sglang_run_card_display(variant: Any, provenance: dict) -> List[Tuple[str, str, bool]]:
    """Topology-aware run card shared by every SGLang suite entry point."""
    server = variant.server_params
    hosts = list(variant.hosts)
    rows: List[Tuple[str, str, bool]] = [
        ("Model", server.model, False),
        ("GPU", variant.gpu_arch, False),
    ]

    if variant.mode == "disaggregated" and hosts:
        roles = assign_disagg_pd_roles(hosts, server.nnodes)
        rows.extend(
            [
                ("Prefill nodes", _format_nodes(roles["prefill_node_list"]), False),
                ("Decode nodes", _format_nodes(roles["decode_node_list"]), False),
                ("Proxy router", _format_nodes(roles["proxy_router_node"]), False),
                ("Benchmark node", _format_nodes(roles["benchmark_serv_node"]), False),
            ]
        )
    elif server.nnodes not in (1, None):
        rows.extend(
            [
                ("Server nodes", _format_nodes(hosts), False),
                ("nnodes", str(server.nnodes), False),
                ("Benchmark node", _format_nodes(hosts[:1]), False),
            ]
        )
    else:
        rows.append(("Benchmark node", _format_nodes(hosts), False))

    rows.append(("TP", str(server.tp), False))
    if server.ep:
        rows.append(("EP", str(server.tp), False))
    else:
        rows.append(("PP", str(server.pp), False))
    rows.append(thresholds_run_card_row(variant))
    rows.extend(provenance_link_rows(provenance))
    return rows


__all__ = ["sglang_run_card_display"]
