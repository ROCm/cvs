'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

vLLM run-card hook: shows TP and EP for wide-EP runs, TP and PP otherwise.
'''

from __future__ import annotations

from typing import Any, List, Tuple

from cvs.lib.inference.vllm_wide_ep import wide_ep_enabled
from cvs.lib.report.rundeck.config_builder import provenance_link_rows, thresholds_run_card_row


def vllm_run_card_display(variant: Any, provenance: dict) -> List[Tuple[str, str, bool]]:
    """Run card rows for a vLLM run.

    Wide-EP runs spread experts over every GPU and use data-parallel attention
    instead of pipeline stages, so they show ``EP`` (equal to the total GPU count
    in ``tensor_parallel_size``) and no ``PP``. Other runs show ``PP``.
    """
    params = variant.server_params
    rows: List[Tuple[str, str, bool]] = [
        ("Model", params.model or "\u2014", False),
        ("GPU", getattr(variant, "gpu_arch", "\u2014"), False),
        thresholds_run_card_row(variant),
        ("TP", str(params.tensor_parallel_size), False),
    ]
    framework = getattr(variant, "framework", None)
    if framework:
        rows.insert(2, ("Framework", framework, False))
    if wide_ep_enabled(variant):
        rows.append(("EP", str(params.tensor_parallel_size), False))
    else:
        rows.append(("PP", str(params.pipeline_parallel_size), False))
    rows.extend(provenance_link_rows(provenance))
    return rows


__all__ = ["vllm_run_card_display"]
