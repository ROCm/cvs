'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

ATOM run-card hook for JSON deck profiles.
'''

from __future__ import annotations

from typing import Any, List, Tuple

from cvs.lib.inference.atom.atom_config_loader import gpu_arch_from_config_path, resolved_atom_image_pin
from cvs.lib.report.rundeck.config_builder import provenance_link_rows, thresholds_run_card_row


def _gpu_from_config_file(provenance):
    """The GPU in the config file name, or a dash when the file is not named ``{gpu}_atom_*``."""
    try:
        return gpu_arch_from_config_path(provenance.get("config_file") or "")
    except ValueError:
        return "\u2014"


def atom_run_card_display(variant: Any, provenance: dict) -> List[Tuple[str, str, bool]]:
    image = resolved_atom_image_pin(variant) or "\u2014"
    rows: List[Tuple[str, str, bool]] = [
        ("Model", variant.model_id, False),
        ("GPU", _gpu_from_config_file(provenance), False),
        ("Driver", variant.atom.driver, False),
        ("Image pin", image, False),
        ("TP", str(variant.server_params.tp), False),
        thresholds_run_card_row(variant),
    ]
    rows.extend(provenance_link_rows(provenance))
    return rows


__all__ = ["atom_run_card_display"]
