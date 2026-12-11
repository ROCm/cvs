'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Adapt PyTorch Vision per-sweep results into the shared training Run Deck.
'''

import re

from cvs.lib.training.pytorch_common.rundeck import flat_train_res, sweep_record
from cvs.lib.training.pytorch_vision.utils.metrics import METRICS

_TOKEN_RE = re.compile(r"([A-Za-z_]+)=([^,]+)")


def _data_label(sweep):
    mode = str(getattr(sweep, "data_mode", "") or "")
    if mode != "rocal":
        return mode
    device = str(getattr(sweep, "rocal_device", "") or "gpu").upper()
    return f"rocAL-{device}"


def vision_cell_dimensions(variant_config, sweep_name):
    """Parse a vision sweep into deck cell dimensions.

    Tokenized sweep names carry the axes, for example
    ``MODEL=resnet50,PRECISION=BF16,MBS=128,GA=1,RES=224,DATA=rocAL-GPU``.
    Smoke and scorecard names such as ``W1-SMOKE-ROCAL-GPU-STANDARD`` do not,
    so missing tokens are filled from the sweep record on the variant.
    """
    tokens = {key.upper(): value.strip() for key, value in _TOKEN_RE.findall(str(sweep_name or ""))}
    dims = {
        "model": tokens.get("MODEL") or "",
        "precision": tokens.get("PRECISION") or "",
        "mbs": tokens.get("MBS") or "",
        "ga": tokens.get("GA") or "",
        "res": tokens.get("RES") or "",
        "data": tokens.get("DATA") or "",
    }
    sweep = sweep_record(variant_config, sweep_name)
    if sweep is None:
        return dims
    fallback = {
        "model": getattr(sweep, "model", "") or "",
        "precision": getattr(sweep, "precision", "") or "",
        "mbs": getattr(sweep, "batch_size", "") or "",
        "ga": getattr(sweep, "gradient_accumulation_steps", "") or "",
        "res": getattr(sweep, "image_size", "") or "",
        "data": _data_label(sweep),
    }
    for key, value in fallback.items():
        if not dims[key] and value not in ("", None):
            dims[key] = str(value)
    return dims


def flat_train_res_from_vision(training_results, loss_series=None):
    """The training Run Deck's flat ``train_res_dict`` for vision sweep results."""
    return flat_train_res(training_results, METRICS, loss_series)
