'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Run-card hooks of the PyTorch Vision and PyTorch Training suites for the training Run Deck.
'''

from cvs.lib.report.rundeck.config_builder import provenance_link_rows, thresholds_run_card_row

_DASH = "\u2014"


def _image_name(variant):
    container = getattr(variant, "container", None)
    image = getattr(container, "image", None) if container is not None else None
    if isinstance(container, dict):
        image = container.get("image")
    return str(image or _DASH)


def _model_id(variant):
    """The variant's model, or the distinct models of its enabled sweeps when each sweep names its own."""
    model = getattr(variant, "model", None)
    model_id = getattr(model, "id", None) if model is not None else None
    if model_id:
        return str(model_id)
    enabled = getattr(getattr(variant, "training", None), "enabled_sweeps", None)
    models = dict.fromkeys(str(sweep.model) for sweep in (enabled() if callable(enabled) else []) if sweep.model)
    return ", ".join(models) or _DASH


def _mode(variant):
    training = getattr(variant, "training", None)
    if training is not None and getattr(training, "distributed", False):
        return "distributed"
    return "single-node"


def _workload(variant):
    training = getattr(variant, "training", None)
    return str(getattr(training, "workload", None) or _DASH)


def _run_card_rows(variant, provenance, framework):
    rows = [
        ("Workload", _workload(variant), False),
        ("Model", _model_id(variant), False),
        ("GPU", str(getattr(variant, "gpu_arch", None) or getattr(variant, "gpu_name", None) or _DASH), False),
        ("Framework", framework, False),
        ("Mode", _mode(variant), False),
        ("Image", _image_name(variant), False),
        thresholds_run_card_row(variant),
    ]
    rows.extend(provenance_link_rows(provenance or {}))
    return rows


def pytorch_vision_run_card_display(variant, provenance):
    return _run_card_rows(variant, provenance, "PyTorch Vision")


def pytorch_training_run_card_display(variant, provenance):
    return _run_card_rows(variant, provenance, "PyTorch Training")
