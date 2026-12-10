'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Adapt PyTorch Training per-sweep results into the shared training Run Deck.
'''

from cvs.lib.training.pytorch_common.rundeck import flat_train_res, sweep_record
from cvs.lib.training.pytorch_training.utils.metrics import METRICS


def training_cell_dimensions(variant_config, sweep_name):
    """Deck cell dimensions read from the sweep record on the variant."""
    sweep = sweep_record(variant_config, sweep_name)
    if sweep is None:
        return {"model": "", "precision": "", "seq": "", "mbs": "", "gbs": ""}
    batch = sweep.global_batch_size
    return {
        "model": str(sweep.model),
        "precision": str(sweep.precision),
        "seq": str(sweep.seq_len),
        "mbs": str(sweep.micro_batch_size),
        "gbs": str(batch) if batch is not None else f"GA{sweep.gradient_accumulation_steps}",
    }


def flat_train_res_from_training(training_results, loss_series=None):
    """The training Run Deck's flat ``train_res_dict`` for LLM sweep results."""
    return flat_train_res(training_results, METRICS, loss_series)
