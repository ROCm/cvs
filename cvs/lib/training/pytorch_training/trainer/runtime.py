"""Version report of the in-container LLM trainer."""

import contextlib
import importlib.metadata

import torch


def versions():
    out = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
    for name in ("transformers", "torchao", "accelerate"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            out[name] = importlib.metadata.version(name)
    return out
