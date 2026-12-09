'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Load a shipped ATOM config in a unit test, with its ``<changeme>`` values filled in.
'''

import tempfile
from pathlib import Path

from cvs.lib.inference.atom.atom_config_loader import load_variant
from cvs.unittests.support import write_filled_config

ATOM_CONFIG_DIR = Path(__file__).resolve().parents[4] / "input" / "config_file" / "inference" / "atom"
CLUSTER = {"username": "testuser"}


def shipped_config_paths():
    """The shipped config files, without the threshold files."""
    return sorted(path for path in ATOM_CONFIG_DIR.glob("*.json") if "threshold" not in path.name)


def load_shipped(name, warn=False):
    """Load ``name`` from the shipped ATOM configs against a fixed cluster dict."""
    with tempfile.TemporaryDirectory() as tmp:
        target = write_filled_config(ATOM_CONFIG_DIR / name, tmp)
        return load_variant(target, CLUSTER, warn=warn)
