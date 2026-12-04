'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Load a shipped ATOM config in a unit test, with its ``<changeme>`` values filled in.
'''

import json
import re
import shutil
import tempfile
from pathlib import Path

from cvs.lib.inference.atom.atom_inference_config import load_inference_config

ATOM_CONFIG_DIR = Path(__file__).resolve().parents[4] / "input" / "config_file" / "inference" / "atom"
_CHANGEME = re.compile(r"<changeme(?:-[^<>]*)?>", re.IGNORECASE)
CLUSTER = {"username": "testuser"}


def shipped_config_paths():
    """The shipped config files, without the threshold files."""
    return sorted(path for path in ATOM_CONFIG_DIR.glob("*.json") if "threshold" not in path.name)


def shipped_profiles(name):
    """A shipped config's profile names, or ``[None]`` when it has none."""
    raw = json.loads((ATOM_CONFIG_DIR / name).read_text(encoding="utf-8"))
    return sorted(raw.get("profiles") or {}) or [None]


def load_shipped(name, profile=None, warn=False):
    """Load ``name`` from the shipped ATOM configs against a fixed cluster dict."""
    source = ATOM_CONFIG_DIR / name
    config_text = _CHANGEME.sub("filled", source.read_text(encoding="utf-8"))
    threshold_name = (json.loads(config_text).get("threshold_json") or "").strip()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / name
        target.write_text(config_text, encoding="utf-8")
        if threshold_name:
            shutil.copy(ATOM_CONFIG_DIR / threshold_name, Path(tmp) / threshold_name)
        return load_inference_config(target, CLUSTER, warn=warn, profile=profile)
