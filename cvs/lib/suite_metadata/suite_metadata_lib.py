'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Reads cvs/tests/suite_metadata.yaml: what each suite needs from the nodes it
runs on (host access, GPUs, NICs, SSH, ...). The keys describe the suite, not a
scheduler; each scheduler maps them to its own settings.
'''

import functools
import os
from collections import namedtuple

import yaml

SCHEMA_VERSION = 1
METADATA_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "tests", "suite_metadata.yaml"
)

NICS_NONE = "none"
NICS_PER_NODE = "per_node"
NICS_MULTI_NODE = "multi_node"
_NICS = (NICS_NONE, NICS_PER_NODE, NICS_MULTI_NODE)
_FLAGS = ("host_access", "gpus", "ssh", "installs", "host_software", "bmc")
_KEYS = _FLAGS + ("nics", "node_count")

SuiteMetadata = namedtuple("SuiteMetadata", ("name",) + _KEYS)
SuiteMetadata.__doc__ = """One suite's entry, with the defaults filled in.

node_count is a tuple of config keys, such as ("rccl", "mpi_params", "no_of_nodes"), or None.
"""


class MetadataError(ValueError):
    """A metadata file that cannot be read or does not follow the schema."""


def _check_values(where, values):
    if not isinstance(values, dict):
        raise MetadataError(f"{where}: expected a mapping of keys, got {values!r}")
    unknown = sorted(set(values) - set(_KEYS))
    if unknown:
        raise MetadataError(f"{where}: unknown keys {', '.join(unknown)}; the keys are {', '.join(_KEYS)}")
    for key in _FLAGS:
        if key in values and not isinstance(values[key], bool):
            raise MetadataError(f"{where}: {key} must be true or false, got {values[key]!r}")
    if "nics" in values and values["nics"] not in _NICS:
        raise MetadataError(f"{where}: nics must be one of {', '.join(_NICS)}, got {values['nics']!r}")
    node_count = values.get("node_count")
    if node_count is not None and (not isinstance(node_count, str) or not all(node_count.split("."))):
        raise MetadataError(f"{where}: node_count must be a dotted config key such as a.b.c, got {node_count!r}")


def _entry(name, defaults, values):
    merged = dict(defaults, **values)
    node_count = merged["node_count"]
    merged["node_count"] = tuple(node_count.split(".")) if node_count else None
    return SuiteMetadata(name=name, **merged)


@functools.lru_cache(maxsize=None)
def load(path=METADATA_FILE):
    """Every suite's metadata from path, as {name: SuiteMetadata}; raise MetadataError on any schema error."""
    try:
        with open(path) as handle:
            data = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise MetadataError(f"{path}: {exc}") from None
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise MetadataError(f"{path}: expected schema_version: {SCHEMA_VERSION}")
    defaults = data.get("defaults")
    _check_values(f"{path}: defaults", defaults)
    missing = sorted(set(_KEYS) - set(defaults))
    if missing:
        raise MetadataError(f"{path}: defaults must set every key; missing {', '.join(missing)}")
    suites = data.get("suites")
    if not isinstance(suites, dict) or not suites:
        raise MetadataError(f"{path}: expected a suites mapping")
    for name, values in suites.items():
        _check_values(f"{path}: suite {name}", values)
    return {name: _entry(name, defaults, values) for name, values in suites.items()}


def lookup(name, path=METADATA_FILE):
    """The SuiteMetadata for a `cvs list` name, or None when the file has no entry for it."""
    return load(path).get(name)
