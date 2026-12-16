'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Command-line flag rendering and container merging shared by the serving suites.
'''

import copy
import json

from cvs.parsers.schemas import check_flags


def refuse_false(flags, section, allowed=frozenset()):
    for name, value in flags.items():
        if name in allowed:
            if not isinstance(value, bool):
                raise ValueError(f"{section}.{name} must be true or false")
        elif value is False:
            raise ValueError(f"{section}.{name}=false is ambiguous; omit it or use the option's negative flag")


def serialize_cli_options(options):
    """Serialize a snake_case option map into command-line flags; true writes a bare flag."""
    check_flags(options, "option", ())
    refuse_false(options, "option")
    argv = []
    for name, value in options.items():
        if value is None:
            continue
        flag = f"--{name.replace('_', '-')}"
        if value is True:
            argv.append(flag)
        elif isinstance(value, list):
            argv.extend([flag, *(str(item) for item in value)])
        elif isinstance(value, dict):
            argv.extend([flag, json.dumps(value, separators=(",", ":"))])
        else:
            argv.extend([flag, str(value)])
    return argv


def _deep_merge(base, override):
    if not (isinstance(base, dict) and isinstance(override, dict)):
        return override
    out = dict(base)
    for key, value in override.items():
        out[key] = _deep_merge(base[key], value) if key in base else value
    return out


def model_requires_hf_download(model):
    """True unless ``model`` is an absolute local checkpoint path (starting with ``/``).

    Shared by ATOM and SGLang so Hub-ID vs local-path checks stay in sync.
    """
    text = str(model or "").strip()
    return bool(text) and not text.startswith("/")


def merged_container(cluster_dict, config):
    """The cluster's container block with the config's merged over it, as a copy.

    Dicts merge by key; lists and scalars from the config replace the cluster's.
    """
    return copy.deepcopy(_deep_merge(cluster_dict.get("container") or {}, config.container.model_dump()))
