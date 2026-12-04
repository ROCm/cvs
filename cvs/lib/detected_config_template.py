'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Build the detection template for ``cvs generate detected_config_json`` from the configs.

The template lists every placeholder field the configs carry (a value holding a
``<changeme>`` variant, ``<auto-detect>`` or ``<detect>``) and says what detection
does with it. The fields come from scanning the configs, so the template never falls
behind them. Whether a field is a node fact is decided by whether CVS can read it: a
placeholder is detected when the caller has a reader for its key (a probe in
cvs/lib/host_facts.py or a cluster-file fact), and no config has to mark it. The
catalog below holds the decisions a reader cannot imply: which facts can have several
defensible answers, which fields are expected values, and which placeholders no node
can answer. A placeholder covered by none of these is reported as unclassified.
'''

import json
import os
import re

DETECT = '<detect>'
DETECT_AMBIGUOUS = '<detect-ambiguous>'
MEASURED_ONLY = '_measured_only'
NOT_DETECTED = '_not_detected'
UNCLASSIFIED = '_unclassified'
FIRMWARE_BLOCK = 'fw_dict'

# <changeme>, <changeme-models-mount>, <your-changeme>, <auto-detect> and <detect>.
PLACEHOLDER_RE = re.compile(r'<[^<>]*changeme[^<>]*>|<auto-detect>|<detect>', re.I)

# A healthy node can answer these more than one way (two NIC models of equal count,
# several usable GID indices, several front-end netdevs), so a human picks.
AMBIGUOUS_FACTS = frozenset(
    {
        'nic_link_interfaces',
        'preflight.connectivity_check.rdma.interfaces',
        'pci_realloc',
        'NCCL_IB_HCA',
        'MORI_RDMA_DEVICES',
        'NCCL_SOCKET_IFNAME',
        'GLOO_SOCKET_IFNAME',
        'GLOO_TCP_IFNAME',
        'TP_SOCKET_IFNAME',
        'NCCL_IB_GID_INDEX',
        'MC_GID_INDEX',
        'gid_index',
    }
)

# Expected-value fields state what every node must have. Writing a reading into a
# config would let the reference node set the bar: a node missing one of its eight
# backend NICs would make seven the requirement. So they are only recorded.
MEASURED_ONLY_FACTS = frozenset(
    {
        'nic_link_speed',
        'expected_rocm_version',
        'backend_nic_count',
        'expected_nic_count',
        'ifoe_fw_version',
        'ifoe_kmod_version',
    }
)

# Placeholder keys no node can answer, grouped by what answers them instead.
NOT_DETECTED_KEYS = {
    '_site_paths': (
        'shared_fs',
        'env_source_script',
        'install_dir',
        'ompi_install_dir',
        'rccl_tests_dir',
        'rccl_tests_install_dir',
        'checkpoint_dir',
        'cluster_key_private_path',
        'cluster_key_public_path',
        'models_dir',
    ),
    '_containers': ('image', 'volumes'),
    '_test_design': (
        'model',
        'training_iterations',
        'gpus_per_node',
        'benchmark_serv_node',
        'server_node_list',
        'NCCL_DEBUG',
        'NCCL_MIN_NCHANNELS',
        'NCCL_MAX_NCHANNELS',
    ),
    '_build_inputs': ('rccl_git_tag', 'rccl_tests_git_tag', 'arc_release_url', 'rack_config'),
    '_mpi': ('mpi_dir', 'mpi_oob_port'),
    '_thresholds': ('threshold_json',),
}

COMMENTS = {
    '_comment': (
        "Template for 'cvs generate detected_config_json', built from the placeholders in the configs "
        "by 'cvs generate detected_config_json --template <new path>'. Edit it and pass it with --template."
    ),
    '_comment_values': (
        "Each key's value is a directive. '<detect>' = read it from the reference node; when it cannot be "
        "read, the key is left out of the output and listed under _unavailable. '<detect-ambiguous>' = read "
        "it; a single answer is written as is, several as '<ambiguous a|b|c>' and none as "
        "'<ambiguous no-value-measured>', for a human to answer. A concrete value = written as is, without "
        "probing (pin a value by replacing the directive). A deleted key = not probed, so matching config "
        "placeholders stay for a human."
    ),
    '_comment_matching': (
        "A key with no dots names a config field by its leaf name, wherever it appears. A key with dots is "
        "an exact path, used where a leaf name means different things in different configs. Keys inside "
        "fw_dict are amd-smi firmware ids and fill the fw_dict block of a config (host.fw_dict)."
    ),
}

BLOCK_COMMENTS = {
    MEASURED_ONLY: (
        'Expected-value fields: a reading is recorded here in the output and never written into a suite '
        'config, so the reference node does not set the requirement.'
    ),
    NOT_DETECTED: 'Placeholder keys that are not node facts; they are answered in the acceptance manifest overrides.',
    UNCLASSIFIED: (
        'Placeholders no rule covers, with the configs that carry them. Add a probe for a node fact, or list '
        'the key in NOT_DETECTED_KEYS in cvs/lib/detected_config_template.py.'
    ),
}

# Operator guidance that belongs beside one key of the template.
KEY_COMMENTS = {
    'nic_pcie_speed': (
        'Delete nic_pcie_speed and nic_pcie_width on UALink parts such as MI450, where the NIC is not PCIe-attached.'
    ),
    'MASTER_ADDR': (
        "Taken from the cluster file's first node_dict entry: MASTER_ADDR is its vpc_ip when set; "
        'master_addr (MORI) must be one of the cluster hosts, so it is the node_dict key.'
    ),
}


class TemplateError(Exception):
    """A config that cannot be scanned."""


def _is_placeholder(value):
    return isinstance(value, str) and bool(PLACEHOLDER_RE.search(value))


def _walk_fields(node, path=''):
    """Yield ``(dotted path, is_placeholder)`` for every value; ``_`` keys are comments and skipped.

    A list of values is one field, a placeholder when any item is one; the objects
    in a list share the list's path.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if not str(key).startswith('_'):
                yield from _walk_fields(value, f'{path}.{key}' if path else str(key))
    elif isinstance(node, list):
        values = [value for value in node if not isinstance(value, (dict, list))]
        if values or not node:
            yield path, any(_is_placeholder(value) for value in values)
        for value in node:
            if isinstance(value, (dict, list)):
                yield from _walk_fields(value, path)
    elif path:
        yield path, _is_placeholder(node)


def config_files(config_roots):
    """Every ``.json`` file under the roots, in a stable order."""
    for root in config_roots:
        for dirpath, dirnames, files in os.walk(root):
            dirnames.sort()
            for name in sorted(files):
                if name.endswith('.json'):
                    yield os.path.join(dirpath, name)


def scan_configs(config_roots):
    """Yield ``(config file, dotted path, is_placeholder)`` for every field of every config."""
    for path in config_files(config_roots):
        try:
            with open(path) as f:
                config = json.load(f)
        except (OSError, ValueError) as exc:
            raise TemplateError(f'cannot read config {path}: {exc}') from exc
        for field, placeholder in _walk_fields(config):
            yield path, field, placeholder


def fact_key(config_path, fact_keys):
    """The fact key that fills a config field: ``fw_dict.<id>``, an exact dotted key, or a leaf name."""
    parts = config_path.split('.')
    if len(parts) >= 2 and parts[-2] == FIRMWARE_BLOCK:
        return f'{FIRMWARE_BLOCK}.{parts[-1]}'
    if config_path in fact_keys:
        return config_path
    return parts[-1] if parts[-1] in fact_keys else None


def not_detected_group(config_path):
    leaf = config_path.rsplit('.', 1)[-1]
    for group, keys in NOT_DETECTED_KEYS.items():
        if leaf in keys or config_path in keys:
            return group, leaf if leaf in keys else config_path
    return None, None


def build_template(config_roots, fact_keys):
    """Return ``(template, unclassified)`` for the configs under ``config_roots``.

    ``fact_keys`` are the keys a reader exists for, in the order the template lists
    them. ``unclassified`` maps each placeholder path no rule covers to its configs.
    """
    fact_keys = list(fact_keys)
    known = set(fact_keys)
    used, firmware, not_detected, unclassified = set(), [], {}, {}
    for config, path, placeholder in scan_configs(config_roots):
        key = fact_key(path, known)
        if key in MEASURED_ONLY_FACTS:
            used.add(key)
        if not placeholder or key in MEASURED_ONLY_FACTS:
            continue
        if key and key.startswith(f'{FIRMWARE_BLOCK}.'):
            if key not in firmware:
                firmware.append(key)
        elif key:
            used.add(key)
        else:
            group, name = not_detected_group(path)
            if group:
                not_detected.setdefault(group, set()).add(name)
            else:
                configs = unclassified.setdefault(path, [])
                configs.extend([config] if config not in configs else [])

    template = dict(COMMENTS)
    _add_keys(template, [k for k in fact_keys if k in used and k not in AMBIGUOUS_FACTS | MEASURED_ONLY_FACTS])
    if firmware:
        template[FIRMWARE_BLOCK] = {key.split('.', 1)[1]: DETECT for key in firmware}
    _add_keys(template, [k for k in fact_keys if k in used and k in AMBIGUOUS_FACTS])
    measured = [k for k in fact_keys if k in used and k in MEASURED_ONLY_FACTS]
    if measured:
        template[f'_comment{MEASURED_ONLY}'] = BLOCK_COMMENTS[MEASURED_ONLY]
        template[MEASURED_ONLY] = {key: DETECT for key in measured}
    if not_detected:
        template[f'_comment{NOT_DETECTED}'] = BLOCK_COMMENTS[NOT_DETECTED]
        template[NOT_DETECTED] = {g: sorted(not_detected[g]) for g in NOT_DETECTED_KEYS if g in not_detected}
    if unclassified:
        template[f'_comment{UNCLASSIFIED}'] = BLOCK_COMMENTS[UNCLASSIFIED]
        template[UNCLASSIFIED] = unclassified
    return template, unclassified


def _add_keys(template, keys):
    for key in keys:
        if key in KEY_COMMENTS:
            template[f'_comment_{key}'] = KEY_COMMENTS[key]
        template[key] = DETECT_AMBIGUOUS if key in AMBIGUOUS_FACTS else DETECT
