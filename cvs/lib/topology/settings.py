"""Validate topology settings and record their resolved sources."""

import copy
import json
import os
import re

from cvs.lib import rdma_gid_lib
from cvs.lib.transferbench import multirank, tool

ENV_NICS = 'CVS_TOPO_NICS'
ENV_TB_BIN = 'CVS_TOPO_TB_BIN'
ENV_ROCM_PATH = 'CVS_TOPO_ROCM_PATH'
ENV_EXPECTED_GPUS = 'CVS_TOPO_EXPECTED_GPUS'
ENV_EXPECTED_NICS = 'CVS_TOPO_EXPECTED_NICS'
ENV_TB_PORT = 'CVS_TOPO_TB_PORT'
ENV_GID_INDEX = 'CVS_TOPO_GID_INDEX'
ENV_LAT_PORT = 'CVS_TOPO_LAT_PORT'
ENV_VARS = (
    ENV_NICS,
    ENV_TB_BIN,
    ENV_ROCM_PATH,
    ENV_EXPECTED_GPUS,
    ENV_EXPECTED_NICS,
    ENV_TB_PORT,
    ENV_GID_INDEX,
    ENV_LAT_PORT,
)
DEFAULT_TB_PORT = multirank.DEFAULT_SOCKET_MASTER_PORT
# Well clear of the ibperf suite's own perftest port range, so a latency run
# and an ibperf run on the same cluster cannot collide on a listening socket.
DEFAULT_LAT_PORT = 18515
DEFAULT_CONFIG = {
    'coverage': 'auto',
    'flag_below_pct_of_median': 90,
    'traffic_class': 'auto',
    'traceroute': False,
    'advanced': {
        'message_size': '64M',
        'queue_pairs': 4,
        'iterations': 10,
        'warmup_iterations': 3,
        # Unset by default: a fixed cap cannot track the work, so the run
        # derives one from the pairs it generates unless told otherwise.
        'timeout': None,
        'transferbench_env': {},
    },
}
TB_ENV_ALLOWLIST = (
    'NUM_CPU_DEVICES',
    'IP_ADDRESS_FAMILY',
    'ROCE_VERSION',
    'NIC_SERVICE_LEVEL',
    'NIC_RELAX_ORDER',
    'NIC_CHUNK_BYTES',
)


def message_size_bytes(value):
    """Byte count for a TransferBench size such as ``64M``, or None."""
    units = {'K': 1024, 'M': 1024**2, 'G': 1024**3}
    match = re.fullmatch(r'(\d+)([KMG]?)', value, re.IGNORECASE) if isinstance(value, str) else None
    if match:
        return int(match.group(1)) * units.get(match.group(2).upper(), 1)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class TopologySettingsError(ValueError):
    """A topology config or host override cannot be used."""


def validate_transferbench_env(env):
    """Accept only user-owned TransferBench environment variables."""
    path = 'topology_validation.advanced.transferbench_env'
    if not isinstance(env, dict):
        raise TopologySettingsError(f'{path} must be a mapping')
    result = {}
    for key, value in env.items():
        if isinstance(key, str) and key.startswith('_'):
            continue
        field = f'{path}.{key}'
        if key not in TB_ENV_ALLOWLIST:
            raise TopologySettingsError(f'{field} is unsupported; allowed: {", ".join(TB_ENV_ALLOWLIST)}')
        if value is None:
            raise TopologySettingsError(f'{field} must not be null')
        if key == 'NUM_CPU_DEVICES':
            try:
                value = tool.parse_cpu_device_count(value)
            except ValueError as exc:
                raise TopologySettingsError(f'{field}: {exc}') from exc
            if value is None:
                raise TopologySettingsError(f'{field} must be a positive CPU count')
        result[key] = str(value)
    return result


def load_topology_config(section):
    """Merge a topology section with defaults after validating every leaf."""
    if not isinstance(section, dict):
        raise TopologySettingsError('topology_validation must be a mapping')
    result = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in section.items():
        if key.startswith('_'):
            continue
        if key not in result:
            raise TopologySettingsError(f'topology_validation.{key} is unknown')
        if key == 'advanced':
            if not isinstance(value, dict):
                raise TopologySettingsError('topology_validation.advanced must be a mapping')
            for subkey, subvalue in value.items():
                if subkey.startswith('_'):
                    continue
                if subkey not in result['advanced']:
                    raise TopologySettingsError(f'topology_validation.advanced.{subkey} is unknown')
                result['advanced'][subkey] = subvalue
        else:
            result[key] = value
    checks = {
        'coverage': lambda v: v in ('full', 'quick', 'auto'),
        'flag_below_pct_of_median': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v <= 100,
        'traffic_class': lambda v: v == 'auto' or (type(v) is int and 0 <= v <= 255),
        'traceroute': lambda v: isinstance(v, bool),
        # TransferBench takes the byte count as argv and rejects a value that
        # is not a positive multiple of 4; 0 makes it sweep a range instead.
        'advanced.message_size': lambda v: (message_size_bytes(v) or 0) > 0 and message_size_bytes(v) % 4 == 0,
        'advanced.queue_pairs': lambda v: type(v) is int and v >= 1,
        'advanced.iterations': lambda v: type(v) is int and v >= 1,
        'advanced.warmup_iterations': lambda v: type(v) is int and v >= 0,
        'advanced.timeout': lambda v: v is None or (type(v) is int and v >= 1),
    }
    for path, check in checks.items():
        section_name, _, leaf = path.partition('.')
        value = result['advanced'][leaf] if leaf else result[section_name]
        if not check(value):
            if path == 'advanced.message_size':
                raise TopologySettingsError(
                    f'topology_validation.advanced.message_size is invalid: {value!r}; '
                    'use a byte count, optionally suffixed K, M or G, '
                    'that is greater than 0 and a multiple of 4 bytes'
                )
            raise TopologySettingsError(f'topology_validation.{path} is invalid: {value!r}')
    result['advanced']['transferbench_env'] = validate_transferbench_env(result['advanced']['transferbench_env'])
    return result


def read_env_overrides(environ=None):
    """Read shell-safe host overrides from the CVS process environment."""
    environ = os.environ if environ is None else environ
    result = {}
    for var in ENV_VARS:
        raw = environ.get(var, '')
        value = str(raw).strip()
        if not value:
            continue
        key = var.removeprefix('CVS_TOPO_')
        try:
            if var == ENV_NICS:
                parsed = re.split(r'[,\s]+', value)
                if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', name) for name in parsed):
                    raise ValueError('expected comma-separated RDMA device names')
                result[key] = list(dict.fromkeys(parsed))
            elif var in (ENV_TB_BIN, ENV_ROCM_PATH):
                if not re.fullmatch(r'/[A-Za-z0-9_./+@\-]*', value):
                    raise ValueError('expected an absolute shell-safe path')
                result[key] = value
            elif var in (ENV_TB_PORT, ENV_LAT_PORT):
                if not re.fullmatch(r'\d+', value) or not 1 <= int(value) <= 65535:
                    raise ValueError('expected port 1..65535')
                result[key] = int(value)
            elif var == ENV_GID_INDEX:
                # Validated by the same function that builds the sysfs path
                # from it, rather than by a second copy of the rule here.
                result[key] = rdma_gid_lib.normalize_gid_index(value)
            else:
                if not re.fullmatch(r'\d+', value) or int(value) < 1:
                    raise ValueError('expected a positive integer')
                result[key] = int(value)
        except ValueError as exc:
            raise TopologySettingsError(f'{var}={value!r} is invalid: {exc}') from exc
    return result


class ResolvedSettings:
    """Rows of resolved values and their source."""

    def __init__(self):
        self._rows = []

    def add(self, name, value, source, override=''):
        if source not in ('config', 'inferred', 'env', 'auto (detected)'):
            raise ValueError(f'invalid resolved settings source: {source}')
        self._rows.append({'name': name, 'value': str(value), 'source': source, 'override': override})

    def rows(self):
        return list(self._rows)

    def table(self):
        return {
            'headers': ['Setting', 'Value', 'Source', 'Override'],
            'rows': [[row[k] for k in ('name', 'value', 'source', 'override')] for row in self._rows],
        }


def summarize_per_node(values_by_node):
    """Collapse equal node values; retain node labels for differences."""
    if not values_by_node:
        return 'not resolved'
    values = list(values_by_node.values())
    if all(value == values[0] for value in values):
        return str(values[0])
    return '; '.join(f'{node}: {value}' for node, value in values_by_node.items())


def resolve_settings(config, env_overrides, inventory=None):
    """Build report rows for config, env and inferred settings."""
    settings = ResolvedSettings()
    settings.add(
        'advanced.transferbench_env', json.dumps(config['advanced']['transferbench_env'], sort_keys=True), 'config'
    )
    nodes = inventory.get('nodes', {}) if inventory else {}
    absent = 'not resolved (test_gpu_nic_pairing did not run)'

    def node_summary(field, formatter=str):
        if inventory is None:
            return absent
        return summarize_per_node({node: formatter(data.get(field)) for node, data in nodes.items()})

    settings.add(
        'ROCm path',
        env_overrides.get('ROCM_PATH') or (inventory or {}).get('rocm_path') or absent,
        'env' if 'ROCM_PATH' in env_overrides else 'inferred',
        ENV_ROCM_PATH,
    )
    settings.add(
        'TransferBench binary',
        node_summary('tb_binary'),
        'env' if 'TB_BIN' in env_overrides else 'inferred',
        ENV_TB_BIN,
    )
    cpu = config['advanced']['transferbench_env'].get('NUM_CPU_DEVICES')
    settings.add(
        'NUM_CPU_DEVICES',
        cpu or (absent if inventory is None else inventory.get('num_cpu_devices') or 'TransferBench default'),
        'config' if cpu else 'inferred',
        'advanced.transferbench_env.NUM_CPU_DEVICES',
    )
    source = 'env' if 'NICS' in env_overrides else 'inferred'
    settings.add('Backend NICs', node_summary('backend_nics', lambda v: ','.join(v or [])), source, ENV_NICS)
    settings.add(
        'Excluded NICs',
        node_summary('excluded_nics', lambda v: ', '.join(f"{entry['name']} ({entry['reason']})" for entry in v or [])),
        'inferred',
        ENV_NICS,
    )
    detected = {
        'EXPECTED_GPUS': (
            'Expected GPUs per node',
            ENV_EXPECTED_GPUS,
            lambda data: (data.get('topology') or {}).get('gpu_count'),
        ),
        'EXPECTED_NICS': (
            'Expected backend NICs per node',
            ENV_EXPECTED_NICS,
            lambda data: len(data.get('pairing_nics', [])),
        ),
    }
    for key, (label, var, count) in detected.items():
        if key in env_overrides:
            settings.add(label, env_overrides[key], 'env', var)
        elif inventory is None:
            settings.add(label, absent, 'auto (detected)', var)
        else:
            settings.add(
                label, summarize_per_node({node: count(data) for node, data in nodes.items()}), 'auto (detected)', var
            )
    return settings
