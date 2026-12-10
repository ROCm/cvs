'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Version drift and version-matrix compliance for the platform suite.

A BKC is a row in the matrix, not a string read from the node. Comparison is
exact after trimming whitespace. A sentinel (unavailable, denied, N/A) never
matches a matrix value.
'''

import html
import json
import os
import re
import shlex

from cvs.lib import globals

log = globals.log

UNAVAILABLE = 'unavailable'
DENIED = 'denied'
NA = 'N/A'
SENTINELS = frozenset((UNAVAILABLE, DENIED, NA))
ENV_UNSET = None
_ENV_UNSET_TOKEN = 'CVS_ENV_UNSET'

# Per-node orch timeout. Four amd-smi calls, ipmitool, and ethtool -m are each
# bounded by `timeout` inside the script; 180s leaves headroom for the slowest
# of those on one node. A node that exceeds it is recorded unavailable.
ORCH_TIMEOUT = 180
_CMD_TIMEOUT = 20
# amd-smi queries every GPU and is slower than cat, ethtool, or ipmitool, so it gets its own,
# longer bound. Keep the two separate rather than lowering amd-smi to the shared value.
_AMD_SMI_TIMEOUT = 30

# system_vendor, product_name, board_vendor, and board_name are the DMI strings that say which OEM and board
# a BIOS or BMC version belongs to. bmc_vendor is the BMC manufacturer from ipmitool.
HOST_KEYS = (
    'os',
    'kernel',
    'system_vendor',
    'product_name',
    'board_vendor',
    'board_name',
    'bios',
    'bmc_vendor',
    'bmc',
    'rocm',
    'amdgpu',
    'amdsmi',
    'ifoe_fw',
    'ifoe_kmod',
)
_SCALAR_COMPONENT_KEYS = HOST_KEYS + ('gpu_ifwi',)
_COMPONENT_KEYS = _SCALAR_COMPONENT_KEYS + ('gpu_fw', 'nic', 'transceiver', 'nvme')
_ENV_PREFIXES = ('ROCM_', 'HIP_', 'HSA_', 'HCC_', 'RCCL_')
_ENV_DRIFT_EXCLUDED = frozenset(('ROCM_PATH',))
_SCHEDULER_PREFIXES = ('SLURM_', 'SPUR_')
_ENV_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_SECTION_RE = re.compile(r'^CVS_VM_SECTION (\S+)\s*$', re.M)
_BMC_FW_RE = re.compile(r'Firmware Revision\s*:\s*(\S+)', re.I)
_BMC_VENDOR_RE = re.compile(r'^\s*Manufacturer Name\s*:\s*(.+?)\s*$', re.I | re.M)
_IFOE_FW_RE = re.compile(r'^\s*Firmware\s+version\s*:\s*(\S+)', re.I | re.M)
_KMOD_RE = re.compile(r'^version:\s*(\S+)', re.I | re.M)
_HEX_LINE_RE = re.compile(r'^\s*(0x[0-9a-fA-F]+)\s*:\s*(.*)$')
_SFF_IDS = frozenset((0x0D, 0x11))
_CMIS_IDS = frozenset((0x18, 0x19, 0x1E))

_ROW_KEYS = frozenset(('bkc_id', 'status', 'reference', 'skus', 'components', 'required_env', 'unset_env'))
_TOP_KEYS = frozenset(('schema_version', 'platform', 'skus', 'bkcs'))
_PLDM_KEYS = frozenset(('bundle', 'ifwi'))
_DEVICE_ID = {'nic': 'driver', 'transceiver': 'part', 'nvme': 'model'}
_GOLDEN_SCALARS = (
    ('os_version', 'os'),
    ('kernel_version', 'kernel'),
    ('system_vendor', 'system_vendor'),
    ('product_name', 'product_name'),
    ('board_vendor', 'board_vendor'),
    ('board_name', 'board_name'),
    ('bios_version', 'bios'),
    ('bmc_vendor', 'bmc_vendor'),
    ('bmc_version', 'bmc'),
    ('rocm_version', 'rocm'),
    ('amdgpu_version', 'amdgpu'),
    ('amdsmi_version', 'amdsmi'),
    ('ifoe_fw_version', 'ifoe_fw'),
    ('ifoe_kmod_version', 'ifoe_kmod'),
    ('gpu_ifwi_version', 'gpu_ifwi'),
)
_GOLDEN_KEYS = frozenset(src for src, _key in _GOLDEN_SCALARS) | frozenset(
    ('gpu_fw', 'nic', 'transceiver', 'nvme', 'required_env', 'unset_env')
)
_NIC_GOLDEN_KEYS = frozenset(('driver', 'driver_version', 'firmware_version'))
_TRANSCEIVER_GOLDEN_KEYS = frozenset(('part', 'revision', 'firmware'))
_NVME_GOLDEN_KEYS = frozenset(('model', 'firmware'))

# Hardware that may differ by model. An extra key the reference node lacks is
# reported and does not fail drift. A missing key the reference has still fails.
_EXTRA_OK_PREFIXES = ('nic.', 'transceiver.', 'nvme.')

HEATMAP_COLUMNS = (
    'os',
    'kernel',
    'system_vendor',
    'product_name',
    'board_vendor',
    'board_name',
    'bios',
    'bmc_vendor',
    'bmc',
    'rocm',
    'amdgpu',
    'amdsmi',
    'gpu_ifwi',
    'gpu_fw',
    'nic',
    'transceiver',
    'nvme',
    'env',
    'ifoe_fw',
    'ifoe_kmod',
)


class SetupError(Exception):
    '''The suite cannot start: bad config, bad matrix, or an unknown drift reference.'''


class MatrixError(SetupError):
    def __init__(self, path, key, message):
        self.path = path
        self.key = key
        super().__init__(f'{path}: {key}: {message}')


def is_sentinel(value):
    return isinstance(value, str) and value in SENTINELS


def _fail(path, key, message):
    raise MatrixError(path, key, message)


def _string_list(path, key, value):
    if not isinstance(value, list) or not value:
        _fail(path, key, 'must be a non-empty list of strings')
    cleaned = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            _fail(path, key, 'must be a non-empty list of strings')
        cleaned.append(item.strip())
    return cleaned


def _string_key_dict(path, key, value):
    if not isinstance(value, dict):
        _fail(path, key, 'must be an object')
    return value


def _drop_doc_keys(value):
    '''Remove keys whose names start with _. Those are examples or comments.'''
    if isinstance(value, dict):
        for key in [key for key in value if str(key).startswith('_')]:
            del value[key]
        for item in value.values():
            _drop_doc_keys(item)
    elif isinstance(value, list):
        for item in value:
            _drop_doc_keys(item)


def validate_matrix(data, path):
    '''Raise MatrixError when the matrix does not match the version-matrix schema.

    A key whose name starts with _ is an example or a comment and is ignored.
    '''
    path = str(path)
    if not isinstance(data, dict):
        _fail(path, 'json', 'matrix must be a JSON object')
    _drop_doc_keys(data)
    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        _fail(path, unknown[0], 'unknown matrix key')
    if data.get('schema_version') != 1:
        _fail(path, 'schema_version', 'unsupported schema_version')
    platform = data.get('platform')
    if not isinstance(platform, str) or not platform.strip():
        _fail(path, 'platform', 'must be a non-empty string')
    skus = data.get('skus')
    if not isinstance(skus, dict):
        _fail(path, 'skus', 'must be an object')
    for sku, spec in skus.items():
        if not isinstance(spec, dict):
            _fail(path, f'skus.{sku}', 'must be an object')
        unknown = sorted(set(spec) - {'match'})
        if unknown:
            _fail(path, f'skus.{sku}.{unknown[0]}', 'unknown key; a BKC belongs in bkcs')
        if 'match' not in spec:
            spec['match'] = {'market_name_contains': sku}
        match = spec['match']
        if not isinstance(match, dict):
            _fail(path, f'skus.{sku}.match', 'must be an object')
        if match.get('market_name_contains'):
            contains = match.get('market_name_contains')
            if not isinstance(contains, str) or not contains.strip():
                _fail(path, f'skus.{sku}.match.market_name_contains', 'must be a non-empty string')
            continue
        _string_list(path, f'skus.{sku}.match.market_name', match.get('market_name'))
        _string_list(path, f'skus.{sku}.match.device_id', match.get('device_id'))
    bkcs = data.get('bkcs')
    if not isinstance(bkcs, list):
        _fail(path, 'bkcs', 'must be a list')
    seen = set()
    for index, row in enumerate(bkcs):
        _flatten_row(path, index, row)
        _validate_row(path, index, row, skus)
        bkc_id = row['bkc_id']
        if bkc_id in seen:
            _fail(path, f'bkcs[{index}].bkc_id', f'duplicate bkc_id {bkc_id}')
        seen.add(bkc_id)
    return data


def _flatten_row(path, index, row):
    '''Fold a flat BKC entry into the components form the rest of the code scores.

    An entry lists its whole stack beside bkc_id and status. comments is the note
    shown for the row. PLDM_BUNDLE.bundle is the PLDM bundle version and
    PLDM_BUNDLE.ifwi is the GPU IFWI (the VBIOS image). An entry that already has a
    components object is left as written.
    '''
    prefix = f'bkcs[{index}]'
    if not isinstance(row, dict):
        _fail(path, prefix, 'must be an object')
    if 'comments' in row:
        if 'reference' in row:
            _fail(path, f'{prefix}.reference', 'use comments or reference, not both')
        if not isinstance(row['comments'], str):
            _fail(path, f'{prefix}.comments', 'must be a string')
        row['reference'] = row.pop('comments')
    flat = [key for key in row if key in _COMPONENT_KEYS or key == 'PLDM_BUNDLE']
    if not flat:
        return
    if 'components' in row:
        _fail(path, f'{prefix}.{flat[0]}', 'set it on the entry or inside components, not both')
    components = {key: row.pop(key) for key in _COMPONENT_KEYS if key in row}
    pldm = row.pop('PLDM_BUNDLE', None)
    if pldm is not None:
        pldm = _string_key_dict(path, f'{prefix}.PLDM_BUNDLE', pldm)
        unknown = sorted(set(pldm) - _PLDM_KEYS)
        if unknown:
            _fail(path, f'{prefix}.PLDM_BUNDLE.{unknown[0]}', 'unknown key')
        if 'bundle' in pldm:
            gpu_fw = components.get('gpu_fw', {})
            if not isinstance(gpu_fw, dict):
                _fail(path, f'{prefix}.gpu_fw', 'must be an object')
            if 'PLDM_BUNDLE' in gpu_fw:
                _fail(path, f'{prefix}.gpu_fw.PLDM_BUNDLE', 'also set under PLDM_BUNDLE.bundle')
            components['gpu_fw'] = {**gpu_fw, 'PLDM_BUNDLE': pldm['bundle']}
        if 'ifwi' in pldm:
            if 'gpu_ifwi' in components:
                _fail(path, f'{prefix}.gpu_ifwi', 'also set under PLDM_BUNDLE.ifwi')
            components['gpu_ifwi'] = pldm['ifwi']
    row['components'] = components


def _validate_row(path, index, row, skus):
    prefix = f'bkcs[{index}]'
    if not isinstance(row, dict):
        _fail(path, prefix, 'must be an object')
    unknown = sorted(set(row) - _ROW_KEYS)
    if unknown:
        _fail(path, f'{prefix}.{unknown[0]}', 'unknown row key')
    bkc_id = row.get('bkc_id')
    if not isinstance(bkc_id, str) or not bkc_id.strip():
        _fail(path, f'{prefix}.bkc_id', 'must be a non-empty string')
    row['bkc_id'] = bkc_id.strip()
    if row.get('status') not in ('approved', 'deprecated'):
        _fail(path, f'{prefix}.status', 'must be approved or deprecated')
    reference = row.get('reference', '')
    if not isinstance(reference, str):
        _fail(path, f'{prefix}.reference', 'must be a string')
    row_skus = row.get('skus')
    if not isinstance(row_skus, list) or not row_skus:
        _fail(path, f'{prefix}.skus', 'must list at least one SKU')
    for sku in row_skus:
        if sku not in skus:
            _fail(path, f'{prefix}.skus', f'{sku} is not a defined SKU')
    components = row.get('components', {})
    if not isinstance(components, dict):
        _fail(path, f'{prefix}.components', 'must be an object')
    for key in components:
        if key not in _COMPONENT_KEYS:
            _fail(path, f'{prefix}.components.{key}', 'unknown component')
    for key in _SCALAR_COMPONENT_KEYS:
        if key in components:
            components[key] = _string_list(path, f'{prefix}.components.{key}', components[key])
    if 'gpu_fw' in components:
        _validate_gpu_fw(path, prefix, components['gpu_fw'])
    if 'nic' in components:
        _validate_nic(path, prefix, components['nic'])
    if 'transceiver' in components:
        _validate_named_group(path, prefix, 'transceiver', components['transceiver'], ('firmware', 'revision'))
    if 'nvme' in components:
        _validate_named_group(path, prefix, 'nvme', components['nvme'], ('firmware',))
    required = row.get('required_env', {})
    if not isinstance(required, dict):
        _fail(path, f'{prefix}.required_env', 'must be an object')
    for name, expected in required.items():
        _check_env_name(path, f'{prefix}.required_env', name)
        if expected is not None and (not isinstance(expected, str) or not expected.strip()):
            _fail(path, f'{prefix}.required_env.{name}', 'must be a string or null')
        if isinstance(expected, str):
            required[name] = expected.strip()
    unset = row.get('unset_env', [])
    if not isinstance(unset, list) or any(not isinstance(name, str) for name in unset):
        _fail(path, f'{prefix}.unset_env', 'must be a list of names')
    for name in unset:
        _check_env_name(path, f'{prefix}.unset_env', name)
    row['components'] = components
    row['required_env'] = required
    row['unset_env'] = list(unset)
    row.setdefault('reference', '')


def _check_env_name(path, key, name):
    if not isinstance(name, str) or not _ENV_NAME_RE.match(name):
        _fail(path, key, f'invalid environment variable name {name!r}')
    if name.startswith(_SCHEDULER_PREFIXES):
        _fail(path, key, f'{name} is a scheduler variable and is not part of the check')


def _validate_gpu_fw(path, prefix, value):
    mapping = _string_key_dict(path, f'{prefix}.components.gpu_fw', value)
    for fw_id, versions in mapping.items():
        mapping[fw_id] = _string_list(path, f'{prefix}.components.gpu_fw.{fw_id}', versions)


def _validate_nic(path, prefix, value):
    mapping = _string_key_dict(path, f'{prefix}.components.nic', value)
    for driver, fields in mapping.items():
        fields = _string_key_dict(path, f'{prefix}.components.nic.{driver}', fields)
        unknown = sorted(set(fields) - {'version', 'firmware'})
        if unknown or not fields:
            _fail(path, f'{prefix}.components.nic.{driver}', 'must list version, firmware, or both')
        for field, versions in fields.items():
            fields[field] = _string_list(path, f'{prefix}.components.nic.{driver}.{field}', versions)


def _validate_named_group(path, prefix, group, value, allowed):
    mapping = _string_key_dict(path, f'{prefix}.components.{group}', value)
    for name, fields in mapping.items():
        fields = _string_key_dict(path, f'{prefix}.components.{group}.{name}', fields)
        unknown = sorted(set(fields) - set(allowed))
        if unknown or not fields:
            _fail(path, f'{prefix}.components.{group}.{name}', f'must list {", ".join(allowed)}')
        for field, versions in fields.items():
            fields[field] = _string_list(path, f'{prefix}.components.{group}.{name}.{field}', versions)


def load_matrix(path):
    path = os.path.expanduser(str(path))
    try:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise MatrixError(path, 'version_matrix_file', 'file not found') from exc
    except json.JSONDecodeError as exc:
        raise MatrixError(path, 'json', f'invalid JSON: {exc}') from exc
    return validate_matrix(data, path)


def empty_matrix():
    return {'schema_version': 1, 'platform': '', 'skus': {}, 'bkcs': []}


def load_configured_matrix(config):
    '''Load the matrix named by version_matrix_file. A blank path loads nothing.'''
    path = str((config or {}).get('version_matrix_file') or '').strip()
    if not path:
        return None, ''
    return load_matrix(path), path


def parse_enforce(value):
    text = str(value if value is not None else 'True').strip().lower()
    if text == 'true':
        return True
    if text == 'false':
        return False
    raise SetupError('version_matrix_enforce must be "True" or "False"')


def _doc_keys(mapping):
    return {key: value for key, value in mapping.items() if not str(key).startswith('_')}


def _golden_string(path, key, value):
    if not isinstance(value, str):
        _fail(path, key, 'must be a string')
    return value.strip()


def validate_golden(data, path):
    '''Raise MatrixError when the file is not the expected-values schema.

    A blank string is valid and means that component is not checked.
    '''
    path = str(path)
    if not isinstance(data, dict):
        _fail(path, 'json', 'expected values must be a JSON object')
    unknown = sorted(key for key in _doc_keys(data) if key != 'expected')
    if unknown:
        _fail(path, unknown[0], 'unknown key')
    golden = data.get('expected')
    if not isinstance(golden, dict):
        _fail(path, 'expected', 'must be an object')
    fields = _doc_keys(golden)
    extra = sorted(set(fields) - _GOLDEN_KEYS)
    if extra:
        _fail(path, extra[0], 'unknown key')
    for src, _key in _GOLDEN_SCALARS:
        if src in fields:
            _golden_string(path, src, fields[src])
    firmware = fields.get('gpu_fw', {})
    if not isinstance(firmware, dict):
        _fail(path, 'gpu_fw', 'must be an object')
    for fw_id, version in _doc_keys(firmware).items():
        _golden_string(path, f'gpu_fw.{fw_id}', version)
    for name, allowed in (
        ('nic', _NIC_GOLDEN_KEYS),
        ('transceiver', _TRANSCEIVER_GOLDEN_KEYS),
        ('nvme', _NVME_GOLDEN_KEYS),
    ):
        group = fields.get(name, {})
        if not isinstance(group, dict):
            _fail(path, name, 'must be an object')
        cleaned = _doc_keys(group)
        unexpected = sorted(set(cleaned) - allowed)
        if unexpected:
            _fail(path, f'{name}.{unexpected[0]}', 'unknown key')
        for key, value in cleaned.items():
            _golden_string(path, f'{name}.{key}', value)
    _require_golden_companion(path, 'nic', fields.get('nic', {}), 'driver', ('driver_version', 'firmware_version'))
    _require_golden_companion(path, 'transceiver', fields.get('transceiver', {}), 'part', ('revision', 'firmware'))
    _require_golden_companion(path, 'nvme', fields.get('nvme', {}), 'model', ('firmware',))
    required = fields.get('required_env', {})
    if not isinstance(required, dict):
        _fail(path, 'required_env', 'must be an object')
    for name, value in _doc_keys(required).items():
        if not _ENV_NAME_RE.match(name) or name.startswith(_SCHEDULER_PREFIXES):
            _fail(path, f'required_env.{name}', 'not a checked environment variable')
        _golden_string(path, f'required_env.{name}', value)
    unset = fields.get('unset_env', [])
    if not isinstance(unset, list):
        _fail(path, 'unset_env', 'must be a list of strings')
    for name in unset:
        if not isinstance(name, str) or not name.strip():
            _fail(path, 'unset_env', 'must be a list of strings')
        text = name.strip()
        if not _ENV_NAME_RE.match(text) or text.startswith(_SCHEDULER_PREFIXES):
            _fail(path, 'unset_env', f'{text} is not a checked environment variable')
    return data


def _require_golden_companion(path, group, values, identity, dependents):
    cleaned = _doc_keys(values if isinstance(values, dict) else {})
    identity_value = cleaned.get(identity, '')
    identity_set = isinstance(identity_value, str) and bool(identity_value.strip())
    for key in dependents:
        value = cleaned.get(key, '')
        if isinstance(value, str) and value.strip() and not identity_set:
            _fail(path, f'{group}.{identity}', f'required when {key} is set')


def load_golden_values(path):
    path = os.path.expanduser(str(path))
    try:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise MatrixError(path, 'expected_values_file', 'file not found') from exc
    except json.JSONDecodeError as exc:
        raise MatrixError(path, 'json', f'invalid JSON: {exc}') from exc
    return validate_golden(data, path)


def load_golden_config(config):
    '''Load the file named by expected_values_file. A blank path loads nothing.'''
    path = str((config or {}).get('expected_values_file') or '').strip()
    if not path:
        return None, ''
    return load_golden_values(path), path


def golden_env_names(document):
    '''Environment names a filled expected value asks the inventory to read.'''
    fields = _doc_keys((document or {}).get('expected') or {})
    names = []
    for name, value in _doc_keys(fields.get('required_env') or {}).items():
        if isinstance(value, str) and value.strip() and name not in names:
            names.append(name)
    for name in fields.get('unset_env') or []:
        text = str(name).strip()
        if text and text not in names and not text.startswith(_SCHEDULER_PREFIXES):
            names.append(text)
    return names


def golden_checks(document):
    '''One check per expected value that is set. A blank string adds no check.'''
    fields = _doc_keys((document or {}).get('expected') or {})
    checks = []
    for src, key in _GOLDEN_SCALARS:
        value = fields.get(src, '')
        if not isinstance(value, str) or not value.strip():
            continue
        checks.append(
            {
                'key': key,
                'kind': 'gpu_ifwi' if key == 'gpu_ifwi' else 'scalar',
                'approved': [value.strip()],
            }
        )
    for fw_id, version in _doc_keys(fields.get('gpu_fw') or {}).items():
        if not isinstance(version, str) or not version.strip():
            continue
        checks.append(
            {
                'key': f'gpu_fw.{fw_id}',
                'kind': 'gpu_fw',
                'fw_id': fw_id,
                'approved': [version.strip()],
            }
        )
    nic = _doc_keys(fields.get('nic') or {})
    driver = str(nic.get('driver') or '').strip()
    for field, src in (('version', 'driver_version'), ('firmware', 'firmware_version')):
        value = str(nic.get(src) or '').strip()
        if not value:
            continue
        checks.append(
            {'key': f'nic.{driver}.{field}', 'kind': 'nic', 'driver': driver, 'field': field, 'approved': [value]}
        )
    transceiver = _doc_keys(fields.get('transceiver') or {})
    part = str(transceiver.get('part') or '').strip()
    for field in ('revision', 'firmware'):
        value = str(transceiver.get(field) or '').strip()
        if not value:
            continue
        checks.append(
            {
                'key': f'transceiver.{part}.{field}',
                'kind': 'transceiver',
                'part': part,
                'field': field,
                'approved': [value],
            }
        )
    nvme = _doc_keys(fields.get('nvme') or {})
    model = str(nvme.get('model') or '').strip()
    firmware = str(nvme.get('firmware') or '').strip()
    if firmware:
        checks.append(
            {
                'key': f'nvme.{model}.firmware',
                'kind': 'nvme',
                'model': model,
                'field': 'firmware',
                'approved': [firmware],
            }
        )
    for name, expected in _doc_keys(fields.get('required_env') or {}).items():
        if not isinstance(expected, str) or not expected.strip():
            continue
        checks.append({'key': f'env.{name}', 'kind': 'required_env', 'name': name, 'approved': expected.strip()})
    for name in fields.get('unset_env') or []:
        text = str(name).strip()
        if text:
            checks.append({'key': f'env.{text}', 'kind': 'unset_env', 'name': text, 'approved': 'unset'})
    return checks


def resolve_reference(nodes, head, override):
    name = str(override or '').strip() or head
    if not name or name not in nodes:
        raise SetupError(
            f'version_drift_reference {name!r} is not one of the run nodes; '
            'use a host from node_dict in the cluster file, written exactly as it appears there'
        )
    return name


def matrix_env_names(matrix):
    names = []
    for row in (matrix or {}).get('bkcs') or []:
        for name in list((row.get('required_env') or {})) + list(row.get('unset_env') or []):
            if name not in names and not str(name).startswith(_SCHEDULER_PREFIXES):
                names.append(name)
    return names


def build_inventory_script(env_names):
    '''One shell script. Privileged reads use sudo -n and print CVS_CMD_DENIED on refusal.

    NICs and transceivers are enumerated through /sys/class/infiniband, so only RDMA-backed
    interfaces are inventoried. A NIC with no RDMA device, such as a management NIC, is not
    reported and a matrix entry for it shows as not reported.
    '''
    names = [name for name in env_names if _ENV_NAME_RE.match(name) and not name.startswith(_SCHEDULER_PREFIXES)]
    quoted = ' '.join(shlex.quote(name) for name in names)
    if quoted:
        env_loop = f'''
for _name in {quoted}; do
  if _val=$(printenv "$_name" 2>/dev/null); then
    printf '%s=%s\\n' "$_name" "$_val"
  else
    printf '%s=%s\\n' "$_name" {_ENV_UNSET_TOKEN}
  fi
done'''
    else:
        env_loop = ''
    return (
        f'''
cvs_section() {{ printf 'CVS_VM_SECTION %s\\n' "$1"; }}
cvs_read() {{
  cvs_section "$1"
  shift
  if ! _out=$(timeout {_CMD_TIMEOUT} "$@" 2>&1); then
    printf 'CVS_SECTION_UNAVAILABLE %s\\n' "$_out"
  elif [ -z "$_out" ]; then
    printf 'CVS_SECTION_UNAVAILABLE\\n'
  else
    printf '%s\\n' "$_out"
  fi
}}
cvs_json() {{
  cvs_section "$1"
  shift
  if ! _out=$(timeout {_AMD_SMI_TIMEOUT} "$@" 2>/dev/null); then
    printf 'CVS_SECTION_UNAVAILABLE\\n'
  elif [ -z "$_out" ]; then
    printf 'CVS_SECTION_UNAVAILABLE\\n'
  else
    printf '%s\\n' "$_out"
  fi
}}
cvs_sudo() {{
  cvs_section "$1"
  shift
  if ! _out=$(timeout {_CMD_TIMEOUT} sudo -n "$@" 2>&1); then
    printf 'CVS_CMD_DENIED %s\\n' "$_out"
  elif [ -z "$_out" ]; then
    printf 'CVS_SECTION_UNAVAILABLE\\n'
  else
    printf '%s\\n' "$_out"
  fi
}}
cvs_section sudo
if sudo -n true >/dev/null 2>&1; then printf 'yes\\n'; else printf 'no\\n'; fi
cvs_section os
if [ -r /etc/os-release ]; then
  ( . /etc/os-release; printf '%s\\n' "$PRETTY_NAME" )
else
  printf 'CVS_SECTION_UNAVAILABLE\\n'
fi
cvs_read kernel uname -r
cvs_read bios cat /sys/class/dmi/id/bios_version
cvs_read system_vendor cat /sys/class/dmi/id/sys_vendor
cvs_read product_name cat /sys/class/dmi/id/product_name
cvs_read board_vendor cat /sys/class/dmi/id/board_vendor
cvs_read board_name cat /sys/class/dmi/id/board_name
cvs_sudo bmc ipmitool mc info
cvs_json version amd-smi version --json
cvs_json asic amd-smi static --asic --json
cvs_json ifwi amd-smi static --ifwi --json
cvs_json firmware amd-smi firmware --json
cvs_section nics
for _path in /sys/class/infiniband/*/device/net/*; do
  [ -e "$_path" ] || continue
  _dev="${{_path##*/}}"
  printf '%s\\n' "$_dev"
  if ! _out=$(timeout {_CMD_TIMEOUT} ethtool -i "$_dev" 2>/dev/null); then
    printf 'CVS_SECTION_UNAVAILABLE\\n'
  else
    printf '%s\\n' "$_out"
  fi
  printf 'CVS_VM_ITEM\\n'
done
cvs_section transceivers
for _path in /sys/class/infiniband/*/device/net/*; do
  [ -e "$_path" ] || continue
  _dev="${{_path##*/}}"
  printf '%s\\n' "$_dev"
  if ! _out=$(timeout {_CMD_TIMEOUT} sudo -n ethtool -m "$_dev" hex on 2>&1); then
    printf 'CVS_CMD_DENIED %s\\n' "$_out"
  else
    printf '%s\\n' "$_out"
  fi
  printf 'CVS_VM_ITEM\\n'
done
cvs_section nvme
for _ctrl in /sys/class/nvme/nvme*; do
  [ -d "$_ctrl" ] || continue
  printf '%s\\n' "${{_ctrl##*/}}"
  printf '%s\\n' "$(cat "$_ctrl/model" 2>/dev/null)"
  printf '%s\\n' "$(cat "$_ctrl/firmware_rev" 2>/dev/null)"
  printf 'CVS_VM_ITEM\\n'
done
cvs_section env
{env_loop}
printenv | while IFS= read -r _line; do
  _key="${{_line%%=*}}"
  case "$_key" in
    ROCM_PATH|SLURM_*|SPUR_*) continue ;;
    ROCM_*|HIP_*|HSA_*|HCC_*|RCCL_*) printf '%s\\n' "$_line" ;;
  esac
done
cvs_read ifoe_kmod modinfo ifoe
cvs_sudo ifoe_fw afmctl show device
'''.strip()
        + '\n'
    )


def _split_sections(text):
    matches = list(_SECTION_RE.finditer(text or ''))
    sections = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[match.group(1)] = text[start:end].strip('\n')
    return sections


def _privilege_sentinel(text):
    lowered = text.lower()
    refusals = (
        'password',
        'not permitted',
        'not allowed',
        'a terminal is required',
        'must have a tty',
        'sudoers',
        'permission denied',
    )
    if any(token in lowered for token in refusals):
        return DENIED
    return UNAVAILABLE


def _section_sentinel(text):
    stripped = (text or '').strip()
    if not stripped:
        return UNAVAILABLE
    if stripped.upper() == 'N/A':
        return NA
    if 'CVS_CMD_DENIED' in stripped:
        return _privilege_sentinel(stripped)
    if stripped.startswith('CVS_SECTION_UNAVAILABLE'):
        return UNAVAILABLE
    return None


def _clean_scalar(value):
    if value is None:
        return UNAVAILABLE
    text = str(value).strip()
    if not text:
        return UNAVAILABLE
    if text.upper() == 'N/A':
        return NA
    return text


def _json_blob(text):
    start = None
    for index, char in enumerate(text):
        if char in '{[':
            start = index
            break
    if start is None:
        return None
    try:
        return json.loads(text[start:])
    except json.JSONDecodeError:
        return None


def _as_gpu_list(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        wrapped = payload.get('gpu_data')
        if isinstance(wrapped, list):
            return wrapped
        return [payload]
    return None


def _gpu_index(gpu, fallback):
    for key in ('gpu', 'gpu_id', 'index'):
        if key in gpu and gpu[key] is not None:
            return str(gpu[key])
    return str(fallback)


def _norm_device_id(value):
    text = _clean_scalar(value)
    if is_sentinel(text):
        return text
    if text.lower().startswith('0x') and re.fullmatch(r'0x[0-9a-fA-F]+', text):
        return '0x' + text[2:].lower()
    if text.isdigit():
        return hex(int(text))
    if re.fullmatch(r'[0-9a-fA-F]+', text):
        return '0x' + text.lower()
    return text


def _nested(gpu, *keys):
    current = gpu
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _parse_version(text):
    sentinel = _section_sentinel(text)
    if sentinel:
        return {'rocm': sentinel, 'amdgpu': sentinel, 'amdsmi': sentinel}
    payload = _json_blob(text)
    # Current amd-smi prints a one-element list. Older releases print an object
    # or {"gpu_data": [...]}. The version block is not per GPU.
    gpus = _as_gpu_list(payload)
    source = gpus[0] if gpus else None
    if not isinstance(source, dict):
        return {'rocm': UNAVAILABLE, 'amdgpu': UNAVAILABLE, 'amdsmi': UNAVAILABLE}
    return {
        'rocm': _clean_scalar(source.get('rocm_version')),
        'amdgpu': _clean_scalar(source.get('amdgpu_version')),
        'amdsmi': _clean_scalar(source.get('version')),
    }


def _parse_asic(text):
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    gpus = _as_gpu_list(_json_blob(text))
    if not gpus:
        return UNAVAILABLE
    parsed = {}
    for index, gpu in enumerate(gpus):
        if not isinstance(gpu, dict):
            continue
        market = _nested(gpu, 'asic', 'market_name')
        if market is None:
            market = gpu.get('market_name')
        device = _nested(gpu, 'asic', 'device_id')
        if device is None:
            device = gpu.get('device_id')
        parsed[_gpu_index(gpu, index)] = {'market_name': _clean_scalar(market), 'device_id': _norm_device_id(device)}
    return parsed or UNAVAILABLE


def _parse_ifwi(text):
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    gpus = _as_gpu_list(_json_blob(text))
    if not gpus:
        return UNAVAILABLE
    parsed = {}
    for index, gpu in enumerate(gpus):
        if not isinstance(gpu, dict):
            continue
        version = _nested(gpu, 'ifwi', 'version')
        if version is None:
            version = _nested(gpu, 'vbios', 'version')
        if version is None:
            version = gpu.get('version')
        parsed[_gpu_index(gpu, index)] = _clean_scalar(version)
    return parsed or UNAVAILABLE


def _fw_map(gpu):
    fw_list = None
    if isinstance(gpu, dict):
        fw_list = gpu.get('fw_list', gpu.get('FW_LIST'))
    if isinstance(fw_list, str) and fw_list.strip().upper() == 'N/A':
        return NA
    if not isinstance(fw_list, list) or not fw_list:
        return UNAVAILABLE
    mapped = {}
    for entry in fw_list:
        if not isinstance(entry, dict):
            continue
        fw_id = entry.get('fw_id')
        if fw_id:
            mapped[str(fw_id)] = _clean_scalar(entry.get('fw_version'))
    return mapped or UNAVAILABLE


def _parse_firmware(text):
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    payload = _json_blob(text)
    if isinstance(payload, str):
        return _clean_scalar(payload)
    gpus = _as_gpu_list(payload)
    if not gpus:
        return UNAVAILABLE
    parsed = {}
    for index, gpu in enumerate(gpus):
        if not isinstance(gpu, dict):
            continue
        parsed[_gpu_index(gpu, index)] = _fw_map(gpu)
    return parsed or UNAVAILABLE


def _parse_bmc(text):
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    match = _BMC_FW_RE.search(text)
    if match is None:
        return UNAVAILABLE
    return _clean_scalar(match.group(1))


def _parse_bmc_vendor(text):
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    match = _BMC_VENDOR_RE.search(text)
    if match is None:
        return UNAVAILABLE
    return _clean_scalar(match.group(1))


def _parse_ifoe_fw(text):
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    versions = [_clean_scalar(item) for item in _IFOE_FW_RE.findall(text)]
    versions = [item for item in versions if item]
    if not versions:
        return UNAVAILABLE
    unique = list(dict.fromkeys(versions))
    if len(unique) == 1:
        return unique[0]
    return unique


def _parse_kmod(text):
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    match = _KMOD_RE.search(text)
    if match is None:
        return UNAVAILABLE
    return _clean_scalar(match.group(1))


def _split_items(text):
    return [block.strip('\n') for block in (text or '').split('CVS_VM_ITEM') if block.strip()]


def _parse_nics(text):
    sentinel = _section_sentinel(text)
    if sentinel and 'CVS_VM_ITEM' not in (text or ''):
        return sentinel
    parsed = {}
    for block in _split_items(text):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        name = lines[0].strip()
        body = '\n'.join(lines[1:])
        item_sentinel = _section_sentinel(body)
        if item_sentinel:
            parsed[name] = item_sentinel
            continue
        fields = {}
        for line in lines[1:]:
            if ':' not in line:
                continue
            key, value = line.split(':', 1)
            fields[key.strip().lower()] = value.strip()
        parsed[name] = {
            'driver': _clean_scalar(fields.get('driver')),
            'version': _clean_scalar(fields.get('version')),
            'firmware': _clean_scalar(fields.get('firmware-version')),
        }
    return parsed


def parse_hex_dump(text):
    '''Map an ethtool hex dump to a byte list. Missing offsets are None.'''
    found = {}
    for line in (text or '').splitlines():
        match = _HEX_LINE_RE.match(line.strip())
        if match is None:
            continue
        offset = int(match.group(1), 16)
        for token in match.group(2).split():
            if re.fullmatch(r'[0-9a-fA-F]{2}', token):
                found[offset] = int(token, 16)
                offset += 1
    if not found:
        return None
    return [found.get(index) for index in range(max(found) + 1)]


def _ascii_field(data, start, end):
    if data is None or end > len(data):
        return None
    chars = []
    for index in range(start, end):
        byte = data[index]
        if byte is None:
            return None
        chars.append(chr(byte))
    text = ''.join(chars).replace('\x00', ' ').strip()
    return text or None


def decode_transceiver(text):
    '''Decode vendor, part, revision, and firmware from an ethtool hex dump.

    SFF-8636 has no standard firmware field, so firmware is N/A. An identifier
    this check does not know, or a dump too short for the offsets, is unavailable.
    '''
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    data = parse_hex_dump(text)
    if not data or data[0] is None:
        return UNAVAILABLE
    identifier = data[0]
    if identifier in _SFF_IDS:
        vendor = _ascii_field(data, 148, 164)
        part = _ascii_field(data, 168, 184)
        revision = _ascii_field(data, 184, 186)
        firmware = NA
    elif identifier in _CMIS_IDS:
        vendor = _ascii_field(data, 129, 145)
        part = _ascii_field(data, 148, 164)
        revision = _ascii_field(data, 164, 166)
        if data is None or len(data) <= 40 or data[39] is None or data[40] is None:
            return UNAVAILABLE
        firmware = f'{data[39]}.{data[40]}'
    else:
        return UNAVAILABLE
    if not vendor or not part or not revision:
        return UNAVAILABLE
    return {'vendor': vendor, 'part': part, 'revision': revision, 'firmware': firmware}


def _parse_transceivers(text):
    sentinel = _section_sentinel(text)
    if sentinel and 'CVS_VM_ITEM' not in (text or ''):
        return sentinel
    parsed = {}
    for block in _split_items(text):
        lines = block.splitlines()
        if not lines:
            continue
        name = lines[0].strip()
        parsed[name] = decode_transceiver('\n'.join(lines[1:]))
    return parsed


def _parse_nvme(text):
    sentinel = _section_sentinel(text)
    if sentinel and 'CVS_VM_ITEM' not in (text or ''):
        return sentinel
    parsed = {}
    for block in _split_items(text):
        lines = block.splitlines()
        if not lines or not lines[0].strip():
            continue
        name = lines[0].strip()
        model = _clean_scalar(lines[1] if len(lines) > 1 else '')
        firmware = _clean_scalar(lines[2] if len(lines) > 2 else '')
        parsed[name] = {'model': model, 'firmware': firmware}
    return parsed


def _parse_env(text, explicit_names):
    sentinel = _section_sentinel(text)
    if sentinel:
        return sentinel
    allowed = set(explicit_names or [])
    env = {}
    for line in text.splitlines():
        if '=' not in line:
            continue
        name, value = line.split('=', 1)
        name = name.strip()
        if not _ENV_NAME_RE.match(name) or name.startswith(_SCHEDULER_PREFIXES):
            continue
        tracked = name in allowed or (name.startswith(_ENV_PREFIXES) and name not in _ENV_DRIFT_EXCLUDED)
        if not tracked:
            continue
        if value == _ENV_UNSET_TOKEN:
            env.setdefault(name, ENV_UNSET)
        else:
            env[name] = value
    return env


def _parse_sudo(text):
    return (text or '').strip().endswith('yes')


def unavailable_inventory():
    inventory = {key: UNAVAILABLE for key in HOST_KEYS}
    inventory.update(
        {
            'sku': UNAVAILABLE,
            'gpu_ifwi': UNAVAILABLE,
            'gpu_fw': UNAVAILABLE,
            'nic': UNAVAILABLE,
            'transceiver': UNAVAILABLE,
            'nvme': UNAVAILABLE,
            'env': UNAVAILABLE,
        }
    )
    return inventory


def parse_inventory(text, explicit_names=None):
    '''Return (inventory, passwordless_sudo) from one node's script output.'''
    if not text or 'CVS_VM_SECTION' not in text:
        return unavailable_inventory(), False
    sections = _split_sections(text)
    inventory = unavailable_inventory()
    versions = _parse_version(sections.get('version', ''))
    inventory.update(versions)
    inventory['os'] = _section_sentinel(sections.get('os', '')) or _clean_scalar(sections.get('os', ''))
    inventory['kernel'] = _section_sentinel(sections.get('kernel', '')) or _clean_scalar(sections.get('kernel', ''))
    for key in ('bios', 'system_vendor', 'product_name', 'board_vendor', 'board_name'):
        inventory[key] = _section_sentinel(sections.get(key, '')) or _clean_scalar(sections.get(key, ''))
    inventory['bmc_vendor'] = _parse_bmc_vendor(sections.get('bmc', ''))
    inventory['bmc'] = _parse_bmc(sections.get('bmc', ''))
    inventory['sku'] = _parse_asic(sections.get('asic', ''))
    inventory['gpu_ifwi'] = _parse_ifwi(sections.get('ifwi', ''))
    inventory['gpu_fw'] = _parse_firmware(sections.get('firmware', ''))
    inventory['nic'] = _parse_nics(sections.get('nics', ''))
    inventory['transceiver'] = _parse_transceivers(sections.get('transceivers', ''))
    inventory['nvme'] = _parse_nvme(sections.get('nvme', ''))
    inventory['env'] = _parse_env(sections.get('env', ''), explicit_names)
    inventory['ifoe_fw'] = _parse_ifoe_fw(sections.get('ifoe_fw', ''))
    inventory['ifoe_kmod'] = _parse_kmod(sections.get('ifoe_kmod', ''))
    return inventory, _parse_sudo(sections.get('sudo', ''))


def _reached(text):
    '''A node that ran the script prints a section marker first; anything else is a connection failure.'''
    return isinstance(text, str) and bool(_SECTION_RE.search(text))


def _unreachable_reason(text):
    lines = [line.strip() for line in str(text or '').splitlines() if line.strip()]
    return lines[0][:300] if lines else 'no output'


def collect_inventory(orch, env_names):
    '''Return (inventories, sudo, unreachable). unreachable maps a host to why the script did not run.'''
    script = build_inventory_script(env_names)
    output = orch.all.exec(script, timeout=ORCH_TIMEOUT, print_console=False)
    inventories = {}
    sudo = {}
    unreachable = {}
    for host in list(getattr(orch, 'hosts', []) or (output or {})):
        text = (output or {}).get(host, '')
        if not _reached(text):
            unreachable[host] = _unreachable_reason(text)
        inventories[host], sudo[host] = parse_inventory(text, env_names)
    return inventories, sudo, unreachable


def unreachable_messages(unreachable):
    return [f'{node} unreachable: {reason}' for node, reason in unreachable.items()]


def unreachable_records(unreachable):
    records = {}
    for node, reason in unreachable.items():
        message = f'unreachable: {reason}'
        records[str(node)] = _node_record(
            'fail', message, [{'name': 'connection', 'status': 'fail', 'message': message}]
        )
    return records


def drift_without_reference(nodes, reference):
    '''Drift result when the reference node could not be read: no node can be compared with it.'''
    message = f'drift not evaluated: reference {reference} is unreachable'
    return {
        'reference': reference,
        'nodes': {
            node: {'status': 'fail', 'items': [{'name': 'reference', 'message': message}], 'reported': []}
            for node in nodes
        },
        'messages': [f'{node} {message}' for node in nodes],
        'groups': {'drifted': [], 'consistent': [], 'reported': []},
    }


def _flat_scalar(target, key, value):
    if isinstance(value, list):
        unique = list(dict.fromkeys(value))
        if len(unique) == 1:
            target[key] = {'value': unique[0], 'disagree': None}
        else:
            target[key] = {'value': None, 'disagree': ', '.join(str(item) for item in unique)}
        return
    target[key] = {'value': value, 'disagree': None}


def _put_device_group(target, key, values_by_device):
    if isinstance(values_by_device, str) or values_by_device is None:
        target[key] = {'value': values_by_device or UNAVAILABLE, 'disagree': None}
        return
    rendered = []
    for device, value in sorted(values_by_device.items(), key=lambda item: str(item[0])):
        rendered.append((str(device), value if not isinstance(value, dict) else None))
    distinct = list(dict.fromkeys(value for _, value in rendered))
    if len(distinct) == 1 and distinct[0] is not None:
        target[key] = {'value': distinct[0], 'disagree': None, 'count': len(rendered)}
        return
    detail = ', '.join(f'{device}: {value}' for device, value in rendered)
    target[key] = {'value': None, 'disagree': detail, 'count': len(rendered)}


def flatten_inventory(inventory):
    '''One comparable value per drift key. disagree is set when devices on the node differ.'''
    flat = {}
    for key in HOST_KEYS:
        _flat_scalar(flat, key, inventory.get(key, UNAVAILABLE))
    sku = inventory.get('sku')
    if isinstance(sku, dict):
        rendered = {}
        for device, spec in sku.items():
            if isinstance(spec, dict):
                rendered[device] = f"{spec.get('market_name')} {spec.get('device_id')}"
            else:
                rendered[device] = spec
        _put_device_group(flat, 'sku', rendered)
    else:
        flat['sku'] = {'value': sku or UNAVAILABLE, 'disagree': None}
    _put_device_group(flat, 'gpu_ifwi', inventory.get('gpu_ifwi'))
    firmware = inventory.get('gpu_fw')
    if isinstance(firmware, dict):
        ids = []
        for per_gpu in firmware.values():
            if isinstance(per_gpu, dict):
                for fw_id in per_gpu:
                    if fw_id not in ids:
                        ids.append(fw_id)
        for fw_id in ids:
            per_device = {}
            for device, per_gpu in firmware.items():
                if isinstance(per_gpu, dict):
                    per_device[device] = per_gpu.get(fw_id, UNAVAILABLE)
                else:
                    per_device[device] = per_gpu if is_sentinel(per_gpu) else UNAVAILABLE
            _put_device_group(flat, f'gpu_fw.{fw_id}', per_device)
    else:
        flat['gpu_fw'] = {'value': firmware or UNAVAILABLE, 'disagree': None}
    _flatten_keyed(flat, inventory.get('nic'), 'nic', ('version', 'firmware'), 'driver')
    _flatten_transceivers(flat, inventory.get('transceiver'))
    _flatten_nvme(flat, inventory.get('nvme'))
    env = inventory.get('env')
    if isinstance(env, dict):
        for name in sorted(env):
            if name in _ENV_DRIFT_EXCLUDED:
                continue
            value = env[name]
            flat[f'env.{name}'] = {'value': 'unset' if value is ENV_UNSET else value, 'disagree': None}
    else:
        flat['env'] = {'value': env or UNAVAILABLE, 'disagree': None}
    return flat


def _put_unreadable_devices(flat, key, undecoded, any_decoded):
    '''Record devices whose read failed. A node where every device is unreadable for the same
    reason, such as no passwordless sudo, has one comparable value; any other mix is a disagreement.'''
    if not undecoded:
        return
    reasons = list(dict.fromkeys(spec for _name, spec in undecoded))
    if not any_decoded and len(reasons) == 1 and is_sentinel(reasons[0]):
        flat[key] = {'value': reasons[0], 'disagree': None, 'count': len(undecoded)}
        return
    detail = ', '.join(f'{name}: {spec}' for name, spec in undecoded)
    flat[key] = {'value': None, 'disagree': detail, 'count': len(undecoded)}


def _flatten_keyed(flat, group, prefix, fields, key_name):
    if not isinstance(group, dict):
        flat[prefix] = {'value': group or UNAVAILABLE, 'disagree': None}
        return
    buckets = {}
    undecoded = []
    for name, spec in group.items():
        if not isinstance(spec, dict):
            undecoded.append((name, spec))
            continue
        buckets.setdefault(spec.get(key_name) or UNAVAILABLE, []).append(spec)
    _put_unreadable_devices(flat, prefix, undecoded, bool(buckets))
    for bucket, specs in buckets.items():
        for field in fields:
            values = [spec.get(field, UNAVAILABLE) for spec in specs]
            distinct = list(dict.fromkeys(values))
            drift_key = f'{prefix}.{bucket}.{field}'
            if len(distinct) == 1:
                flat[drift_key] = {'value': distinct[0], 'disagree': None, 'count': len(specs)}
            else:
                flat[drift_key] = {
                    'value': None,
                    'disagree': ', '.join(str(value) for value in distinct),
                    'count': len(specs),
                }


def _flatten_transceivers(flat, group):
    if not isinstance(group, dict):
        flat['transceiver'] = {'value': group or UNAVAILABLE, 'disagree': None}
        return
    buckets = {}
    undecoded = []
    for name, spec in group.items():
        if not isinstance(spec, dict):
            undecoded.append((name, spec))
            continue
        buckets.setdefault(spec.get('part') or UNAVAILABLE, []).append(spec)
    _put_unreadable_devices(flat, 'transceiver', undecoded, bool(buckets))
    for part, specs in buckets.items():
        for field in ('firmware', 'revision'):
            values = [spec.get(field, UNAVAILABLE) for spec in specs]
            distinct = list(dict.fromkeys(values))
            drift_key = f'transceiver.{part}.{field}'
            if len(distinct) == 1:
                flat[drift_key] = {'value': distinct[0], 'disagree': None, 'count': len(specs)}
            else:
                flat[drift_key] = {
                    'value': None,
                    'disagree': ', '.join(str(value) for value in distinct),
                    'count': len(specs),
                }


def _flatten_nvme(flat, group):
    if not isinstance(group, dict):
        flat['nvme'] = {'value': group or UNAVAILABLE, 'disagree': None}
        return
    buckets = {}
    for spec in group.values():
        if isinstance(spec, dict):
            buckets.setdefault(spec.get('model') or UNAVAILABLE, []).append(spec.get('firmware', UNAVAILABLE))
    for model, versions in buckets.items():
        distinct = list(dict.fromkeys(versions))
        drift_key = f'nvme.{model}.firmware'
        if len(distinct) == 1:
            flat[drift_key] = {'value': distinct[0], 'disagree': None, 'count': len(versions)}
        else:
            flat[drift_key] = {
                'value': None,
                'disagree': ', '.join(str(value) for value in distinct),
                'count': len(versions),
            }


def _display(value):
    if value is ENV_UNSET or value == 'unset':
        return 'unset'
    if value is None:
        return UNAVAILABLE
    if isinstance(value, list):
        return ', '.join(str(item) for item in value)
    return str(value)


def _gpu_firmware_lines(group):
    if not isinstance(group, dict) or not group:
        return [_display(group)]
    ids = []
    for per_gpu in group.values():
        if isinstance(per_gpu, dict):
            for fw_id in per_gpu:
                if fw_id not in ids:
                    ids.append(fw_id)
    if not ids:
        return [_display(group)]
    lines = []
    for fw_id in ids:
        values = []
        for device in sorted(group, key=str):
            per_gpu = group[device]
            if isinstance(per_gpu, dict):
                values.append((str(device), per_gpu.get(fw_id, UNAVAILABLE)))
            else:
                values.append((str(device), per_gpu if is_sentinel(per_gpu) else UNAVAILABLE))
        unique = list(dict.fromkeys(value for _device, value in values))
        if len(unique) == 1:
            lines.append(f'{fw_id}: {_display(unique[0])}')
        else:
            rendered = ', '.join(f'gpu {device} {_display(value)}' for device, value in values)
            lines.append(f'{fw_id}: {rendered}')
    return lines


def _nic_firmware_lines(group):
    if not isinstance(group, dict) or not group:
        return [_display(group)]
    lines = []
    for name in sorted(group, key=str):
        spec = group[name]
        if isinstance(spec, dict):
            driver = spec.get('driver')
            label = f'{name} ({driver})' if driver and not is_sentinel(driver) else str(name)
            lines.append(f'{label}: {_display(spec.get("firmware", UNAVAILABLE))}')
        else:
            lines.append(f'{name}: {_display(spec)}')
    return lines


def log_checked_versions(inventories, compliance):
    '''Log the matrix-check versions with the host banner host_configs prints for command output.'''
    compliance = compliance or {}
    verdicts = compliance.get('nodes') or {}
    for node, inventory in (inventories or {}).items():
        inventory = inventory or {}
        log.info('#----------------------------------------------------------#')
        log.info('Host == %s ==', node)
        log.info('#----------------------------------------------------------#')
        verdict = verdicts.get(node) or {}
        if compliance.get('skipped'):
            bkc = compliance['skipped']
        else:
            bkc = verdict.get('summary') or verdict.get('bkc_id') or UNAVAILABLE
        log.info('BKC: %s', bkc)
        for label, key in (('BIOS', 'bios'), ('BMC', 'bmc'), ('ROCm', 'rocm'), ('AMDGPU', 'amdgpu')):
            log.info('%s: %s', label, _display(inventory.get(key, UNAVAILABLE)))
        for line in _gpu_firmware_lines(inventory.get('gpu_fw')):
            log.info('GPU firmware %s', line)
        for line in _nic_firmware_lines(inventory.get('nic')):
            log.info('NIC firmware %s', line)


def evaluate_drift(inventories, reference):
    '''Compare every node with the reference node.

    A sentinel compares as its own value, so a component that is denied on
    every node passes. When the reference node's devices disagree, that
    component fails on the reference and the other nodes fail only when they
    do not agree with each other.
    '''
    flats = {node: flatten_inventory(inventory) for node, inventory in inventories.items()}
    ref_flat = flats.get(reference, {})
    nodes = {node: {'status': 'pass', 'items': [], 'reported': []} for node in inventories}
    keys = []
    for flat in flats.values():
        for key in flat:
            if key not in keys:
                keys.append(key)
    for key in keys:
        ref_entry = ref_flat.get(key)
        if ref_entry is None:
            if any(key.startswith(prefix) for prefix in _EXTRA_OK_PREFIXES):
                holders = [node for node, flat in flats.items() if key in flat]
                for node in holders:
                    nodes[node]['reported'].append(
                        f'{key}: {_entry_text(flats[node][key])} (not on reference {reference})'
                    )
                continue
            for node, flat in flats.items():
                if key not in flat:
                    continue
                _add_drift_item(
                    nodes[node],
                    key,
                    f'{key}: {_entry_text(flat[key])} (not on reference {reference})',
                )
            continue
        # A sentinel is its own value: every node denied (or unavailable) still passes.
        # Devices that disagree leave no single reference value, so the reference
        # fails and the other nodes fail only when they disagree with each other.
        if ref_entry.get('disagree'):
            _fail_unusable_reference(nodes, flats, key, reference)
            continue
        ref_value = ref_entry.get('value')
        for node, flat in flats.items():
            entry = flat.get(key)
            if entry is None and key.startswith('env.'):
                entry = {'value': 'unset', 'disagree': None}
            if entry is None:
                _add_drift_item(nodes[node], key, f'{key}: not reported (reference {reference}: {_display(ref_value)})')
                continue
            if entry.get('disagree'):
                _add_drift_item(nodes[node], key, f'{key} differs across devices ({entry["disagree"]})')
                continue
            if entry.get('value') != ref_value:
                _add_drift_item(
                    nodes[node],
                    key,
                    f'{key}: {_display(entry.get("value"))} (reference {reference}: {_display(ref_value)})',
                )
    messages = []
    for node, info in nodes.items():
        for item in info['items']:
            messages.append(f'{node} {item["message"]}')
    return {
        'reference': reference,
        'nodes': nodes,
        'messages': messages,
        'groups': _drift_groups(flats, reference, keys),
    }


def _entry_text(entry):
    if entry.get('disagree'):
        return entry['disagree']
    return _display(entry.get('value'))


def _add_drift_item(info, key, message):
    info['status'] = 'fail'
    info['items'].append({'name': key, 'message': message})


def _fail_unusable_reference(nodes, flats, key, reference):
    ref_entry = flats.get(reference, {}).get(key) or {'value': UNAVAILABLE, 'disagree': None}
    if ref_entry.get('disagree'):
        _add_drift_item(nodes[reference], key, f'{key} differs across devices ({ref_entry["disagree"]})')
    else:
        _add_drift_item(nodes[reference], key, f'{key}: {_display(ref_entry.get("value"))} (no usable reference)')
    buckets = {}
    for node, flat in flats.items():
        if node == reference:
            continue
        entry = flat.get(key)
        if entry is None:
            bucket = 'not reported'
        elif entry.get('disagree'):
            _add_drift_item(nodes[node], key, f'{key} differs across devices ({entry["disagree"]})')
            continue
        else:
            bucket = _display(entry.get('value'))
        buckets.setdefault(bucket, []).append(node)
    if len(buckets) <= 1:
        return
    joined = '; '.join(f'{value}: {", ".join(holders)}' for value, holders in buckets.items())
    for holders in buckets.values():
        for node in holders:
            _add_drift_item(nodes[node], key, f'{key}: reference {reference} unreadable; values differ ({joined})')


def _drift_groups(flats, reference, keys):
    drifted = []
    consistent = []
    reported = []
    for key in keys:
        rows = []
        for node, flat in flats.items():
            entry = flat.get(key)
            if entry is None:
                continue
            label = _entry_text(entry)
            rows.append((node, label, entry.get('count')))
        if not rows:
            continue
        on_reference = key in flats.get(reference, {})
        if not on_reference and any(key.startswith(prefix) for prefix in _EXTRA_OK_PREFIXES):
            reported.append({'component': key, 'rows': _group_rows(rows, reference)})
            continue
        values = {label for _, label, _ in rows}
        target = consistent if len(values) == 1 and len(rows) == len(flats) else drifted
        target.append({'component': key, 'rows': _group_rows(rows, reference)})
    return {'drifted': drifted, 'consistent': consistent, 'reported': reported}


def _group_rows(rows, reference):
    grouped = []
    for node, label, count in rows:
        found = None
        for item in grouped:
            if item['value'] == label:
                found = item
                break
        if found is None:
            found = {'value': label, 'nodes': [], 'reference': False, 'count': count}
            grouped.append(found)
        found['nodes'].append(node)
        if node == reference:
            found['reference'] = True
        if count:
            found['count'] = count
    return grouped


def _sku_identity(spec):
    if not isinstance(spec, dict):
        return spec if is_sentinel(spec) else UNAVAILABLE, UNAVAILABLE
    return spec.get('market_name', UNAVAILABLE), spec.get('device_id', UNAVAILABLE)


def _match_sku(matrix, market_name, device_id):
    text = str(market_name or '')
    for name, spec in (matrix.get('skus') or {}).items():
        match = spec.get('match') or {}
        contains = str(match.get('market_name_contains') or '').strip()
        if contains:
            if contains.upper() in text.upper():
                return name
            continue
        names = [item.strip() for item in match.get('market_name') or []]
        devices = [str(item).strip().lower() for item in match.get('device_id') or []]
        if market_name in names and str(device_id).lower() in devices:
            return name
    return None


def _constraint_list(row):
    '''Each constrained component, in row order, as (column, key, matcher inputs).'''
    checks = []
    components = row.get('components') or {}
    for key in _SCALAR_COMPONENT_KEYS:
        if key in components:
            column = 'gpu_ifwi' if key == 'gpu_ifwi' else key
            checks.append(
                {
                    'column': column,
                    'key': key,
                    'kind': 'scalar' if key != 'gpu_ifwi' else 'gpu_ifwi',
                    'approved': components[key],
                }
            )
    for fw_id, versions in (components.get('gpu_fw') or {}).items():
        checks.append(
            {'column': 'gpu_fw', 'key': f'gpu_fw.{fw_id}', 'kind': 'gpu_fw', 'fw_id': fw_id, 'approved': versions}
        )
    for driver, fields in (components.get('nic') or {}).items():
        for field, versions in fields.items():
            checks.append(
                {
                    'column': 'nic',
                    'key': f'nic.{driver}.{field}',
                    'kind': 'nic',
                    'driver': driver,
                    'field': field,
                    'approved': versions,
                }
            )
    for part, fields in (components.get('transceiver') or {}).items():
        for field, versions in fields.items():
            checks.append(
                {
                    'column': 'transceiver',
                    'key': f'transceiver.{part}.{field}',
                    'kind': 'transceiver',
                    'part': part,
                    'field': field,
                    'approved': versions,
                }
            )
    for model, fields in (components.get('nvme') or {}).items():
        for field, versions in fields.items():
            checks.append(
                {
                    'column': 'nvme',
                    'key': f'nvme.{model}.{field}',
                    'kind': 'nvme',
                    'model': model,
                    'field': field,
                    'approved': versions,
                }
            )
    for kind in _DEVICE_ID:
        listed = list(components.get(kind) or {})
        if listed:
            checks.append(
                {
                    'column': kind,
                    'key': f'{kind}.{_DEVICE_ID[kind]}',
                    'kind': 'devices',
                    'device_class': kind,
                    'approved': listed,
                }
            )
    for name, expected in (row.get('required_env') or {}).items():
        checks.append(
            {'column': 'env', 'key': f'env.{name}', 'kind': 'required_env', 'name': name, 'approved': expected}
        )
    for name in row.get('unset_env') or []:
        checks.append({'column': 'env', 'key': f'env.{name}', 'kind': 'unset_env', 'name': name, 'approved': 'unset'})
    return checks


def _approved_text(approved):
    if isinstance(approved, list):
        return ' or '.join(approved)
    if approved is None:
        return 'set'
    return str(approved)


def _score_check(inventory, check):
    kind = check['kind']
    if kind == 'scalar':
        value = inventory.get(check['key'], UNAVAILABLE)
        return _score_value(value, check['approved'])
    if kind == 'gpu_ifwi':
        return _score_all_devices(inventory.get('gpu_ifwi'), check['approved'])
    if kind == 'gpu_fw':
        return _score_fw(inventory.get('gpu_fw'), check['fw_id'], check['approved'])
    if kind == 'nic':
        return _score_nic(inventory.get('nic'), check['driver'], check['field'], check['approved'])
    if kind == 'transceiver':
        return _score_transceiver(inventory.get('transceiver'), check['part'], check['field'], check['approved'])
    if kind == 'nvme':
        return _score_nvme(inventory.get('nvme'), check['model'], check['field'], check['approved'])
    if kind == 'devices':
        return _score_unlisted_devices(inventory.get(check['device_class']), check['device_class'], check['approved'])
    if kind == 'required_env':
        return _score_required_env(inventory.get('env'), check['name'], check['approved'])
    if kind == 'unset_env':
        return _score_unset_env(inventory.get('env'), check['name'])
    return False, UNAVAILABLE, True


def _score_value(value, approved):
    if isinstance(value, list):
        if not value:
            return False, UNAVAILABLE, True
        for item in value:
            if is_sentinel(item):
                return False, item, True
        for item in value:
            if item not in approved:
                return False, item, False
        return True, value[0], False
    if is_sentinel(value):
        return False, value, True
    return value in approved, value, False


def _score_all_devices(group, approved):
    if not isinstance(group, dict) or not group:
        value = group if is_sentinel(group) else UNAVAILABLE
        return False, value, True
    values = list(group.values())
    if any(is_sentinel(value) for value in values):
        return False, next(value for value in values if is_sentinel(value)), True
    if all(value in approved for value in values):
        return True, values[0], False
    mismatch = next(value for value in values if value not in approved)
    return False, mismatch, False


def _score_fw(group, fw_id, approved):
    if not isinstance(group, dict) or not group:
        value = group if is_sentinel(group) else UNAVAILABLE
        return False, value, is_sentinel(value)
    missing = []
    bad = None
    sentinel = None
    for device, per_gpu in sorted(group.items(), key=lambda item: str(item[0])):
        if per_gpu == NA or per_gpu == UNAVAILABLE or not isinstance(per_gpu, dict):
            if per_gpu == NA:
                return False, f'firmware list unavailable gpu {device}', False
            return False, f'firmware list unavailable gpu {device}', is_sentinel(per_gpu)
        if fw_id not in per_gpu:
            missing.append(str(device))
            continue
        value = per_gpu[fw_id]
        if is_sentinel(value):
            sentinel = value
        elif value not in approved and bad is None:
            bad = (device, value)
    if sentinel:
        return False, sentinel, True
    if missing:
        return False, f'{fw_id} gpu {", ".join(missing)} not reported', False
    if bad:
        return False, bad[1], False
    return True, approved[0], False


def _score_nic(group, driver, field, approved):
    if not isinstance(group, dict):
        value = group if is_sentinel(group) else UNAVAILABLE
        return False, value, is_sentinel(value)
    matched = []
    for spec in group.values():
        if isinstance(spec, dict) and spec.get('driver') == driver:
            matched.append(spec.get(field, UNAVAILABLE))
        elif not isinstance(spec, dict) and is_sentinel(spec):
            return False, spec, True
    if not matched:
        return False, 'not reported', False
    return _score_all_devices({index: value for index, value in enumerate(matched)}, approved)


def _score_transceiver(group, part, field, approved):
    if not isinstance(group, dict):
        value = group if is_sentinel(group) else UNAVAILABLE
        return False, value, is_sentinel(value)
    values = []
    saw_sentinel = None
    for spec in group.values():
        if not isinstance(spec, dict):
            saw_sentinel = spec if is_sentinel(spec) else UNAVAILABLE
            continue
        if spec.get('part') == part:
            values.append(spec.get(field, UNAVAILABLE))
    if saw_sentinel:
        return False, saw_sentinel, True
    if not values:
        return False, 'not reported', False
    return _score_all_devices({index: value for index, value in enumerate(values)}, approved)


def _score_nvme(group, model, field, approved):
    if not isinstance(group, dict):
        value = group if is_sentinel(group) else UNAVAILABLE
        return False, value, is_sentinel(value)
    values = []
    for spec in group.values():
        if isinstance(spec, dict) and spec.get('model') == model:
            values.append(spec.get(field, UNAVAILABLE))
    if not values:
        return False, 'not reported', False
    return _score_all_devices({index: value for index, value in enumerate(values)}, approved)


def _present_device_ids(group, kind):
    '''Driver, part, or model of every device on the node. None when the class is empty or unreadable.'''
    if not isinstance(group, dict) or not group:
        return None
    ids = set()
    for spec in group.values():
        if not isinstance(spec, dict):
            return None
        ids.add(spec.get(_DEVICE_ID[kind]) or UNAVAILABLE)
    return ids


def _not_installed(inventory, check):
    '''A listed driver, part, or model is not required when the node has other devices of that class.

    A class with no devices at all is not skipped, so the node fails on the missing hardware.
    '''
    kind = check['kind']
    if kind not in _DEVICE_ID:
        return False
    present = _present_device_ids(inventory.get(kind), kind)
    return present is not None and check[_DEVICE_ID[kind]] not in present


def _score_unlisted_devices(group, kind, listed):
    present = _present_device_ids(group, kind)
    if present is None:
        return True, '', False
    unlisted = sorted((item for item in present if item not in listed), key=str)
    if unlisted:
        return False, ', '.join(str(item) for item in unlisted), False
    return True, ', '.join(sorted(str(item) for item in present)), False


def _score_row_check(inventory, check):
    if _not_installed(inventory, check):
        return {'check': check, 'ok': True, 'value': '', 'sentinel': False, 'skipped': True}
    ok, value, sentinel = _score_check(inventory, check)
    return {'check': check, 'ok': ok, 'value': value, 'sentinel': sentinel, 'skipped': False}


def _device_values(inventory, check):
    kind = check['kind']
    if kind == 'scalar':
        value = inventory.get(check['key'])
        return value if isinstance(value, list) else []
    group = inventory.get(kind)
    if kind == 'gpu_fw':
        if not isinstance(group, dict):
            return []
        return [
            per_gpu[check['fw_id']]
            for per_gpu in group.values()
            if isinstance(per_gpu, dict) and check['fw_id'] in per_gpu
        ]
    if kind == 'gpu_ifwi':
        return list(group.values()) if isinstance(group, dict) else []
    if kind in _DEVICE_ID and isinstance(group, dict):
        return [
            spec.get(check['field'], UNAVAILABLE)
            for spec in group.values()
            if isinstance(spec, dict) and spec.get(_DEVICE_ID[kind]) == check[_DEVICE_ID[kind]]
        ]
    return []


def _mixed_warnings(inventory, scored):
    '''Constrained device values that differ between devices on one node although every one is allowed.'''
    warnings = []
    for item in scored:
        check = item['check']
        approved = check['approved']
        if not item['ok'] or item['skipped'] or not isinstance(approved, list) or len(approved) < 2:
            continue
        distinct = list(dict.fromkeys(str(value) for value in _device_values(inventory, check)))
        if len(distinct) > 1:
            warnings.append(
                {
                    'name': check['key'],
                    'column': check['column'],
                    'kind': 'warn',
                    'message': f'{check["key"]}: {", ".join(distinct)} on one node (all allowed)',
                    'value': ', '.join(distinct),
                    'approved': _approved_text(approved),
                }
            )
    return warnings


def _env_table(env):
    if isinstance(env, dict):
        return env, None
    return {}, env if is_sentinel(env) else UNAVAILABLE


def _score_required_env(env, name, expected):
    table, sentinel = _env_table(env)
    if sentinel:
        return False, sentinel, True
    if name not in table or table[name] is ENV_UNSET:
        return False, 'unset', False
    value = table[name]
    if is_sentinel(value):
        return False, value, True
    if expected is None:
        return True, value, False
    return value == expected, value, False


def _score_unset_env(env, name):
    table, sentinel = _env_table(env)
    if sentinel:
        return False, sentinel, True
    if name not in table or table[name] is ENV_UNSET:
        return True, 'unset', False
    value = table[name]
    if is_sentinel(value):
        return False, value, True
    return False, value, False


def _unlisted_fw(inventory, row):
    listed = set((row.get('components') or {}).get('gpu_fw') or {})
    firmware = inventory.get('gpu_fw')
    if not isinstance(firmware, dict):
        return []
    notes = []
    for device, per_gpu in sorted(firmware.items(), key=lambda item: str(item[0])):
        if not isinstance(per_gpu, dict):
            continue
        for fw_id in per_gpu:
            if fw_id not in listed:
                notes.append(f'{fw_id} gpu {device}')
    return notes


def _verdict_for(scored, row):
    diffs = [item for item in scored if not item['ok']]
    if not diffs:
        if row['status'] == 'approved':
            return 'Compliant', False
        return 'Compliant, deprecated', False
    if any(item['sentinel'] for item in diffs):
        return 'Unreadable', True
    return 'Not compliant', True


def _resolve_sku(inventory, matrix):
    sku = inventory.get('sku')
    if not isinstance(sku, dict) or not sku:
        value = sku if is_sentinel(sku) else UNAVAILABLE
        return None, {'verdict': 'Unreadable', 'fails': True, 'item': f'sku: {value}', 'sku': ''}
    resolved = []
    for device, spec in sku.items():
        market, device_id = _sku_identity(spec)
        if is_sentinel(market) or is_sentinel(device_id):
            sentinel = market if is_sentinel(market) else device_id
            return None, {'verdict': 'Unreadable', 'fails': True, 'item': f'sku: {sentinel}', 'sku': ''}
        resolved.append(_match_sku(matrix, market, device_id))
    unique = list(dict.fromkeys(resolved))
    if len(unique) != 1 or unique[0] is None:
        if any(item is None for item in unique) and any(item is not None for item in unique):
            return None, {'verdict': 'Unsupported', 'fails': True, 'item': 'mixed SKU', 'sku': ''}
        if unique == [None] or not unique:
            return None, {'verdict': 'Unsupported', 'fails': True, 'item': 'unsupported SKU', 'sku': ''}
        return None, {'verdict': 'Unsupported', 'fails': True, 'item': 'mixed SKU', 'sku': ''}
    return unique[0], None


def evaluate_compliance(inventories, matrix):
    if not (matrix or {}).get('bkcs'):
        return {'skipped': 'no version matrix', 'nodes': {}, 'messages': []}
    nodes = {}
    messages = []
    for node, inventory in inventories.items():
        verdict = _compliance_node(inventory, matrix)
        nodes[node] = verdict
        if verdict['fails']:
            detail = '; '.join(item['message'] for item in verdict['items'] if item['kind'] not in ('info', 'warn'))
            messages.append(
                f'{node} {verdict["summary"]}' + (f': {detail}' if detail and detail not in verdict['summary'] else '')
            )
    return {'skipped': '', 'nodes': nodes, 'messages': messages}


def evaluate_golden(inventories, checks):
    '''Compare each node with the expected values that are set. No checks means nothing to fail.'''
    if not checks:
        return {'skipped': 'no expected values set', 'nodes': {}, 'messages': []}
    nodes = {}
    messages = []
    for node, inventory in inventories.items():
        items = []
        for check in checks:
            ok, value, sentinel = _score_check(inventory, check)
            if ok:
                continue
            items.append(
                {
                    'name': check['key'],
                    'kind': 'sentinel' if sentinel else 'fail',
                    'message': (f'{check["key"]}: {_display(value)} (expected: {_approved_text(check["approved"])})'),
                }
            )
        nodes[node] = {
            'status': 'fail' if items else 'pass',
            'items': items,
            'summary': items[0]['message'] if items else 'PASS',
        }
        for item in items:
            messages.append(f'{node} {item["message"]}')
    return {'skipped': '', 'nodes': nodes, 'messages': messages}


def _row_rank(score, misses, index, row):
    approved = row['status'] == 'approved'
    if misses == 0:
        tier = 0 if approved else 1
    else:
        tier = 2
    return (tier, misses, -score, 0 if approved else 1, index)


def _compliance_node(inventory, matrix):
    sku, blocked = _resolve_sku(inventory, matrix)
    if blocked:
        return _blocked_verdict(blocked)
    candidates = [(index, row) for index, row in enumerate(matrix['bkcs']) if sku in (row.get('skus') or [])]
    if not candidates:
        return _blocked_verdict({'verdict': 'Unsupported', 'fails': True, 'item': f'no BKC row for {sku}', 'sku': sku})
    ranked = []
    for index, row in candidates:
        checks = _constraint_list(row)
        scored = [_score_row_check(inventory, check) for check in checks]
        score = sum(1 for item in scored if item['ok'] and not item['skipped'])
        misses = sum(1 for item in scored if not item['ok'])
        ranked.append((score, misses, index, row, scored))
    # A row the node fully matches always beats one it does not, however many checks the other
    # row constrains, and among full matches an approved row beats a deprecated one.
    ranked.sort(key=lambda item: _row_rank(item[0], item[1], item[2], item[3]))
    score, _misses, _index, row, scored = ranked[0]
    total = sum(1 for item in scored if not item['skipped'])
    verdict, fails = _verdict_for(scored, row)
    items = []
    for item in scored:
        if item['ok']:
            continue
        items.append(
            {
                'name': item['check']['key'],
                'kind': 'sentinel' if item['sentinel'] else 'fail',
                'message': f'{item["check"]["key"]}: {_display(item["value"])} (approved: {_approved_text(item["check"]["approved"])})',
                'value': _display(item['value']),
                'approved': _approved_text(item['check']['approved']),
            }
        )
    for note in _unlisted_fw(inventory, row):
        items.append(
            {'name': 'gpu_fw', 'kind': 'info', 'message': f'unlisted firmware {note}', 'value': note, 'approved': ''}
        )
    warnings = _mixed_warnings(inventory, scored)
    items.extend(warnings)
    mixed = ', '.join(item['name'] for item in warnings)
    if verdict == 'Compliant':
        summary = f'WARN {row["bkc_id"]} mixed {mixed}' if warnings else row['bkc_id']
    elif verdict == 'Compliant, deprecated':
        summary = f'WARN {row["bkc_id"]} deprecated' + (f', mixed {mixed}' if warnings else '')
    elif verdict == 'Not compliant':
        summary = f'{score}/{total} closest {row["bkc_id"]}'
    else:
        summary = verdict
    approved_rows = [candidate[3] for candidate in ranked if candidate[3]['status'] == 'approved']
    cells = _cells(scored, row, approved_rows, inventory, {item['column'] for item in warnings})
    return {
        'verdict': verdict,
        'fails': fails,
        'bkc_id': row['bkc_id'],
        'row_status': row['status'],
        'sku': sku,
        'score': score,
        'total': total,
        'summary': summary,
        'items': items,
        'warnings': [item['message'] for item in warnings],
        'cells': cells,
    }


def _blocked_verdict(blocked):
    return {
        'verdict': blocked['verdict'],
        'fails': blocked['fails'],
        'bkc_id': '',
        'row_status': '',
        'sku': blocked.get('sku', ''),
        'score': 0,
        'total': 0,
        'summary': blocked['item'],
        'items': [
            {'name': 'sku', 'kind': 'fail', 'message': blocked['item'], 'value': blocked['item'], 'approved': ''}
        ],
        'warnings': [],
        'cells': {},
    }


def _cells(scored, row, approved_rows, inventory, mixed_columns):
    by_column = {}
    for item in scored:
        if not item['skipped']:
            by_column.setdefault(item['check']['column'], []).append(item)
    cells = {}
    for column, items in by_column.items():
        if any(not item['ok'] and not item['sentinel'] for item in items):
            cells[column] = 'fail'
        elif any(item['sentinel'] and not item['ok'] for item in items):
            cells[column] = 'denied'
        elif row['status'] == 'deprecated' and any(
            not _approved_has_check(approved_rows, item['check'], inventory) for item in items
        ):
            cells[column] = 'deprecated'
        elif column in mixed_columns:
            cells[column] = 'mixed'
        else:
            cells[column] = 'pass'
    return cells


def _approved_has_check(approved_rows, check, inventory):
    if not approved_rows:
        return True
    constrained = False
    for row in approved_rows:
        twin = _find_check(row, check)
        if twin is None:
            continue
        constrained = True
        if _score_row_check(inventory, twin)['ok']:
            return True
    return not constrained


def _find_check(row, check):
    for candidate in _constraint_list(row):
        if candidate['key'] == check['key'] and candidate['kind'] == check['kind']:
            return candidate
    return None


def _node_record(status, summary, items):
    return {
        'status': status,
        'items_summary': summary,
        'items': items,
        'errors_json_href': '',
        'log_tarball_href': '',
    }


def drift_records(drift):
    records = {}
    reference = drift['reference']
    for node, info in drift['nodes'].items():
        label = 'PASS' if info['status'] == 'pass' else 'FAIL'
        if node == reference and info['status'] == 'pass':
            label = 'PASS reference'
        items = [{'name': item['name'], 'status': 'fail', 'message': item['message']} for item in info['items']]
        for note in info['reported']:
            items.append({'name': 'reported', 'status': 'na', 'message': note})
        summary = info['items'][0]['message'] if info['items'] else label
        records[str(node)] = _node_record('fail' if info['status'] == 'fail' else 'pass', summary, items)
    return records


def compliance_records(compliance, nodes):
    if compliance.get('skipped'):
        return {str(node): _node_record('na', compliance['skipped'], []) for node in nodes}
    records = {}
    for node, verdict in compliance['nodes'].items():
        if verdict['verdict'] == 'Compliant':
            status = 'pass'
        elif verdict['verdict'] == 'Compliant, deprecated':
            status = 'pass'
        else:
            status = 'fail'
        items = []
        if verdict['verdict'] == 'Compliant, deprecated':
            items.append({'name': 'bkc', 'status': 'warn', 'message': f'matches deprecated BKC {verdict["bkc_id"]}'})
        for item in verdict['items']:
            if item['kind'] == 'warn':
                item_status = 'warn'
            elif item['kind'] == 'info':
                item_status = 'na'
            else:
                item_status = 'fail'
            items.append({'name': item['name'], 'status': item_status, 'message': item['message']})
        records[str(node)] = _node_record(status, verdict['summary'], items)
    return records


def golden_records(golden, nodes):
    if golden.get('skipped'):
        return {str(node): _node_record('na', golden['skipped'], []) for node in nodes}
    records = {}
    for node, info in golden['nodes'].items():
        items = [{'name': item['name'], 'status': 'fail', 'message': item['message']} for item in info['items']]
        status = 'fail' if info['status'] == 'fail' else 'pass'
        records[str(node)] = _node_record(status, info['summary'], items)
    return records


def _escape(value):
    return html.escape(str(value if value is not None else ''))


def render_version_page(run):
    '''Standalone HTML page: heatmap, failing cells, drift groups, and the rows that applied.'''
    drift = run['drift']
    compliance = run['compliance']
    sudo = run.get('sudo') or {}
    sudo_yes = sum(1 for value in sudo.values() if value)
    sku = ''
    if compliance.get('nodes'):
        sku = next((info['sku'] for info in compliance['nodes'].values() if info.get('sku')), '')
    header = (
        f'matrix: {_escape(run.get("matrix_label") or "none")} · SKU {_escape(sku or "—")} · '
        f'mode: {_escape(run.get("mode"))} · sudo: yes on {sudo_yes}/{len(sudo) or 0} nodes'
    )
    columns = [column for column in HEATMAP_COLUMNS if _column_used(column, compliance, run['inventories'])]
    heatmap = _heatmap_table(columns, compliance, run['inventories'], drift['reference'])
    failures = _failure_table(compliance)
    warnings = _warning_list(compliance)
    compliance_status_html = _compliance_status(compliance, run.get('enforce'))
    drift_status_html = _drift_status(drift)
    golden = run.get('golden')
    expected_html = '' if golden is None else f'<h2>Expected values</h2>\n{_expected_status(golden)}'
    drift_html = _group_table('Drifted', drift['groups']['drifted'])
    reported_html = _group_table('Reported', drift['groups']['reported'])
    consistent_html = _group_table('Consistent', drift['groups']['consistent'])
    matrix_html = _matrix_table(run.get('matrix') or {}, sku)
    shell = _escape(run.get('shell'))
    unreachable = run.get('unreachable') or {}
    unreachable_html = ''
    if unreachable:
        rows = ''.join(f'<li>{_escape(node)}: {_escape(reason)}</li>' for node, reason in unreachable.items())
        unreachable_html = (
            f'<p class="fail"><strong>Could not read {len(unreachable)} node(s); they are not compared.</strong></p>'
            f'<ul>{rows}</ul>'
        )
    return f'''<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Version compatibility</title>
<style>
body {{ font: 14px/1.4 sans-serif; margin: 24px; color: #1a1a1a; }}
table {{ border-collapse: collapse; margin: 8px 0 16px; }}
th, td {{ border: 1px solid #ddd; padding: 4px 8px; text-align: left; vertical-align: top; }}
th {{ background: #f4f4f4; }}
.pass {{ background: #d1e7dd; }}
.fail {{ background: #f8d7da; }}
.deprecated {{ background: #fff3cd; }}
.mixed {{ background: #fff3cd; }}
.denied {{ background: #e2e3e5; }}
.open {{ background: #fff; }}
.scroll {{ overflow-x: auto; }}
</style></head><body>
<h1>Version compatibility</h1>
<p>{header}</p>
<p>Environment read from the {shell}. Scheduler variables (SLURM_*, SPUR_*) are not published.</p>
{unreachable_html}
<p>Drift reference: {_escape(drift["reference"])} ({_escape(run.get("reference_source"))}). Passwordless sudo was not available on: {_escape(", ".join(node for node, ok in sudo.items() if not ok) or "none")}.</p>
<h2>Compliance</h2>
{compliance_status_html}
<div class="scroll">{heatmap}</div>
<p>■ pass · ✗ fail · ~ deprecated · ≈ mixed allowed values · ? denied or unavailable · · not constrained</p>
{failures}
{warnings}
<h2>Drift and inventory</h2>
{drift_status_html}
{drift_html}
{reported_html}
<details open><summary>Consistent components</summary>{consistent_html}</details>
<h2>Version Matrix</h2>
{matrix_html}
{expected_html}
</body></html>
'''


def _column_used(column, compliance, inventories):
    if column in (
        'os',
        'kernel',
        'bios',
        'bmc',
        'rocm',
        'amdgpu',
        'amdsmi',
        'gpu_ifwi',
        'gpu_fw',
        'nic',
        'transceiver',
        'nvme',
        'env',
    ):
        return True
    if any(column in (info.get('cells') or {}) for info in (compliance.get('nodes') or {}).values()):
        return True
    if column in ('ifoe_fw', 'ifoe_kmod'):
        return any(not is_sentinel((inventory or {}).get(column, UNAVAILABLE)) for inventory in inventories.values())
    return False


def _heatmap_table(columns, compliance, inventories, reference):
    if compliance.get('skipped'):
        return f'<p>Compliance skipped: {_escape(compliance["skipped"])}.</p>'
    head = ''.join(f'<th>{_escape(column)}</th>' for column in columns)
    body = []
    for node in inventories:
        info = (compliance.get('nodes') or {}).get(node, {})
        verdict = info.get('verdict', '')
        if verdict == 'Not compliant':
            verdict = f'Not compliant {info.get("score")}/{info.get("total")}'
        ref = ' (reference)' if node == reference else ''
        cells = ''.join(
            f'<td class="{_escape(_cell_class(info, column))}">{_cell_mark(info, column)}</td>' for column in columns
        )
        body.append(
            f'<tr><td>{_escape(node)}{_escape(ref)}</td><td>{_escape(verdict)}</td><td>{_escape(info.get("bkc_id", ""))}</td>{cells}</tr>'
        )
    return f'<table><tr><th>Node</th><th>Verdict</th><th>BKC</th>{head}</tr>{"".join(body)}</table>'


def _cell_class(info, column):
    return (info.get('cells') or {}).get(column, 'open')


def _cell_mark(info, column):
    kind = (info.get('cells') or {}).get(column)
    return {'pass': '■', 'fail': '✗', 'deprecated': '~', 'mixed': '≈', 'denied': '?'}.get(kind, '·')


def _failure_table(compliance):
    rows = []
    for node, info in (compliance.get('nodes') or {}).items():
        for item in info.get('items') or []:
            if item['kind'] in ('info', 'warn'):
                continue
            rows.append(
                f'<tr><td>{_escape(node)}</td><td>{_escape(item["name"])}</td><td>{_escape(item["value"])}</td>'
                f'<td>{_escape(item["approved"])}</td><td>{_escape(info.get("bkc_id", ""))}</td></tr>'
            )
    if not rows:
        return '<p>No failing compliance cells.</p>'
    return (
        '<table><tr><th>Node</th><th>Component</th><th>Value</th><th>Approved</th><th>Closest BKC</th></tr>'
        + ''.join(rows)
        + '</table>'
    )


def _warning_list(compliance):
    rows = [
        f'<li>{_escape(node)}: {_escape(message)}</li>'
        for node, info in (compliance.get('nodes') or {}).items()
        for message in info.get('warnings') or []
    ]
    if not rows:
        return ''
    return f'<p>Mixed values on one node (every value is allowed):</p><ul>{"".join(rows)}</ul>'


_NO_NODES = 'no reachable node to compare'


def drift_summary(drift):
    nodes = drift.get('nodes') or {}
    if not nodes:
        return f'Version drift: {_NO_NODES} (reference {drift["reference"]})'
    passed = sum(1 for info in nodes.values() if info['status'] == 'pass')
    return f'Version drift: {passed}/{len(nodes)} nodes pass (reference {drift["reference"]})'


def compliance_summary(compliance, enforce):
    nodes = compliance.get('nodes') or {}
    if not nodes:
        return f'Version matrix: {_NO_NODES}'
    passed = sum(1 for verdict in nodes.values() if not verdict['fails'])
    mode = 'enforced' if enforce else 'not enforced'
    return f'Version matrix: {passed}/{len(nodes)} nodes compliant ({mode})'


def golden_summary(result):
    nodes = result.get('nodes') or {}
    if not nodes:
        return f'Expected values: {_NO_NODES}'
    passed = sum(1 for info in nodes.values() if info['status'] == 'pass')
    return f'Expected values: {passed}/{len(nodes)} nodes match'


def terminal_summary_lines(run):
    '''One (status, text) pair per check for the end-of-run terminal summary.

    Status is PASS, FAIL, WARN (matrix misses that enforcement does not fail) or SKIP.
    '''
    drift = run['drift']
    compliance = run['compliance']
    golden = run['golden']
    drift_failed = not drift['nodes'] or any(info['status'] == 'fail' for info in drift['nodes'].values())
    lines = [('FAIL' if drift_failed else 'PASS', drift_summary(drift))]
    if compliance.get('skipped'):
        lines.append(('SKIP', f'Version matrix: skipped ({compliance["skipped"]})'))
    else:
        failed = any(verdict['fails'] for verdict in compliance['nodes'].values())
        if not compliance['nodes']:
            status = 'FAIL'
        else:
            status = 'PASS' if not failed else ('FAIL' if run.get('enforce') else 'WARN')
        lines.append((status, compliance_summary(compliance, run.get('enforce'))))
    if golden.get('skipped'):
        lines.append(('SKIP', f'Expected values: skipped ({golden["skipped"]})'))
    else:
        failed = not golden['nodes'] or any(info['status'] == 'fail' for info in golden['nodes'].values())
        lines.append(('FAIL' if failed else 'PASS', golden_summary(golden)))
    unreachable = run.get('unreachable') or {}
    if unreachable:
        names = ', '.join(str(node) for node in unreachable)
        lines.append(('FAIL', f'Unreachable: {len(unreachable)} node(s) not compared: {names}'))
    return lines


def _result_banner(title, skipped, failed, total, fail_verb, pass_text, note=''):
    if skipped:
        return f'<p><strong>{_escape(title)}: skipped</strong> · {_escape(skipped)}</p>'
    if not total:
        return f'<p class="fail"><strong>{_escape(title)}: FAIL</strong> · {_NO_NODES}</p>'
    if failed:
        listed = _escape(', '.join(str(node) for node in failed))
        suffix = f' · {_escape(note)}' if note else ''
        return (
            f'<p class="fail"><strong>{_escape(title)}: FAIL</strong> · {len(failed)} of {total} node(s) '
            f'{fail_verb}: {listed}{suffix}</p>'
        )
    return f'<p class="pass"><strong>{_escape(title)}: PASS</strong> · {_escape(pass_text)}</p>'


def _compliance_status(compliance, enforce):
    skipped = compliance.get('skipped')
    if skipped:
        return _result_banner('Version matrix', skipped, [], 0, '', '')
    nodes = compliance.get('nodes') or {}
    failed = [node for node, verdict in nodes.items() if verdict.get('fails')]
    note = 'enforcement is off, so the test still passes' if failed and enforce is False else ''
    return _result_banner(
        'Version matrix', '', failed, len(nodes), 'not compliant', f'all {len(nodes)} node(s) compliant', note
    )


def _expected_status(golden):
    nodes = golden.get('nodes') or {}
    failed = [node for node, info in nodes.items() if info.get('status') == 'fail']
    banner = _result_banner(
        'Expected values', golden.get('skipped'), failed, len(nodes), 'differ', f'all {len(nodes)} node(s) match'
    )
    if not failed:
        return banner
    items = ''.join(f'<li>{_escape(message)}</li>' for message in golden.get('messages') or [])
    return banner + (f'<ul>{items}</ul>' if items else '')


def _drift_status(drift):
    nodes = drift.get('nodes') or {}
    failed = [node for node, info in nodes.items() if info['status'] == 'fail']
    reference = _escape(drift['reference'])
    if not nodes:
        return f'<p class="fail"><strong>Drift: FAIL</strong> · {_NO_NODES} (reference {reference})</p>'
    if failed:
        listed = _escape(
            ', '.join(f'{node} (reference)' if node == drift['reference'] else str(node) for node in failed)
        )
        if drift['reference'] in failed:
            reason = (nodes[drift['reference']].get('items') or [{}])[0].get('message') or 'drift failed'
            detail = f'the reference node failed on its own: {_escape(reason)}'
            return (
                f'<p class="fail"><strong>Drift: FAIL</strong> · {len(failed)} of {len(nodes)} node(s) failed: '
                f'{listed} · {detail}</p>'
            )
        return (
            f'<p class="fail"><strong>Drift: FAIL</strong> · {len(failed)} of {len(nodes)} node(s) '
            f'differ from reference {reference}: {listed}</p>'
        )
    return f'<p class="pass"><strong>Drift: PASS</strong> · all {len(nodes)} node(s) match reference {reference}</p>'


def _group_table(title, groups):
    if not groups:
        return f'<h3>{_escape(title)}</h3><p>None.</p>'
    rows = []
    for group in groups:
        for row in group['rows']:
            count = f', {row["count"]} each' if row.get('count') else ''
            ref = ' (ref)' if row.get('reference') else ''
            nodes = ', '.join(row['nodes'])
            rows.append(
                f'<tr><td>{_escape(group["component"])}</td><td>{_escape(row["value"])}{_escape(ref)}</td><td>{_escape(nodes)}{_escape(count)}</td></tr>'
            )
    return f'<h3>{_escape(title)}</h3><table><tr><th>Component</th><th>Value</th><th>Nodes</th></tr>{"".join(rows)}</table>'


def _matrix_table(matrix, sku):
    rows = [row for row in matrix.get('bkcs') or [] if not sku or sku in (row.get('skus') or [])]
    if not rows:
        return '<p>No matrix rows applied to this run.</p>'
    body = []
    for row in rows:
        components = row.get('components') or {}
        gpu_fw = (components.get('gpu_fw') or {}).get('PLDM_BUNDLE', [''])[0]
        body.append(
            '<tr>'
            f'<td>{_escape(row["bkc_id"])}</td><td>{_escape(row["status"])}</td>'
            f'<td>{_escape(_first(components.get("os")))}</td>'
            f'<td>{_escape(_first(components.get("kernel")))}</td>'
            f'<td>{_escape(_first(components.get("system_vendor")))}</td>'
            f'<td>{_escape(_first(components.get("product_name")))}</td>'
            f'<td>{_escape(_first(components.get("bios")))}</td>'
            f'<td>{_escape(_first(components.get("bmc")))}</td>'
            f'<td>{_escape(_first(components.get("rocm")))}</td>'
            f'<td>{_escape(_first(components.get("amdgpu")))}</td>'
            f'<td>{_escape(gpu_fw)}</td>'
            f'<td>{_escape(row.get("reference", ""))}</td></tr>'
        )
    return (
        '<table><tr><th>BKC</th><th>Status</th><th>os</th><th>kernel</th><th>system_vendor</th><th>product_name</th><th>bios</th><th>bmc</th>'
        f'<th>rocm</th><th>amdgpu</th><th>gpu_fw.PLDM_BUNDLE</th><th>reference</th></tr>{"".join(body)}</table>'
    )


def _first(values):
    if isinstance(values, list) and values:
        return values[0]
    return ''


def render_inventory_json(run):
    document = {
        'reference': run['drift']['reference'],
        'mode': run.get('mode'),
        'shell': run.get('shell'),
        'matrix': run.get('matrix_label'),
        'unreachable': run.get('unreachable') or {},
        'sudo': run.get('sudo') or {},
        'nodes': run['inventories'],
    }
    return json.dumps(document, indent=2, sort_keys=True, default=_json_default) + '\n'


def _json_default(value):
    return str(value)


def run_mode():
    '''SSH unless this process is inside a scheduler job step.

    The same environment test as ``is_managed_compute``, kept local so importing
    this module does not pull the orchestrator stack. SPUR sets SPUR_JOB_ID
    alongside the SLURM_* twins.
    '''
    in_step = (
        os.environ.get('SLURM_JOB_ID') is not None
        and os.environ.get('SLURM_STEP_ID') is not None
        and os.environ.get('SLURM_PROCID') is not None
    )
    if not in_step:
        return 'SSH', 'non-interactive SSH shell'
    if os.environ.get('SPUR_JOB_ID'):
        return 'SPUR', 'job-step shell'
    return 'Slurm', 'job-step shell'


def prepare_version_run(orch, config):
    '''Collect one inventory and evaluate drift and compliance. Raises SetupError.'''
    config = config or {}
    enforce = parse_enforce(config.get('version_matrix_enforce', 'True'))
    configured, configured_label = load_configured_matrix(config)
    golden_doc, golden_label = load_golden_config(config)
    env_names = matrix_env_names(configured)
    for name in golden_env_names(golden_doc):
        if name not in env_names:
            env_names.append(name)
    inventories, sudo, unreachable = collect_inventory(orch, env_names)
    if not inventories:
        raise SetupError('inventory collection returned no nodes')
    reachable = {node: inventory for node, inventory in inventories.items() if node not in unreachable}
    head = getattr(orch, 'head_node', None)
    if configured is None:
        matrix, matrix_label = empty_matrix(), ''
    else:
        matrix, matrix_label = configured, configured_label
    reference = resolve_reference(list(inventories), head, config.get('version_drift_reference'))
    mode, shell = run_mode()
    reference_source = (
        'version_drift_reference' if str(config.get('version_drift_reference') or '').strip() else 'head node'
    )
    if reference in unreachable:
        drift = drift_without_reference(list(reachable), reference)
    else:
        drift = evaluate_drift(reachable, reference)
    if configured is None:
        compliance = {'skipped': 'version_matrix_file not set', 'nodes': {}, 'messages': []}
    else:
        compliance = evaluate_compliance(reachable, matrix)
    if golden_doc is None:
        golden = {'skipped': 'expected_values_file not set', 'nodes': {}, 'messages': []}
    else:
        golden = evaluate_golden(reachable, golden_checks(golden_doc))
    if unreachable:
        log.error(
            'version compatibility: %s of %s nodes unreachable: %s',
            len(unreachable),
            len(inventories),
            ', '.join(unreachable),
        )
    log.info(
        'version compatibility: %s nodes, matrix %s, reference %s, sudo on %s/%s',
        len(inventories),
        matrix_label or 'none',
        reference,
        sum(1 for ok in sudo.values() if ok),
        len(sudo),
    )
    log_checked_versions(reachable, compliance)
    return {
        'inventories': inventories,
        'unreachable': unreachable,
        'sudo': sudo,
        'matrix': matrix,
        'matrix_label': matrix_label,
        'enforce': enforce,
        'drift': drift,
        'compliance': compliance,
        'golden': golden,
        'golden_label': golden_label,
        'mode': mode,
        'shell': shell,
        'reference_source': reference_source,
    }
