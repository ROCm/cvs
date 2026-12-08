"""Shared sysfs GID probing and validation for RDMA suites."""

import shlex

SYSFS_IB_ROOT = '/sys/class/infiniband'
DEFAULT_GID_TYPE = 'RoCE v2'
GID_TYPE_ANY = 'any'
ZERO_GID = '0000:0000:0000:0000:0000:0000:0000:0000'
IPV4_MAPPED_GID_PREFIX = '0000:0000:0000:0000:0000:ffff:'
LINK_LOCAL_GID_PREFIX = 'fe80:'

GID_OK = 'OK'
GID_EMPTY = 'EMPTY'
GID_MISSING = 'MISSING'
GID_DEVICE_MISSING = 'DEVICE_MISSING'
GID_WRONG_TYPE = 'WRONG_TYPE'
GID_NOT_REPORTED = 'NOT_REPORTED'


def normalize_gid_index(gid_index):
    """Return a safe, non-negative sysfs GID index."""
    index = str(gid_index).strip()
    if not index.isascii() or not index.isdigit():
        raise ValueError(f"gid_index must be a non-negative integer, got {gid_index!r}")
    return index


def is_auto_gid_index(gid_index):
    """Whether an index requests automatic selection."""
    return gid_index is None or str(gid_index).strip().lower() in ('', 'auto')


def is_infiniband(link_layer):
    """Whether a sysfs port link layer is native InfiniBand."""
    return (link_layer or '').strip().lower() == 'infiniband'


def gid_type_matches(actual, expected):
    """Compare sysfs GID types, including the configured escape hatch."""
    wanted = ' '.join((expected or '').split()).lower()
    return wanted in ('', GID_TYPE_ANY) or ' '.join((actual or '').split()).lower() == wanted


def gid_scope(gid):
    """Classify a GID address by its prefix."""
    value = (gid or '').lower()
    if value.startswith(IPV4_MAPPED_GID_PREFIX):
        return 'ipv4-mapped'
    if value.startswith(LINK_LOCAL_GID_PREFIX):
        return 'link-local'
    return 'global'


def build_gid_probe_cmd(gid_index, devices=None, port=1):
    """Build a shell command to read one GID and its type per device."""
    index = normalize_gid_index(gid_index)
    targets = (
        ' '.join(shlex.quote(f'{SYSFS_IB_ROOT}/{device}') for device in devices)
        if devices is not None
        else f'{SYSFS_IB_ROOT}/*'
    )
    skip_missing = '[ -d "$dev" ] || continue;' if devices is None else ''
    return f'''
for dev in {targets}; do
    {skip_missing}
    dev_name=$(basename "$dev"); echo "DEVICE:$dev_name"
    if [ ! -d "$dev" ]; then echo "DEVICE_MISSING"; continue; fi
    echo "LINK_LAYER:$(cat "$dev/ports/{port}/link_layer" 2>/dev/null)"
    if [ -f "$dev/ports/{port}/gids/{index}" ]; then
        echo "GID:$(cat "$dev/ports/{port}/gids/{index}" 2>/dev/null)"
        echo "GID_TYPE:$(cat "$dev/ports/{port}/gid_attrs/types/{index}" 2>/dev/null)"
    else
        echo "GID_MISSING"
    fi
done
'''


def parse_gid_probe_output(output):
    """Parse tagged per-device GID probe output."""
    entries = {}
    current = None
    for line in (output or '').splitlines():
        line = line.strip()
        if line.startswith('DEVICE:'):
            current = line.partition(':')[2].strip()
            entries[current] = {'present': True, 'link_layer': '', 'gid': None, 'gid_type': ''}
        elif current is not None:
            entry = entries[current]
            if line == 'DEVICE_MISSING':
                entry['present'] = False
            elif line == 'GID_MISSING':
                entry['gid'] = None
            elif line.startswith('LINK_LAYER:'):
                entry['link_layer'] = line.partition(':')[2].strip()
            elif line.startswith('GID:'):
                entry['gid'] = line.partition(':')[2].strip()
            elif line.startswith('GID_TYPE:'):
                entry['gid_type'] = line.partition(':')[2].strip()
    return entries


def check_gid_entry(device, entry, gid_index, expected_gid_type=DEFAULT_GID_TYPE):
    """Check presence, value, and type of one device's GID."""
    index = str(gid_index)
    if entry is None:
        return GID_NOT_REPORTED, f'RDMA device {device} was not reported by the GID probe'
    if not entry['present']:
        return GID_DEVICE_MISSING, f'RDMA device {device} not found under {SYSFS_IB_ROOT}'
    gid = entry['gid']
    if gid is None:
        return GID_MISSING, f'GID index {index} missing on {device}: no sysfs GID entry'
    # Checked before the InfiniBand exemption on purpose: the kernel never stores an
    # all-zero GID, so no verbs QP can use it on any link layer. Unused InfiniBand
    # slots read as the subnet prefix with a zero GUID (fe80::), are valid, and pass.
    if not gid or gid.lower() == ZERO_GID:
        return GID_EMPTY, f"GID index {index} is empty on {device} (value '{gid}')"
    if is_infiniband(entry['link_layer']):
        return GID_OK, ''
    if not gid_type_matches(entry['gid_type'], expected_gid_type):
        return GID_WRONG_TYPE, (
            f"GID index {index} on {device} has type '{entry['gid_type'] or 'unknown'}', "
            f"expected '{expected_gid_type}' (GID {gid})"
        )
    return GID_OK, ''


def build_gid_table_cmd(devices=None, port=1):
    """Build a shell command to dump populated GID table entries and the port link layer."""
    targets = (
        ' '.join(shlex.quote(f'{SYSFS_IB_ROOT}/{device}') for device in devices)
        if devices is not None
        else f'{SYSFS_IB_ROOT}/*'
    )
    return f'''
for dev in {targets}; do
    [ -d "$dev" ] || continue
    dev_name=$(basename "$dev")
    link_layer=$(cat "$dev/ports/{port}/link_layer" 2>/dev/null)
    for entry in "$dev"/ports/{port}/gids/*; do
        [ -f "$entry" ] || continue
        idx=$(basename "$entry")
        gid=$(cat "$entry" 2>/dev/null)
        [ -n "$gid" ] && [ "$gid" != "{ZERO_GID}" ] || continue
        gid_type=$(cat "$dev/ports/{port}/gid_attrs/types/$idx" 2>/dev/null)
        echo "GIDENT|$dev_name|$idx|$gid|$gid_type|$link_layer"
    done
done
'''


def parse_gid_table_output(output):
    """Parse populated GID table entries from tagged output."""
    tables = {}
    for line in (output or '').splitlines():
        parts = line.strip().split('|')
        if (
            len(parts) not in (5, 6)
            or parts[0] != 'GIDENT'
            or not parts[1]
            or not parts[2].isascii()
            or not parts[2].isdigit()
            or not parts[3]
        ):
            continue
        tables.setdefault(parts[1], {})[int(parts[2])] = {
            'gid': parts[3].strip(),
            'gid_type': parts[4].strip(),
            'link_layer': parts[5].strip() if len(parts) == 6 else '',
        }
    return tables


def usable_gid_indices(table, expected_gid_type=DEFAULT_GID_TYPE):
    """Return the set of GID indices in one device's table that a verbs QP can use.

    On RoCE, a candidate must have the expected type and an IPv4-mapped address.
    On InfiniBand, where GID types and IPv4 addresses do not apply, every
    populated index is a candidate.
    """
    return {
        index
        for index, entry in table.items()
        if is_infiniband(entry.get('link_layer'))
        or (gid_type_matches(entry['gid_type'], expected_gid_type) and gid_scope(entry['gid']) == 'ipv4-mapped')
    }


def nic_gid_candidates(table, label, expected_gid_type=DEFAULT_GID_TYPE):
    """Return ``(candidates, error)`` for one NIC's GID table.

    ``error`` is None when the NIC has a usable index. Otherwise it names the NIC
    (``label``) and lists what its table holds, so a NIC with nothing usable is
    reported instead of silently narrowing a common index to nothing.
    """
    candidates = usable_gid_indices(table, expected_gid_type)
    if candidates:
        return candidates, None
    summary = (
        ', '.join(f"idx={index} type={entry['gid_type']} gid={entry['gid']}" for index, entry in sorted(table.items()))
        or 'none'
    )
    return candidates, f'{label}: no {expected_gid_type} GID with an IPv4-mapped address (found: {summary})'


def select_common_gid_index(tables_by_node, node_dev_dict, expected_gid_type=DEFAULT_GID_TYPE):
    """Find the lowest GID index usable on every selected NIC.

    Candidates per NIC come from usable_gid_indices; on InfiniBand index 0 (the
    port GID) normally wins.
    """
    common = None
    errors = []
    candidates_by_nic = {}
    for node, devices in node_dev_dict.items():
        for device in devices:
            table = tables_by_node.get(node, {}).get(device, {})
            candidates, error = nic_gid_candidates(table, f'Node {node} NIC {device}', expected_gid_type)
            candidates_by_nic[f'{node}/{device}'] = candidates
            if error:
                errors.append(error)
            common = candidates if common is None else common & candidates
    if errors:
        return None, errors
    if not common:
        summary = '; '.join(f'{nic}={sorted(indices)}' for nic, indices in candidates_by_nic.items())
        return None, [
            f'No GID index is usable on every NIC ({expected_gid_type} with an IPv4-mapped address on RoCE, '
            f'populated on InfiniBand); candidates per NIC: {summary}'
        ]
    return str(min(common)), []
