'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Hardware inventory check (test_host_inventory).

Two comparisons run on the same collected data. Each node is compared with the
SKU profile it resolves to (the site's source of truth), and, through ``drift``,
with the other nodes that resolved to the same profile.
'''

import json
import os
import re

from cvs.lib import globals, linux_utils
from cvs.lib.platform.host_readiness_base import (
    HostReadinessCheck,
    denied_lines,
    first_marker,
    new_found,
    parse_markers,
    to_number,
)
from cvs.lib.platform.host_sku_profiles import resolve_profile

log = globals.log

INVENTORY_SCHEMA_VERSION = 1
DIMM_SIZE_TOLERANCE_GB = 0.5
# Firmware reserves part of the installed memory, so MemTotal differs a little between identical nodes.
MEM_TOTAL_TOLERANCE = 0.01

_SIZE_RE = re.compile(r'^\s*(\d+(?:\.\d+)?)\s*(KB|MB|GB|TB)\b', re.I)
_BLK_FIELD_RE = re.compile(r'(\w+)="([^"]*)"')
_EDAC_RE = re.compile(r'(?P<path>.*/dimm\d+)/size:(?P<size>\d+)')
_SAFE_NAME_RE = re.compile(r'[^A-Za-z0-9._-]')
_TO_GB = {'KB': 1 / 1024 / 1024, 'MB': 1 / 1024, 'GB': 1, 'TB': 1024}


def parse_size_gb(text):
    '''Return a dmidecode size such as ``64 GB`` or ``65536 MB`` in GB, or None for ``No Module Installed``.'''
    match = _SIZE_RE.match(str(text or ''))
    if not match:
        return None
    return float(match.group(1)) * _TO_GB[match.group(2).upper()]


def parse_lscpu(markers):
    '''Return ``{model, sockets, cores_per_socket, cores}``; a value lscpu did not give is None.'''
    fields = {}
    for line in markers.get('LSCPU', []):
        key, _, value = line.partition(':')
        fields[key.strip()] = value.strip()
    sockets = to_number(fields.get('Socket(s)'))
    per_socket = to_number(fields.get('Core(s) per socket'))
    cores = sockets * per_socket if sockets is not None and per_socket is not None else None
    return {
        'model': fields.get('Model name') or None,
        'sockets': sockets,
        'cores_per_socket': per_socket,
        'cores': cores,
    }


def parse_dimms(markers, output):
    '''Return ``(dimms, source)``. ``source`` is ``dmidecode``, ``edac`` or None when neither could be read.

    A dimm is ``{locator, size_gb, type, speed}``. EDAC gives a size and the sysfs path only.
    Only ``dimm*`` entries count: ``rank*`` entries are chip selects, and on some CPUs they
    list more entries than there are DIMMs, so they cannot give a DIMM count.
    '''
    if not denied_lines(output):
        dimms = []
        current = None
        for line in markers.get('DMI', []):
            text = line.strip()
            if text == 'Memory Device':
                current = {'locator': None, 'size_gb': None, 'type': None, 'speed': None}
                dimms.append(current)
            elif current is not None:
                key, _, value = text.partition(':')
                value = value.strip()
                if key == 'Size':
                    current['size_gb'] = parse_size_gb(value)
                elif key == 'Locator':
                    current['locator'] = value
                elif key == 'Type':
                    current['type'] = value
                elif key == 'Speed':
                    current['speed'] = value
        return [dimm for dimm in dimms if dimm['size_gb']], 'dmidecode'
    entries = [_EDAC_RE.search(line) for line in markers.get('EDAC', [])]
    entries = [entry for entry in entries if entry and int(entry.group('size')) > 0]
    dimms = [
        {'locator': entry.group('path'), 'size_gb': int(entry.group('size')) / 1024, 'type': None, 'speed': None}
        for entry in entries
    ]
    return dimms, ('edac' if dimms else None)


def parse_block_devices(markers):
    '''Return ``[{name, size_gb, tran, type, model}, ...]`` from ``lsblk -P`` lines. GB is 10^9 bytes.'''
    devices = []
    for line in markers.get('BLK', []):
        fields = dict(_BLK_FIELD_RE.findall(line))
        size = to_number(fields.get('SIZE'))
        devices.append(
            {
                'name': fields.get('NAME', ''),
                'size_gb': size / 1e9 if size is not None else None,
                'tran': fields.get('TRAN', ''),
                'type': fields.get('TYPE', ''),
                'model': fields.get('MODEL', '').strip(),
            }
        )
    return devices


def nvme_devices(devices):
    return [
        device
        for device in devices
        if device['type'] == 'disk' and (device['tran'] == 'nvme' or device['name'].startswith('nvme'))
    ]


def parse_nics(markers):
    '''Return ``[{name, operstate, speed, driver, rdma, vf, physical}, ...]`` from the NIC probe lines.'''
    nics = []
    for line in markers.get('NIC', []):
        parts = line.split('|')
        if len(parts) < 7:
            continue
        speed = to_number(parts[2])
        nics.append(
            {
                'name': parts[0],
                'operstate': parts[1].strip(),
                'speed': speed,
                'driver': parts[3].strip(),
                'rdma': parts[4].strip() == '1',
                'vf': parts[5].strip() == '1',
                'physical': parts[6].strip() == '1',
            }
        )
    return nics


def frontend_nics(nics, backend_interfaces):
    '''PCI, non-VF NICs that are not backend.

    A NIC on USB, such as a BMC host interface, has no PCI vendor file and is not a front-end NIC.
    '''
    backend = set(backend_interfaces or [])
    return [nic for nic in nics if nic['physical'] and not nic['vf'] and nic['name'] not in backend]


def _safe_name(node):
    return _SAFE_NAME_RE.sub('_', str(node))


def export_inventory(results, directory):
    '''Write ``<node>.json`` and ``host_inventory.json`` under ``directory``. Return True on success.

    A write failure is logged and never changes a check result.
    '''
    records = {}
    for node, result in results.items():
        details = result['details']
        records[node] = {
            'schema_version': INVENTORY_SCHEMA_VERSION,
            'node': node,
            'status': result['status'],
            'profile': details.get('profile'),
            'inventory': details.get('inventory'),
            'errors': result['errors'],
            'warnings': result['warnings'],
        }
    try:
        os.makedirs(directory, exist_ok=True)
        for node, record in records.items():
            with open(os.path.join(directory, f'{_safe_name(node)}.json'), 'w') as handle:
                json.dump(record, handle, indent=2)
        with open(os.path.join(directory, 'host_inventory.json'), 'w') as handle:
            json.dump({'schema_version': INVENTORY_SCHEMA_VERSION, 'nodes': records}, handle, indent=2)
    except OSError as exc:
        log.warning('Could not write the host inventory to %s: %s', directory, exc)
        return False
    return True


def _num(value):
    return f'{value:g}'


class HostInventoryCheck(HostReadinessCheck):
    label = 'Host Inventory'
    drift_tolerances = {'MemTotal (GiB)': MEM_TOTAL_TOLERANCE}

    def __init__(self, orch, settings):
        super().__init__(orch, settings)
        self.sku_profiles = [profile.model_dump() for profile in settings.sku_profiles]
        self.default_profile = settings.default_profile
        self.backend_interfaces = []
        self.detected_backend = {}
        self.export_dir = None
        self.exported = False

    def validate_host_config(self, config_dict):
        '''Read the backend NIC names from ``nic_link_interfaces``, which tell frontend from backend NICs.'''
        names = (config_dict or {}).get('nic_link_interfaces') or []
        self.backend_interfaces = [name for name in names if isinstance(name, str)]

    def collect(self):
        '''Without ``nic_link_interfaces``, find the backend NICs the way test_check_be_nic_link_speed does.'''
        if not self.backend_interfaces:
            self.detected_backend = linux_utils.get_backend_nic_dict(self.orch.all, exclude_management=True)
        return super().collect()

    def build_command(self):
        edac = '/sys/devices/system/edac/mc/mc*'
        return '; '.join(
            [
                "lscpu 2>/dev/null | sed 's/^/LSCPU=/'",
                "echo \"MEM_TOTAL_KB=$(grep -m1 '^MemTotal:' /proc/meminfo 2>/dev/null | sed 's/[^0-9]//g')\"",
                'if _out=$(sudo -n dmidecode -t 17 2>&1); then printf "%s\\n" "$_out" | sed "s/^/DMI=/"; '
                'else printf "CVS_CMD_DENIED sudo -n dmidecode -t 17: %s\\n" "$_out" | head -n 1; '
                f"grep -H . {edac}/dimm*/size 2>/dev/null | sed 's/^/EDAC=/'; fi",
                "lsblk -d -e 7 -b -n -P -o NAME,SIZE,TRAN,TYPE,MODEL 2>/dev/null | sed 's/^/BLK=/'",
                'for n in /sys/class/net/*; do i=$(basename "$n"); '
                'echo "NIC=$i|$(cat "$n/operstate" 2>/dev/null)|$(cat "$n/speed" 2>/dev/null)'
                '|$(basename "$(readlink "$n/device/driver" 2>/dev/null)" 2>/dev/null)'
                '|$([ -e "$n/device/infiniband" ] && echo 1 || echo 0)'
                '|$([ -e "$n/device/physfn" ] && echo 1 || echo 0)'
                '|$([ -e "$n/device/vendor" ] && echo 1 || echo 0)"; done',
            ]
        )

    def _compare(self, profile, inventory, dimm_source, found):
        name = profile['name']
        cpu = inventory['cpu']

        def mismatch(label, shown, expected):
            found['mismatches'].append(f'{label} is {shown}, expected {expected} (profile {name})')

        if profile.get('cpu_sockets') is not None or profile.get('min_cpu_cores') is not None:
            if cpu['sockets'] is None or cpu['cores'] is None:
                found['errors'].append('CPU topology is unreadable: lscpu did not report sockets and cores')
            else:
                if profile.get('cpu_sockets') is not None and cpu['sockets'] != profile['cpu_sockets']:
                    mismatch('CPU sockets', _num(cpu['sockets']), profile['cpu_sockets'])
                if profile.get('min_cpu_cores') is not None and cpu['cores'] < profile['min_cpu_cores']:
                    mismatch('CPU cores', _num(cpu['cores']), f'at least {profile["min_cpu_cores"]}')
        if profile.get('min_ram_gb') is not None:
            if inventory['mem_total_gib'] is None:
                found['errors'].append('MemTotal is unreadable in /proc/meminfo')
            elif inventory['mem_total_gib'] < profile['min_ram_gb']:
                mismatch('RAM', f'{inventory["mem_total_gib"]:.1f} GiB', f'at least {_num(profile["min_ram_gb"])} GiB')
        self._compare_dimms(profile, inventory, dimm_source, found, mismatch)
        if profile.get('nvme_count') is not None:
            floor = profile.get('nvme_min_size_gb')
            counted = [disk for disk in inventory['nvme'] if floor is None or (disk['size_gb'] or 0) >= floor]
            suffix = f' of at least {_num(floor)} GB' if floor is not None else ''
            if len(counted) != profile['nvme_count']:
                mismatch(f'NVMe drive count{suffix}', len(counted), profile['nvme_count'])
        if profile.get('frontend_nic_count') is not None:
            count = len(inventory['frontend_nics'])
            if not inventory['backend_nics']:
                found['errors'].append(
                    'Front-end NICs cannot be counted: no backend NIC was found; set host.nic_link_interfaces'
                )
            elif count != profile['frontend_nic_count']:
                mismatch('Frontend NIC count', count, profile['frontend_nic_count'])
        for interface in profile.get('frontend_nic_interfaces') or []:
            nic = next((entry for entry in inventory['nics'] if entry['name'] == interface), None)
            if nic is None:
                found['mismatches'].append(f'Frontend NIC {interface} does not exist (profile {name})')
            elif nic['operstate'] != 'up':
                found['mismatches'].append(
                    f'Frontend NIC {interface} is {nic["operstate"] or "unknown"}, expected up (profile {name})'
                )

    def _compare_dimms(self, profile, inventory, dimm_source, found, mismatch):
        wants_count = profile.get('dimm_count') is not None
        wants_size = profile.get('dimm_size_gb') is not None
        if not (wants_count or wants_size):
            return
        if dimm_source is None:
            found['errors'].append(
                'DIMM inventory is unreadable: sudo -n dmidecode was refused and EDAC lists no DIMMs'
            )
            return
        dimms = inventory['dimms']
        if wants_count and len(dimms) != profile['dimm_count']:
            mismatch('DIMM count', len(dimms), profile['dimm_count'])
        if wants_size:
            expected = profile['dimm_size_gb']
            off = sorted(
                {
                    round(dimm['size_gb'], 1)
                    for dimm in dimms
                    if abs(dimm['size_gb'] - expected) > DIMM_SIZE_TOLERANCE_GB
                }
            )
            if off:
                shown = ', '.join(_num(size) for size in off)
                mismatch('DIMM size', f'{shown} GB on some DIMMs', f'{_num(expected)} GB on every DIMM')

    def _signature(self, product, inventory, dimm_source):
        cpu = inventory['cpu']
        signature = {'Product name': product or None}
        if cpu['sockets'] is not None:
            signature['CPU sockets'] = cpu['sockets']
        if cpu['cores'] is not None:
            signature['CPU cores'] = cpu['cores']
        if inventory['mem_total_gib'] is not None:
            signature['MemTotal (GiB)'] = inventory['mem_total_gib']
        if dimm_source is not None:
            signature['DIMM count'] = len(inventory['dimms'])
            signature['DIMM sizes (GB)'] = sorted({round(dimm['size_gb'], 1) for dimm in inventory['dimms']})
        signature['NVMe count'] = len(inventory['nvme'])
        signature['NVMe sizes (GB)'] = sorted(round(disk['size_gb'] or 0, 1) for disk in inventory['nvme'])
        signature['Frontend NIC count'] = len(inventory['frontend_nics'])
        signature['NIC link speeds (Mb/s)'] = sorted(
            nic['speed']
            for nic in inventory['nics']
            if nic['physical'] and not nic['vf'] and nic['operstate'] == 'up' and nic['speed'] is not None
        )
        return signature

    def evaluate_node(self, node, output):
        markers = parse_markers(output)
        found = new_found()
        product = first_marker(markers, 'PRODUCT_NAME', '').strip()
        cpu = parse_lscpu(markers)
        mem_kb = to_number(first_marker(markers, 'MEM_TOTAL_KB', ''))
        dimms, dimm_source = parse_dimms(markers, output)
        nics = parse_nics(markers)
        backend = self.backend_interfaces or self.detected_backend.get(node, [])
        inventory = {
            'product_name': product,
            'cpu': cpu,
            'mem_total_gib': round(mem_kb / 1048576, 2) if mem_kb is not None else None,
            'dimm_source': dimm_source,
            'dimms': dimms,
            'nvme': nvme_devices(parse_block_devices(markers)),
            'nics': nics,
            'backend_nics': backend,
            'frontend_nics': [nic['name'] for nic in frontend_nics(nics, backend)],
        }
        found['details']['product_name'] = product
        found['details']['inventory'] = inventory

        if denied_lines(output):
            fallback = (
                'DIMM details come from EDAC sysfs' if dimm_source == 'edac' else 'EDAC sysfs lists no DIMMs either'
            )
            found['warnings'].append(f'sudo -n dmidecode was refused on this node; {fallback}')

        if not self.sku_profiles:
            found['warnings'].append('No SKU profiles configured; inventory recorded only')
        else:
            profile = resolve_profile(node, product, self.sku_profiles, self.default_profile)
            if profile is None:
                found['errors'].append(
                    f'No SKU profile matches node {node} (product {product or "unknown"}) and no default_profile is set'
                )
            else:
                found['details']['profile'] = profile['name']
                self._compare(profile, inventory, dimm_source, found)

        found['signature'] = self._signature(product, inventory, dimm_source)
        return found

    def finish(self, results):
        if self.export_dir:
            self.exported = export_inventory(results, self.export_dir)
