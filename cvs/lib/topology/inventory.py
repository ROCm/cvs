"""Collect TransferBench topology and classify backend RDMA NICs."""

import re
import shlex

from cvs.lib import globals, linux_utils, rdma_gid_lib
from cvs.lib.report.health_lifecycle import timed_stage
from cvs.lib.topology.settings import ENV_NICS
from cvs.lib.transferbench import tool

log = globals.log
NIC_NET_TAG = 'NICNET'


def natural_key(name):
    """Sort RDMA names with numeric suffixes numerically."""
    return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', name)]


def build_nic_net_cmd(devices):
    """Probe the first netdev and IPv4 address of each RDMA device."""
    targets = ' '.join(shlex.quote(f'/sys/class/infiniband/{device}') for device in devices)
    return f'''
for dev in {targets}; do
    [ -d "$dev" ] || continue
    rdma=$(basename "$dev")
    for net in "$dev"/device/net/*; do
        [ -e "$net" ] || continue
        nd=$(basename "$net")
        ipv4=$({linux_utils.IP_BIN} -4 -br addr show dev "$nd" 2>/dev/null | awk '{{print $3}}')
        printf '{NIC_NET_TAG}|%s|%s|%s\\n' "$rdma" "$nd" "$ipv4"
    done
done
'''


def parse_nic_net_output(output):
    """Parse tagged netdev and IPv4 probe records."""
    result = {}
    for line in (output or '').splitlines():
        parts = line.strip().split('|')
        if len(parts) == 4 and parts[0] == NIC_NET_TAG and parts[1] and parts[2]:
            result.setdefault(parts[1], {'netdev': parts[2], 'ipv4': parts[3].split('/')[0]})
    return result


def select_pairing_nics(node, tb_nics, lshw_backend_devs, override=None):
    """Select backend NICs by classification, not by whether a GPU picked them.

    TransferBench fills "Closest GPU(s)" from each GPU's single chosen NIC, so a usable
    NIC that no GPU picked has a blank cell. Inactive NICs also stay for the verdict.
    """
    selected = []
    excluded = []
    errors = []
    by_name = {nic['name']: nic for nic in tb_nics}
    if override:
        for name in override:
            if name in by_name:
                selected.append(by_name[name])
            else:
                errors.append(f'Node {node}: NIC {name} from CVS_TOPO_NICS is not listed by TransferBench')
        excluded = [
            {'name': name, 'reason': 'not selected by CVS_TOPO_NICS'} for name in by_name if name not in override
        ]
    elif lshw_backend_devs is None:
        errors.append(
            f'Node {node}: could not classify backend NICs (lshw); set {ENV_NICS} to the backend RDMA devices, e.g. {ENV_NICS}=ionic_0,ionic_1'
        )
    else:
        for nic in tb_nics:
            name = nic['name']
            if name not in lshw_backend_devs:
                excluded.append({'name': name, 'reason': 'front-end (not a backend NIC per lshw)'})
            else:
                selected.append(nic)
    if not selected and not errors:
        errors.append(f'Node {node}: no backend NIC found; set {ENV_NICS}')
    selected.sort(key=lambda nic: natural_key(nic['name']))
    return {
        'pairing': selected,
        'backend': sorted((nic['name'] for nic in selected if nic['active']), key=natural_key),
        'excluded': excluded,
        'errors': errors,
    }


def bdf_key(bdf):
    """Normalise a PCI address to (domain, bus, device, function) so tools that print it differently compare equal."""
    match = re.fullmatch(r'(?:([0-9a-f]+):)?([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])', str(bdf).strip(), re.IGNORECASE)
    if not match:
        return None
    return tuple(int(field, 16) for field in match.groups(default='0'))


def fallback_map_for_node(card_map, allowed_nics):
    """Return ({bdf_key: rdma_dev or None}, {bdf_key: bdf}) from a get_gpu_nic_mapping_dict node entry."""
    by_key = {}
    bdfs = {}
    for pair in (card_map or {}).values():
        key = bdf_key(pair.get('gpu_bdf', ''))
        if key is None:
            continue
        rdma = pair.get('rdma_dev')
        by_key[key] = rdma if rdma and (allowed_nics is None or rdma in allowed_nics) else None
        bdfs[key] = pair['gpu_bdf']
    return by_key, bdfs


def lshw_nics(lshw_info, allowed_nics):
    """Build NIC records from lshw data when TransferBench could not be read."""
    nics = []
    for rdma, info in lshw_info.items():
        if allowed_nics is not None and rdma not in allowed_nics:
            continue
        status = info.get('device_status', 'ACTIVE')
        nics.append(
            {
                'index': None,
                'name': rdma,
                'active': bool(re.search('ACTIVE', status, re.IGNORECASE)),
                'active_raw': status,
                'pci_bus': info.get('pci_bus', ''),
                'closest_gpus': [],
            }
        )
    return sorted(nics, key=lambda nic: natural_key(nic['name']))


def resolve_pairing(
    node, topology, tb_error, pairing_nics, fallback_by_key, fallback_bdfs, lshw_info, allowed_nics, excluded=()
):
    """Choose TransferBench's GPU to NIC pairing, using the PCI-topology pairing only where it names nothing.

    The PCI pairing fills a GPU only when TransferBench cannot be read on the node or lists no NIC at
    all for that GPU. A GPU that TransferBench pairs with a NIC outside the selected backend set stays
    unpaired and is reported with that NIC and why it was excluded, because re-pairing it would hide a
    real mismatch. Returns {'nics', 'view', 'source', 'reason', 'fallback_gpus', 'excluded_gpus',
    'errors'}; 'view' is None when neither source yields a usable GPU list.
    """
    nics = [dict(nic, closest_gpus=list(nic['closest_gpus'])) for nic in pairing_nics]
    out = {
        'nics': nics,
        'view': None,
        'source': 'transferbench',
        'reason': '',
        'fallback_gpus': [],
        'excluded_gpus': {},
        'errors': [],
    }
    names = {nic['name'] for nic in nics}
    if topology:
        count = topology.get('gpu_count')
        gpus = topology.get('gpus', {})
        out['view'] = {'gpu_count': count, 'gpus': gpus}
        if count is None:
            return out
        mapped = {gpu for nic in nics for gpu in nic['closest_gpus']}
        reasons = {entry['name']: entry['reason'] for entry in excluded}
        for gpu in range(count):
            if gpu in mapped:
                continue
            named = [nic['name'] for nic in topology['nics'] if gpu in nic['closest_gpus']]
            if named:
                out['excluded_gpus'][gpu] = ', '.join(
                    f'{name} ({reasons.get(name, "not a selected backend NIC")})' for name in named
                )
                continue
            key = bdf_key(gpus.get(gpu, {}).get('pci_bus', ''))
            rdma = (fallback_by_key or {}).get(key)
            if rdma in names:
                next(nic for nic in nics if nic['name'] == rdma)['closest_gpus'].append(gpu)
                out['fallback_gpus'].append(gpu)
        if out['fallback_gpus']:
            listed = ', '.join(str(gpu) for gpu in out['fallback_gpus'])
            out.update(source='pci_fallback', reason=f'TransferBench lists no NIC for GPU {listed}')
        return out
    keys = sorted(fallback_by_key or {})
    lshw_nic_list = lshw_nics(lshw_info or {}, allowed_nics)
    if not keys or not any((fallback_by_key or {}).get(key) for key in keys) or not lshw_nic_list:
        out['source'] = ''
        out['reason'] = (
            f'{tb_error or "TransferBench topology unavailable"}; PCI-topology pairing found no GPU to NIC mapping'
        )
        return out
    by_name = {nic['name']: nic for nic in lshw_nic_list}
    for gpu, key in enumerate(keys):
        rdma = fallback_by_key.get(key)
        if rdma in by_name:
            by_name[rdma]['closest_gpus'].append(gpu)
    out['nics'] = lshw_nic_list
    out['view'] = {
        'gpu_count': len(keys),
        'gpus': {gpu: {'pci_bus': fallback_bdfs[key]} for gpu, key in enumerate(keys)},
    }
    out.update(
        source='pci_fallback',
        reason=tb_error or 'TransferBench topology unavailable',
        fallback_gpus=list(range(len(keys))),
    )
    return out


def build_nic_filter(names):
    """TransferBench full-matches this regex, so bare ionic matches no NIC."""
    if not names:
        raise ValueError('cannot build TB_NIC_FILTER without backend NICs')
    return '(' + '|'.join(re.escape(name) for name in sorted(names, key=natural_key)) + ')'


def infer_gid_indices(tables_by_node, nics_by_node, override=None):
    """Find each backend NIC's lowest RoCE v2 IPv4-mapped GID index."""
    indices = {}
    errors = {}
    for node, nics in nics_by_node.items():
        indices[node] = {}
        errors[node] = []
        for nic in nics:
            if override is not None:
                indices[node][nic] = str(override)
                continue
            index, failures = rdma_gid_lib.select_common_gid_index(tables_by_node, {node: [nic]})
            if index is not None:
                indices[node][nic] = index
            errors[node].extend(f'{failure}; set CVS_TOPO_GID_INDEX' for failure in failures)
    return indices, errors


def common_value(values_by_node):
    """Return one shared value across all node and NIC entries."""
    values = {value for by_nic in values_by_node.values() for value in by_nic.values()}
    return next(iter(values)) if len(values) == 1 else None


def output_text(value):
    """Extract stdout from an orchestrator result."""
    if isinstance(value, dict):
        return value.get('output', '')
    return str(value or '')


def _classify_backend_nics(orch):
    """Return ({node: {rdma_dev}}, {node: {rdma_dev: lshw info}}), or (None, {}) when lshw cannot classify."""
    try:
        lshw = linux_utils.get_lshw_backend_nic_dict(orch, use_sudo=False, active_only=False)
        backend = {node: {info['rdma_dev'] for info in data.values()} for node, data in lshw.items()}
        info = {node: {entry['rdma_dev']: entry for entry in data.values()} for node, data in lshw.items()}
        return backend, info
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        log.warning('Could not classify backend NICs: %s', exc)
        return None, {}


def collect_inventory(orch, config, env_overrides, lifecycle=None):
    """Collect per-node topology while keeping node failures isolated."""
    rocm_path = env_overrides.get('ROCM_PATH') or tool.detect_rocm_path(orch, '')
    configured_cpu = config['advanced']['transferbench_env'].get('NUM_CPU_DEVICES')
    num_cpu = configured_cpu or tool.detect_num_cpu_devices(orch)
    discovered = (
        orch.exec(tool.build_discover_transferbench_cmd(rocm_path, env_overrides.get('TB_BIN')), timeout=60) or {}
    )
    nodes = {}
    for node, output in discovered.items():
        data = {
            'tb_binary': '',
            'tb_version': '',
            'topology': None,
            'topology_error': '',
            'pairing_nics': [],
            'backend_nics': [],
            'excluded_nics': [],
            'nic_filter': '',
            'nic_net': {},
            'gid_index': {},
            'errors': [],
            'pairing_errors': [],
            'pairing_view': None,
            'pairing_source': '',
            'pairing_reason': '',
            'fallback_gpus': [],
            'excluded_gpus': {},
        }
        nodes[node] = data
        text = output_text(output)
        if 'ABORT: Host Unreachable Error' in text:
            data['topology_error'] = f'Node {node}: unreachable during TransferBench discovery; restore connectivity'
            continue
        binary = tool.parse_discovered_binary(text)
        if binary:
            data['tb_binary'] = binary
        elif env_overrides.get('TB_BIN'):
            data['topology_error'] = (
                f"CVS_TOPO_TB_BIN={env_overrides['TB_BIN']} is not an executable TransferBench on {node}"
            )
        else:
            data['topology_error'] = (
                f'TransferBench not found on {node} (searched {tool.TB_SEARCH_DESCRIPTION}); set CVS_TOPO_TB_BIN'
            )
    groups = {}
    for node, data in nodes.items():
        if data['tb_binary']:
            groups.setdefault(data['tb_binary'], []).append(node)
    with timed_stage(lifecycle, 'transferbench_topology'):
        for binary, hosts in groups.items():
            env = dict(config['advanced']['transferbench_env'])
            if num_cpu:
                env['NUM_CPU_DEVICES'] = str(num_cpu)
            cmd = tool.build_transferbench_binary_command(
                binary, rocm_path, '', env, sudo_prefix=tool.payload_sudo_prefix(orch)
            )
            output_by_node = orch.exec(cmd, hosts=hosts, timeout=120) or {}
            for node in hosts:
                text = output_text(output_by_node.get(node))
                if 'ABORT: Host Unreachable Error' in text:
                    nodes[node]['topology_error'] = (
                        f'Node {node}: unreachable during TransferBench topology; restore connectivity'
                    )
                    continue
                try:
                    nodes[node]['topology'] = tool.parse_topology_table(text)
                    nodes[node]['tb_version'] = tool.parse_transferbench_version(text)
                except tool.TransferBenchTopologyError as exc:
                    nodes[node]['topology_error'] = (
                        f'{exc}; set CVS_TOPO_TB_BIN to a TransferBench built with NIC support'
                    )
                    log.warning('TransferBench topology unavailable on %s: %s', node, text[:2000])
    with timed_stage(lifecycle, 'nic_inventory'):
        override = env_overrides.get('NICS')
        backend_by_node, lshw_info = (None, {}) if override else _classify_backend_nics(orch)
        selections = {}
        needs_fallback = False
        for node, data in nodes.items():
            if not data['topology']:
                needs_fallback = True
                continue
            selected = select_pairing_nics(
                node,
                data['topology']['nics'],
                None if backend_by_node is None else backend_by_node.get(node),
                override,
            )
            selections[node] = selected
            named = {gpu for nic in data['topology']['nics'] for gpu in nic['closest_gpus']}
            count = data['topology'].get('gpu_count')
            if count is not None and any(gpu not in named for gpu in range(count)):
                needs_fallback = True
        card_maps = {}
        if needs_fallback:
            if not lshw_info:
                _, lshw_info = _classify_backend_nics(orch)
            try:
                card_maps = linux_utils.get_gpu_nic_mapping_dict(orch, use_sudo=False, active_only=False)
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                log.warning('PCI-topology GPU to NIC pairing unavailable: %s', exc)
        for node, data in nodes.items():
            selected = selections.get(node)
            if selected:
                data['excluded_nics'] = selected['excluded']
                data['errors'].extend(selected['errors'])
                data['pairing_errors'].extend(selected['errors'])
            if selected and selected['errors']:
                data['pairing_nics'] = selected['pairing']
                data['pairing_view'] = data['topology']
                continue
            allowed = set(override) if override else (backend_by_node or {}).get(node)
            by_key, bdfs = fallback_map_for_node(card_maps.get(node), allowed)
            resolved = resolve_pairing(
                node,
                data['topology'],
                data['topology_error'],
                selected['pairing'] if selected else [],
                by_key,
                bdfs,
                lshw_info.get(node),
                allowed,
                selected['excluded'] if selected else (),
            )
            data['pairing_nics'] = resolved['nics']
            data['pairing_view'] = resolved['view']
            data['pairing_source'] = resolved['source']
            data['pairing_reason'] = resolved['reason']
            data['fallback_gpus'] = resolved['fallback_gpus']
            data['excluded_gpus'] = resolved['excluded_gpus']
            data['backend_nics'] = sorted((nic['name'] for nic in resolved['nics'] if nic['active']), key=natural_key)
            if data['backend_nics']:
                data['nic_filter'] = build_nic_filter(data['backend_nics'])
        devices = sorted({nic['name'] for data in nodes.values() for nic in data['pairing_nics']}, key=natural_key)
        if devices:
            cmd = rdma_gid_lib.build_gid_table_cmd(devices) + '\n' + build_nic_net_cmd(devices)
            probed = orch.exec(cmd, timeout=60, print_console=False) or {}
            gid_tables = {node: rdma_gid_lib.parse_gid_table_output(output_text(out)) for node, out in probed.items()}
            gid_indices, gid_errors = infer_gid_indices(
                gid_tables, {node: data['backend_nics'] for node, data in nodes.items()}, env_overrides.get('GID_INDEX')
            )
            for node, data in nodes.items():
                data['gid_index'] = gid_indices.get(node, {})
                data['errors'].extend(gid_errors.get(node, []))
                data['nic_net'] = parse_nic_net_output(output_text(probed.get(node)))
                for nic in data['backend_nics']:
                    net = data['nic_net'].get(nic)
                    if not net or not net['ipv4']:
                        data['errors'].append(
                            f'Node {node}: NIC {nic} has no netdev/IPv4; set CVS_TOPO_NICS to NICs with an IPv4 address'
                        )
    return {'rocm_path': rocm_path, 'num_cpu_devices': str(num_cpu) if num_cpu else None, 'nodes': nodes}


def parse_ip_brief(text):
    """Map netdevs to ordered IPv4 CIDR addresses from ip brief output."""
    result = {}
    for line in (text or '').splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        cidrs = [part for part in parts[2:] if '/' in part]
        if cidrs:
            result[parts[0].split('@')[0]] = cidrs
    return result


def build_nic_ipv4_map(inventory, ip_brief_by_node):
    """Map each RDMA NIC to its netdev and first IPv4 address."""
    result = {}
    for node, data in (inventory or {}).get('nodes', {}).items():
        result[node] = {}
        for nic, net in data.get('nic_net', {}).items():
            netdev = net.get('netdev')
            if not netdev:
                continue
            cidrs = ip_brief_by_node.get(node, {}).get(netdev, [])
            cidr = cidrs[0] if cidrs else ''
            result[node][nic] = {'netdev': netdev, 'ipv4': cidr.split('/')[0], 'cidr': cidr}
    return result
