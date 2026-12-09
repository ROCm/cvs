"""Collect TransferBench topology and classify backend RDMA NICs."""

import re
import shlex

from cvs.lib import globals, linux_utils, rdma_gid_lib
from cvs.lib.report.health_lifecycle import timed_stage
from cvs.lib.topology.settings import ENV_GID_INDEX, ENV_NICS
from cvs.lib.transferbench import tool

log = globals.log

NIC_NET_TAG = 'NICNET'


def natural_key(name):
    """Sort RDMA names with numeric suffixes numerically."""
    return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', name)]


def build_nic_net_cmd(devices):
    """Probe the first netdev of each RDMA device so LLDP neighbours can be matched to NICs."""
    targets = ' '.join(shlex.quote(f'/sys/class/infiniband/{device}') for device in devices)
    return f'''
for dev in {targets}; do
    [ -d "$dev" ] || continue
    rdma=$(basename "$dev")
    for net in "$dev"/device/net/*; do
        [ -e "$net" ] || continue
        printf '{NIC_NET_TAG}|%s|%s\\n' "$rdma" "$(basename "$net")"
    done
done
'''


def parse_nic_net_output(output):
    """Parse tagged netdev probe records, keeping the first netdev per RDMA device."""
    result = {}
    for line in (output or '').splitlines():
        parts = line.strip().split('|')
        if len(parts) == 3 and parts[0] == NIC_NET_TAG and parts[1] and parts[2]:
            result.setdefault(parts[1], {'netdev': parts[2]})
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


def excluded_gpu_map(topology, pairing_nics, excluded):
    """Map each GPU that TransferBench pairs only with an excluded NIC to that NIC and why it was excluded.

    Re-pairing such a GPU would hide a real mismatch, so it is reported instead.
    """
    count = topology.get('gpu_count')
    if count is None:
        return {}
    mapped = {gpu for nic in pairing_nics for gpu in nic['closest_gpus']}
    reasons = {entry['name']: entry['reason'] for entry in excluded}
    result = {}
    for gpu in range(count):
        if gpu in mapped:
            continue
        named = [nic['name'] for nic in topology['nics'] if gpu in nic['closest_gpus']]
        if named:
            result[gpu] = ', '.join(f'{name} ({reasons.get(name, "not a selected backend NIC")})' for name in named)
    return result


def output_text(value):
    """Extract stdout from an orchestrator result."""
    if isinstance(value, dict):
        return value.get('output', '')
    return str(value or '')


def _classify_backend_nics(orch):
    """Return {node: {rdma_dev}} of backend NICs, or None when lshw cannot classify."""
    try:
        lshw = linux_utils.get_lshw_backend_nic_dict(orch, use_sudo=False, active_only=False)
        return {node: {info['rdma_dev'] for info in data.values()} for node, data in lshw.items()}
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        log.warning('Could not classify backend NICs (%s): %s', type(exc).__name__, exc)
        return None


def collect_inventory(orch, config, env_overrides, lifecycle=None, username=None):
    """Collect per-node topology while keeping node failures isolated."""
    rocm_path = env_overrides.get('ROCM_PATH') or tool.detect_rocm_path(orch, '')
    installer_dir = tool.installer_transferbench_dir(username)
    configured_cpu = config['advanced']['transferbench_env'].get('NUM_CPU_DEVICES')
    num_cpu = configured_cpu or tool.detect_num_cpu_devices(orch)
    discovered = (
        orch.exec(
            tool.build_discover_transferbench_cmd(rocm_path, env_overrides.get('TB_BIN'), installer_dir), timeout=60
        )
        or {}
    )
    nodes = {}
    for node, output in discovered.items():
        data = {
            'tb_binary': '',
            'tb_version': '',
            'topology': None,
            'topology_error': '',
            'unreachable': False,
            'pairing_nics': [],
            'backend_nics': [],
            'excluded_nics': [],
            'errors': [],
            'excluded_gpus': {},
            'nic_net': {},
        }
        nodes[node] = data
        text = output_text(output)
        if 'ABORT: Host Unreachable Error' in text:
            data['unreachable'] = True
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
                f'TransferBench not found on {node} '
                f'(searched {tool.search_description(rocm_path, installer_dir)}); set CVS_TOPO_TB_BIN'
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
                    nodes[node]['unreachable'] = True
                    nodes[node]['topology_error'] = (
                        f'Node {node}: unreachable during TransferBench topology; restore connectivity'
                    )
                    continue
                try:
                    nodes[node]['topology'] = tool.parse_topology_table(text)
                    nodes[node]['tb_version'] = tool.parse_transferbench_version(text)
                except tool.TransferBenchTopologyError as exc:
                    nodes[node]['topology_error'] = (
                        f'Node {node}: {exc}; set CVS_TOPO_TB_BIN to a TransferBench built with NIC support'
                    )
                    log.warning('TransferBench topology unavailable on %s: %s', node, text[:2000])
    with timed_stage(lifecycle, 'nic_inventory'):
        override = env_overrides.get('NICS')
        readable = any(data['topology'] for data in nodes.values())
        backend_by_node = None if override or not readable else _classify_backend_nics(orch)
        for node, data in nodes.items():
            if not data['topology']:
                continue
            selected = select_pairing_nics(
                node,
                data['topology']['nics'],
                None if backend_by_node is None else backend_by_node.get(node),
                override,
            )
            data['errors'].extend(selected['errors'])
            data['excluded_nics'] = selected['excluded']
            data['pairing_nics'] = selected['pairing']
            data['backend_nics'] = selected['backend']
            data['excluded_gpus'] = excluded_gpu_map(data['topology'], selected['pairing'], selected['excluded'])
        devices = sorted({nic['name'] for data in nodes.values() for nic in data['pairing_nics']}, key=natural_key)
        if devices:
            probed = orch.exec(build_nic_net_cmd(devices), timeout=60, print_console=False) or {}
            for node, data in nodes.items():
                data['nic_net'] = parse_nic_net_output(output_text(probed.get(node)))
    return {'rocm_path': rocm_path, 'num_cpu_devices': str(num_cpu) if num_cpu else None, 'nodes': nodes}


def infer_gid_indices(tables_by_node, nics_by_node, override=None):
    """Find each backend NIC's lowest usable GID index, per node.

    The latency measurement addresses one NIC at a time with ``-x <index>``,
    so the index is resolved per NIC rather than cluster-wide: a cluster whose
    NICs disagree still measures, instead of being refused for want of one
    index common to all of them.

    ``override`` is a GID index already validated by
    ``rdma_gid_lib.normalize_gid_index``, so it is a string of digits or None.
    It is stored as given: the sysfs path and perftest's ``-x`` both take it
    as text, and re-coercing it here would hide a caller passing something
    that never went through that validator.

    Returns ``(indices_by_node, errors_by_node)``. A NIC with no usable index
    is absent from ``indices`` and named in ``errors``, so one unreadable NIC
    costs its own measurements and not the run.
    """
    indices = {}
    errors = {}
    for node, nics in nics_by_node.items():
        indices[node] = {}
        errors[node] = []
        for nic in nics:
            if override is not None:
                indices[node][nic] = override
                continue
            index, failures = rdma_gid_lib.select_common_gid_index(tables_by_node, {node: [nic]})
            if index is not None:
                indices[node][nic] = index
            errors[node].extend(f'{failure}; set {ENV_GID_INDEX}' for failure in failures)
    return indices, errors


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
