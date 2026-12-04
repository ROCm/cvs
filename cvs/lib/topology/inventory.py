"""Collect TransferBench topology and classify backend RDMA NICs."""

import re

from cvs.lib import globals, linux_utils
from cvs.lib.report.health_lifecycle import timed_stage
from cvs.lib.topology.settings import ENV_NICS
from cvs.lib.transferbench import tool

log = globals.log


def natural_key(name):
    """Sort RDMA names with numeric suffixes numerically."""
    return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', name)]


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


def _text(value):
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
        }
        nodes[node] = data
        text = _text(output)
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
                text = _text(output_by_node.get(node))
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
    return {'rocm_path': rocm_path, 'num_cpu_devices': str(num_cpu) if num_cpu else None, 'nodes': nodes}
