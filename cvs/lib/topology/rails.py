"""Infer rails from LLDP neighbours and validate backend NIC cabling."""

import ipaddress
from collections import Counter

from cvs.lib import globals, linux_utils
from cvs.lib.report.health_lifecycle import timed_stage
from cvs.lib.topology import inventory, lldp

log = globals.log
GROUP = 'rail_validation'
FAIL = 'fail'
ADVISORY = 'advisory'
LLDP_BEGIN, LLDP_END = 'CVS_LLDP_BEGIN', 'CVS_LLDP_END'
IPV4_BEGIN, IPV4_END = 'CVS_IPV4_BEGIN', 'CVS_IPV4_END'
UNREACHABLE = 'ABORT: Host Unreachable Error'


def build_link_probe_cmd(sudo_prefix):
    """Return one host command with tagged LLDP and IPv4 sections."""
    return (
        f'echo {LLDP_BEGIN}; {lldp.build_lldpcli_cmd(sudo_prefix)}; echo {LLDP_END}; '
        f'echo {IPV4_BEGIN}; {linux_utils.IP_BIN} -4 -br addr 2>/dev/null; echo {IPV4_END}'
    )


def _section(text, begin, end):
    if begin not in text:
        return None
    tail = text.split(begin, 1)[1]
    # A missing end marker means the stream was cut off, so the tail cannot be trusted.
    return tail.split(end, 1)[0] if end in tail else None


def parse_link_probe_output(text):
    """Parse one node's LLDP and IPv4 probe output."""
    text = str(text or '')
    result = {'reachable': UNREACHABLE not in text, 'lldpcli': True, 'neighbors': {}, 'error': '', 'ip_brief': {}}
    result['ip_brief'] = inventory.parse_ip_brief(_section(text, IPV4_BEGIN, IPV4_END) or '')
    if not result['reachable']:
        result['error'] = 'unreachable during LLDP collection'
        return result
    section = _section(text, LLDP_BEGIN, LLDP_END)
    if section is None:
        result['error'] = 'LLDP probe output was truncated' if LLDP_BEGIN in text else 'LLDP probe printed no output'
    elif lldp.LLDPCLI_MISSING in section:
        result['lldpcli'] = False
    else:
        try:
            result['neighbors'] = lldp.normalize_neighbors(lldp.parse_lldpcli_json(section))
        except lldp.LldpError as exc:
            result['error'] = str(exc)
    return result


def collect_links(orch, lifecycle=None):
    """Probe every node on the host OS, including container-backed runs."""
    with timed_stage(lifecycle, 'lldp_neighbors'):
        output = orch.exec_on_host(build_link_probe_cmd(orch.sudo_prefix()), timeout=60, print_console=False) or {}
        return {node: parse_link_probe_output(inventory.output_text(value)) for node, value in output.items()}


def rail_key(neighbor):
    """Return the switch identity of a neighbour."""
    return neighbor['sysname'], neighbor['chassis_id']


def rail_label(key):
    """Format a switch identity for reports."""
    name, chassis = key
    return f'{name} ({chassis})' if name and chassis else name or chassis


def subnet_of(cidr):
    """Return the canonical IPv4 subnet or an empty string."""
    try:
        return str(ipaddress.ip_interface(cidr).network) if cidr else ''
    except ValueError:
        return ''


def gpu_nics(data):
    """Map logical GPUs to their closest selected backend NICs."""
    backend = set(data.get('backend_nics') or [])
    result = {}
    for nic in data.get('pairing_nics') or []:
        name = nic['name']
        if name in backend:
            for gpu in nic.get('closest_gpus') or []:
                result.setdefault(gpu, []).append(name)
    return {gpu: sorted(names, key=inventory.natural_key) for gpu, names in result.items()}


def _finding(severity, check, message, nic='', gpu=None):
    return {'severity': severity, 'check': check, 'message': message, 'nic': nic, 'gpu': gpu}


def node_wiring(node, data, link, ip_brief):
    """Join backend NICs to addresses and LLDP neighbours."""
    wiring, findings = {}, []
    for nic in data.get('backend_nics') or []:
        netdev = (data.get('nic_net', {}).get(nic) or {}).get('netdev', '')
        if not netdev:
            findings.append(
                _finding(
                    FAIL,
                    'no_netdev',
                    f'Node {node}: NIC {nic} has no netdev; cannot match it to an LLDP neighbour',
                    nic,
                )
            )
            continue
        cidrs = ip_brief.get(netdev) or []
        cidr = cidrs[0] if cidrs else ''
        neighbor = link.get('neighbors', {}).get(netdev)
        wiring[nic] = {
            'netdev': netdev,
            'ipv4': cidr.split('/')[0],
            'cidr': cidr,
            'subnet': subnet_of(cidr),
            'neighbor': neighbor,
            'rail': rail_key(neighbor) if neighbor else None,
        }
        if not neighbor:
            findings.append(
                _finding(
                    FAIL,
                    'missing_neighbor',
                    f'Node {node}: NIC {nic} (netdev {netdev}) has no LLDP neighbour; check the cable, LLDP on the switch port, and that lldpd is running',
                    nic,
                )
            )
    return wiring, findings


def find_duplicate_ports(wiring_by_node):
    """Report switch ports reached by more than one cluster NIC."""
    ports = {}
    for node, wiring in wiring_by_node.items():
        for nic, entry in wiring.items():
            neighbor = entry.get('neighbor')
            if not neighbor or not neighbor.get('port_id'):
                continue
            key = (neighbor['chassis_id'] or neighbor['sysname'], neighbor['port_id'])
            user = (node, nic, entry['netdev'], rail_label(entry['rail']))
            if not any((prior[0], prior[2]) == (node, entry['netdev']) for prior in ports.get(key, [])):
                ports.setdefault(key, []).append(user)
    findings = {}
    for (_, port), users in ports.items():
        if len(users) < 2:
            continue
        for node, nic, _, label in users:
            others = ', '.join(
                f'{other}/{other_nic}' for other, other_nic, _, _ in users if (other, other_nic) != (node, nic)
            )
            findings.setdefault(node, []).append(
                _finding(
                    FAIL,
                    'duplicate_port',
                    f'Node {node}: NIC {nic} shares switch {label} port {port} with {others}; check cabling',
                    nic,
                )
            )
    return findings


def find_shared_rails(wiring_by_node):
    """Report backend NICs on one node that reach the same rail."""
    findings = {}
    for node, wiring in wiring_by_node.items():
        by_rail = {}
        for nic, entry in wiring.items():
            if entry['rail']:
                by_rail.setdefault(entry['rail'], []).append(nic)
        for key, nics in by_rail.items():
            if len(nics) > 1:
                names = ', '.join(sorted(nics, key=inventory.natural_key))
                findings.setdefault(node, []).append(
                    _finding(
                        FAIL,
                        'shared_rail',
                        f'Node {node}: NICs {names} share rail {rail_label(key)}; each backend NIC must reach a different switch',
                    )
                )
    return findings


def compare_gpu_keys(keys_by_node, severity, check, describe):
    """Flag GPU indices whose rail or subnet differs across nodes."""
    findings = {}
    for gpu in sorted({gpu for keys in keys_by_node.values() for gpu in keys}):
        by_node = {node: keys[gpu] for node, keys in keys_by_node.items() if gpu in keys}
        counts = Counter(by_node.values())
        if len(counts) < 2:
            continue
        highest = max(counts.values())
        winners = [key for key, count in counts.items() if count == highest]
        detail = ', '.join(f'{node}={describe(key)}' for node, key in sorted(by_node.items()))
        for node, key in by_node.items():
            if len(winners) == 1 and key == winners[0]:
                continue
            if len(winners) == 1:
                message = f'Node {node}: GPU {gpu} is on {describe(key)} but {highest} of {len(by_node)} nodes have GPU {gpu} on {describe(winners[0])}'
            else:
                message = f'Node {node}: GPU {gpu} is on {describe(key)}; nodes disagree with no majority: {detail}'
            if severity == ADVISORY:
                message = f'Advisory: {message}; all NICs reach one switch, so this costs no extra hop'
            findings.setdefault(node, []).append(_finding(severity, check, message, gpu=gpu))
    return findings


def skip_reason(inventory_data, links):
    """Return a whole-suite skip reason, if one applies."""
    nodes = [node for node, data in inventory_data['nodes'].items() if data.get('backend_nics')]
    if not nodes:
        return 'No backend NICs to check: test_gpu_nic_pairing found none; see its findings or set CVS_TOPO_NICS'
    if all(links.get(node, {}).get('lldpcli') is False for node in nodes):
        return f'lldpcli not found on any node; {lldp.LLDPD_HINT}'
    return None


def skipped_result(inventory_data, reason):
    """Return an n/a result for a skipped cluster check."""
    return {
        'mode': 'none',
        'rails': [],
        'legend': [],
        'skipped': reason,
        'nodes': {
            node: {'status': 'na', 'reason': reason, 'wiring': {}, 'gpus': [], 'findings': []}
            for node in inventory_data['nodes']
        },
    }


def evaluate_rails(inventory_data, links):
    """Validate LLDP wiring and compare GPU rail assignments across nodes."""
    nodes, wiring_by_node = {}, {}
    for node, data in inventory_data['nodes'].items():
        link = links.get(node)
        record = {'status': 'pass', 'reason': '', 'wiring': {}, 'gpus': [], 'findings': []}
        nodes[node] = record
        if not data.get('backend_nics'):
            record.update(status='na', reason=data.get('topology_error') or 'no backend NICs')
        elif not link or not link.get('reachable', True):
            record.update(status='na', reason='unreachable during LLDP collection')
            log.warning('Rail validation skipped on %s: %s', node, record['reason'])
        elif link.get('lldpcli') is False:
            record['findings'].append(
                _finding(FAIL, 'lldpcli_missing', f'Node {node}: lldpcli not found; {lldp.LLDPD_HINT}')
            )
        elif link.get('error'):
            record['findings'].append(_finding(FAIL, 'lldp_error', f"Node {node}: {link['error']}; {lldp.LLDPD_HINT}"))
        else:
            record['wiring'], found = node_wiring(node, data, link, link.get('ip_brief') or {})
            record['findings'].extend(found)
            wiring_by_node[node] = record['wiring']

    keys = sorted({entry['rail'] for wiring in wiring_by_node.values() for entry in wiring.values() if entry['rail']})
    mode = 'multi_switch' if len(keys) > 1 else 'single_switch' if keys else 'none'
    rails = []
    for index, key in enumerate(keys, 1):
        count = sum(entry['rail'] == key for wiring in wiring_by_node.values() for entry in wiring.values())
        rails.append(
            {'index': index, 'sysname': key[0], 'chassis_id': key[1], 'label': rail_label(key), 'nic_count': count}
        )
    for found in (
        find_duplicate_ports(wiring_by_node),
        find_shared_rails(wiring_by_node) if mode == 'multi_switch' else {},
    ):
        for node, entries in found.items():
            nodes[node]['findings'].extend(entries)

    keys_by_node = {}
    for node, wiring in wiring_by_node.items():
        keys_by_node[node] = {}
        if mode == 'none':
            continue
        for gpu, nics in gpu_nics(inventory_data['nodes'][node]).items():
            field = 'rail' if mode == 'multi_switch' else 'subnet'
            values = [wiring.get(nic, {}).get(field) for nic in nics]
            key = tuple(sorted(set(values))) if values and all(values) else None
            if key:
                keys_by_node[node][gpu] = key
            nodes[node]['gpus'].append(
                {
                    'gpu': gpu,
                    'nics': nics,
                    'rails': sorted(
                        {rail_label(wiring[nic]['rail']) for nic in nics if nic in wiring and wiring[nic]['rail']}
                    ),
                    'subnets': sorted(
                        {wiring[nic]['subnet'] for nic in nics if nic in wiring and wiring[nic]['subnet']}
                    ),
                    'key_index': None,
                    'status': 'pass',
                    'advisory': False,
                    'message': '',
                }
            )
    if mode == 'multi_switch':

        def describe(key):
            return ', '.join(rail_label(value) for value in key)

        severity, check, kind = FAIL, 'gpu_rail_mismatch', 'switch'
    else:

        def describe(key):
            return ', '.join(key)

        severity, check, kind = ADVISORY, 'gpu_subnet_advisory', 'subnet'
    compared = compare_gpu_keys(keys_by_node, severity, check, describe)
    legend_keys = sorted({key for by_gpu in keys_by_node.values() for key in by_gpu.values()})
    legend = [{'index': index, 'kind': kind, 'label': describe(key)} for index, key in enumerate(legend_keys, 1)]
    indices = {key: index for index, key in enumerate(legend_keys, 1)}
    for node, record in nodes.items():
        record['findings'].extend(compared.get(node, []))
        for row in record['gpus']:
            row['key_index'] = indices.get(keys_by_node[node].get(row['gpu']))
            finding = next((item for item in compared.get(node, []) if item['gpu'] == row['gpu']), None)
            row['status'] = FAIL if finding and finding['severity'] == FAIL else 'pass'
            row['advisory'] = bool(finding and finding['severity'] == ADVISORY)
            row['message'] = finding['message'] if finding else f"{', '.join(row['nics'])} → {', '.join(row['rails'])}"
        if record['status'] != 'na' and any(item['severity'] == FAIL for item in record['findings']):
            record['status'] = FAIL
    return {'mode': mode, 'rails': rails, 'legend': legend, 'skipped': '', 'nodes': nodes}
