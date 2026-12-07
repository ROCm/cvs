"""Build topology JSON and Run Deck data from partial or complete results."""

import json

from cvs.lib.topology import nic_reporting, proximity_reporting
from cvs.lib.topology.pairing import format_ratio
from cvs.lib.topology.rails import rail_label

SCALEUP_NOTE = (
    'Scale-up (vPOD/IFoE) admission is not re-checked here; see preflight test_node_health (scale-up fabric admission).'
)


def pairing_table(pairing):
    """Return one drill-down row per node and logical GPU."""
    rows = []
    for node, record in (pairing or {}).items():
        if not record.get('gpus'):
            rows.append([node, '', '', '', '', record.get('reason', '')])
        for gpu in record.get('gpus', []):
            rows.append(
                [
                    node,
                    gpu['gpu'],
                    gpu['pci_bus'],
                    ', '.join(gpu['nics']),
                    'Yes' if gpu['nic_active'] else 'No',
                    gpu['status'],
                ]
            )
    return {
        'headers': ['Node', 'GPU', 'PCIe bus', 'Closest NIC', 'NIC active', 'Verdict'],
        'rows': rows,
    }


def build_topology_json(
    settings,
    inventory,
    pairing,
    reachability,
    rails=None,
    nic_ipv4=None,
    links=None,
    nic_bandwidth=None,
    proximity=None,
    traceroutes=None,
):
    """Return the stable topology report document."""
    nodes = {}
    for node, data in (inventory or {}).get('nodes', {}).items():
        nodes[node] = {
            key: data.get(key)
            for key in (
                'tb_binary',
                'tb_version',
                'backend_nics',
                'excluded_nics',
                'errors',
            )
        }
        if node in (links or {}):
            nodes[node]['ipv4_addresses'] = links[node].get('ip_brief', {})
    pairing_doc = {}
    for node, record in (pairing or {}).items():
        pairing_doc[node] = {
            key: record.get(key)
            for key in (
                'status',
                'gpu_count',
                'nic_count',
                'gpus',
                'findings',
                'advisories',
                'reason',
            )
        }
        pairing_doc[node]['gpus_per_nic'] = format_ratio(record.get('gpus_per_nic'))
    rail_doc = None
    if rails:
        rail_doc = {key: rails[key] for key in ('mode', 'rails', 'skipped')}
        rail_doc['nodes'] = {}
        for node, record in rails['nodes'].items():
            wiring = {}
            for nic, entry in record['wiring'].items():
                neighbor = entry.get('neighbor') or {}
                wiring[nic] = {
                    'netdev': entry['netdev'],
                    'ipv4': entry['ipv4'],
                    'cidr': entry['cidr'],
                    'switch': rail_label(entry['rail']) if entry['rail'] else '',
                    'rail': rail_label(entry['rail']) if entry['rail'] else None,
                    **{
                        key: neighbor.get(key, '')
                        for key in ('chassis_id', 'sysname', 'port_id', 'port_descr', 'mgmt_ip')
                    },
                }
            rail_doc['nodes'][node] = {key: record[key] for key in ('status', 'reason', 'gpus', 'findings')}
            rail_doc['nodes'][node]['wiring'] = wiring
    return {
        'schema_version': 1,
        'resolved_settings': settings.rows() if settings else [],
        'nodes': nodes,
        'gpu_nic_pairing': pairing_doc,
        'rail_validation': rail_doc,
        'nic_bandwidth': nic_bandwidth,
        'proximity': proximity,
        'traceroutes': [
            {'src_node': s[0], 'src_nic': s[1], 'dst_node': d[0], 'dst_nic': d[1], **entry}
            for (s, d), entry in sorted((traceroutes or {}).items())
        ],
        'nic_ipv4': nic_ipv4 or {},
        'scaleup_admission': SCALEUP_NOTE,
    }


def rail_tables(rails):
    """Return rail legend, GPU wiring, and findings tables."""
    if not rails:
        return {}
    legend = [[entry['index'], entry['kind'], entry['label']] for entry in rails['legend']]
    wiring_rows, findings_rows = [], []
    for node, record in rails['nodes'].items():
        if record['status'] == 'na':
            wiring_rows.append([node, '', '', '', '', record['reason'], '', '', ''])
        else:
            for gpu in record['gpus']:
                for nic in gpu['nics']:
                    wire = record['wiring'].get(nic, {})
                    neighbor = wire.get('neighbor') or {}
                    wiring_rows.append(
                        [
                            node,
                            gpu['gpu'],
                            nic,
                            wire.get('netdev', ''),
                            wire.get('ipv4', ''),
                            rail_label(wire['rail']) if wire.get('rail') else '',
                            neighbor.get('chassis_id', ''),
                            neighbor.get('port_id', ''),
                            gpu['key_index'] or '',
                        ]
                    )
        for finding in record['findings']:
            findings_rows.append([node, finding['severity'], finding['check'], finding['message']])
    findings_rows.sort(key=lambda row: 0 if row[1] == 'fail' else 1)
    return {
        'rails': {'headers': ['#', 'Kind', 'Switch / subnet'], 'rows': legend},
        'rail_map': {
            'headers': ['Node', 'GPU', 'NIC', 'Netdev', 'IPv4', 'Switch', 'Chassis ID', 'Port', 'Rail #'],
            'rows': wiring_rows,
        },
        'rail_findings': {'headers': ['Node', 'Severity', 'Check', 'Message'], 'rows': findings_rows},
    }


def rail_heatmap(rails):
    """Return a cluster-wide node by GPU legend-index heatmap."""
    if not rails:
        return None
    records = {node: record for node, record in rails['nodes'].items() if record['gpus']}
    if not records:
        return None
    gpus = sorted({row['gpu'] for record in records.values() for row in record['gpus']})
    return {
        'name': 'GPU rail by node' if rails['mode'] == 'multi_switch' else 'GPU subnet by node (single switch)',
        'group': 'rail_validation',
        'row_label': 'Node',
        'col_label': 'GPU',
        'unit': 'number = row in the Rails table',
        'rows': list(records),
        'cols': [f'GPU {gpu}' for gpu in gpus],
        'values': [
            [next((row['key_index'] for row in record['gpus'] if row['gpu'] == gpu), None) for gpu in gpus]
            for record in records.values()
        ],
    }


def rail_group(rails):
    """Return status-matrix node cells for rail validation."""
    result = {}
    for node, record in rails['nodes'].items():
        items = []
        failed_nics = {item['nic'] for item in record['findings'] if item['severity'] == 'fail' and item['nic']}
        for nic, wire in record['wiring'].items():
            neighbor = wire.get('neighbor') or {}
            label = rail_label(wire['rail']) if wire['rail'] else 'no neighbour'
            items.append(
                {
                    'name': f"{nic} ({wire['netdev']}) → {label}:{neighbor.get('port_id', '')}",
                    'status': 'fail' if nic in failed_nics else 'pass',
                    'message': next(
                        (finding['message'] for finding in record['findings'] if finding['nic'] == nic), ''
                    ),
                }
            )
        for gpu in record['gpus']:
            items.append(
                {
                    'name': f"GPU {gpu['gpu']} → rail {gpu['key_index']}" + (' (advisory)' if gpu['advisory'] else ''),
                    'status': gpu['status'],
                    'message': gpu['message'],
                }
            )
        for finding in record['findings']:
            if finding['check'] not in ('missing_neighbor', 'gpu_rail_mismatch', 'gpu_subnet_advisory'):
                items.append({'name': finding['check'], 'status': 'fail', 'message': finding['message']})
        passed = sum(item['status'] == 'pass' for item in items)
        failed = sum(item['status'] == 'fail' for item in items)
        result[node] = {
            'status': record['status'],
            'items_summary': record['reason']
            if record['status'] == 'na'
            else f'Items: {len(items)} Total | {passed} PASSED, {failed} FAILED',
            'items': items,
        }
    return result


def write_topology_json(doc, path):
    """Write a human-readable topology report."""
    with open(path, 'w', encoding='utf-8') as stream:
        json.dump(doc, stream, indent=2, sort_keys=True, default=str)


def build_topology_deck(state, cluster_dict):
    """Adapt topology state to the shared status matrix builder."""
    inventory = state.get('inventory') or {}
    pairing = state.get('pairing') or {}
    versions = [data.get('tb_version') for data in inventory.get('nodes', {}).values() if data.get('tb_version')]
    groups = {}
    reachability = state.get('reachability') or {}
    if reachability:
        groups['node_reachability'] = {
            'nodes': {node: {'status': 'pass' if reachable else 'fail'} for node, reachable in reachability.items()}
        }
    if pairing:
        group_nodes = {}
        for node, record in pairing.items():
            items = [
                {
                    'name': f"GPU {row['gpu']} → {', '.join(row['nics']) or 'no NIC'}",
                    'status': row['status'],
                    'message': row['message'],
                }
                for row in record.get('gpus', [])
            ]
            items.extend(
                {'name': 'node', 'status': 'fail', 'message': finding} for finding in record.get('findings', [])
            )
            items.extend({'name': 'advisory', 'status': 'na', 'message': note} for note in record.get('advisories', []))
            passed = sum(item['status'] == 'pass' for item in items)
            failed = sum(item['status'] == 'fail' for item in items)
            group_nodes[node] = {
                'status': record.get('status', 'na'),
                'items_summary': (
                    record.get('reason', '')
                    if record.get('status') == 'na'
                    else f'Items: {len(items)} Total | {passed} PASSED, {failed} FAILED'
                ),
                'items': items,
            }
        groups['gpu_nic_pairing'] = {'nodes': group_nodes}
    tables = {'gpu_nic_pairing': pairing_table(pairing)} if pairing else {}
    rails = state.get('rails')
    if rails:
        groups['rail_validation'] = {'nodes': rail_group(rails)}
        tables.update(rail_tables(rails))
    if state.get('settings'):
        tables['resolved_settings'] = state['settings'].table()
    deck = {
        '_meta': {
            'cluster': str(cluster_dict.get('cluster_name') or cluster_dict.get('name') or '—'),
            'version': versions[0] if versions else '—',
            'version_label': 'TransferBench',
            'suite': 'topology_validation',
            'generated_at': '',
        },
        'groups': groups,
        'tables': tables,
    }
    heatmap = rail_heatmap(rails)
    if heatmap:
        deck['heatmaps'] = [heatmap]
    bandwidth = state.get('nic_bandwidth')
    if bandwidth:
        # Recorded into the finished deck rather than assembled here: the
        # matrix carries its own per-node heatmaps and cluster grids, and
        # nic_reporting owns how a pair is graded against the median and what
        # an unmeasured node is told to say.
        nic_reporting.record_results(deck, **bandwidth)
    nearness = state.get('proximity')
    if nearness:
        proximity_reporting.record_results(deck, **nearness)
        tables['proximity_groups'] = proximity_reporting.group_table(nearness['result'])
        tables['proximity_summary'] = proximity_reporting.summary_table(nearness['result'])
    return deck
