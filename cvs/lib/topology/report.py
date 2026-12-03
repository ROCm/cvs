"""Build topology JSON and Run Deck data from partial or complete results."""

import json

from cvs.lib.topology.pairing import format_ratio

SCALEUP_NOTE = (
    'Scale-up (vPOD/IFoE) admission is not re-checked here; see preflight test_node_health (scale-up fabric admission).'
)


def pairing_table(pairing):
    """Return one drill-down row per node and logical GPU."""
    rows = []
    for node, record in (pairing or {}).items():
        if record.get('status') == 'na':
            rows.append([node, '', '', '', '', '', record.get('reason', '')])
        for gpu in record.get('gpus', []):
            rows.append(
                [
                    node,
                    gpu['gpu'],
                    gpu['pci_bus'],
                    ', '.join(gpu['nics']),
                    'Yes' if gpu['nic_active'] else 'No',
                    gpu.get('source', 'transferbench'),
                    gpu['status'],
                ]
            )
    return {
        'headers': ['Node', 'GPU', 'PCIe bus', 'Closest NIC', 'NIC active', 'Pairing source', 'Verdict'],
        'rows': rows,
    }


def build_topology_json(settings, inventory, pairing, reachability):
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
                'nic_filter',
                'nic_net',
                'gid_index',
                'errors',
            )
        }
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
                'pairing_source',
                'pairing_reason',
                'reason',
            )
        }
        pairing_doc[node]['gpus_per_nic'] = format_ratio(record.get('gpus_per_nic'))
    return {
        'schema_version': 1,
        'resolved_settings': settings.rows() if settings else [],
        'nodes': nodes,
        'gpu_nic_pairing': pairing_doc,
        'scaleup_admission': SCALEUP_NOTE,
    }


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
    if state.get('settings'):
        tables['resolved_settings'] = state['settings'].table()
    return {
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
