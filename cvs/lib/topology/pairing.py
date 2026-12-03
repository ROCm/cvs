"""Evaluate logical GPU to backend NIC pairing across nodes."""

from collections import Counter
from fractions import Fraction

from cvs.lib.topology.inventory import natural_key

GROUP = 'gpu_nic_pairing'


def format_ratio(ratio):
    """Render an exact GPUs-per-NIC ratio."""
    if ratio is None:
        return 'unknown'
    return str(ratio.numerator) if ratio.denominator == 1 else f'{ratio.numerator}/{ratio.denominator}'


def evaluate_node_pairing(
    node, topology, pairing_nics, source='transferbench', fallback_gpus=(), source_reason='', excluded_gpus=None
):
    """Check every logical GPU and each selected NIC on one node."""
    count = topology.get('gpu_count')
    names = sorted((nic['name'] for nic in pairing_nics), key=natural_key)
    ordinals = {name: idx for idx, name in enumerate(names)}
    findings = []
    rows = []
    pattern = []
    advisories = []
    if source == 'pci_fallback':
        advisories.append(f'Node {node}: GPU-NIC pairing used the PCI-topology fallback: {source_reason}')
    if count is None:
        findings.append(f'Node {node}: TransferBench did not report the GPU count')
    for gpu in range(count or 0):
        closest = [nic for nic in pairing_nics if gpu in nic['closest_gpus']]
        gpu_names = [nic['name'] for nic in closest]
        active = all(nic['active'] for nic in closest) if closest else None
        if not closest:
            message = f'Node {node}: GPU {gpu} has no closest backend NIC'
            if (excluded_gpus or {}).get(gpu):
                message += f'; TransferBench pairs it with excluded NIC {excluded_gpus[gpu]}'
            findings.append(message)
        elif not active:
            inactive = next(nic['name'] for nic in closest if not nic['active'])
            message = f'Node {node}: GPU {gpu} closest NIC {inactive} is not Active'
            findings.append(message)
        else:
            message = f'closest NIC {", ".join(gpu_names)} · Active'
        rows.append(
            {
                'gpu': gpu,
                'pci_bus': topology.get('gpus', {}).get(gpu, {}).get('pci_bus', ''),
                'nics': gpu_names,
                'nic_active': active,
                'source': 'pci_fallback' if gpu in fallback_gpus else 'transferbench',
                'status': 'pass' if active else 'fail',
                'message': message,
            }
        )
        pattern.append(tuple(sorted(ordinals[name] for name in gpu_names)))
    picked = {gpu for nic in pairing_nics for gpu in nic['closest_gpus']}
    for nic in pairing_nics:
        if not nic['closest_gpus'] and picked:
            advisories.append(f'Node {node}: no GPU selects {nic["name"]} as its closest NIC')
        if not nic['active']:
            findings.append(
                f"Node {node}: NIC {nic['name']} is not Active (TransferBench reports '{nic['active_raw']}')"
            )
    return {
        'status': 'fail' if findings else 'pass',
        'gpu_count': count,
        'nic_count': len(pairing_nics),
        'gpus_per_nic': Fraction(count, len(pairing_nics)) if count is not None and pairing_nics else None,
        'pattern': tuple(pattern),
        'gpus': rows,
        'findings': findings,
        'advisories': advisories,
        'pairing_source': source,
        'pairing_reason': source_reason,
    }


def _pattern_text(record):
    return ', '.join(f"GPU{row['gpu']}→{','.join(row['nics']) or 'none'}" for row in record['gpus'])


def apply_cross_node_findings(records):
    """Compare ratios and GPU-to-NIC ordinal patterns against cluster majorities."""
    candidates = {node: record for node, record in records.items() if record.get('gpus_per_nic') is not None}
    if len(candidates) < 2:
        return records
    for field in ('gpus_per_nic', 'pattern'):
        values = {node: record[field] for node, record in candidates.items()}
        counts = Counter(values.values())
        maximum = max(counts.values())
        winners = [value for value, count in counts.items() if count == maximum]
        if len(winners) == 1:
            majority = winners[0]
            for node, value in values.items():
                if value == majority:
                    continue
                record = records[node]
                if field == 'gpus_per_nic':
                    message = (
                        f'Node {node}: {format_ratio(value)} GPUs per NIC '
                        f"({record['gpu_count']} GPUs / {record['nic_count']} NICs) "
                        f'differs from the majority {format_ratio(majority)} '
                        f'({maximum} of {len(values)} nodes)'
                    )
                else:
                    majority_node = next(name for name, item in values.items() if item == majority)
                    message = (
                        f'Node {node}: GPU→NIC pattern {_pattern_text(record)} differs from '
                        f'the majority {_pattern_text(records[majority_node])}'
                    )
                record['findings'].append(message)
                record['status'] = 'fail'
        else:
            summary = ', '.join(
                f'{node}={format_ratio(value) if field == "gpus_per_nic" else _pattern_text(records[node])}'
                for node, value in values.items()
            )
            for node, value in values.items():
                if value not in winners:
                    continue
                descriptor = (
                    f'GPUs per NIC {format_ratio(value)}'
                    if field == 'gpus_per_nic'
                    else f'GPU→NIC pattern {_pattern_text(records[node])}'
                )
                records[node]['findings'].append(
                    f'Node {node}: {descriptor}; nodes disagree with no majority: {summary}'
                )
                records[node]['status'] = 'fail'
    return records


def evaluate_pairing(inventory):
    """Evaluate readable nodes and leave nodes with no GPU to NIC source as n/a."""
    records = {}
    for node, data in inventory.get('nodes', {}).items():
        view = data.get('pairing_view') or (None if data.get('topology_error') else data.get('topology'))
        if not view:
            records[node] = {
                'status': 'na',
                'reason': data.get('pairing_reason')
                or data.get('topology_error')
                or 'TransferBench topology unavailable',
                'gpu_count': None,
                'nic_count': 0,
                'gpus_per_nic': None,
                'pattern': (),
                'gpus': [],
                'findings': [],
                'advisories': [],
                'pairing_source': '',
                'pairing_reason': '',
            }
            continue
        record = evaluate_node_pairing(
            node,
            view,
            data.get('pairing_nics', []),
            data.get('pairing_source') or 'transferbench',
            data.get('fallback_gpus', ()),
            data.get('pairing_reason', ''),
            data.get('excluded_gpus'),
        )
        record['findings'] = list(data.get('pairing_errors', [])) + record['findings']
        if record['findings']:
            record['status'] = 'fail'
        records[node] = record
    return apply_cross_node_findings(records)
