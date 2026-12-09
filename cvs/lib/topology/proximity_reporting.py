"""Run Deck records for the switch-hop proximity estimate.

The headline is a node-by-node grid coloured by estimated switch count, with
the latency and its distance from the one-switch baseline in each cell's
hover. It is published cluster-wide rather than per node: the interesting
shape is which nodes sit close to which, and an N x N grid copied into all N
node records would say the same thing N times.
"""

from cvs.lib.topology import proximity
from cvs.lib.topology.nic_reporting import build_heatmap
from cvs.lib.transferbench_rundeck import build_node_record, record_group

GROUP = 'proximity'
CLUSTER_GRID_META_KEY = 'proximity_grid'
UNIT = 'estimated switches'

# Fewer switches is better, and one switch is the best a leaf-attached pair
# can do, so a cell at 1 is the pass colour and anything above it is graded
# down from there.
BEST_SWITCHES = 1


def _best_latency_by_node_pair(result):
    """Fastest measured latency between each node pair, in one pass.

    Built once for the whole grid. Scanning every measured pair per cell made
    the grid O(nodes^2 x pairs), which on a 256-node cluster is millions of
    comparisons to render a table.
    """
    best = {}
    for (src, dst), latency in (result.get('latency_by_pair') or {}).items():
        if src[0] == dst[0]:
            continue
        key = tuple(sorted((src[0], dst[0])))
        if key not in best or latency < best[key]:
            best[key] = latency
    return best


def _cell_hover(baseline, best):
    """Latency and its distance from the baseline, for one node pair's cell."""
    if best is None:
        return ''
    if baseline is None:
        return f'{best:.2f} us'
    return f'{best:.2f} us ({best - baseline:+.2f} vs baseline)'


def node_grid(result):
    """Node by node, coloured by estimated switch count."""
    hops = result.get('node_hops') or {}
    nodes = sorted({node for pair in hops for node in pair})
    if not nodes:
        return None
    baseline = result.get('baseline_us')
    best_latency = _best_latency_by_node_pair(result)
    values = []
    hover = []
    for left in nodes:
        value_row = []
        hover_row = []
        for right in nodes:
            if left == right:
                # Only cross-node pairs are measured, so there is nothing to
                # show on the diagonal.
                value_row.append(None)
                hover_row.append('')
                continue
            key = tuple(sorted((left, right)))
            entry = hops.get(key)
            value_row.append(None if entry is None else entry['switches'])
            hover_row.append('' if entry is None else _cell_hover(baseline, best_latency.get(key)))
        values.append(value_row)
        hover.append(hover_row)
    return build_heatmap(
        'Estimated switches between nodes',
        nodes,
        nodes,
        values,
        BEST_SWITCHES,
        row_label='node',
        col_label='node',
        scale='',
        unit=UNIT,
        direction='lower',
        hover=hover,
    )


def group_table(result):
    """Proximity groups, lowest hop count first."""
    rows = []
    for index, group in enumerate(result.get('groups') or []):
        rows.append([index, len(group), ', '.join(group)])
    return {'headers': ['Group', 'Nodes', 'Members'], 'rows': rows}


def summary_table(result):
    """The numbers behind the grid, including what could not be answered."""
    per_switch = result.get('per_switch_us')
    rows = [
        ['One-switch baseline', _micro(result.get('baseline_us'))],
        ['Tier threshold', _micro(result.get('tier_threshold_us'))],
        [
            'Estimated delay per switch',
            'not measured (one tier)' if per_switch is None else f'{per_switch:.3f} us',
        ],
        ['Per-switch estimate note', proximity.to_topology_json(result)['per_switch_note']],
        ['Tiers found', str(len(result.get('tiers') or []))],
        ['NIC pairs measured', str(len(result.get('latency_by_pair') or {}))],
        ['Hostfile order', ', '.join(result.get('hostfile_order') or []) or '—'],
    ]
    if result.get('reason'):
        rows.insert(0, ['Not fully answered', result['reason']])
    return {'headers': ['Setting', 'Value'], 'rows': rows}


def _micro(value):
    return '—' if value is None else f'{value:.3f} us'


def _node_items(result, node):
    """What this node's cell says when a reader opens it."""
    items = []
    for (left, right), entry in sorted((result.get('node_hops') or {}).items()):
        if node not in (left, right):
            continue
        peer = right if node == left else left
        items.append(
            {
                'name': f'{node} → {peer}',
                'status': 'pass',
                'message': f'{entry["switches"]} switch(es) over {entry["nic_pairs"]} NIC pair(s)',
            }
        )
    for src, dst in result.get('slow_pairs') or []:
        if node in (src[0], dst[0]):
            items.append(
                {
                    'name': f'{src[0]}:{src[1]} → {dst[0]}:{dst[1]}',
                    'status': 'fail',
                    'message': 'slower than the other pairs at its hop count (congested or a longer path)',
                }
            )
    for src, dst in result.get('anchor_anomalies') or []:
        if node in (src[0], dst[0]):
            items.append(
                {
                    'name': f'{src[0]}:{src[1]} → {dst[0]}:{dst[1]}',
                    'status': 'fail',
                    'message': 'shares a switch but is slower than the other one-switch pairs',
                }
            )
    return items


def record_results(results_store, result, node_failures=None, skipped_by_node=None):
    """Record the proximity estimate as a deck group plus the cluster grid.

    Every node the run knows about gets a record, measured or not. A node that
    went unmeasured carries the only report of why; leaving it out would show
    a deck of healthy nodes for a cluster most of which was never tested.
    """
    node_failures = dict(node_failures or {})
    skipped_by_node = dict(skipped_by_node or {})
    measured = {node for pair in (result.get('node_hops') or {}) for node in pair}
    nodes = sorted(measured | set(node_failures) | set(skipped_by_node))

    node_records = {}
    for node in nodes:
        if node in node_failures:
            reasons = list(node_failures[node])
            node_records[node] = build_node_record(
                'fail',
                items=[{'name': 'proximity', 'status': 'fail', 'message': reason} for reason in reasons],
                items_summary='; '.join(reasons),
            )
            continue
        if node not in measured:
            reason = skipped_by_node.get(node) or 'no latency was measured for this node'
            node_records[node] = build_node_record(
                'na',
                items=[{'name': 'proximity', 'status': 'na', 'message': reason}],
                items_summary=reason,
            )
            continue
        items = _node_items(result, node)
        failed = sum(item['status'] == 'fail' for item in items)
        group = next((members for members in result.get('groups') or [] if node in members), [node])
        node_records[node] = build_node_record(
            'fail' if failed else 'pass',
            items=items,
            items_summary=f'group of {len(group)} node(s); {len(items)} item(s), {failed} FAILED',
        )

    record_group(results_store, GROUP, node_records)

    grid = node_grid(result)
    store_meta = results_store.setdefault('_meta', {})
    store_meta[CLUSTER_GRID_META_KEY] = {'heatmaps': [grid]} if grid else {}
    return results_store
