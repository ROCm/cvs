"""Run Deck records for the cross-node NIC bandwidth matrix.

Cells carry bandwidth as a percentage of the cluster median rather than GB/s,
so one threshold reads the same on every cluster and the colour ramp bands mean
the same thing everywhere.
"""

from cvs.lib.report.render.heatmap_hover import normalize_cell_grid
from cvs.lib.topology import naming
from cvs.lib.transferbench_rundeck import build_node_record, make_meta, record_group

GROUP = 'nic_bandwidth'
CLUSTER_GRID_META_KEY = 'nic_grid'
UNIT = '% of median'

__all__ = [
    'GROUP',
    'CLUSTER_GRID_META_KEY',
    'UNIT',
    'build_heatmap',
    'cell_label',
    'node_heatmap',
    'cluster_heatmap',
    'record_results',
    # Re-exported for callers that build the deck meta beside these records;
    # this module does not use it.
    'make_meta',
]


def cell_label(node, nic, names=None):
    """``node:nic`` axis label, using the node's display name when one was resolved."""
    return naming.nic_label(names, node, nic)


def build_heatmap(
    name,
    rows,
    cols,
    values,
    threshold,
    row_label='',
    col_label='',
    scale='graded',
    unit=UNIT,
    direction='higher',
    hover=None,
    cell_status=None,
    blocked_note='',
):
    """Assemble one heatmap, rejecting a grid whose shape does not line up.

    Grids published through ``_meta`` skip the dataset builder's validation, so
    the shape is checked here instead of silently rendering a ragged table.
    That applies to ``hover`` too: a hover row of the wrong width would put one
    cell's text on another, which is worse than showing none.

    ``unit`` and ``direction`` default to the bandwidth matrix's own, so a
    caller measuring something else -- switch hops, where fewer is better --
    says so rather than being described in percent of a median.
    """
    if not rows or not cols:
        return None
    if len(values) != len(rows) or any(not isinstance(row, list) or len(row) != len(cols) for row in values):
        raise ValueError(f'heatmap {name!r} is {len(values)}x? but needs {len(rows)}x{len(cols)}')
    # Same rule the dataset builder and the Run Deck renderer use, but a
    # different policy: those two drop a bad hover, because they are handed
    # whatever a suite published. This one is building the grid, so a wrong
    # shape is an authoring mistake and is refused loudly, like the values
    # check above.
    hover, hover_problem = normalize_cell_grid(hover, len(rows), len(cols))
    if hover_problem:
        raise ValueError(f'heatmap {name!r} {hover_problem}')
    cell_status, status_problem = normalize_cell_grid(cell_status, len(rows), len(cols), label='cell_status')
    if status_problem:
        raise ValueError(f'heatmap {name!r} {status_problem}')
    heat = {
        'name': name,
        'unit': unit,
        'rows': [str(row) for row in rows],
        'cols': [str(col) for col in cols],
        'values': values,
        'threshold': threshold,
        'direction': direction,
        'scale': scale,
    }
    if row_label:
        heat['row_label'] = row_label
    if col_label:
        heat['col_label'] = col_label
    if hover is not None:
        heat['hover'] = hover
    if cell_status is not None:
        heat['cell_status'] = cell_status
    if blocked_note:
        heat['blocked_note'] = blocked_note
    return heat


def _percent(value, median):
    """A cell's bandwidth as a percentage of the cluster median.

    Deliberately unrounded: the renderer compares this against the threshold
    to pick a colour, and rounding first lifts a pair that is below it onto
    the boundary. 41.399 of a 46 median is 89.998%, flagged by the suite and
    shown as a healthier grade once rounded to 90.00. Formatting for display
    is the renderer's job.
    """
    if value is None or not median:
        return None
    return value / median * 100.0


def _sources(matrix):
    return sorted(matrix)


def _destinations(matrix):
    seen = set()
    for row in matrix.values():
        seen.update(row)
    return sorted(seen)


def node_heatmap(node, matrix, median, threshold, names=None):
    """That node's NICs against every peer NIC.

    Same-node columns are left empty: cross-node pairs are the only ones
    measured, so there is no value to show.

    Under quick coverage only the reference nodes are sources, so every other
    node has incoming measurements and no outgoing ones. Those nodes get the
    reversed view rather than no heatmap at all: their own NICs stay on the
    rows, and the axis labels say the traffic came the other way.
    """
    rows = [source for source in _sources(matrix) if source[0] == node]
    cols = [dest for dest in _destinations(matrix) if dest[0] != node]
    if rows and cols:
        values = [[_percent(matrix.get(row, {}).get(col), median) for col in cols] for row in rows]
        return build_heatmap(
            'NIC bandwidth',
            [nic for _, nic in rows],
            [cell_label(peer, nic, names) for peer, nic in cols],
            values,
            threshold,
            row_label='source NIC',
            col_label='destination NIC',
        )

    incoming_rows = [dest for dest in _destinations(matrix) if dest[0] == node]
    incoming_cols = [source for source in _sources(matrix) if source[0] != node]
    if not incoming_rows or not incoming_cols:
        return None
    values = [[_percent(matrix.get(col, {}).get(row), median) for col in incoming_cols] for row in incoming_rows]
    return build_heatmap(
        'NIC bandwidth (incoming)',
        [nic for _, nic in incoming_rows],
        [cell_label(peer, nic, names) for peer, nic in incoming_cols],
        values,
        threshold,
        row_label='destination NIC',
        col_label='source NIC',
    )


def node_rollup(matrix, median, threshold, names=None):
    """Node-to-node view: the worst NIC pair between each ordered node pair."""
    nodes = sorted({source[0] for source in matrix} | {dest[0] for dest in _destinations(matrix)})
    if not nodes:
        return None
    worst = {}
    for source, row in matrix.items():
        for dest, value in row.items():
            key = (source[0], dest[0])
            if key not in worst or value < worst[key]:
                worst[key] = value
    values = [[_percent(worst.get((src, dst)), median) for dst in nodes] for src in nodes]
    return build_heatmap(
        'Node to node (worst NIC pair)',
        [naming.node_label(names, node) for node in nodes],
        [naming.node_label(names, node) for node in nodes],
        values,
        threshold,
        row_label='source node',
        col_label='destination node',
        cell_status=[['blocked' if src == dst else '' for dst in nodes] for src in nodes],
        blocked_note='same node: only cross-node pairs are measured',
    )


def cluster_heatmap(matrix, median, threshold, names=None):
    """Every source NIC against every destination NIC, cluster wide.

    Half this grid is empty by construction: only cross-node pairs are
    measured, so every same-node block has nothing in it. Those cells are
    marked rather than left blank, because a blank cell is also what a pair
    whose measurement never came back looks like, and the difference between
    "not measured on purpose" and "measurement missing" is the whole reason
    the reader is looking at the grid.
    """
    rows = _sources(matrix)
    cols = _destinations(matrix)
    if not rows or not cols:
        return None
    values = [[_percent(matrix.get(row, {}).get(col), median) for col in cols] for row in rows]
    status = [['blocked' if row[0] == col[0] else '' for col in cols] for row in rows]
    return build_heatmap(
        'NIC to NIC bandwidth',
        [cell_label(node, nic, names) for node, nic in rows],
        [cell_label(node, nic, names) for node, nic in cols],
        values,
        threshold,
        row_label='source NIC',
        col_label='destination NIC',
        cell_status=status,
        blocked_note='same node: only cross-node pairs are measured',
    )


def _flagged_nodes(flags):
    """Every node named by any flag shape, gathered in one pass.

    Scanned once for the whole deck rather than per node: on a large cluster
    the flag lists and the node list both grow, and rescanning every shape for
    each node multiplies them together.
    """
    affected = set()
    for src_node, dst_node in flags.get('nodes', []):
        affected.update((src_node, dst_node))
    for flagged_node, _, _ in flags.get('nics', []):
        affected.add(flagged_node)
    for source, dest in flags.get('pairs', []):
        affected.update((source[0], dest[0]))
    return affected


def record_results(
    results_store,
    matrix,
    flags,
    meta=None,
    excluded_by_node=None,
    node_failures=None,
    out_of_scope=None,
    names=None,
):
    """Record the matrix as a deck group, one record per node plus the cluster grids.

    Every node the run knows about gets a record, measured or not. A node whose
    NICs were all excluded, and a node CVS could not discover at all, each carry
    the only report of why they went unmeasured; leaving either out would show
    a deck of healthy nodes for a cluster that was never fully tested.

    ``node_failures`` maps a node to the reasons it failed validation. Those
    nodes are marked failed and keep whatever heatmaps they have: a node that
    failed for a reason the matrix cannot show did not pass, and a record
    saying otherwise contradicts the suite's own verdict.

    ``out_of_scope`` names the nodes the ``CVS_TOPO_NICS`` override left out.
    They are 'na' rather than failed, and say so: they do have backend NICs,
    so reporting them as having none would describe the wrong cluster.

    The node-to-node rollup is cluster-wide, so it is published once beside the
    cluster grid rather than copied into all N node records, which would put
    N^3 cells in the deck.
    """
    median = flags.get('median')
    threshold_pct = flags.get('threshold_pct')
    measured = {source[0] for source in matrix} | {dest[0] for dest in _destinations(matrix)}
    node_failures = node_failures or {}
    out_of_scope = set(out_of_scope or ())
    flagged = _flagged_nodes(flags)
    nodes = sorted(measured | set(excluded_by_node or {}) | set(node_failures) | out_of_scope)

    node_records = {}
    for node in nodes:
        heatmaps = [heat for heat in (node_heatmap(node, matrix, median, threshold_pct, names),) if heat]
        excluded = (excluded_by_node or {}).get(node) or []
        # The status-matrix builder reads 'message'; a 'detail' key renders blank.
        items = [{'name': f'{nic["nic"]} excluded', 'status': 'na', 'message': nic['reason']} for nic in excluded]
        if node in node_failures:
            # 'na' would read as "does not apply" for a node the user still
            # has to look at, and 'pass' on surviving bandwidth would
            # contradict the suite's verdict.
            reasons = list(node_failures[node])
            items = [{'name': 'validation', 'status': 'fail', 'message': reason} for reason in reasons] + items
            status = 'fail'
            summary = '; '.join(reasons)
        elif node in measured:
            status = 'fail' if node in flagged else 'pass'
            summary = f'{len(heatmaps)} heatmap(s)'
        elif node in out_of_scope:
            status = 'na'
            summary = 'not in scope: no NIC matches CVS_TOPO_NICS'
        else:
            status = 'na'
            reasons = sorted({nic.get('reason') for nic in excluded if nic.get('reason')})
            summary = f'not measured: {"; ".join(reasons) or "no addressable backend NIC"}'
        node_records[node] = build_node_record(status, items=items, items_summary=summary, heatmaps=heatmaps)

    record_group(results_store, GROUP, node_records, meta=meta)

    cluster_grids = [
        heat
        for heat in (
            cluster_heatmap(matrix, median, threshold_pct, names),
            node_rollup(matrix, median, threshold_pct, names),
        )
        if heat
    ]
    store_meta = results_store.setdefault('_meta', {})
    store_meta[CLUSTER_GRID_META_KEY] = {'heatmaps': cluster_grids} if cluster_grids else {}
    return results_store
