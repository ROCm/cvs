"""Per-node RDMA NIC inventory and the NIC-to-GPU map.

Topology tests address NICs individually, so they need every backend NIC on a
node and the GPU that drives each one -- not the one-NIC-per-GPU pairing that
``pair_gpus_with_nics`` produces.
"""

import re

from cvs.lib import globals
from cvs.lib.linux_utils import closest_gpu_for_nics, is_valid_pci_bdf

log = globals.log

# Every probe line carries this marker because a login shell may print a banner
# or MOTD ahead of the command's own output.
PROBE_MARKER = 'CVSNIC'

# Every port is reported, not just port 1: a dual-port adapter can have its
# first port down and its second carrying the backend link.
PROBE_CMD = (
    'for d in /sys/class/infiniband/*; do '
    '[ -e "$d" ] || continue; '
    'n=$(basename "$d"); '
    'bdf=$(basename "$(readlink -f "$d/device")"); '
    'for p in "$d"/ports/*; do '
    '[ -e "$p" ] || continue; '
    'pn=$(basename "$p"); '
    's=$(cat "$p/state" 2>/dev/null); '
    'r=$(cat "$p/rate" 2>/dev/null); '
    f'printf \'{PROBE_MARKER}|%s|%s|%s|%s|%s\\n\' "$n" "$bdf" "$pn" "$s" "$r"; '
    'done; '
    'done'
)

EXCLUDED_LINK_DOWN = 'no ACTIVE port'
EXCLUDED_NO_LOCAL_GPU = 'no GPU in the same PCI domain (treated as a front-end NIC)'
EXCLUDED_INVALID_BDF = 'PCI address could not be read'
# Distinct from the front-end verdict: with no GPUs discovered, nothing can be
# said about a NIC's affinity, and reporting them all as front-end NICs would
# send the user after the wrong problem.
EXCLUDED_NO_GPUS_DETECTED = 'no GPUs were detected on this node, so NIC affinity is unknown'
EXCLUDED_NOT_IN_TB_TABLE = 'TransferBench does not list this device, so it cannot be addressed'
EXCLUDED_NO_TB_GPU = 'TransferBench reports no closest GPU for this device'


DEFAULT_IB_PORT = 1
EXCLUDED_OTHER_PORT = 'its active port is not the one the run addresses'
EXCLUDED_UNADDRESSABLE_PORT = 'its active port is not numbered, so the run cannot address it'
EXCLUDED_BY_FILTER = 'nic_filter does not match this device'


def apply_nic_filter(nics_by_node, pattern):
    """Restrict each node's NICs to those the configured filter keeps.

    The port is chosen over the NICs the run will actually measure, so the
    filter has to narrow the candidates first. Filtering afterwards lets the
    excluded majority pick the port: two NICs up on port 1 and a third up only
    on port 2 settle on port 1, and a filter naming just that third NIC then
    leaves the node with nothing addressable.

    TransferBench applies ``TB_NIC_FILTER`` with its own regex engine, and its
    table stays the authority on which devices the run can address. This pass
    only has to avoid keeping too few, so a pattern Python cannot compile
    filters nothing and leaves the decision where it already was.

    Returns ``(kept_by_node, dropped_by_node)``.
    """
    if not pattern:
        return dict(nics_by_node), {}
    try:
        matcher = re.compile(pattern)
    except re.error as exc:
        log.warning('nic_filter %r is not a Python regex (%s); leaving the selection to TransferBench', pattern, exc)
        return dict(nics_by_node), {}

    kept = {}
    dropped = {}
    for node, nics in nics_by_node.items():
        matched, missed = [], []
        for nic in nics:
            if matcher.search(nic['nic']):
                matched.append(nic)
            else:
                missed.append(dict(nic, reason=EXCLUDED_BY_FILTER))
        if matched:
            kept[node] = matched
        if missed:
            dropped[node] = missed
    return kept, dropped


def _port_number(port):
    """The port as the integer TransferBench needs, or None if it is not one."""
    try:
        return int(str(port).strip())
    except (TypeError, ValueError):
        return None


def _active_ports(nic):
    """Ports this NIC has up, from the per-port records the probe kept."""
    detail = nic.get('port_state') or {}
    if detail:
        return {port for port, info in detail.items() if info.get('active')}
    # A record built before the per-port detail existed carries only the one
    # port it settled on.
    return {nic['port']} if nic.get('active') else set()


def select_common_port(nics_by_node):
    """Pick the one IB port the run can address, and drop NICs that disagree.

    TransferBench takes a single global ``IB_PORT_NUMBER``, so every NIC in
    one run has to be measured on the same port. The choice is made over every
    port each NIC has *up*, not over the single port the probe happened to
    settle on: a dual-port adapter up on both 1 and 2, beside a single-port
    adapter up only on 2, has port 2 in common, and picking 1 would exclude a
    node that was perfectly measurable.

    A NIC with no port in common is excluded with a reason rather than
    measured on a link that is down. Each retained NIC is rewritten to carry
    the chosen port's own state and rate.

    Returns ``(port, kept_by_node, dropped_by_node)``.
    """
    reach = {}
    nodes_reached = {}
    for node, nics in nics_by_node.items():
        for nic in nics:
            for port in _active_ports(nic):
                # Only a label the run can actually address is a candidate.
                # TransferBench takes IB_PORT_NUMBER as an integer, so a port
                # that does not parse cannot be selected -- and must not be,
                # or the NICs kept for it would be measured on whatever the
                # conversion fell back to, a link nothing checked.
                if _port_number(port) is None:
                    continue
                reach[port] = reach.get(port, 0) + 1
                nodes_reached.setdefault(port, set()).add(node)
    if not reach:
        # Nothing addressable. Returning an empty result would drop every NIC
        # without saying why, which reads to the caller like a node that had
        # no NICs at all. The two ways to get here need different reasons: a
        # NIC whose ports are all down, and one whose ports are up under a
        # label the run cannot address -- telling the second its links are
        # down sends the user to check cabling that is fine.
        dropped = {}
        for node, nics in nics_by_node.items():
            for nic in nics:
                reason = EXCLUDED_UNADDRESSABLE_PORT if _active_ports(nic) else EXCLUDED_LINK_DOWN
                dropped.setdefault(node, []).append(dict(nic, reason=reason))
        return DEFAULT_IB_PORT, {}, dropped

    # Nodes first, then NICs: a matrix needs nodes to pair, so a port up on
    # one 16-NIC node must not beat one up on seven 2-NIC nodes and drop six
    # measurable nodes to keep one. Lowest port number breaks a tie so the
    # choice does not move between runs on a symmetric cluster.
    chosen = sorted(reach, key=lambda port: (-len(nodes_reached[port]), -reach[port], _port_sort_key(port)))[0]

    kept = {}
    dropped = {}
    for node, nics in nics_by_node.items():
        on_port = []
        off_port = []
        for nic in nics:
            active = _active_ports(nic)
            if chosen not in active:
                # Why it is off the chosen port decides what the user should
                # check. A NIC up on another numbered port is a port-choice
                # matter; one whose only active ports are unnumbered cannot
                # be addressed at all, and sending the user to compare port
                # numbers would waste the trip.
                if any(_port_number(port) is not None for port in active):
                    reason = EXCLUDED_OTHER_PORT
                elif active:
                    reason = EXCLUDED_UNADDRESSABLE_PORT
                else:
                    reason = EXCLUDED_LINK_DOWN
                off_port.append(dict(nic, reason=reason))
                continue
            info = (nic.get('port_state') or {}).get(chosen, {})
            on_port.append(
                dict(
                    nic,
                    port=chosen,
                    state=info.get('state', nic.get('state')),
                    rate=info.get('rate', nic.get('rate')),
                    active=True,
                )
            )
        if on_port:
            kept[node] = on_port
        if off_port:
            dropped[node] = off_port
    # Selection already rejected anything unparseable, so this cannot
    # disagree with the port the kept NICs were chosen for.
    port_number = _port_number(chosen)
    # The records carry the same value the caller is handed, so a reader of
    # one NIC's 'port' cannot disagree with the port the run addresses.
    kept = {node: [dict(nic, port=port_number) for nic in nics] for node, nics in kept.items()}
    return port_number, kept, dropped


def _affinity_gpu_index(nic, local_gpu_bdfs, gpu_index_by_bdf):
    """TransferBench's index for the GPU this suite paired the NIC with.

    ``nic['gpu']`` indexes this suite's own GPU list, which is in ``amd-smi``
    card order -- a different order from TransferBench's. The PCI address is
    the only key the two share.
    """
    own_index = nic.get('gpu')
    if not isinstance(own_index, int) or not 0 <= own_index < len(local_gpu_bdfs):
        return None
    return gpu_index_by_bdf.get(str(local_gpu_bdfs[own_index]).lower())


def annotate_transferbench_indices(nics_by_node, table_by_node, gpu_table_by_node=None, gpu_bdfs_by_node=None):
    """Attach TransferBench's own NIC and GPU indices to each selected NIC.

    Returns ``(annotated, dropped)``. A transfer file addresses a NIC as
    ``I<n>`` and a GPU as ``G<n>`` using TransferBench's own numbering, which
    is positional in its table and matches neither device-name order nor the
    order ``amd-smi`` lists GPUs in. The PCI-affinity pairing done earlier
    decides *which* NICs are backend NICs; this decides *how to address* them,
    and the two must not be conflated.

    A device TransferBench does not list cannot be addressed at all, so it is
    dropped with a reason rather than silently given a neighbour's index.

    ``Closest GPU(s)`` is the inverse of TransferBench's own GPU-to-nearest-NIC
    choice, so a perfectly usable NIC has a blank column whenever no GPU
    picked it. Rather than drop it, the GPU this suite already chose by PCI
    affinity is translated through TransferBench's GPU table, which is keyed
    by PCI address -- the one identifier both tools agree on. The fallback
    only ever runs where the column is blank; TransferBench's own answer is
    never overridden, and a NIC whose GPU is not in that table is still
    dropped rather than guessed at.
    """
    annotated = {}
    dropped = {}
    for node, nics in nics_by_node.items():
        by_name = {row['nic']: row for row in table_by_node.get(node, [])}
        gpu_index_by_bdf = (gpu_table_by_node or {}).get(node) or {}
        local_gpu_bdfs = (gpu_bdfs_by_node or {}).get(node) or []
        kept = []
        for nic in nics:
            row = by_name.get(nic['nic'])
            if row is None:
                dropped.setdefault(node, []).append(dict(nic, reason=EXCLUDED_NOT_IN_TB_TABLE))
                continue
            closest = row.get('closest_gpus') or []
            gpu = closest[0] if closest else _affinity_gpu_index(nic, local_gpu_bdfs, gpu_index_by_bdf)
            if gpu is None:
                dropped.setdefault(node, []).append(dict(nic, reason=EXCLUDED_NO_TB_GPU))
                continue
            kept.append(dict(nic, index=row['index'], gpu=gpu))
        if kept:
            annotated[node] = kept
    return annotated, dropped


def _port_sort_key(port):
    """Order ports numerically where possible, so port 2 follows port 1."""
    try:
        return (0, int(port))
    except (TypeError, ValueError):
        return (1, str(port))


def parse_nic_probe(output):
    """Parse marked probe lines into one record per device.

    A device reports one line per port. The record keeps the port that carries
    the link, so a caller drives traffic on the port that is actually up.
    """
    by_device = {}
    order = []
    if not isinstance(output, str):
        return []
    for line in output.splitlines():
        line = line.strip()
        if not line.startswith(PROBE_MARKER + '|'):
            continue
        fields = line.split('|')
        if len(fields) != 6:
            continue
        _, name, bdf, port, state, rate = fields
        if not name or not bdf:
            continue
        if name not in by_device:
            by_device[name] = []
            order.append(name)
        by_device[name].append(
            {
                'port': port.strip(),
                'state': state.strip(),
                'rate': rate.strip(),
                'active': 'ACTIVE' in state.upper(),
                'bdf': bdf,
            }
        )

    nics = []
    for name in order:
        ports = sorted(by_device[name], key=lambda entry: _port_sort_key(entry['port']))
        chosen = next((entry for entry in ports if entry['active']), ports[0])
        nics.append(
            {
                'nic': name,
                'bdf': chosen['bdf'],
                'port': chosen['port'],
                'state': chosen['state'],
                'rate': chosen['rate'],
                'active': chosen['active'],
                'ports': [entry['port'] for entry in ports],
                # Every port's own state is kept, not just the chosen one's.
                # The run addresses a single port cluster-wide, and the port
                # that is up everywhere can only be found by comparing all of
                # them: collapsing to one here would hide it.
                'port_state': {
                    entry['port']: {'state': entry['state'], 'rate': entry['rate'], 'active': entry['active']}
                    for entry in ports
                },
            }
        )
    nics.sort(key=lambda nic: nic['nic'])
    return nics


def collect_nic_inventory(orch, timeout=60):
    """Probe every reachable node for its RDMA NICs.

    Returns ``(nics_by_node, failures_by_node)``. A node that returns nothing
    usable is reported rather than raised, so one bad node does not stop a run.
    Each failure reason stands on its own, because the causes call for
    different follow-up and the caller quotes the reason verbatim.
    """
    out_dict = orch.exec(PROBE_CMD, timeout=timeout, detailed=True, print_console=False)
    nics_by_node = {}
    failures = {}
    for node, res in (out_dict or {}).items():
        output = res.get('output') if isinstance(res, dict) else res
        if isinstance(output, str) and 'ABORT: Host Unreachable Error' in output:
            # An unreachable node is not a node without NICs; the two call for
            # different follow-up and must not read the same in a report.
            failures[node] = 'the NIC probe could not run: host unreachable'
            continue
        if not isinstance(res, dict) or res.get('exit_code') != 0:
            # A node that times out or disconnects mid-probe can still have
            # printed a few real lines; accepting those as the full inventory
            # would silently understate how many NICs the node actually has.
            failures[node] = 'the NIC probe timed out or disconnected before finishing'
            continue
        nics = parse_nic_probe(output)
        if nics:
            nics_by_node[node] = nics
        else:
            failures[node] = 'the NIC probe found no RDMA devices'
    return nics_by_node, failures


def select_backend_nics(nics, gpu_bdf_list):
    """Split a node's NICs into testable backend NICs and excluded ones.

    Returns ``(selected, excluded)``. Each selected entry gains a ``gpu`` index
    into ``gpu_bdf_list``. Excluded entries carry a ``reason`` so the report can
    say why a NIC was left out instead of silently shrinking the matrix.
    """
    if not gpu_bdf_list:
        return [], [dict(nic, reason=EXCLUDED_NO_GPUS_DETECTED) for nic in nics]

    # An address that cannot be parsed is set aside first: letting it reach the
    # pairing helper would raise and cost the node every other NIC.
    usable = [nic for nic in nics if is_valid_pci_bdf(nic['bdf'])]
    excluded = [dict(nic, reason=EXCLUDED_INVALID_BDF) for nic in nics if not is_valid_pci_bdf(nic['bdf'])]

    closest = closest_gpu_for_nics(gpu_bdf_list, [nic['bdf'] for nic in usable])
    selected = []
    for nic, gpu_index in zip(usable, closest):
        if gpu_index is None:
            excluded.append(dict(nic, reason=EXCLUDED_NO_LOCAL_GPU))
            continue
        if not nic['active']:
            excluded.append(dict(nic, reason=EXCLUDED_LINK_DOWN))
            continue
        selected.append(dict(nic, gpu=gpu_index))
    return selected, excluded
