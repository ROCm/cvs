"""The IB port a whole TransferBench run addresses, and the NICs that carry it.

TransferBench takes a single global ``IB_PORT_NUMBER``, so one run measures
every NIC on the same port. The topology inventory names the backend NICs but
not their per-port link state, which is what choosing that one port needs.
"""

# Every probe line carries this marker because a login shell may print a banner
# or MOTD ahead of the command's own output. It is interpolated into the shell
# snippet below, so it has to stay free of anything the shell would read.
PROBE_MARKER = 'CVSNIC'
assert PROBE_MARKER.isalnum(), 'PROBE_MARKER is interpolated into a shell command'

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

DEFAULT_IB_PORT = 1
EXCLUDED_LINK_DOWN = 'no ACTIVE port'
EXCLUDED_OTHER_PORT = 'its active port is not the one the run addresses'
EXCLUDED_UNADDRESSABLE_PORT = 'its active port is not numbered, so the run cannot address it'


def _port_sort_key(port):
    """Order ports numerically where possible, so port 2 follows port 1."""
    try:
        return (0, int(port))
    except (TypeError, ValueError):
        return (1, str(port))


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


def collect_nic_ports(orch, timeout=60):
    """Probe every reachable node for its RDMA NICs and their per-port state.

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
