"""Estimate how many switches separate node pairs, from RDMA latency.

Switches do not answer RDMA, so no segment of a path can be timed on its own,
and traceroute is routinely suppressed by these switches. The only observable
is end-to-end latency per NIC pair. What makes a switch count recoverable from
it is that a Clos fabric puts two leaf-attached NICs an *odd* number of
switches apart -- 1 on one leaf, 3 via a spine, 5 across pods -- so latency
does not vary continuously but lands in bands two switch-crossings apart.

LLDP supplies the calibration for free: a pair whose NICs report the same
chassis ID is plugged into one physical switch, so it crosses exactly one.
The median of those pairs is the baseline, the bands above it are found by
gap clustering, and band *i* is ``1 + 2i`` switches.

Everything here is pure: no orchestrator, no I/O. ``proximity_runner`` does
the measuring and hands the latencies in.
"""

import statistics
from collections import deque

# A tier boundary is a gap wide enough to be two switch crossings rather than
# jitter. A 400G leaf's store-and-forward is roughly 0.3-0.6 us, so a step is
# about 0.6-1.2 us; against a typical 1-hop RoCE baseline of 2-3 us that is
# 25-50% of baseline. Cable-length and mild-congestion spread inside one tier
# is far smaller, normally under 10%. 25% therefore sits between the two, and
# being a fraction of the baseline it carries to a fabric with a different
# absolute latency instead of being retuned per cluster.
#
# Derived from those figures rather than measured. The tests pin the behaviour
# -- separation found when it is there, no split when it is not -- so this can
# be retuned against real multi-leaf hardware without rewriting them.
TIER_GAP_PCT_OF_BASELINE = 25.0

# A floor, so an implausibly small baseline cannot produce a threshold near
# zero that splits on measurement noise.
TIER_GAP_MIN_US = 0.25

# A real Clos fabric gives two or three tiers. More than this means the gap
# rule is fragmenting noise rather than finding structure, and a wrong hop
# count is worse than an absent one for a placement decision.
MAX_TIERS = 4

# How far above its own tier's median a pair is called slow, as a fraction of
# the baseline so it reads in the same unit as the tier threshold.
#
# It has to be strictly smaller than TIER_GAP_PCT_OF_BASELINE, and that is the
# whole reason it is expressed against the baseline rather than against the
# tier's own median. A margin at or above the tier threshold is unreachable:
# a pair that far above its tier would have been split into a tier of its own
# before anything asked whether it was slow. 10% is also the intra-tier spread
# quoted above, so a pair beyond it is outside what cable length explains.
FLAG_ABOVE_PCT_OF_BASELINE = 10.0

SWITCHES_PER_TIER_STEP = 2

# The per-switch figure is a tier step halved, and a tier step is two switch
# crossings plus the cable either side of them. Stated wherever the number is
# shown, so a reader never takes it for a switch's own latency.
PER_SWITCH_NOTE = (
    'average over the measured tiers; includes cable delay either side of the switch, '
    'so it is not a pure switch latency'
)
UNKNOWN = None


class TierError(ValueError):
    """Latency did not separate into usable tiers."""


def switches_for_tier(index):
    """Switch count for a tier index: 1, 3, 5, ..."""
    return 1 + SWITCHES_PER_TIER_STEP * index


def pair_key(src, dst):
    """Order a NIC pair so both directions name the same measurement.

    ``ib_write_lat`` reports one round-trip-derived number, so A->B and B->A
    are the same quantity. Keying on the sorted endpoints means a caller
    cannot accidentally record it twice and double the apparent sample count.
    """
    return tuple(sorted((tuple(src), tuple(dst))))


def is_same_leaf(src, dst, rail_by_endpoint):
    """Whether both NICs report the same LLDP chassis, so cross one switch.

    An endpoint with no LLDP neighbour is not same-leaf and not an anchor; it
    is still measured, and still placed in a tier by its latency alone.
    """
    src_rail = rail_by_endpoint.get(tuple(src))
    dst_rail = rail_by_endpoint.get(tuple(dst))
    return bool(src_rail) and src_rail == dst_rail


def schedule_rounds(pairs):
    """Group NIC pairs into rounds no endpoint appears in twice.

    One ``ib_write_lat`` process pair occupies both its NICs, and a NIC
    carrying two measurements at once would time neither honestly. A round is
    therefore a matching: first-fit assignment guarantees that property for
    any shape of input, including nodes with different NIC counts.

    The input order decides how close to optimal the packing gets. Callers
    that want the minimum number of rounds should hand pairs in the order
    :func:`ordered_pairs` produces; first-fit stays correct either way.

    Returns a list of rounds, each a list of pairs.
    """
    rounds = []
    busy = []
    for pair in pairs:
        src, dst = pair_key(pair['src'], pair['dst'])
        for index, taken in enumerate(busy):
            if src not in taken and dst not in taken:
                taken.add(src)
                taken.add(dst)
                rounds[index].append(pair)
                break
        else:
            rounds.append([pair])
            busy.append({src, dst})
    return rounds


def node_round_index(nodes):
    """Round-robin tournament: which round each node pair meets in.

    The circle method, so every round is a set of node pairs sharing no node.
    Node pairs from one round can therefore all run at once, which is what
    lets the NIC-level schedule below reach the minimum number of rounds.

    Returns ``{(left, right): round}`` with the pair ordered as sorted.
    """
    ordered = sorted(nodes)
    # An odd count gets a bye, which simply sits out whichever round it draws.
    circle = ordered + [None] if len(ordered) % 2 else list(ordered)
    size = len(circle)
    rounds = {}
    if size < 2:
        return rounds
    fixed, rotating = circle[0], circle[1:]
    for index in range(size - 1):
        turned = rotating[index:] + rotating[:index]
        meeting = [(fixed, turned[-1])] + [(turned[i], turned[size - 3 - i]) for i in range((size - 2) // 2)]
        for left, right in meeting:
            if left is not None and right is not None:
                rounds[tuple(sorted((left, right)))] = index
    return rounds


def _nic_ordinals(pairs):
    """Position of each NIC within its own node, from the pairs themselves."""
    by_node = {}
    for pair in pairs:
        for node, nic in (tuple(pair['src']), tuple(pair['dst'])):
            by_node.setdefault(node, set()).add(nic)
    return {node: {nic: index for index, nic in enumerate(sorted(nics))} for node, nics in by_node.items()}


def ordered_pairs(pairs):
    """Order pairs so first-fit scheduling packs them into the fewest rounds.

    Two interleavings. The outer one is the node round from
    :func:`node_round_index`, so pairs that can share a round sit together.
    The inner one is the offset between the two NICs' positions within their
    nodes, which is the Latin-square decomposition of a complete bipartite
    graph into perfect matchings: for one node pair, all the pairs at one
    offset use each NIC exactly once.

    On a uniform cluster that reaches the theoretical minimum of
    ``(nodes - 1) x nics`` rounds. On an asymmetric one it is simply a good
    order, and :func:`schedule_rounds` stays correct regardless.
    """
    pairs = list(pairs)
    if not pairs:
        return []
    ordinals = _nic_ordinals(pairs)
    nodes = set(ordinals)
    node_rounds = node_round_index(nodes)
    width = max((len(found) for found in ordinals.values()), default=1) or 1

    def sort_key(pair):
        src, dst = pair_key(pair['src'], pair['dst'])
        offset = (ordinals[dst[0]][dst[1]] - ordinals[src[0]][src[1]]) % width
        return (node_rounds.get((src[0], dst[0]), len(node_rounds)), offset, src, dst)

    return sorted(pairs, key=sort_key)


def _tier_threshold(baseline):
    return max(TIER_GAP_MIN_US, baseline * TIER_GAP_PCT_OF_BASELINE / 100.0)


def split_into_tiers(latencies, baseline):
    """Split sorted latencies wherever the gap is a switch step, not jitter.

    ``latencies`` is any iterable of floats; ``baseline`` scales the
    threshold. Returns a list of tiers, each a sorted list of values.
    """
    values = sorted(float(value) for value in latencies)
    if not values:
        return []
    threshold = _tier_threshold(baseline)
    tiers = [[values[0]]]
    for previous, current in zip(values, values[1:]):
        if current - previous >= threshold:
            tiers.append([current])
        else:
            tiers[-1].append(current)
    return tiers


def _tier_index_for(value, tiers):
    for index, tier in enumerate(tiers):
        if value <= tier[-1]:
            return index
    return len(tiers) - 1


def per_switch_estimate(tiers):
    """Average microseconds one switch adds, or None with fewer than 2 tiers.

    A tier step is two switch crossings, hence the halving. This is an average
    that includes the cable either side of the switch; it is not a pure switch
    latency and the report must not quote it as one.
    """
    if len(tiers) < 2:
        return UNKNOWN
    medians = [statistics.median(tier) for tier in tiers]
    steps = [later - earlier for earlier, later in zip(medians, medians[1:])]
    return statistics.fmean(steps) / SWITCHES_PER_TIER_STEP


def node_hops(pair_switches):
    """Collapse NIC-pair switch counts to one number per node pair.

    ``pair_switches`` maps ``((node, nic), (node, nic))`` to a switch count.
    The headline figure is the **minimum**, because proximity is about the
    best path two nodes have and that is what a scheduler acts on. The max and
    median come too, so a node pair whose rails disagree -- one miscabled NIC
    -- is visible rather than hidden behind the min.
    """
    collected = {}
    for (src, dst), switches in pair_switches.items():
        if switches is UNKNOWN or src[0] == dst[0]:
            continue
        collected.setdefault(tuple(sorted((src[0], dst[0]))), []).append(switches)
    return {
        nodes: {
            'switches': min(found),
            'max_switches': max(found),
            'median_switches': statistics.median(found),
            'nic_pairs': len(found),
        }
        for nodes, found in collected.items()
    }


def group_nodes(hops_by_node_pair, nodes=None):
    """Connected components of node pairs at the lowest observed hop count.

    On a single-pod rail-optimised fabric every node pair does have a one-hop
    same-rail path, so this correctly returns one group holding the whole
    cluster. It splits only when the fabric genuinely has pods.

    ``nodes`` adds nodes that were measured but reached nobody at the lowest
    hop count, so each still appears as its own group rather than vanishing.
    """
    known = set(nodes or ())
    for left, right in hops_by_node_pair:
        known.update((left, right))
    if not hops_by_node_pair:
        return [[node] for node in sorted(known)]

    lowest = min(entry['switches'] for entry in hops_by_node_pair.values())
    adjacent = {node: set() for node in known}
    for (left, right), entry in hops_by_node_pair.items():
        if entry['switches'] == lowest:
            adjacent[left].add(right)
            adjacent[right].add(left)

    groups = []
    seen = set()
    for node in sorted(known):
        if node in seen:
            continue
        component = []
        queue = deque([node])
        seen.add(node)
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbour in sorted(adjacent[current]):
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
        groups.append(sorted(component))
    # Largest first so the hostfile hint leads with the biggest block of
    # mutually close nodes, which is what a job wants filled first.
    return sorted(groups, key=lambda group: (-len(group), group[0]))


def hostfile_order(groups):
    """Flatten proximity groups into a hostfile ordering hint."""
    return [node for group in groups for node in group]


def infer(latency_by_pair, rail_by_endpoint, nodes=None):
    """Infer switch counts, node groups and the per-switch estimate.

    ``latency_by_pair`` maps ``((node, nic), (node, nic))`` -- as
    :func:`pair_key` returns -- to one latency in microseconds.
    ``rail_by_endpoint`` maps ``(node, nic)`` to the switch identity LLDP
    reported for it, as ``rails.rail_key`` returns.

    The result always carries ``reason`` explaining anything it could not
    answer, because a report that silently omits a switch count reads like a
    healthy cluster rather than an unanswered question.
    """
    result = {
        'baseline_us': UNKNOWN,
        'tier_threshold_us': UNKNOWN,
        'tiers': [],
        'per_switch_us': UNKNOWN,
        'switches_by_pair': {},
        'latency_by_pair': dict(latency_by_pair),
        'anchors': [],
        'anchor_anomalies': [],
        'slow_pairs': [],
        'node_hops': {},
        'groups': [],
        'hostfile_order': [],
        'reason': '',
    }
    if not latency_by_pair:
        result['reason'] = 'no NIC pair returned a latency, so no switch count could be estimated'
        result['groups'] = group_nodes({}, nodes)
        result['hostfile_order'] = hostfile_order(result['groups'])
        return result

    anchors = sorted(pair for pair in latency_by_pair if is_same_leaf(pair[0], pair[1], rail_by_endpoint))
    result['anchors'] = anchors
    if not anchors:
        # Distinct from "nothing measured": tiers are still findable, but
        # nothing ties the lowest one to one switch, so no switch count is
        # claimed. Guessing here would put a number a scheduler acts on behind
        # an assumption the data does not support.
        result['reason'] = (
            'no NIC pair shares an LLDP switch, so the one-switch baseline could not be '
            'established; tiers are reported relative to each other without switch counts'
        )
        baseline = statistics.median(latency_by_pair.values())
        result['tier_threshold_us'] = _tier_threshold(baseline)
        result['tiers'] = split_into_tiers(latency_by_pair.values(), baseline)
        result['groups'] = group_nodes({}, nodes)
        result['hostfile_order'] = hostfile_order(result['groups'])
        return result

    baseline = statistics.median(latency_by_pair[pair] for pair in anchors)
    tiers = split_into_tiers(latency_by_pair.values(), baseline)

    # An anchor above tier 0 crosses one switch by LLDP's account, whatever
    # its latency says, so it is a bad cable or a congested link -- not
    # evidence of another tier. Reporting it and re-anchoring on the rest
    # keeps one bad link from inventing a phantom tier for the whole cluster.
    anomalies = [pair for pair in anchors if _tier_index_for(latency_by_pair[pair], tiers) > 0]
    if anomalies and len(anomalies) < len(anchors):
        result['anchor_anomalies'] = anomalies
        anomalous = set(anomalies)
        healthy = [pair for pair in anchors if pair not in anomalous]
        baseline = statistics.median(latency_by_pair[pair] for pair in healthy)
        tiers = split_into_tiers((latency_by_pair[pair] for pair in latency_by_pair), baseline)
    elif anomalies:
        # Every LLDP-confirmed one-switch pair sits above the lowest tier, so
        # there is no healthy anchor left to re-anchor on. The tier structure
        # is still worth reporting, but the baseline it rests on is a set of
        # pairs we have reason to distrust, and a switch count derived from it
        # must not read as if it were calibrated.
        result['anchor_anomalies'] = anomalies
        result['reason'] = (
            'every LLDP-confirmed one-switch pair is slower than the fastest pairs measured, '
            'so the baseline may not reflect a healthy one-switch path; the switch counts below '
            'rest on it and should be treated as provisional'
        )

    result['baseline_us'] = baseline
    result['tier_threshold_us'] = _tier_threshold(baseline)
    result['tiers'] = tiers

    if len(tiers) > MAX_TIERS:
        result['reason'] = (
            f'latency split into {len(tiers)} tiers, more than the {MAX_TIERS} a Clos fabric '
            'produces, so the spread is noise rather than switch hops; no switch count is reported'
        )
        result['groups'] = group_nodes({}, nodes)
        result['hostfile_order'] = hostfile_order(result['groups'])
        return result

    switches_by_pair = {}
    slow = []
    tier_medians = [statistics.median(tier) for tier in tiers]
    margin = baseline * FLAG_ABOVE_PCT_OF_BASELINE / 100.0
    for pair, latency in latency_by_pair.items():
        index = _tier_index_for(latency, tiers)
        switches_by_pair[pair] = switches_for_tier(index)
        if latency > tier_medians[index] + margin:
            slow.append(pair)
    result['switches_by_pair'] = switches_by_pair
    result['slow_pairs'] = sorted(slow)
    result['per_switch_us'] = per_switch_estimate(tiers)
    result['node_hops'] = node_hops(switches_by_pair)
    result['groups'] = group_nodes(result['node_hops'], nodes)
    result['hostfile_order'] = hostfile_order(result['groups'])
    return result


def single_switch_result(nodes):
    """The answer for a cluster LLDP shows on one switch.

    Nothing is measured: every pair crosses that one switch by construction,
    so a latency run would spend the time to confirm what the wiring already
    says. The shape matches :func:`infer` so one reporter handles both.
    """
    ordered = sorted(nodes or ())
    hops = {
        tuple(sorted((left, right))): {
            'switches': 1,
            'max_switches': 1,
            'median_switches': 1,
            'nic_pairs': 0,
        }
        for index, left in enumerate(ordered)
        for right in ordered[index + 1 :]
    }
    groups = group_nodes(hops, ordered)
    return {
        'baseline_us': UNKNOWN,
        'tier_threshold_us': UNKNOWN,
        'tiers': [],
        'per_switch_us': UNKNOWN,
        'switches_by_pair': {},
        'latency_by_pair': {},
        'anchors': [],
        'anchor_anomalies': [],
        'slow_pairs': [],
        'node_hops': hops,
        'groups': groups,
        'hostfile_order': hostfile_order(groups),
        'reason': 'LLDP found one switch, so every node pair is 1 hop and no latency was measured',
    }


def describe_findings(result):
    """Render the inference's findings as reasons a reader can act on."""
    messages = []
    for src, dst in result.get('anchor_anomalies', []):
        messages.append(
            f'NIC pair {src[0]}:{src[1]} -> {dst[0]}:{dst[1]} shares a switch but is slower than '
            'the other one-switch pairs (cable or congestion), so it was left out of the baseline'
        )
    for src, dst in result.get('slow_pairs', []):
        switches = result.get('switches_by_pair', {}).get((src, dst))
        at = f' at {switches} switch(es)' if switches else ''
        messages.append(
            f'NIC pair {src[0]}:{src[1]} -> {dst[0]}:{dst[1]} is slower than the other pairs{at} '
            '(congested or a longer path)'
        )
    return messages


def to_topology_json(result, meta=None, node_failures=None):
    """Serialize the proximity result for ``topology.json``.

    ``node_failures`` names each node that went unmeasured and why, so a
    reader can tell a cluster that is close together from one most of which
    was never tested.
    """
    # Built once rather than per pair: the pairs list is O(nodes^2 x NICs^2),
    # and rebuilding the anchor set inside it made the serializer quadratic.
    anchors = set(result.get('anchors') or [])
    switches_by_pair = result.get('switches_by_pair') or {}
    return {
        'meta': dict(meta or {}),
        'reason': result.get('reason', ''),
        'baseline_us': result.get('baseline_us'),
        'tier_threshold_us': result.get('tier_threshold_us'),
        'per_switch_us': result.get('per_switch_us'),
        'per_switch_note': PER_SWITCH_NOTE,
        'tiers': [
            {
                'tier': index,
                'switches': switches_for_tier(index),
                'median_us': statistics.median(tier),
                'min_us': tier[0],
                'max_us': tier[-1],
                'pairs': len(tier),
            }
            for index, tier in enumerate(result.get('tiers') or [])
        ],
        'unvalidated': [
            {'node': node, 'reasons': list(reasons)} for node, reasons in sorted((node_failures or {}).items())
        ],
        'node_hops': [
            {'nodes': list(nodes), **entry} for nodes, entry in sorted((result.get('node_hops') or {}).items())
        ],
        'groups': [{'group': index, 'nodes': list(group)} for index, group in enumerate(result.get('groups') or [])],
        'hostfile_order': list(result.get('hostfile_order') or []),
        'pairs': [
            {
                'src_node': src[0],
                'src_nic': src[1],
                'dst_node': dst[0],
                'dst_nic': dst[1],
                'latency_us': latency,
                'switches': switches_by_pair.get((src, dst)),
                'same_leaf': (src, dst) in anchors,
            }
            for (src, dst), latency in sorted((result.get('latency_by_pair') or {}).items())
        ],
        'flagged': {
            'slow_pairs': [
                {'src_node': s[0], 'src_nic': s[1], 'dst_node': d[0], 'dst_nic': d[1]}
                for s, d in result.get('slow_pairs') or []
            ],
            'anchor_anomalies': [
                {'src_node': s[0], 'src_nic': s[1], 'dst_node': d[0], 'dst_nic': d[1]}
                for s, d in result.get('anchor_anomalies') or []
            ],
        },
    }
