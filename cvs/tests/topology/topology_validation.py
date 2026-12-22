"""Validate cluster GPU-to-backend-NIC topology."""

import json
import os
import tempfile

import pytest

from cvs.lib import globals
from cvs.lib.report.health_lifecycle import HealthLifecycle, timed_stage
from cvs.lib.utils_lib import *
from cvs.lib.topology import inventory as topo_inventory
from cvs.lib.topology import naming as topo_naming
from cvs.lib.topology import nic_matrix, nic_ports, nic_runner
from cvs.lib.topology import proximity as topo_proximity
from cvs.lib.topology import proximity_runner
from cvs.lib.topology import pairing as topo_pairing
from cvs.lib.topology import report as topo_report
from cvs.lib.topology import rails as topo_rails
from cvs.lib.topology import settings as topo_settings

log = globals.log


@pytest.fixture(scope='module')
def cluster_file(pytestconfig):
    return pytestconfig.getoption('cluster_file')


@pytest.fixture(scope='module')
def config_file(pytestconfig):
    return pytestconfig.getoption('config_file')


@pytest.fixture(scope='module')
def cluster_dict(cluster_file):
    with open(cluster_file, encoding='utf-8') as stream:
        return resolve_cluster_config_placeholders(json.load(stream))


@pytest.fixture(scope='module')
def config_dict(config_file, cluster_dict):
    with open(config_file, encoding='utf-8') as stream:
        full = json.load(stream)
    if 'topology_validation' not in full:
        raise ValueError('Configuration file must contain topology_validation section')
    section = resolve_test_config_placeholders(full['topology_validation'], cluster_dict)
    return topo_settings.load_topology_config(section)


@pytest.fixture(scope='module')
def env_overrides():
    return topo_settings.read_env_overrides()


@pytest.fixture(scope='module')
def lifecycle():
    return HealthLifecycle()


@pytest.fixture(scope='module')
def topology_state():
    return {}


@pytest.fixture(scope='module')
def topology_res_dict():
    """The topology profile binds this fixture as its results source."""
    return {}


@pytest.fixture(scope='module', autouse=True)
def _bind_topology_rundeck(topology_state, topology_res_dict, cluster_dict):
    yield
    try:
        topology_res_dict.clear()
        topology_res_dict.update(topo_report.build_topology_deck(topology_state, cluster_dict))
    except Exception as exc:
        log.warning('Could not capture topology Run Deck results: %s', exc)


@pytest.fixture(scope='module')
def topology_inventory(orch, config_dict, env_overrides, topology_state, lifecycle, cluster_dict):
    inventory = topo_inventory.collect_inventory(
        orch, config_dict, env_overrides, lifecycle, username=cluster_dict.get('username')
    )
    topology_state['inventory'] = inventory
    return inventory


@pytest.fixture(scope='module')
def topology_links(orch, topology_state, lifecycle):
    links = topo_rails.collect_links(orch, lifecycle)
    topology_state['links'] = links
    return links


def test_node_reachability(orch, topology_state, lifecycle):
    globals.error_list = []
    with timed_stage(lifecycle, 'node_reachability'):
        output = orch.all.exec(topo_naming.build_probe_cmd(), timeout=60)
        probed = {node: topo_naming.parse_probe_output(value) for node, value in output.items()}
        reachability = {node: reachable for node, (reachable, _name) in probed.items()}
        topology_state['reachability'] = reachability
        # Collected on the reachability probe rather than a round trip of its
        # own: every card that names a node reads this, and the deck is the
        # only place the address is not already the useful identifier.
        topology_state['hostnames'] = {node: name for node, (_ok, name) in probed.items() if name}
        failed = [node for node, reachable in reachability.items() if not reachable]
        removable = [node for node in failed if node in orch.all.reachable_hosts]
        if removable:
            orch.all.prune_nodes(removable)
        for node in failed:
            fail_test(f'Node {node} is unreachable; it is excluded from the remaining topology checks')
    update_test_result()


def test_gpu_nic_pairing(topology_inventory, env_overrides, topology_state, lifecycle):
    globals.error_list = []
    with timed_stage(lifecycle, 'gpu_nic_pairing'):
        pairing = topo_pairing.evaluate_pairing(
            topology_inventory, env_overrides.get('EXPECTED_GPUS'), env_overrides.get('EXPECTED_NICS')
        )
        topology_state['pairing'] = pairing
        if not pairing or all(record['status'] == 'na' for record in pairing.values()):
            reasons = [record['reason'] for record in pairing.values()]
            pytest.skip('No reachable node to evaluate GPU-NIC topology: ' + '; '.join(reasons))
        for node, record in pairing.items():
            if record['status'] == 'na':
                log.warning('Topology unavailable on %s: %s', node, record['reason'])
                continue
            for advisory in record['advisories']:
                log.warning('%s', advisory)
            for finding in record['findings']:
                fail_test(finding)
            if record['gpu_count'] is not None:
                log.info(
                    'Node %s: %s GPUs, %s NICs, ratio %s',
                    node,
                    record['gpu_count'],
                    record['nic_count'],
                    topo_pairing.format_ratio(record['gpus_per_nic']),
                )
    update_test_result()


def test_rail_validation(topology_inventory, topology_links, topology_state, lifecycle):
    globals.error_list = []
    with timed_stage(lifecycle, 'rail_validation'):
        topology_state['nic_ipv4'] = topo_inventory.build_nic_ipv4_map(
            topology_inventory, {node: link['ip_brief'] for node, link in topology_links.items()}
        )
        reason = topo_rails.skip_reason(topology_inventory, topology_links)
        if reason:
            topology_state['rails'] = topo_rails.skipped_result(topology_inventory, reason)
            pytest.skip(reason)
        rails = topo_rails.evaluate_rails(topology_inventory, topology_links)
        topology_state['rails'] = rails
        log.info('Rail mode %s: %s', rails['mode'], ', '.join(rail['label'] for rail in rails['rails']))
        for node, record in rails['nodes'].items():
            if record['status'] == 'na':
                log.warning('Rail validation skipped on %s: %s', node, record['reason'])
                continue
            for finding in record['findings']:
                if finding['severity'] == topo_rails.FAIL:
                    fail_test(finding['message'])
                else:
                    log.warning('%s', finding['message'])
    update_test_result()


# select_pairing_nics stamps this on every NIC the CVS_TOPO_NICS override
# left out, which is the override doing its job rather than a fault.
FILTER_REASON = 'not selected by CVS_TOPO_NICS'
EXCLUDED_NO_TB_INDEX = 'TransferBench does not number this device, so the run cannot address it'
EXCLUDED_NO_CLOSEST_GPU = 'no closest GPU is known for this device, so no transfer can be built for it'
EXCLUDED_NOT_PROBED = 'the NIC port probe did not report this device'


def _addressable_nics(orch, inventory):
    """NICs to measure, the ones left out, and the IB port the run addresses.

    Two sources answer two questions. ``test_gpu_nic_pairing``'s inventory
    decides which devices are backend NICs and how TransferBench addresses
    them -- its own NIC index, and the closest GPU that drives each one. It
    does not collect per-port link state, and TransferBench takes a single
    global ``IB_PORT_NUMBER`` for a whole run, so the ports are probed here
    and the one port every node can be measured on is chosen over them.

    Returns ``(by_node, excluded_by_node, failures, out_of_scope, ib_port)``.
    ``out_of_scope`` names nodes the CVS_TOPO_NICS override emptied, which is
    not a fault and must not read as one.
    """
    excluded, failures, candidates, out_of_scope = {}, {}, {}, set()
    for node, data in ((inventory or {}).get('nodes') or {}).items():
        if data.get('topology_error'):
            failures[node] = data['topology_error']
            continue
        for nic in data.get('excluded_nics') or []:
            excluded.setdefault(node, []).append({'nic': nic['name'], 'reason': nic['reason']})
        keep = []
        for nic in data.get('pairing_nics') or []:
            name = nic['name']
            if not nic.get('active'):
                excluded.setdefault(node, []).append({'nic': name, 'reason': nic_ports.EXCLUDED_LINK_DOWN})
            elif nic.get('index') is None:
                excluded.setdefault(node, []).append({'nic': name, 'reason': EXCLUDED_NO_TB_INDEX})
            elif not nic.get('closest_gpus'):
                excluded.setdefault(node, []).append({'nic': name, 'reason': EXCLUDED_NO_CLOSEST_GPU})
            else:
                keep.append(nic)
        if keep:
            candidates[node] = keep
        elif any(nic.get('reason') == FILTER_REASON for nic in data.get('excluded_nics') or []):
            out_of_scope.add(node)
        elif node not in excluded:
            failures[node] = 'TransferBench listed no backend NIC on this node'

    port_records, probe_failures = nic_ports.collect_nic_ports(orch)
    for node, reason in probe_failures.items():
        if node in candidates:
            failures.setdefault(node, reason)
    merged = {}
    for node, keep in candidates.items():
        by_name = {record['nic']: record for record in port_records.get(node, [])}
        rows = []
        for nic in keep:
            record = by_name.get(nic['name'])
            if record is None:
                excluded.setdefault(node, []).append({'nic': nic['name'], 'reason': EXCLUDED_NOT_PROBED})
                continue
            # The port record carries the link state; the TransferBench index
            # and its closest GPU are what the transfer file is written from.
            rows.append(dict(record, index=nic['index'], gpu=nic['closest_gpus'][0]))
        if rows:
            merged[node] = rows

    ib_port, by_node, off_port = nic_ports.select_common_port(merged)
    for node, items in off_port.items():
        excluded.setdefault(node, []).extend(items)
    return by_node, excluded, failures, out_of_scope, ib_port


def _switch_by_node(rails):
    """Map each node to the switch LLDP found it on, for reference-node choice.

    Quick coverage measures from two reference nodes, and nodes on different
    switches are preferred so the run still crosses the fabric. A node whose
    neighbour could not be read is simply absent, which leaves it eligible.
    """
    switches = {}
    for node, record in ((rails or {}).get('nodes') or {}).items():
        for wire in (record.get('wiring') or {}).values():
            if wire.get('rail'):
                switches[node] = wire['rail']
                break
    return switches


def test_nic_bandwidth(orch, topology_inventory, topology_state, config_dict, cluster_dict, env_overrides, lifecycle):
    """Measure cross-node NIC bandwidth and flag pairs below the cluster median."""
    globals.error_list = []
    with timed_stage(lifecycle, 'nic_bandwidth'):
        if len(orch.all.reachable_hosts) < 2:
            pytest.skip('cross-node NIC bandwidth needs at least 2 nodes')

        # config_dict is already the topology_validation section, validated
        # and merged with defaults by the fixture. Looking the section up
        # inside it again finds nothing and silently runs on defaults.
        settings = nic_runner.run_settings(config_dict, cluster_dict, env_overrides, inventory=topology_inventory)
        by_node, excluded_by_node, discovery_failures, out_of_scope, ib_port = _addressable_nics(
            orch, topology_inventory
        )

        # Every reason a node went unvalidated is collected here rather than
        # only raised, so the deck and topology.json carry the same verdict
        # pytest does.
        node_failures = {}

        def record_failure(node, message):
            node_failures.setdefault(node, []).append(message)
            fail_test(f'{node} {message}')

        # A node CVS could not discover was never validated. Reporting the
        # cluster as healthy because the remaining nodes measured well would
        # answer a question the user did not ask.
        for node, reason in sorted(discovery_failures.items()):
            record_failure(node, f'was not validated: {reason}')

        # A node that reported NICs but none CVS can address is a hardware or
        # configuration fault, not a reason the suite does not apply: every
        # backend link down cluster-wide must read as FAIL, never as SKIP.
        # A node the override left out is the exception: no edit to that node
        # could clear it, and quoting its own NIC reasons back would point at
        # a setting doing its job.
        for node in sorted(set(excluded_by_node) - set(by_node) - set(discovery_failures) - out_of_scope):
            reasons = sorted({nic['reason'] for nic in excluded_by_node[node] if nic.get('reason')})
            record_failure(node, f'has no addressable backend NIC: {"; ".join(reasons) or "every NIC was excluded"}')

        # An override that matches nothing anywhere is a mistake in the run
        # rather than a narrower one, and measuring nothing would hide it.
        if out_of_scope and not by_node:
            fail_test(f'CVS_TOPO_NICS matched no usable NIC on any node (left out {len(out_of_scope)} node(s))')

        matrix, pairs, problems, flags = {}, [], [], {}
        # Bound before the run so the finally below can read it whatever happens:
        # run_matrix can raise, and the records are most worth publishing then.
        measured = set()
        attempted = len(by_node) >= 2
        try:
            if attempted:
                matrix, pairs, problems = nic_runner.run_matrix(
                    orch,
                    by_node,
                    settings,
                    switch_by_node=_switch_by_node(topology_state.get('rails')),
                    ib_port=ib_port,
                )
                for problem in problems:
                    log.warning('reduced coverage: %s', problem)

                # A node can drop out between discovery and the run. Measuring
                # the survivors and reporting PASS would certify a cluster a
                # node of which was never tested, so anything that produced no
                # measurement is named here -- before the empty-matrix check,
                # so a run that measured nothing still says which nodes went
                # untested rather than only that it failed.
                measured = {src[0] for src in matrix} | {dst[0] for row in matrix.values() for dst in row}
                detail = '; '.join(problems) if problems else 'it contributed no measurable NIC pair'
                for node in sorted(set(by_node) - measured):
                    record_failure(node, f'was not measured: {detail}')

                flags = nic_matrix.flag_outliers(matrix, settings['flag_below_pct_of_median']) if matrix else {}
                if matrix:
                    log.info(
                        'Measured %d cross-node NIC pair(s); median %.2f GB/s, flagging below %.2f GB/s '
                        '(traffic class %s, IB port %s)',
                        len(pairs),
                        flags['median'],
                        flags['threshold'],
                        settings['traffic_class'],
                        ib_port,
                    )
        finally:
            # Published on every exit, not just the normal one: the deck and
            # topology.json are the only record of which nodes went untested,
            # and a run that fell over is exactly when that record matters.
            # Anything raised here would replace the error that caused it.
            try:
                # Only where a measurement was actually started. Too few
                # nodes to pair is not an incomplete measurement, and saying
                # so would fail a node the run never had anything to ask of.
                if attempted:
                    for node in sorted(set(by_node) - set(node_failures) - measured):
                        node_failures.setdefault(node, ['the measurement did not complete'])
                topology_state['nic_bandwidth'] = {
                    'matrix': matrix,
                    'flags': flags,
                    'excluded_by_node': excluded_by_node,
                    'node_failures': node_failures,
                    'out_of_scope': out_of_scope,
                }
                topology_state['nic_bandwidth_json'] = nic_matrix.to_topology_json(
                    matrix,
                    flags,
                    node_failures=node_failures,
                    out_of_scope=out_of_scope,
                    meta={
                        'coverage': settings['coverage'],
                        'traffic_class': settings['traffic_class'],
                        'message_size': settings['message_size'],
                        'queue_pairs': settings['queue_pairs'],
                        'ib_port': ib_port,
                        'flag_below_pct_of_median': settings['flag_below_pct_of_median'],
                        # Counted from the matrix, not from the plan: run_matrix
                        # returns the pairs it planned even when staging failed
                        # before any ran, and a file saying 128 pairs measured
                        # beside an empty matrix contradicts itself.
                        'pairs_measured': sum(len(row) for row in matrix.values()),
                        'pairs_planned': len(pairs),
                    },
                )
            except Exception as exc:
                log.warning('the NIC bandwidth results could not be recorded: %s', exc)

        if len(by_node) < 2:
            if node_failures:
                update_test_result()
                return
            pytest.skip(f'cross-node NIC bandwidth needs backend NICs on at least 2 nodes, found {len(by_node)}')

        if not matrix:
            # problems carries why -- staging, or no host left to rank -- and
            # is otherwise only logged, so it is put in front of the reader.
            if problems:
                detail = '; '.join(problems)
            elif pairs:
                detail = f'{len(pairs)} pair(s) were planned but none returned a result'
            else:
                detail = 'no cross-node NIC pair could be planned'
            fail_test(f'no bandwidth was measured: {detail}')
            update_test_result()
            return

        for message in nic_matrix.describe_flags(flags):
            fail_test(message)
    update_test_result()


def _rail_by_endpoint(rails):
    """Map each (node, NIC) to the switch LLDP found it on.

    This is the calibration the whole estimate rests on: a pair whose two NICs
    report the same chassis is plugged into one switch, so it crosses exactly
    one and needs no inferring.
    """
    endpoints = {}
    for node, record in ((rails or {}).get('nodes') or {}).items():
        for nic, wire in (record.get('wiring') or {}).items():
            if wire.get('rail'):
                endpoints[(node, nic)] = wire['rail']
    return endpoints


def _ipv4_by_endpoint(nic_ipv4):
    """Map each (node, NIC) to its IPv4 address, skipping NICs without one.

    Used for traceroute, which has to leave by the NIC being measured. It is
    deliberately not used as perftest's rendezvous address -- see
    :func:`_rendezvous_by_node`.
    """
    return {
        (node, nic): entry['ipv4']
        for node, by_nic in (nic_ipv4 or {}).items()
        for nic, entry in by_nic.items()
        if entry.get('ipv4')
    }


def _rendezvous_by_node(orch):
    """An address of each node that its peers can open a TCP socket to.

    ``ib_write_lat`` swaps queue-pair details over an ordinary TCP connection
    before any RDMA starts, so the client needs an address of the server that
    actually routes. The backend NIC's own address is the wrong choice: on a
    routed fabric those are point-to-point /31 links towards the switch and
    carry no host-to-host IP traffic, so the handshake never completes and
    every pair times out. Measured on 10E, where the NIC addresses are
    10.2.2.0/31 and 10.4.1.0/31 and do not reach each other.

    The address CVS already uses to reach the node does route, by definition
    -- it is how the orchestrator got there. Which link is measured is fixed
    by ``-d`` and ``-x``, so this changes the rendezvous and not the result.
    """
    return {node: node for node in orch.all.reachable_hosts}


def _proximity_pairs(by_node, rail_by_endpoint, coverage, switch_by_node):
    """Cross-node NIC pairs to measure, deduplicated and sampled if quick.

    The ordered pairs PR3 builds for bandwidth are halved here: ib_write_lat
    reports one number for a pair, so measuring both directions would spend
    twice the time for the same value.

    Quick coverage also samples. Its two reference nodes are the only sources,
    so every pair competes for their NICs and the run serializes on them: a
    256-node cluster would need thousands of rounds. Sampling keeps every
    same-leaf pair, because those are the baseline, and takes as many
    cross-leaf pairs again so the tiers above it still have members.
    """
    inventory = {
        node: [{'nic': nic['nic'], 'index': nic.get('index'), 'gpu': nic.get('gpu')} for nic in nics]
        for node, nics in by_node.items()
    }
    ordered = nic_matrix.build_pairs(inventory, coverage=coverage, switch_by_node=switch_by_node)
    seen = {}
    for pair in ordered:
        src = (pair['src_node'], pair['src_nic'])
        dst = (pair['dst_node'], pair['dst_nic'])
        seen.setdefault(topo_proximity.pair_key(src, dst), {'src': src, 'dst': dst})
    pairs = list(seen.values())
    effective = nic_matrix.resolve_coverage(coverage, len(by_node))[0]
    if effective != nic_matrix.COVERAGE_QUICK:
        return pairs
    return _sample_pairs(pairs, rail_by_endpoint)


def _sample_pairs(pairs, rail_by_endpoint):
    """Keep every same-leaf pair and an equal number of cross-leaf ones."""
    by_nodes = {}
    for pair in pairs:
        by_nodes.setdefault(tuple(sorted((pair['src'][0], pair['dst'][0]))), []).append(pair)
    kept = []
    for members in by_nodes.values():
        anchors = [p for p in members if topo_proximity.is_same_leaf(p['src'], p['dst'], rail_by_endpoint)]
        others = [p for p in members if p not in anchors]
        kept.extend(anchors)
        kept.extend(others[: max(len(anchors), 1)])
    return kept


def _measure_proximity(
    orch, usable, rails, rail_by_endpoint, binary_by_node, config_dict, cluster_dict, env_overrides, topology_state
):
    """Resolve GID indices, measure every pair, and collect optional traces.

    Returns ``(latency_by_pair, problems)``. Everything here is the part of
    the stage that talks to the cluster; the caller keeps the verdict.
    """
    devices = {nic['nic'] for nics in usable.values() for nic in nics}
    gid_by_node, gid_errors = topo_inventory.infer_gid_indices(
        proximity_runner.collect_gid_tables(orch, devices),
        {node: [nic['nic'] for nic in nics] for node, nics in usable.items()},
        env_overrides.get('GID_INDEX'),
    )
    for node, errors in sorted(gid_errors.items()):
        for error in errors:
            log.warning('%s', error)

    pairs = _proximity_pairs(usable, rail_by_endpoint, config_dict['coverage'], _switch_by_node(rails))
    tclass = nic_matrix.resolve_traffic_class(config_dict['traffic_class'], cluster_dict.get('env_vars'))
    latencies, problems = proximity_runner.run_latency(
        orch,
        pairs,
        binary_by_node,
        gid_by_node,
        _rendezvous_by_node(orch),
        traffic_class=tclass,
        tclass_supported=proximity_runner.probe_tclass_support(orch, binary_by_node),
        base_port=env_overrides.get('LAT_PORT'),
    )
    for problem in problems:
        log.warning('reduced coverage: %s', problem)

    if config_dict['traceroute']:
        traced, dropped = proximity_runner.select_traceroute_pairs(pairs)
        if dropped:
            log.warning(
                'traceroute covers %d of %d node pairs; the rest were left out to bound the run',
                len(traced),
                len(traced) + dropped,
            )
        topology_state['proximity_traceroutes'] = proximity_runner.collect_traceroutes(
            orch, traced, _ipv4_by_endpoint(topology_state.get('nic_ipv4'))
        )
    return latencies, problems


def _publish_proximity(topology_state, result, nodes, node_failures, skipped_by_node, config_dict):
    """Record the proximity result, whatever brought the stage to an end.

    Called from a ``finally``, so it never raises: the deck and
    ``topology.json`` are the only record of which nodes went untested, and a
    run that skipped or fell over is exactly when that record matters. A
    stage that ended before inferring anything still publishes, naming the
    nodes it never reached.
    """
    try:
        if result is None:
            result = topo_proximity.infer({}, {}, nodes=nodes)
        topology_state['proximity'] = {
            'result': result,
            'node_failures': node_failures,
            'skipped_by_node': skipped_by_node,
        }
        topology_state['proximity_json'] = topo_proximity.to_topology_json(
            result,
            node_failures=node_failures,
            meta={
                'coverage': config_dict['coverage'],
                'traceroute': config_dict['traceroute'],
                'message_bytes': proximity_runner.MESSAGE_BYTES,
                'iterations': proximity_runner.ITERATIONS,
                'signal': proximity_runner.SIGNAL_COLUMN,
                'skipped': {node: why for node, why in sorted(skipped_by_node.items())},
            },
        )
    except Exception as exc:
        # exc_info, because this catch is broad enough to swallow a
        # programming error and the warning alone would not locate it.
        log.warning('the proximity results could not be recorded (%s): %s', type(exc).__name__, exc, exc_info=True)


def test_proximity(orch, topology_state, config_dict, cluster_dict, env_overrides, lifecycle):
    """Estimate how many switches separate node pairs, and group close nodes."""
    globals.error_list = []
    with timed_stage(lifecycle, 'proximity'):
        rails = topology_state.get('rails') or {}
        nodes = sorted(orch.all.reachable_hosts)
        node_failures = {}
        skipped_by_node = {}
        result = None

        def record_failure(node, message):
            node_failures.setdefault(node, []).append(message)
            fail_test(f'{node} {message}')

        try:
            if not rails:
                result = topo_proximity.infer({}, {}, nodes=nodes)
                pytest.skip('test_rail_validation did not run, so no LLDP switch map is available')
            if rails['mode'] != 'multi_switch':
                # Scoped to the nodes LLDP actually wired: claiming 1 hop for
                # a node whose neighbours were never read would state a fact
                # nothing established.
                wired = sorted(node for node, record in rails['nodes'].items() if record.get('wiring'))
                if wired:
                    # One switch means every pair is 1 hop by construction, so
                    # a latency run would spend the time to confirm the wiring.
                    result = topo_proximity.single_switch_result(wired)
                    reason = 'LLDP found one switch, so every node pair is 1 hop and no latency was measured'
                else:
                    # Nothing was read, which is not the same as reading it and
                    # finding one switch. Saying "LLDP found no switch, so every
                    # node pair is 1 hop" would state a hop count nothing
                    # established -- seen on 10E, where lldpd is running but its
                    # socket is not readable, so rail validation failed outright.
                    result = topo_proximity.infer({}, {}, nodes=nodes)
                    reason = (
                        'no LLDP neighbour could be read on any node, so there is no switch map to '
                        'infer hop counts from; see test_rail_validation'
                    )
                for node in sorted(set(nodes) - set(wired)):
                    skipped_by_node[node] = 'no LLDP neighbour was read for this node'
                pytest.skip(reason)

            by_node, excluded_by_node, discovery_failures, out_of_scope, _port = _addressable_nics(
                orch, topology_state.get('inventory')
            )
            # A node CVS could not discover was never validated. Reporting it
            # as not-applicable and passing on the strength of the other
            # nodes would certify a cluster part of which was never tested --
            # the same rule test_nic_bandwidth applies to the same inputs.
            for node, why in sorted(discovery_failures.items()):
                record_failure(node, f'was not validated: {why}')
            # The one benign category: no edit to that node could clear it,
            # and the override is doing what it was set to do.
            for node in sorted(out_of_scope):
                skipped_by_node[node] = 'not in scope: no NIC matches CVS_TOPO_NICS'
            if len(by_node) < 2:
                result = topo_proximity.infer({}, {}, nodes=nodes)
                if node_failures:
                    update_test_result()
                    return
                pytest.skip(f'proximity needs addressable backend NICs on at least 2 nodes, found {len(by_node)}')

            binary_by_node, binary_failures = proximity_runner.discover_binary(
                orch, username=cluster_dict.get('username')
            )
            usable = {node: nics for node, nics in by_node.items() if node in binary_by_node}
            if len(usable) < 2:
                # Missing everywhere is an unmet prerequisite, like lldpd for
                # rail validation, so the stage skips rather than failing a
                # cluster for a tool CVS does not install.
                result = topo_proximity.infer({}, {}, nodes=nodes)
                for node, why in sorted(binary_failures.items()):
                    if node in by_node:
                        skipped_by_node[node] = why
                if node_failures:
                    update_test_result()
                    return
                pytest.skip(f'{proximity_runner.BINARY} is available on fewer than 2 nodes; install perftest')
            # Missing on only some nodes is different: the rest are about to
            # be measured, and passing while one node sits out would report a
            # cluster nobody checked all of.
            for node, why in sorted(binary_failures.items()):
                if node in by_node:
                    record_failure(node, why)

            rail_by_endpoint = _rail_by_endpoint(rails)
            latencies, problems = _measure_proximity(
                orch,
                usable,
                rails,
                rail_by_endpoint,
                binary_by_node,
                config_dict,
                cluster_dict,
                env_overrides,
                topology_state,
            )
            result = topo_proximity.infer(latencies, rail_by_endpoint, nodes=sorted(usable))
            measured = {node for pair in (result['node_hops'] or {}) for node in pair}
            detail = '; '.join(problems) if problems else 'it contributed no measurable NIC pair'
            for node in sorted(set(usable) - measured):
                node_failures.setdefault(node, []).append(f'was not measured: {detail}')
                fail_test(f'{node} was not measured: {detail}')
            if not latencies:
                fail_test(f'no latency was measured: {detail}')
            for message in topo_proximity.describe_findings(result):
                fail_test(message)
            for node in proximity_runner.survivors(orch):
                fail_test(f'{node}: an {proximity_runner.BINARY} process outlived the run')
        finally:
            # Published on every exit, including the skips above: the deck and
            # topology.json are the only record of which nodes went untested,
            # and a run that stopped early is when that record matters most.
            _publish_proximity(topology_state, result, nodes, node_failures, skipped_by_node, config_dict)
    update_test_result()


def test_generate_topology_report(request, config_dict, env_overrides, topology_state, lifecycle):
    with timed_stage(lifecycle, 'report'):
        settings = topo_settings.resolve_settings(config_dict, env_overrides, topology_state.get('inventory'))
        topology_state['settings'] = settings
        log.info('Resolved settings')
        for row in settings.rows():
            log.info('%-28s %-40s %-8s %s', row['name'], row['value'], row['source'], row['override'])
        doc = topo_report.build_topology_json(
            settings,
            topology_state.get('inventory'),
            topology_state.get('pairing'),
            topology_state.get('reachability'),
            rails=topology_state.get('rails'),
            nic_ipv4=topology_state.get('nic_ipv4'),
            links=topology_state.get('links'),
            nic_bandwidth=topology_state.get('nic_bandwidth_json'),
            proximity=topology_state.get('proximity_json'),
            traceroutes=topology_state.get('proximity_traceroutes'),
        )
        path = os.path.join(tempfile.mkdtemp(prefix='cvs_topology_'), 'topology.json')
        topo_report.write_topology_json(doc, path)
        manager = getattr(request.config, '_html_report_manager', None)
        if manager is not None:
            try:
                manager.add_html_to_report(path, link_name='topology.json', request=request, dest_name='topology.json')
            except Exception as exc:
                log.warning('Could not attach topology.json: %s', exc)
