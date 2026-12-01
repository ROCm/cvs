'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import re
from collections import namedtuple

import pytest

from cvs.lib import globals, rocm_plib
from cvs.lib.topology import nic_inventory, nic_matrix, nic_reporting, nic_runner
from cvs.lib.transferbench import nic_table
from cvs.lib.utils_lib import fail_test, update_test_result
from cvs.lib.verify_lib import DmesgWindow
from cvs.tests.topology.conftest import launch_containers, teardown_containers

log = globals.log

TOPOLOGY_JSON = 'topology.json'

# Named rather than a widening tuple: the caller needs six different answers
# about discovery and a positional unpack had stopped being readable.
Inventory = namedtuple('Inventory', 'nics excluded failures ib_port probed out_of_scope filter_kept_nothing')


def test_launch_containers(orch, lifecycle):
    launch_containers(orch, lifecycle)


def _gpu_bdfs_by_node(orch):
    """GPU PCI addresses per node, in card order.

    Only the GPU addresses are needed, to decide which NICs share a PCI domain
    with a GPU. The full GPU-to-NIC mapping would also run lshw under sudo,
    which the shipped ``use_sudo: false`` config does not assume is available.
    """
    bus_dict = rocm_plib.get_gpu_pcie_bus_dict(orch, use_sudo=False)
    gpu_bdfs = {}
    for node, cards in (bus_dict or {}).items():
        ordered = sorted(cards, key=lambda card: int(''.join(ch for ch in card if ch.isdigit()) or 0))
        gpu_bdfs[node] = [cards[card].get('PCI Bus') for card in ordered if cards[card].get('PCI Bus')]
    return gpu_bdfs


def _collect_inventory(orch, settings):
    """Backend NICs per node, plus the NICs left out and why.

    Two different questions, answered by two different sources: PCI affinity
    decides which NICs are backend NICs, and TransferBench's own table decides
    how to address them in the transfer file.
    """
    nics_by_node, probe_failures = nic_inventory.collect_nic_inventory(orch)
    gpu_bdfs = _gpu_bdfs_by_node(orch)

    # A node that reported NICs but no GPU addresses was not discovered, it
    # merely answered: every NIC would be excluded as having no local GPU,
    # which reads like a cabling verdict rather than a failed GPU probe.
    gpu_failures = {
        node: 'no GPU PCI addresses were discovered, so NIC affinity cannot be decided'
        for node in nics_by_node
        if not gpu_bdfs.get(node)
    }

    selected_by_node = {}
    excluded_by_node = {}
    for node, nics in nics_by_node.items():
        selected, excluded = nic_inventory.select_backend_nics(nics, gpu_bdfs.get(node, []))
        if selected:
            selected_by_node[node] = selected
        excluded_by_node[node] = excluded

    # The filter narrows the candidates before the port is chosen, so the port
    # is picked over the NICs the run will measure rather than over devices the
    # filter has already ruled out.
    had_candidates = set(selected_by_node)
    selected_by_node, filtered_out = nic_inventory.apply_nic_filter(selected_by_node, settings.get('nic_filter'))
    for node, items in filtered_out.items():
        excluded_by_node.setdefault(node, []).extend(items)
    # Recorded here, where both sides of the filter are in hand. Inferring it
    # downstream from the reasons a node accumulated does not work: a node
    # also carries a reason for its management NIC, so no node on real
    # hardware has the filter as its only reason.
    out_of_scope = had_candidates - set(selected_by_node)
    # Decided here too, for the same reason: downstream, "no node ended up
    # addressable" is not the same question. Nodes the filter kept can still
    # lose every NIC later -- to the port choice or to TransferBench's table --
    # and telling the user their filter matched nothing would send them to
    # edit a filter that worked.
    filter_kept_nothing = bool(had_candidates) and had_candidates == out_of_scope

    # One global IB_PORT_NUMBER serves the whole run, so the port is settled
    # before the table is queried and the same value is used to measure.
    ib_port, selected_by_node, off_port = nic_inventory.select_common_port(selected_by_node)
    for node, items in off_port.items():
        excluded_by_node.setdefault(node, []).extend(items)

    table_env = dict(settings.get('transferbench_env') or {})
    table_env['IB_PORT_NUMBER'] = str(ib_port)
    table_by_node, gpu_table_by_node, table_failures = nic_table.query_nic_table(
        orch,
        settings['tb_binary'],
        nic_filter=settings.get('nic_filter'),
        extra_env=table_env,
        use_sudo=settings['use_sudo'],
    )
    inventory, unaddressable = nic_inventory.annotate_transferbench_indices(
        selected_by_node, table_by_node, gpu_table_by_node, gpu_bdfs
    )
    for node, items in unaddressable.items():
        excluded_by_node.setdefault(node, []).extend(items)

    for node in sorted(set(selected_by_node) | set(excluded_by_node)):
        log.info(
            '%s: %d backend NIC(s) addressable, %d excluded',
            node,
            len(inventory.get(node, [])),
            len(excluded_by_node.get(node, [])),
        )
    # A node can fail discovery more than one way, and the causes call for
    # different follow-up; keeping only the last would hide the others.
    by_node = {}
    for node, reason in sorted(gpu_failures.items()):
        by_node.setdefault(node, []).append(reason)
    for node, reason in sorted(probe_failures.items()):
        by_node.setdefault(node, []).append(reason)
    for node, reason in sorted(table_failures.items()):
        if node in out_of_scope:
            # The table is queried under the same filter, so a node the
            # filter emptied is expected to list nothing. Recording that as a
            # discovery failure would fail the very nodes the filter is there
            # to leave out, and it is recorded before the exemption below can
            # reach them.
            log.info('%s: no NIC table under nic_filter, as expected for a node it excludes', node)
            continue
        by_node.setdefault(node, []).append(f'TransferBench could not report its NIC table ({reason})')
    discovery_failures = {node: '; '.join(reasons) for node, reasons in sorted(by_node.items())}
    for node, reason in discovery_failures.items():
        log.warning('%s: %s', node, reason)
    return Inventory(
        inventory,
        excluded_by_node,
        discovery_failures,
        ib_port,
        set(nics_by_node),
        out_of_scope,
        filter_kept_nothing,
    )


class _HostSubsetHandle:
    """Adapts the orchestrator to the handle interface DmesgWindow expects.

    ``exec_on_host`` runs on the cluster host OS under either backend, which
    is what a kernel log needs: a GPU reset or a NIC/PCIe error is a host
    event, and a container's view of dmesg is not where it is recorded. It
    also takes a host subset, which the bare parallel handle does not.

    It also watches the collection go past. The scanner returns only the
    lines it matched, and the collector keeps no per-host status, so a read
    that was cut short is indistinguishable from a clean log by the time the
    caller sees the result. Every host whose collection came back empty or
    unreachable is remembered in ``incomplete``, which is the only place that
    fact exists.
    """

    def __init__(self, orch, hosts):
        self.orch = orch
        self.hosts = list(hosts)
        self.incomplete = {}

    def exec(self, cmd, **kwargs):
        out_dict = self.orch.exec_on_host(cmd, hosts=self.hosts, **kwargs)
        if 'dmesg' in cmd and '--time-format' in cmd:
            self._note_incomplete(out_dict)
        return out_dict

    def _note_incomplete(self, out_dict):
        for host in self.hosts:
            text = str((out_dict or {}).get(host) or '')
            if UNREACHABLE_ABORT in text:
                self.incomplete[host] = KERNEL_LOG_HOST_GONE
            elif TIMEOUT_ABORT in text:
                self.incomplete[host] = KERNEL_LOG_TIMED_OUT
            elif not DMESG_LINE_RE.search(text):
                # Asked positively, because "not empty" is not evidence the
                # log was read: the parallel layer folds stderr into the same
                # string, so a sudo refusal or a dmesg error arrives as
                # ordinary-looking text carrying no abort marker. Only a
                # timestamped kernel line proves the read happened.
                self.incomplete[host] = f'the kernel log was not read ({_first_line(text) or "no output"})'


DMESG_PROBE_MARKER = 'CVSDMESGPROBE'
# Both commands the window runs, not a stand-in: a sudoers rule can permit
# `sudo -n true` and still deny these, and the collector pipes dmesg into
# grep and keeps the pipeline's status, so a denial arrives as output that
# scans clean. The window also writes a marker to /dev/kmsg at open and
# close, so a rule scoped to dmesg alone would pass a dmesg-only probe and
# then error on every marker write.
#
# Probed with `-n` while the collector uses plain `sudo`; that is the strict
# direction, so a host that passes here cannot fail there for want of a
# password. The marker goes to /dev/null rather than /dev/kmsg: this only
# asks whether the command is permitted, and the window writes the real
# markers moments later.
DMESG_PROBE_CMD = (
    f'sudo -n dmesg --time-format iso -x >/dev/null 2>&1; _d=$?; '
    f'echo {DMESG_PROBE_MARKER} | sudo -n tee /dev/null >/dev/null 2>&1; _t=$?; '
    f'echo {DMESG_PROBE_MARKER}=$((_d | _t))'
)

UNREACHABLE_ABORT = 'ABORT: Host Unreachable Error'
# A timed-out read keeps whatever it had already received and appends this,
# so the output is neither empty nor marked unreachable -- it just stops
# part-way through the log.
TIMEOUT_ABORT = 'ABORT: Timeout Error in Host'

KERNEL_LOG_NEEDS_SUDO = 'reading the kernel log needs passwordless sudo'
KERNEL_LOG_HOST_GONE = 'the host stopped answering while its kernel log was being read'
KERNEL_LOG_TIMED_OUT = 'reading the kernel log timed out, so only part of it was scanned'

# The timestamp node-scraper parses these logs by, matched wherever it falls
# on the line: `-x` prints the decoded facility and level first, so the real
# shape is `kern  :info  : 2026-10-15T06:24:34,073039+00:00 ...` and an
# anchored pattern matches no genuine output at all. One of these is proof
# the read produced a kernel log rather than a diagnostic about why it could
# not.
DMESG_LINE_RE = re.compile(r'\d{4}-\d+-\d+T\d+:\d+:\d+,\d+[+-]\d+:\d+')


def _first_line(text, limit=120):
    """The first non-blank line, for quoting a failure back to the user."""
    for line in str(text or '').splitlines():
        if line.strip():
            return line.strip()[:limit]
    return ''


def _dmesg_probe(orch, hosts):
    """Classify ``hosts`` by whether the kernel log can be collected there.

    Returns ``(readable, denied, unreachable)``. A host that has gone away is
    kept apart from one that refused: telling the user to grant sudo on a node
    that is no longer answering sends them after the wrong fault, and that is
    the likeliest case for the probe run after the measurement.
    """
    if not hosts:
        return [], [], []
    out_dict = orch.exec_on_host(DMESG_PROBE_CMD, hosts=list(hosts), timeout=60, print_console=False) or {}
    readable, denied, unreachable = [], [], []
    for host in hosts:
        output = str(out_dict.get(host) or '')
        # Matched on its own line: a login banner or a sudo lecture can print
        # ahead of the command's own output.
        statuses = [line.strip() for line in output.splitlines() if line.strip().startswith(f'{DMESG_PROBE_MARKER}=')]
        if f'{DMESG_PROBE_MARKER}=0' in statuses:
            readable.append(host)
        elif statuses:
            # The command ran and dmesg refused it.
            denied.append(host)
        else:
            # The probe always echoes its status, so no status line at all
            # means it never finished -- an unreachable host, a reset
            # connection, or a timeout. None of those is a sudo problem.
            unreachable.append(host)
    return sorted(readable), sorted(denied), sorted(unreachable)


def _dmesg_window(orch, hosts):
    """Kernel-log window for the measurement, plus the hosts it cannot cover.

    Returns ``(window_or_None, readable_hosts, unscanned_by_host)``, the last
    mapping each uncovered host to why it could not be covered. Reading the
    log needs passwordless sudo for dmesg, which the shipped ``use_sudo:
    false`` config does not assume. One node without it must not disable the
    scan everywhere, so the readable hosts are scanned on their own and the
    rest are returned for the caller to report as lacking kernel-error
    validation.

    ``hosts`` is the set taking part in the measurement, not every reachable
    host: a node that already failed discovery has its own verdict, and
    failing it a second time for an unread kernel log would report one fault
    as two.
    """
    candidates = sorted(hosts)
    readable, denied, unreachable = _dmesg_probe(orch, candidates)
    unscanned = {host: KERNEL_LOG_NEEDS_SUDO for host in denied}
    unscanned.update({host: KERNEL_LOG_HOST_GONE for host in unreachable})
    if not readable:
        return None, [], unscanned
    return DmesgWindow(_HostSubsetHandle(orch, readable), 'nic_bandwidth', False), readable, unscanned


def _write_topology_json(document):
    """Write topology.json beside the run's other artefacts."""
    from cvs.core.run_layout import RunLayout

    path = RunLayout.get().run_dir / TOPOLOGY_JSON
    with open(path, 'w') as fp:
        json.dump(document, fp, indent=2, sort_keys=True)
    log.info('Wrote %s', path)
    return str(path)


def _record_deck(cvs_results_dict, cluster_dict, matrix, flags, excluded_by_node, node_failures, out_of_scope):
    """Write the Run Deck group: the run's verdict, one record per node.

    This is the output that must exist whatever else happens. A run that
    measured nothing still has the thing the user needs -- which nodes went
    untested and why -- and dropping it on the way out would leave only a
    pytest message. ``node_failures`` maps a node to the reasons it failed,
    so the deck marks it failed rather than passed on its surviving
    bandwidth or 'na' as though the suite did not apply to it.
    """
    nic_reporting.record_results(
        cvs_results_dict,
        matrix,
        flags or {},
        meta=nic_reporting.make_meta(cluster_dict, 'nic_bandwidth'),
        excluded_by_node=excluded_by_node,
        node_failures=node_failures,
        out_of_scope=out_of_scope,
    )


def _write_artefact(settings, matrix, flags, planned_pairs, node_failures, out_of_scope):
    """Write topology.json: a second output, independent of the deck.

    Kept apart from :func:`_record_deck` so that the order is explicit and a
    failure here costs the file alone. A read-only run directory must not
    discard records the deck already holds correctly.

    Returns False when the file could not be written. ``fail_test`` only
    records the failure, so a caller that goes on to skip would report
    SKIPPED over a recorded failure and leave it in the shared error list
    for the next test to trip over.
    """
    try:
        _write_topology_json(
            nic_matrix.to_topology_json(
                matrix,
                flags or {},
                node_failures=node_failures,
                out_of_scope=out_of_scope,
                meta={
                    'coverage': settings['coverage'],
                    'traffic_class': settings['traffic_class'],
                    'message_size': settings['message_size'],
                    'queue_pairs': settings['queue_pairs'],
                    'flag_below_pct_of_median': settings['flag_below_pct_of_median'],
                    # Counted from the matrix, not from the plan: run_matrix
                    # returns the pairs it planned even when staging or
                    # dispatch failed before any of them ran, and a file
                    # saying 128 pairs measured beside an empty matrix
                    # contradicts itself.
                    'pairs_measured': sum(len(row) for row in matrix.values()),
                    'pairs_planned': planned_pairs,
                },
            ),
        )
    except OSError as exc:
        fail_test(f'{TOPOLOGY_JSON} could not be written: {exc}')
        return False
    return True


def _exclusion_reasons(excluded_by_node, host, skip=()):
    """Distinct reasons this host's NICs were left out, most recent first.

    ``skip`` drops reasons the caller has already accounted for: quoting the
    filter back at a node the filter did not empty contradicts the exemption
    that let such nodes through, and points at a setting doing its job.
    """
    skipped = set(skip)
    return sorted(
        {
            nic.get('reason')
            for nic in (excluded_by_node.get(host) or [])
            if nic.get('reason') and nic.get('reason') not in skipped
        }
    )


def test_nic_bandwidth(orch, settings, cluster_dict, cvs_results_dict):
    """Measure cross-node NIC bandwidth and flag pairs below the cluster median."""
    globals.error_list = []
    if len(orch.hosts) < 2:
        pytest.skip('cross-node NIC bandwidth needs at least 2 nodes')

    inventory, excluded_by_node, discovery_failures, ib_port, probed, out_of_scope, filter_kept_nothing = (
        _collect_inventory(orch, settings)
    )

    # Every reason a node went unvalidated is collected here rather than only
    # raised, so the deck and topology.json carry the same verdict pytest does.
    node_failures = {}

    def record_failure(node, message):
        node_failures.setdefault(node, []).append(message)
        fail_test(f'{node} {message}')

    # A node CVS could not fully discover was never validated, whichever probe
    # failed. Reporting the cluster as healthy because the remaining nodes
    # measured well would answer a question the user did not ask, so every
    # such node fails the test whether or not enough nodes survived to measure.
    for node, reason in sorted(discovery_failures.items()):
        record_failure(node, f'was not validated: {reason}')

    # A node that reported NICs but none we can address is a hardware or
    # configuration fault, not a reason the suite does not apply: every
    # backend link down cluster-wide must read as FAIL, never as SKIP.
    # A node left out by the user's own nic_filter is the exception -- that is
    # the filter doing its job, and on a cluster whose nodes name NICs
    # differently it would otherwise be a failure no edit to the cluster can
    # clear.
    for host in sorted(probed - set(inventory) - set(discovery_failures)):
        if host in out_of_scope:
            log.info('%s: no NIC matches nic_filter, so it is not part of this run', host)
            continue
        reasons = _exclusion_reasons(excluded_by_node, host, skip=(nic_inventory.EXCLUDED_BY_FILTER,))
        record_failure(host, f'has no addressable backend NIC: {"; ".join(reasons) or "every NIC was excluded"}')

    # A filter that matches nothing anywhere is a mistake in the config rather
    # than a narrower run, and silently measuring nothing would hide it.
    if filter_kept_nothing:
        fail_test(f'nic_filter {settings.get("nic_filter")!r} matched no NIC on any node')

    if len(inventory) < 2:
        # Published either way. A filter that matches on one node and
        # excludes every peer leaves no failure and no measurement, but it
        # did discover exclusions and out-of-scope nodes, and skipping
        # without recording them loses the only account of what was found.
        written = True
        if excluded_by_node or node_failures or out_of_scope:
            _record_deck(cvs_results_dict, cluster_dict, {}, {}, excluded_by_node, node_failures, out_of_scope)
            written = _write_artefact(settings, {}, {}, 0, node_failures, out_of_scope)
        if node_failures or filter_kept_nothing or not written:
            update_test_result()
            return
        # No fault, just too few nodes left to pair: nothing here to measure.
        pytest.skip(
            f'cross-node NIC bandwidth needs backend NICs on at least 2 nodes, found {len(inventory)}'
            + (f' ({len(out_of_scope)} node(s) left out by nic_filter)' if out_of_scope else '')
        )

    matrix, pairs, problems = {}, [], []
    recorded = False
    try:
        # A GPU reset or a NIC/PCIe error during the run leaves bandwidth looking
        # fine, so the kernel log is scanned over the window the workload ran in.
        dmesg_window, scanned, unscanned = _dmesg_window(orch, set(inventory))
        if dmesg_window:
            dmesg_window.open()
        try:
            matrix, pairs, problems = nic_runner.run_matrix(orch, inventory, settings, ib_port=ib_port)
        finally:
            # Bracketed in a finally so a failed run is still scanned: a host that
            # fell over mid-measurement is exactly when the kernel log matters.
            if dmesg_window:
                # verify_dmesg_for_errors has already called fail_test for each
                # matched line, so the verdict is set; what the record needs is
                # which node it was. Without this a node with healthy bandwidth
                # and a PCIe error in the window is written to the deck as a pass
                # while the suite fails, which is the contradiction the per-node
                # failures exist to prevent.
                try:
                    scan_result = dmesg_window.close_and_scan() or {}
                except Exception as exc:
                    # Raised from a finally, this would replace whatever took
                    # the measurement down -- the error the user needs. The
                    # hosts it covered go unverified either way, so they are
                    # reported as unscanned rather than left to a log line.
                    scan_result = {}
                    log.warning('kernel-log scan failed: %s', exc)
                    for host in scanned:
                        unscanned.setdefault(host, f'the kernel log could not be scanned ({exc})')
                for host, lines in sorted(scan_result.items()):
                    if lines:
                        node_failures.setdefault(host, []).append(
                            f'kernel errors during the measurement ({len(lines)} matching line(s))'
                        )
                # The scanner returns only the lines it matched, so a read
                # that was cut short cannot be told from a clean log by its
                # return value. The handle that carried the collection saw
                # the raw output and is the only place that fact exists --
                # which is also why no second probe is run here: it could
                # only speak for hosts this already covers, and reading
                # silence as "the host is gone" failed nodes whose logs had
                # in fact been collected and scanned clean.
                unscanned.update(getattr(dmesg_window.handle, 'incomplete', {}))
            # Recorded inside the finally, next to where the reasons are
            # found. Left until after the try, an exception out of the
            # measurement would skip them and the salvage path would label
            # these hosts with its generic "did not complete" -- discarding
            # the specific diagnosis this whole path exists to produce.
            # A host whose kernel log could not be read is not kernel-error
            # validated; leaving that as a log line would let the suite pass
            # with no scan at all.
            for host, reason in sorted(unscanned.items()):
                record_failure(host, f'was not checked for kernel errors: {reason}')

        for problem in problems:
            log.warning('reduced coverage: %s', problem)

        # A node can drop out between discovery and the run, or arrive with every
        # backend link down, and neither is a discovery failure. Measuring the
        # survivors and reporting PASS would certify a cluster a node of which was
        # never tested, so anything that produced no measurement is named here.
        # This runs before the empty-matrix check so a run that measured nothing
        # still says which nodes went untested, rather than only that it failed.
        measured = {source[0] for source in matrix} | {dest[0] for row in matrix.values() for dest in row}
        # Its own NIC exclusions say nothing here: this host is in the inventory,
        # so it had addressable NICs, and every real node carries a reason for its
        # management NIC. Quoting those would blame a front-end NIC for a
        # TransferBench crash. What went wrong is in problems, or nothing specific
        # is known.
        unmeasured_reason = '; '.join(problems) if problems else 'it contributed no measurable NIC pair'
        for host in sorted(set(inventory) - measured):
            if unscanned.get(host) == KERNEL_LOG_HOST_GONE:
                # Already reported as having stopped answering, which is also why
                # it was not measured. One fault, one line.
                continue
            record_failure(host, f'was not measured: {unmeasured_reason}')

        flags = nic_matrix.flag_outliers(matrix, settings['flag_below_pct_of_median']) if matrix else {}
        if matrix:
            log.info(
                'Measured %d cross-node NIC pair(s); median %.2f GB/s, flagging below %.2f GB/s (traffic class %s)',
                len(pairs),
                flags['median'],
                flags['threshold'],
                settings['traffic_class'],
            )

        _record_deck(cvs_results_dict, cluster_dict, matrix, flags, excluded_by_node, node_failures, out_of_scope)
        # Set between the two, not after both: the deck now holds the
        # verdict, so the guard below must not replace it if the artefact
        # write fails.
        recorded = True
        _write_artefact(settings, matrix, flags, len(pairs), node_failures, out_of_scope)

        if not matrix:
            # problems carries why -- staging, or no host left to rank -- and is
            # otherwise only logged, so it is put in front of the reader here.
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
    finally:
        # The deck and topology.json are the only record of which nodes went
        # untested. An unexpected error out of the measurement -- a transport
        # fault, say -- would otherwise leave the user a traceback and nothing
        # else, which is the one outcome this publication exists to prevent.
        if not recorded:
            # Reached only when something ended the run before the records
            # were written. A node with results keeps them; the rest are
            # named, which is the whole value of the record on this path.
            try:
                # Everything here runs inside the guard, flagging included:
                # this is a finally, so anything that escapes replaces the
                # error that brought the run here.
                measured_hosts = {source[0] for source in matrix} | {dest[0] for row in matrix.values() for dest in row}
                for host in sorted(set(inventory) - set(node_failures) - measured_hosts):
                    node_failures[host] = ['the measurement did not complete']
                salvaged = nic_matrix.flag_outliers(matrix, settings['flag_below_pct_of_median']) if matrix else {}
                _record_deck(
                    cvs_results_dict, cluster_dict, matrix, salvaged, excluded_by_node, node_failures, out_of_scope
                )
                _write_artefact(settings, matrix, salvaged, len(pairs), node_failures, out_of_scope)
            except Exception as exc:
                # Raised here it would replace the original error.
                log.warning('the results could not be recorded: %s', exc)


def test_teardown_containers(orch, lifecycle):
    teardown_containers(orch, lifecycle)
