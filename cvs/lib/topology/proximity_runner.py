"""Measure RDMA latency per cross-node NIC pair with ``ib_write_lat``.

TransferBench has no NIC latency test, so the measurement is perftest's, run
through the ``orch`` fixture rather than the legacy file-drop launcher the
ibperf suite still uses.

One ``ib_write_lat`` is a server and a client, so a NIC pair costs a process
on each side. They cannot be batched into one run the way the bandwidth matrix
batches its transfers, so pairs are measured in rounds: every round is a
matching no NIC appears in twice, which keeps each measurement on an otherwise
idle NIC and still runs about half the cluster's NICs at once.

Each process is wrapped in ``timeout``. That, rather than any cleanup this
module performs, is what guarantees nothing outlives the run: a control
channel that dies takes the shell with it but not its background children,
and only a bound the child carries itself survives that.
"""

import re
import shlex

from cvs.lib import globals, ibperf_lib, rdma_gid_lib
from cvs.lib.topology import proximity
from cvs.lib.topology.settings import DEFAULT_LAT_PORT

log = globals.log

BINARY = 'ib_write_lat'

# Fixed, not configurable: the ticket's point is that a proximity number from
# one cluster can be compared with one from another, which it cannot be if the
# message size or the iteration count moves. 8 bytes keeps wire time
# negligible beside switching delay; 2000 iterations makes the statistic
# stable without making a round slow.
MESSAGE_BYTES = 8
ITERATIONS = 2000

# Which of perftest's seven columns the inference clusters on. t_avg is pulled
# around by occasional host scheduling outliers; t_typical is perftest's own
# robust central measure.
SIGNAL_COLUMN = 't_typical'

# Seconds between starting this node's servers and its clients. Every node
# runs the same shape at once, so after this much every server in the round is
# listening.
SETTLE_SECONDS = 3

# Hard bound on one ib_write_lat. The work itself is well under a second; this
# covers QP setup on a loaded node and still kills a process whose peer never
# arrived.
PROCESS_TIMEOUT_SECONDS = 30

# What the orchestrator allows one round. It must exceed the settle plus the
# process bound plus the reporting tail, or the round is killed while its own
# timeouts are still doing their job and every pair in it reads as unmeasured.
# test_round_budget_covers_the_work checks that at the boundary.
ROUND_TIMEOUT_SECONDS = 60

# Markers, because a login shell may print a banner ahead of the output and
# because exec_cmd_list discards exit codes.
LOG_BEGIN = 'CVSLATBEGIN'
LOG_END = 'CVSLATEND'
RC_MARKER = 'CVSLATRC'

_RC_RE = re.compile(rf'^{RC_MARKER}\|(?P<tag>[A-Za-z0-9_]+)\|(?P<code>-?\d+)\s*$', re.MULTILINE)

# Tags name a slot in a round, never anything a user supplies, so they cannot
# carry shell syntax. Enforced rather than assumed: the tag is interpolated
# unquoted into a filename and a printf.
_TAG_RE = re.compile(r'^[A-Za-z0-9_]+$')

# perftest discovery: where a cluster that did not put it on PATH tends to
# have it. The ibperf suite builds into <install_dir>/perftest, whose shipped
# default is this.
SEARCH_DIRS = ('/usr/bin', '/usr/local/bin', '/opt/perftest/bin')
INSTALLER_SUBDIR = 'INSTALL/perftest'


class LatencyRunError(RuntimeError):
    """The latency measurement cannot be set up at all."""


def _validate_tag(tag):
    if not _TAG_RE.fullmatch(str(tag)):
        raise ValueError(f'latency log tag must match {_TAG_RE.pattern}, got {tag!r}')
    return str(tag)


def installer_perftest_dir(username):
    """Where the ibperf suite's own install puts perftest for this user."""
    return f'/home/{username}/{INSTALLER_SUBDIR}' if username else ''


def build_discover_cmd(username=None):
    """Print the first usable ib_write_lat, or nothing."""
    candidates = [f'{directory}/{BINARY}' for directory in SEARCH_DIRS]
    installer = installer_perftest_dir(username)
    if installer:
        candidates.append(f'{installer}/{BINARY}')
    quoted = ' '.join(shlex.quote(path) for path in candidates)
    return (
        f'found="$(command -v {BINARY} 2>/dev/null)"; '
        f'if [ -z "$found" ]; then for candidate in {quoted}; do '
        'if [ -x "$candidate" ]; then found="$candidate"; break; fi; done; fi; '
        f'if [ -n "$found" ]; then printf \'{LOG_BEGIN}|%s\\n\' "$found"; fi'
    )


def search_description(username=None):
    """Where discovery looked, for a message that has to be actionable."""
    places = ['PATH'] + list(SEARCH_DIRS)
    installer = installer_perftest_dir(username)
    if installer:
        places.append(installer)
    return ', '.join(places)


def parse_discovered_binary(text):
    """The path discovery printed behind its marker, or ''."""
    for line in str(text or '').splitlines():
        if line.startswith(LOG_BEGIN + '|'):
            path = line.split('|', 1)[1].strip()
            if path.startswith('/'):
                return path
    return ''


def discover_binary(orch, username=None, timeout=60):
    """Find ib_write_lat per node. Returns ``(binary_by_node, failures)``."""
    output = orch.exec(build_discover_cmd(username), timeout=timeout, print_console=False) or {}
    found = {}
    failures = {}
    for node, value in output.items():
        text = value.get('output', '') if isinstance(value, dict) else str(value or '')
        path = parse_discovered_binary(text)
        if path:
            found[node] = path
        else:
            failures[node] = f'{BINARY} was not found (searched {search_description(username)}); install perftest'
    return found, failures


def collect_gid_tables(orch, devices, timeout=60):
    """Dump each node's populated GID entries for the given RDMA devices.

    The probe and the parser are ``rdma_gid_lib``'s, which the ibperf suite
    already reads real sysfs with; only the dispatch is here.
    """
    if not devices:
        return {}
    cmd = rdma_gid_lib.build_gid_table_cmd(sorted(devices))
    output = orch.exec(cmd, timeout=timeout, print_console=False) or {}
    tables = {}
    for node, value in output.items():
        text = value.get('output', '') if isinstance(value, dict) else str(value or '')
        tables[node] = rdma_gid_lib.parse_gid_table_output(text)
    return tables


def build_tclass_probe_cmd(binary):
    """Ask the binary itself whether it takes --tclass."""
    return (
        f'help_out=$({shlex.quote(binary)} --help 2>&1); '
        'case "$help_out" in *--tclass*) echo tclass=supported ;; *) echo tclass=unsupported ;; esac'
    )


def probe_tclass_support(orch, binary_by_node, timeout=60):
    """Whether every node's binary accepts ``--tclass``.

    Probed rather than assumed. An option this suite passes blindly would
    fail every pair remotely, after dispatch, on every node -- so the run
    drops the traffic class instead and says it did.
    """
    if not binary_by_node:
        return False
    by_binary = {}
    for node, binary in binary_by_node.items():
        by_binary.setdefault(binary, []).append(node)
    for binary, hosts in by_binary.items():
        output = orch.exec(build_tclass_probe_cmd(binary), hosts=hosts, timeout=timeout, print_console=False) or {}
        for node in hosts:
            value = output.get(node)
            text = value.get('output', '') if isinstance(value, dict) else str(value or '')
            if 'tclass=supported' not in text:
                log.warning('%s on %s does not accept --tclass; the run will not set a traffic class', binary, node)
                return False
    return True


def assign_roles(pair):
    """Which endpoint listens and which connects.

    Derived from the endpoint names so both nodes' commands agree without
    exchanging anything: each node builds its own half of the round, and the
    two halves have to name the same port and the same peer.
    """
    return proximity.pair_key(pair['src'], pair['dst'])


def plan_round(round_pairs, rendezvous_by_node, gid_by_node, base_port=DEFAULT_LAT_PORT):
    """Turn one round's pairs into per-node server and client invocations.

    Ports are numbered per server node, so two servers on one node never
    collide; a round is a matching, so a node hosts at most one server per
    NIC. Returns ``(by_node, skipped)``.

    ``rendezvous_by_node`` maps a node to an address its peers can open a TCP
    connection to. That is **not** the backend NIC's own address: perftest
    exchanges queue-pair details over an ordinary TCP socket before any RDMA
    happens, and on a routed fabric the backend NICs are point-to-point /31
    links towards the switch which do not carry host-to-host IP traffic. The
    link actually measured is fixed by ``-d`` and ``-x``, so using the node
    address CVS already reaches changes the rendezvous and not the result.

    A pair missing a rendezvous address or a GID index on either endpoint is
    skipped and says which. Neither has a safe default: falling back to GID
    index 0 would measure a different link from the one the inventory
    resolved, which is the mistake the per-NIC inference exists to prevent.
    """
    by_node = {}
    skipped = []
    port_next = {}
    for index, pair in enumerate(round_pairs):
        server, client = assign_roles(pair)
        key = proximity.pair_key(server, client)
        address = (rendezvous_by_node or {}).get(server[0])
        if not address:
            skipped.append((key, f'{server[0]} has no address its peers can reach'))
            continue
        gids = {}
        for endpoint in (server, client):
            gid = ((gid_by_node or {}).get(endpoint[0]) or {}).get(endpoint[1])
            if gid is None:
                break
            gids[endpoint] = gid
        if len(gids) != 2:
            missing = next(e for e in (server, client) if e not in gids)
            skipped.append((key, f'{missing[0]}:{missing[1]} has no usable GID index'))
            continue
        port = base_port + port_next.get(server[0], 0)
        port_next[server[0]] = port_next.get(server[0], 0) + 1
        tag = f'p{index}'
        by_node.setdefault(server[0], {'servers': [], 'clients': []})['servers'].append(
            {'tag': f's{tag}', 'nic': server[1], 'gid': gids[server], 'port': port, 'peer': '', 'pair': key}
        )
        by_node.setdefault(client[0], {'servers': [], 'clients': []})['clients'].append(
            {'tag': f'c{tag}', 'nic': client[1], 'gid': gids[client], 'port': port, 'peer': address, 'pair': key}
        )
    return by_node, skipped


def _invocation(binary, entry, traffic_class, tclass_supported):
    args = [
        '-d',
        str(entry['nic']),
        '-x',
        str(entry['gid']),
        '-F',
        '-p',
        str(entry['port']),
        '-s',
        str(MESSAGE_BYTES),
        '-n',
        str(ITERATIONS),
    ]
    if tclass_supported and traffic_class is not None:
        args += ['--tclass', str(traffic_class)]
    if entry['peer']:
        args.append(str(entry['peer']))
    quoted = ' '.join(shlex.quote(part) for part in [binary] + args)
    tag = _validate_tag(entry['tag'])
    # Each process carries its own bound, so nothing it leaves behind depends
    # on this shell, the trap, or the control channel surviving.
    return (
        f'( timeout -k 5 {PROCESS_TIMEOUT_SECONDS} {quoted} > "$LATDIR"/{tag} 2>&1; '
        f'echo "{RC_MARKER}|{tag}|$?" >> "$LATDIR"/{tag} ) &'
    )


def build_round_command(entries, binary, traffic_class=None, tclass_supported=True):
    """One node's whole round: its servers, a settle, its clients, then logs.

    Servers go first across the entire round, not just this node's: every node
    runs this same shape at the same moment, so once the settle has passed
    every server in the round is listening, including the ones this node's
    clients are about to connect to.
    """
    servers = entries.get('servers') or []
    clients = entries.get('clients') or []
    if not servers and not clients:
        return 'true'
    lines = ['LATDIR="$(mktemp -d)"']
    for entry in servers:
        lines.append(_invocation(binary, entry, traffic_class, tclass_supported))
    if clients:
        lines.append(f'sleep {SETTLE_SECONDS}')
        for entry in clients:
            lines.append(_invocation(binary, entry, traffic_class, tclass_supported))
    lines.append('wait')
    for entry in servers + clients:
        tag = _validate_tag(entry['tag'])
        lines.append(f'echo "{LOG_BEGIN}|{tag}"; cat "$LATDIR"/{tag} 2>/dev/null; echo "{LOG_END}|{tag}"')
    lines.append('rm -rf "$LATDIR"')
    # Newline-separated, not '; '-separated. Every invocation above ends in
    # '&', which already terminates a command, and bash rejects '& ;' as a
    # syntax error -- so joining these with a semicolon makes the whole round
    # unparseable and nothing runs. test_the_generated_command_is_valid_bash
    # pins this by parsing the result rather than by matching text.
    return '\n'.join(lines)


def parse_round_output(text, tag):
    """One tagged log's latency columns and exit code.

    Returns ``(values, exit_code)``. ``exit_code`` is None when the process
    never reported one, which is the only proof of completion available:
    exec_cmd_list discards exit status, and non-empty output is not proof --
    perftest prints its banner before it measures anything.
    """
    text = str(text or '')
    begin, end = f'{LOG_BEGIN}|{tag}', f'{LOG_END}|{tag}'
    if begin not in text:
        return {}, None
    section = text.split(begin, 1)[1]
    section = section.split(end, 1)[0] if end in section else section
    code = None
    for match in _RC_RE.finditer(section):
        if match.group('tag') == tag:
            code = int(match.group('code'))
    match = re.search(ibperf_lib.lat_result_pattern(MESSAGE_BYTES), section)
    if not match:
        return {}, code
    return dict(zip(ibperf_lib.LAT_RESULT_KEYS, (float(value) for value in match.groups()))), code


def collect_round(output_by_node, plan):
    """Read one round's results. Returns ``(latency_by_pair, problems)``.

    The client's reading is the measurement; the server's log is only checked
    for completion. A pair whose client did not report an exit code is not
    recorded at all: a latency read off a process that died is worse than a
    missing cell, because the matrix would look complete.
    """
    latencies = {}
    problems = []
    outputs = {}
    for node, value in (output_by_node or {}).items():
        outputs[node] = value.get('output', '') if isinstance(value, dict) else str(value or '')

    for node, entries in plan.items():
        for entry in entries.get('clients') or []:
            tag = entry['tag']
            values, code = parse_round_output(outputs.get(node, ''), tag)
            pair = entry['pair']
            if code is None:
                problems.append(f'{node}:{entry["nic"]} did not report an exit status for {_pair_label(pair)}')
                continue
            if code != 0:
                problems.append(f'{node}:{entry["nic"]} exited {code} measuring {_pair_label(pair)}')
                continue
            if SIGNAL_COLUMN not in values:
                problems.append(f'{node}:{entry["nic"]} printed no latency row for {_pair_label(pair)}')
                continue
            latencies[pair] = values[SIGNAL_COLUMN]
    return latencies, problems


def _pair_label(pair):
    (src_node, src_nic), (dst_node, dst_nic) = pair
    return f'{src_node}:{src_nic} -> {dst_node}:{dst_nic}'


def run_latency(
    orch,
    pairs,
    binary_by_node,
    gid_by_node,
    rendezvous_by_node,
    traffic_class=None,
    tclass_supported=True,
    base_port=None,
):
    """Measure every pair, a round at a time.

    Returns ``(latency_by_pair, problems)``. A round that fails costs its own
    pairs and the run continues: a partial matrix with its gaps named is more
    use than no matrix, and the caller reports every pair that went unmeasured.
    """
    base_port = DEFAULT_LAT_PORT if base_port is None else base_port
    reachable = list(orch.all.reachable_hosts)
    latencies = {}
    problems = []

    reachable_set = set(reachable)
    scheduled = proximity.schedule_rounds(proximity.ordered_pairs(pairs))
    log.info('Measuring %d NIC pair(s) in %d round(s) of up to %ds', len(pairs), len(scheduled), ROUND_TIMEOUT_SECONDS)

    for index, round_pairs in enumerate(scheduled, 1):
        plan, skipped = plan_round(round_pairs, rendezvous_by_node, gid_by_node, base_port)
        for pair, reason in skipped:
            problems.append(f'{_pair_label(pair)} was not measured: {reason}')
        if not plan:
            continue

        missing = [node for node in plan if node not in binary_by_node]
        if missing:
            problems.append(f'round {index} skipped: {BINARY} is not available on {", ".join(sorted(missing))}')
            continue
        # exec_cmd_list places commands by position in the reachable list, so
        # a node that dropped out since the pairs were built would silently
        # get no command while its peer waited out the settle for a server
        # that never started. Both halves of a pair have to run or neither.
        unreachable = [node for node in plan if node not in reachable_set]
        if unreachable:
            problems.append(f'round {index} skipped: {", ".join(sorted(unreachable))} is no longer reachable')
            continue

        commands = []
        for node in reachable:
            entries = plan.get(node)
            if not entries:
                commands.append('true')
                continue
            commands.append(build_round_command(entries, binary_by_node[node], traffic_class, tclass_supported))
        try:
            output = orch.exec_cmd_list(commands, timeout=ROUND_TIMEOUT_SECONDS, print_console=False)
        except Exception as exc:
            # A transport fault costs this round's pairs, not the run. Every
            # process it started is bounded by its own timeout, so nothing is
            # left behind by moving on.
            problems.append(f'round {index} of {len(scheduled)} did not run ({type(exc).__name__}: {exc})')
            log.warning('latency round %d did not run: %s: %s', index, type(exc).__name__, exc)
            continue
        found, round_problems = collect_round(output, plan)
        latencies.update(found)
        problems.extend(round_problems)

    return latencies, problems


def survivors(orch, timeout=30):
    """Nodes still running the binary after the run, which should be none.

    Reported rather than killed: these clusters are shared, and the ibperf
    suite runs the same binary, so a blanket kill here could take down
    somebody else's measurement. Every process this module starts carries its
    own timeout, so a survivor means that bound did not hold and is worth a
    human looking at it.
    """
    # pgrep -x matches the kernel's comm name, which is truncated to 15
    # characters, so a longer binary name would never match in full.
    cmd = f'pgrep -x {BINARY[:15]} > /dev/null; echo "pgrep_rc=$?"'
    try:
        output = orch.exec(cmd, timeout=timeout, print_console=False) or {}
    except Exception as exc:
        log.warning('could not check for leftover %s processes: %s', BINARY, exc)
        return []
    left = []
    for node, value in output.items():
        text = value.get('output', '') if isinstance(value, dict) else str(value or '')
        if not re.search(r'\bpgrep_rc=1\b', text):
            left.append(node)
    for node in sorted(left):
        log.warning('%s: a %s process outlived the run and should be checked by hand', node, BINARY)
    return sorted(left)


def build_traceroute_cmd(source_ip, destination_ip):
    """Trace from one NIC's address to another's.

    The source **address** is bound, never the interface: ``-I <ifname>``
    bypasses policy routing, so it can leave by a path the RDMA traffic would
    never take and make the trace describe a route nothing uses.
    """
    return f'traceroute -n -s {shlex.quote(str(source_ip))} {shlex.quote(str(destination_ip))} 2>&1'


def parse_traceroute(text):
    """Hop addresses in order, skipping the ones that did not answer."""
    hops = []
    for line in str(text or '').splitlines():
        match = re.match(r'\s*(\d+)\s+(.*)$', line)
        if not match:
            continue
        addresses = re.findall(r'\b(\d{1,3}(?:\.\d{1,3}){3})\b', match.group(2))
        hops.append({'hop': int(match.group(1)), 'address': addresses[0] if addresses else ''})
    return hops


# Each trace is its own round trip, so this is bounded rather than run once
# per measured NIC pair: a 16-node cluster with 8 NICs has 7680 of those, and
# tracing them all would cost far more wall clock than the measurement it is
# only meant to annotate.
MAX_TRACEROUTES = 64


def select_traceroute_pairs(pairs, limit=MAX_TRACEROUTES):
    """One NIC pair per node pair, capped. Returns ``(selected, dropped)``.

    Traceroute is evidence about the path between two *nodes*, so a second
    trace between the same two nodes adds a round trip and no information.
    """
    by_nodes = {}
    for pair in pairs:
        src, dst = proximity.pair_key(pair['src'], pair['dst'])
        by_nodes.setdefault((src[0], dst[0]), (src, dst))
    chosen = [by_nodes[key] for key in sorted(by_nodes)]
    return chosen[:limit], max(0, len(chosen) - limit)


def collect_traceroutes(orch, node_pairs, ipv4_by_endpoint, timeout=60):
    """Optional supporting evidence; never a signal on its own.

    These switches routinely do not answer traceroute, so a missing or short
    trace says nothing about the path. The result is recorded for a reader and
    never reaches a verdict.

    Traces run one node pair at a time, by design: each has to leave by a
    named source address, so they cannot share one command the way the
    latency rounds do. The cost is bounded by MAX_TRACEROUTES rather than by
    concurrency -- at the cap, a fabric that never answers would spend
    ``MAX_TRACEROUTES x timeout`` before giving up, which is why the cap is
    small and the whole thing is off by default. Batching per source node
    would be the next step if that ceiling ever starts to matter.
    """
    traces = {}
    for src, dst in node_pairs:
        source = (ipv4_by_endpoint or {}).get(src)
        destination = (ipv4_by_endpoint or {}).get(dst)
        if not source or not destination:
            continue
        try:
            output = orch.exec(
                build_traceroute_cmd(source, destination), hosts=[src[0]], timeout=timeout, print_console=False
            )
        except Exception as exc:
            log.warning('traceroute %s -> %s did not run: %s', source, destination, exc)
            continue
        value = (output or {}).get(src[0])
        text = value.get('output', '') if isinstance(value, dict) else str(value or '')
        traces[proximity.pair_key(src, dst)] = {
            'source': source,
            'destination': destination,
            'hops': parse_traceroute(text),
        }
    return traces
