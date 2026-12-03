"""Drive one TransferBench run for the cross-node NIC bandwidth matrix."""

from cvs.lib import globals
from cvs.lib.topology import nic_matrix
from cvs.lib.topology.settings import DEFAULT_CONFIG
from cvs.lib.transferbench import multirank, staging, tool

# Far above any real transfer, and low enough that the derived timeout's
# arithmetic stays in range. The suite schema sets no upper bound on
# message_size, so this clamps the estimate rather than rejecting the config.
MAX_MESSAGE_BYTES = 1024**4

log = globals.log

STAGED_FILE_PREFIX = 'cvs_topo_nic_'

# The per-pair allowance below was calibrated at the shipped defaults, so the
# estimate scales against those rather than against a second copy of them.
_BASELINE = DEFAULT_CONFIG['advanced']

# A fixed timeout cannot track the work: quick coverage on a large cluster
# measures far more pairs than full coverage on a small one. The default is
# therefore derived from the pairs actually generated, at a deliberately
# generous allowance -- a slower link or a larger message size only pushes the
# real cost one way, and a run killed at the wire discards every result.
#
# The allowance is a deliberate upper bound, timed on two platforms at
# 64 MiB, 4 QPs and 10 iterations. 3x MI325X (gfx942, 8x 400 Gbps NICs,
# TransferBench v1.71.01) measured 384 cross-node pairs in 38s, about 0.1s
# per pair. 2x gfx1250 (4x NICs at ~94 GB/s, TransferBench v1.71.02)
# measured 32 pairs in 6s, about 0.19s per pair. Wire time is a small part
# of either, so the rest is per-transfer setup. Three seconds per pair
# leaves at least 15x headroom on the slower of the two; raise it only if a
# timed run shows the overhead has grown.
SECONDS_PER_PAIR_ALLOWANCE = 3
MIN_RUN_TIMEOUT = 900

# Purely a guard against an absurd configuration producing an effectively
# infinite timeout. It is set well clear of any real cluster -- a 256-node
# quick run estimates about 27 hours -- so reaching it means the settings,
# not the cluster, need attention. An explicit advanced.timeout overrides it.
MAX_DERIVED_TIMEOUT = 7 * 86400


def run_settings(config, cluster_dict=None, env_overrides=None, inventory=None):
    """Flatten the validated suite config into the values one run needs.

    ``config`` is the ``topology_validation`` section as
    ``topology.settings.load_topology_config`` returns it, so defaults are
    already merged and every leaf already validated; nothing is re-checked
    here. Only what that schema cannot express is resolved: the traffic class
    follows the cluster's NCCL class when it is ``auto``, the NIC filter and
    master port come from the ``CVS_TOPO_*`` overrides, and the ROCm path and
    per-node binary come from the inventory the pairing stage collected.
    """
    advanced = config['advanced']
    env = env_overrides or {}
    nodes = (inventory or {}).get('nodes') or {}
    return {
        'rocm_path': (inventory or {}).get('rocm_path'),
        # Per node, not one global name: a cluster can have TransferBench
        # installed at different paths on different nodes, and PR1's discovery
        # already resolves each one.
        'tb_binary_by_node': {node: data.get('tb_binary') for node, data in nodes.items()},
        'coverage': config['coverage'],
        'flag_below_pct_of_median': config['flag_below_pct_of_median'],
        'traffic_class': nic_matrix.resolve_traffic_class(
            config['traffic_class'], (cluster_dict or {}).get('env_vars')
        ),
        'transferbench_env': advanced['transferbench_env'],
        'nic_filter': env.get('NICS'),
        'message_size': advanced['message_size'],
        'queue_pairs': advanced['queue_pairs'],
        'iterations': advanced['iterations'],
        'warmup_iterations': advanced['warmup_iterations'],
        'timeout': advanced['timeout'],
        'master_port': multirank.resolve_socket_master_port(env.get('TB_PORT')),
    }


def _bytes_from_size(text):
    """Byte count for a validated message_size like ``64M``."""
    units = {'K': 1024, 'M': 1024**2, 'G': 1024**3}
    text = str(text).strip()
    return int(text[:-1]) * units[text[-1].upper()] if text[-1].upper() in units else int(text)


def _duration(seconds):
    """Seconds, with a human scale beside them once they stop being readable.

    An estimate can reach twenty-two digits on an absurd config, and a bare
    number that long tells the reader nothing about what went wrong.
    """
    seconds = int(seconds)
    if seconds < 3600:
        return f'{seconds}s'
    if seconds < 86400:
        return f'{seconds}s (~{seconds / 3600:.1f} hours)'
    return f'{seconds}s (~{seconds / 86400:.1f} days)'


def work_estimate(pair_count, settings=None):
    """Seconds the measurement itself is expected to take.

    Unfloored, unlike :func:`estimate_timeout`. The floor is padding for a
    timeout the suite derives on its own; judging a deliberate
    ``advanced.timeout`` against it would tell a four-pair run that its
    300-second cap cannot cover 900 seconds of work it does not have.
    """
    factor = 1.0
    if settings:
        passes = int(settings.get('iterations', _BASELINE['iterations'])) + int(
            settings.get('warmup_iterations', _BASELINE['warmup_iterations'])
        )
        base_passes = _BASELINE['iterations'] + _BASELINE['warmup_iterations']
        # Clamped, not rejected: an unclamped 400-digit byte count raises
        # OverflowError in the division below and takes the run down, instead
        # of landing on the cap resolve_timeout applies.
        size = min(_bytes_from_size(settings.get('message_size', _BASELINE['message_size'])), MAX_MESSAGE_BYTES)
        base_size = _bytes_from_size(_BASELINE['message_size'])
        factor = (passes / base_passes) * (size / base_size)
    return int(pair_count * SECONDS_PER_PAIR_ALLOWANCE * max(factor, 1.0))


def estimate_timeout(pair_count, settings=None):
    """Seconds to allow a run of this many pairs.

    The allowance was calibrated against the shipped defaults, so it is scaled
    by how far the configured workload departs from them: a pair costs roughly
    its byte count times the number of passes over it. Without this, raising
    iterations from 10 to 1000 would leave the timeout untouched and kill a
    healthy run.
    """
    estimated = max(MIN_RUN_TIMEOUT, work_estimate(pair_count, settings))
    if estimated > MAX_DERIVED_TIMEOUT:
        # Past this the estimate has stopped being a safety margin. Capping it
        # keeps an absurd configuration from being handed to the exec layer as
        # an effectively infinite timeout, and says what to set instead.
        log.warning(
            'this workload estimates %s, beyond the %s the suite will derive on its own; '
            'set advanced.timeout explicitly if the run really needs longer',
            _duration(estimated),
            _duration(MAX_DERIVED_TIMEOUT),
        )
        return MAX_DERIVED_TIMEOUT
    return estimated


def resolve_timeout(configured, pair_count, settings=None):
    """Timeout for this run, derived from its size unless one is configured.

    A configured value is honoured as given, because an operator may have a
    reason to cap the run, but one that cannot cover the work is called out
    rather than silently discarding the results at the wire.
    """
    # The cap's advice is "set advanced.timeout explicitly", so it has nothing
    # to tell a user who already did.
    if configured is None:
        return estimate_timeout(pair_count, settings)
    # Judged against the work, not the derived default's floor.
    estimated = min(work_estimate(pair_count, settings), MAX_DERIVED_TIMEOUT)
    if configured < estimated:
        log.warning(
            'configured timeout %s may not cover %d pair(s); around %s is expected, '
            'and a run killed at the timeout reports no results',
            _duration(configured),
            pair_count,
            _duration(estimated),
        )
    return configured


def build_run_env(settings, ib_port=None):
    """Environment shared by every rank.

    The transfer file and the message size are argv, not environment:
    TransferBench has no environment variable for the byte count, and setting
    one leaves every transfer at its built-in default size.
    """
    env = {
        'NUM_ITERATIONS': str(settings['iterations']),
        'NUM_WARMUPS': str(settings['warmup_iterations']),
        'NIC_TRAFFIC_CLASS': str(settings['traffic_class']),
    }
    if settings.get('nic_filter'):
        env['TB_NIC_FILTER'] = str(settings['nic_filter'])
    if ib_port is not None:
        # TransferBench defaults this to port 1; a cluster whose adapters are
        # up on another port would otherwise be measured on a down link.
        env['IB_PORT_NUMBER'] = str(ib_port)
    return env


def _report_cleanup(orch, paths):
    """Remove the staged files and name any that could not be confirmed gone.

    ``remove_files`` returns the hosts it could not confirm, and the rest of
    the staging layer treats that as worth saying: the file is 0600 under a
    random name, so nothing else will find it and every run leaves another.

    Called from a ``finally``, so it never raises: a transport fault while
    tidying up must not discard a complete measurement, and must not replace
    the dispatch error that brought the run here.
    """
    try:
        leaked = staging.remove_files(orch, paths)
    except Exception as exc:
        log.warning('the staged files could not be removed (%s)', exc)
        for host, path in sorted(paths.items()):
            log.error('%s: staged file %s was left behind and must be removed by hand', host, path)
        return [f'staged files could not be removed ({exc})']
    for host in leaked:
        log.error('%s: staged file %s was left behind and must be removed by hand', host, paths[host])
    if not leaked:
        return []
    return [f'staged files could not be removed from {", ".join(sorted(leaked))}']


def run_matrix(orch, inventory, settings, switch_by_node=None, ib_port=None):
    """Measure every cross-node NIC pair and return the matrix.

    Returns ``(matrix, pairs, problems)``. ``problems`` lists nodes that could
    not take part, so one bad node reduces coverage instead of ending the run.
    """
    # Only a node that is both reachable and has addressable NICs can be a
    # rank. The ranks are numbered once, here, and the same map is used to
    # write the transfer file and to launch: numbering them separately lets a
    # node with no backend NICs shift every later rank, so the file would name
    # ranks belonging to other hosts.
    with_nics = {node for node, nics in inventory.items() if nics}
    participants = [host for host in orch.all.reachable_hosts if host in with_nics]
    master = multirank.resolve_master_node(participants)
    if not master:
        return {}, [], []
    node_by_rank = multirank.rank_order(participants, master)
    rank_by_node = {node: rank for rank, node in enumerate(node_by_rank)}

    ranked_inventory = {node: inventory[node] for node in node_by_rank}
    # Resolved here as well as inside build_pairs so the downgrade reaches the
    # report: a run that measured reference nodes must not be described as a
    # full matrix just because that is what the config asked for.
    _effective, coverage_note = nic_matrix.resolve_coverage(settings['coverage'], len(node_by_rank))
    pairs = nic_matrix.build_pairs(
        ranked_inventory,
        coverage=settings['coverage'],
        switch_by_node=switch_by_node,
        rank_by_node=rank_by_node,
    )
    if not pairs:
        return {}, [], []

    transfer_file = nic_matrix.render_transfer_file(pairs, settings['queue_pairs'])
    paths, failures = staging.stage_file(orch, transfer_file, STAGED_FILE_PREFIX, timeout=60)
    # Staging runs on every reachable host, ranked or not. A host with no
    # rank takes no part in this run, so its failure is not a reduction in
    # coverage -- and the caller quotes these per node, which would point the
    # user at a machine that is fine.
    ranked = set(node_by_rank)
    for node, reason in sorted(failures.items()):
        if node not in ranked:
            log.info('%s: staging failed on a host that has no rank in this run (%s)', node, reason)
    problems = [coverage_note] if coverage_note else []
    problems += [f'{node}: {reason}' for node, reason in sorted(failures.items()) if node in ranked]
    if not paths:
        return {}, pairs, problems

    # Every rank the transfer file names has to have the file, because each
    # reads its own copy. Staging that succeeded on some ranks and not others
    # cannot be run as a smaller matrix either: the pairs are numbered against
    # this rank set. Clean up and report, rather than letting the missing path
    # surface as an exception from inside the dispatch callback.
    unstaged = [node for node in node_by_rank if node not in paths]
    if unstaged:
        problems.extend(_report_cleanup(orch, paths))
        problems.append(f'staging incomplete, no measurement attempted (missing on {", ".join(sorted(unstaged))})')
        return {}, pairs, problems

    base_env = build_run_env(settings, ib_port=ib_port)
    # Whether the payload needs sudo is a property of the backend, not a
    # setting: container exec already runs as root, bare metal does not.
    sudo_prefix = tool.payload_sudo_prefix(orch)

    def command_for_rank(rank, num_ranks, master_addr):
        node = node_by_rank[rank]
        env = dict(settings.get('transferbench_env') or {})
        env.update(base_env)
        env.update(multirank.rank_env(rank, num_ranks, master_addr, settings['master_port']))
        # The transfer file and the message size are the binary's two
        # positional arguments; neither has an environment variable.
        command = tool.build_transferbench_binary_command(
            settings['tb_binary_by_node'][node],
            settings['rocm_path'],
            f'{paths[node]} {settings["message_size"]}',
            env,
            sudo_prefix=sudo_prefix,
        )
        # dispatch_multi_rank identifies a finished rank by this sentinel, and
        # the shared builder does not emit one. Appended outside the wrapper
        # rather than smuggled through its argument string: `bash -c` exits
        # with the status of its last command, so $? here is the binary's own
        # -- or sudo's, when sudo is what failed, which is equally worth
        # reporting. Without it every rank reads as never having completed.
        return f'{command}; echo "{multirank.EXIT_SENTINEL}=$?"'

    # The refusal is captured rather than returned from inside the try: a
    # return value is built before the finally runs, so anything the cleanup
    # appends to problems on that path would never reach the caller.
    refusal = None
    per_node = {}
    try:
        per_node = multirank.dispatch_multi_rank(
            orch,
            command_for_rank,
            timeout=resolve_timeout(settings['timeout'], len(pairs), settings),
            hosts=node_by_rank,
            executor=orch,
        )
    except multirank.DispatchRefused as exc:
        # Reported like every other way the run yields no matrix, so the
        # caller still publishes the deck and names the untested nodes. An
        # escaping exception would leave the user a traceback and no report.
        refusal = str(exc)
    finally:
        problems = problems + _report_cleanup(orch, paths)

    if refusal:
        return {}, pairs, problems + [refusal]

    # Rank 0 gathers and prints the results for every rank.
    output = ''
    for record in per_node.values():
        if record.get('rank') == 0:
            output = record.get('output') or ''
            break

    # exec_cmd_list discards exit codes, so dispatch_multi_rank's own contract
    # requires recovering completion from the sentinel; non-empty output is
    # not proof the run finished (see query_nic_table, which checks the same
    # way for the same reason). Every rank is checked, not just the one that
    # prints the table: a worker that segfaults after its transfers still
    # leaves rank 0 with a complete-looking result, and accepting it would
    # report bandwidth measured against a process that died.
    # Iterated over the ranks we numbered, not over whatever the dispatch
    # returned: the parallel layer appends pruned hosts to its result dict,
    # and treating one of those as a rank would throw away a matrix every
    # real rank completed.
    failures = []
    for rank, node in enumerate(node_by_rank):
        record = per_node.get(node)
        if record is None:
            failures.append(f'{node} (rank {rank}) returned no result')
            continue
        rank_exit = multirank.extract_exit_code(record.get('output') or '')
        if rank_exit is None:
            failures.append(f'{node} (rank {rank}) did not report an exit status')
        elif rank_exit != 0:
            failures.append(f'{node} (rank {rank}) exited {rank_exit}')
    if failures:
        return {}, pairs, problems + [f'TransferBench did not complete on every rank: {"; ".join(failures)}']

    try:
        matrix = nic_matrix.parse_results(output, pairs)
    except ValueError as exc:
        # Raising here would abandon a run that can take tens of minutes:
        # update_test_result never runs, the deck is never recorded and the
        # problems collected so far are lost. Report it like any other way
        # the run can fail to produce a matrix.
        problems.append(f'TransferBench output could not be matched to the transfer file ({exc})')
        return {}, pairs, problems
    return matrix, pairs, problems
