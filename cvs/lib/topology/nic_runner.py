"""Drive one TransferBench run for the cross-node NIC bandwidth matrix."""

import math
import re

from cvs.lib import globals
from cvs.lib.env_lib import build_env_prefix
from cvs.lib.topology import nic_matrix
from cvs.lib.transferbench import multirank, staging

# TransferBench takes the per-transfer byte count as its second argument:
# digits with an optional K/M/G suffix. There is no environment variable for
# it, so a value that is not in this form has to be rejected here.
_MESSAGE_SIZE_RE = re.compile(r'^[0-9]+[KMG]?$', re.IGNORECASE)

# Far above any real transfer, and low enough that the derived timeout's
# arithmetic stays in range.
MAX_MESSAGE_BYTES = 1024**4

log = globals.log

STAGED_FILE_PREFIX = 'cvs_topo_nic_'

DEFAULT_MESSAGE_SIZE = '64M'
DEFAULT_QUEUE_PAIRS = 4
DEFAULT_ITERATIONS = 10
DEFAULT_WARMUP_ITERATIONS = 3
# A fixed timeout cannot track the work: quick coverage on a large cluster
# measures far more pairs than full coverage on a small one. The default is
# therefore derived from the pairs actually generated, at a deliberately
# generous allowance -- a slower link or a larger message size only pushes the
# real cost one way, and a run killed at the wire discards every result.
SECONDS_PER_PAIR_ALLOWANCE = 3
MIN_RUN_TIMEOUT = 900

# Above any real configuration; keeps a typo out of the transfer file and the
# timeout arithmetic.
MAX_COUNT = 100000
# Purely a guard against an absurd configuration producing an effectively
# infinite timeout. It is set well clear of any real cluster -- a 256-node
# quick run estimates about 27 hours -- so reaching it means the settings,
# not the cluster, need attention. An explicit advanced.timeout overrides it.
MAX_DERIVED_TIMEOUT = 7 * 86400


def validate_threshold_pct(value):
    """Validate the outlier threshold, as a percentage of the cluster median.

    Checked here rather than where it is used: ``flag_outliers`` multiplies by
    it, so a string or None raises only after the whole matrix has been
    measured, throwing away a run that can take hours.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'flag_below_pct_of_median must be a number, got {value!r}')
    if not math.isfinite(value):
        raise ValueError(f'flag_below_pct_of_median must be finite, got {value!r}')
    if not 0 < value <= 100:
        raise ValueError(f'flag_below_pct_of_median must be above 0 and at most 100, got {value!r}')
    return value


def validate_nic_filter(value):
    """Validate the TransferBench NIC filter.

    The pattern is TransferBench's own regex, not Python's, so it is not
    compiled here; only the type is checked, because a non-string would be
    stringified into the command as something the tool cannot match, and
    every NIC would then be reported as one it does not list.
    """
    if value is None or value == '':
        return None
    if not isinstance(value, str):
        raise ValueError(f'nic_filter must be a string pattern, got {value!r}')
    return value


def validate_coverage(value):
    """Validate the coverage mode here rather than deep inside pair building.

    ``build_pairs`` rejects an unknown mode, but only after discovery has
    already queried every node.
    """
    if value not in nic_matrix.COVERAGE_CHOICES:
        raise ValueError(f'coverage must be one of {nic_matrix.COVERAGE_CHOICES}, got {value!r}')
    return value


def validate_optional_timeout(value):
    """Validate an explicitly configured timeout; ``None`` means derive it."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'timeout must be a number of seconds, got {value!r}')
    if value <= 0:
        raise ValueError(f'timeout must be greater than zero, got {value}')
    return value


def validate_count(config_key, value, minimum=1, maximum=MAX_COUNT):
    """Validate a whole-number setting that later reaches arithmetic.

    Same reason as the threshold: these feed the timeout estimate and the
    rendered command, so an unchecked string surfaces either as a crash
    part-way through a long run or as a nonsense value handed to
    TransferBench. Bounded above for the same reason: the timeout cap absorbs
    an absurd iteration count, but a queue-pair count goes into the transfer
    file unmediated, and no real run needs more than this.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{config_key} must be a whole number, got {value!r}')
    if value > maximum:
        raise ValueError(f'{config_key} must be at most {maximum}, got {value}')
    if value < minimum:
        raise ValueError(f'{config_key} must be at least {minimum}, got {value}')
    return value


def validate_message_size(value):
    """Validate the per-transfer byte count handed to TransferBench.

    The tool's own constraints, from its usage text: the count must be a
    multiple of 4 bytes, and 0 means "benchmark a range of sizes", which
    changes the shape of the output and would break the result count check.
    A K/M/G suffix is always a multiple of 4, so only a bare number is checked
    for that; zero is rejected whatever the suffix, since 0M is the same zero.

    The byte count is also bounded. Nothing downstream wants an unbounded
    integer: the timeout estimate divides by it in floating point, where a
    value of a few hundred digits raises OverflowError and takes the run down
    with a traceback instead of the cap that exists for exactly this.
    Rejecting here rather than remotely saves a staged run.
    """
    text = str(value).strip()
    if not _MESSAGE_SIZE_RE.fullmatch(text):
        raise ValueError(f'message_size must be digits with an optional K/M/G suffix, got {value!r}')
    suffixed = text[-1].upper() in ('K', 'M', 'G')
    count = int(text[:-1]) if suffixed else int(text)
    if count == 0:
        raise ValueError('message_size 0 makes TransferBench sweep a range of sizes; give an explicit size')
    if not suffixed and count % 4:
        raise ValueError(f'message_size must be a multiple of 4 bytes, got {value!r}')
    if _bytes_from_size(text) > MAX_MESSAGE_BYTES:
        raise ValueError(f'message_size must be at most {MAX_MESSAGE_BYTES} bytes (1 TiB), got {value!r}')
    return text


def build_settings(config_dict, cluster_dict=None):
    """Read the suite config into the values the run needs, rejecting bad input."""
    config = config_dict if isinstance(config_dict, dict) else {}
    advanced = config.get('advanced') if isinstance(config.get('advanced'), dict) else {}
    cluster_env = (cluster_dict or {}).get('env_vars')

    return {
        'coverage': validate_coverage(config.get('coverage', nic_matrix.COVERAGE_AUTO)),
        'flag_below_pct_of_median': validate_threshold_pct(
            config.get('flag_below_pct_of_median', nic_matrix.DEFAULT_FLAG_BELOW_PCT_OF_MEDIAN)
        ),
        'traffic_class': nic_matrix.resolve_traffic_class(config.get('traffic_class', 'auto'), cluster_env),
        'tb_binary': multirank.validate_binary_name('tb_binary', config.get('tb_binary', 'TransferBench')),
        'use_sudo': bool(config.get('use_sudo', False)),
        'transferbench_env': multirank.validate_extra_env(config.get('transferbench_env')),
        'nic_filter': validate_nic_filter(config.get('nic_filter')),
        'message_size': validate_message_size(advanced.get('message_size', DEFAULT_MESSAGE_SIZE)),
        'queue_pairs': validate_count('queue_pairs', advanced.get('queue_pairs', DEFAULT_QUEUE_PAIRS)),
        'iterations': validate_count('iterations', advanced.get('iterations', DEFAULT_ITERATIONS)),
        'warmup_iterations': validate_count(
            'warmup_iterations', advanced.get('warmup_iterations', DEFAULT_WARMUP_ITERATIONS), minimum=0
        ),
        'timeout': validate_optional_timeout(advanced.get('timeout')),
        'master_port': multirank.resolve_socket_master_port(advanced.get('master_port')),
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
        passes = int(settings.get('iterations', DEFAULT_ITERATIONS)) + int(
            settings.get('warmup_iterations', DEFAULT_WARMUP_ITERATIONS)
        )
        base_passes = DEFAULT_ITERATIONS + DEFAULT_WARMUP_ITERATIONS
        size = _bytes_from_size(settings.get('message_size', DEFAULT_MESSAGE_SIZE))
        base_size = _bytes_from_size(DEFAULT_MESSAGE_SIZE)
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

    pairs = nic_matrix.build_pairs(
        {node: inventory[node] for node in node_by_rank},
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
    problems = [f'{node}: {reason}' for node, reason in sorted(failures.items()) if node in ranked]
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

    def command_for_rank(rank, num_ranks, master_addr):
        node = node_by_rank[rank]
        env = dict(base_env)
        env.update(multirank.rank_env(rank, num_ranks, master_addr, settings['master_port']))
        return multirank.build_command(
            settings['tb_binary'],
            [paths[node], settings['message_size']],
            env,
            use_sudo=settings['use_sudo'],
            runtime_env_prefix=build_env_prefix(settings.get('transferbench_env')),
            sudo_argv0='cvs-topology-nic',
        )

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
