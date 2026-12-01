"""Multi-rank TransferBench invocation shared by preflight and topology.

TransferBench's socket-comm mode needs one process per node, each carrying its
own ``TB_RANK`` and a common ``TB_MASTER_ADDR``. The rank bookkeeping, shell
quoting, sudo wrapping and exit-code recovery are identical for every caller,
so they live here rather than in any one suite.
"""

import os
import re
import shlex

DEFAULT_SOCKET_MASTER_PORT = 31337

# Callers that need a port distinct from the preflight default read it from the
# environment; preflight keeps passing its configured value so its behaviour is
# unchanged by this module.
SOCKET_MASTER_PORT_ENV = 'CVS_TOPO_TB_PORT'

# Appended to every per-node command so the exit code survives a parallel SSH
# layer that discards it.
EXIT_SENTINEL = '__TB_SMOKE_EXIT__'
EXIT_SENTINEL_RE = re.compile(re.escape(EXIT_SENTINEL) + r'\s*=\s*(?P<code>-?\d+)\s*$', re.MULTILINE)

_ENV_VAR_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

# The sentinel is echoed inside double quotes and later matched as a regex, so
# it is held to characters that are inert in both.
_SENTINEL_RE = re.compile(r'^[A-Za-z0-9_]+$')


def validate_binary_name(config_key, value):
    """Validate a configured executable name or path."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{config_key} must be a non-empty string')
    return value.strip()


def validate_extra_env(extra_env):
    """Validate runtime environment supplied for the TransferBench process.

    Restricting keys to shell environment variable names prevents a config key
    from changing command syntax before quoting is applied.
    """
    if extra_env is None:
        return {}
    if not isinstance(extra_env, dict):
        raise ValueError('extra_env must be a mapping of environment variable names to values')

    normalized = {}
    for key, value in extra_env.items():
        if not isinstance(key, str) or not _ENV_VAR_NAME_RE.fullmatch(key):
            raise ValueError(f'Invalid environment variable name in extra_env: {key!r}')
        if value is None:
            raise ValueError(f'extra_env[{key!r}] must not be null')
        normalized[key] = str(value)
    return normalized


def resolve_socket_master_port(configured=None, environ=None):
    """Resolve the socket-comm master port.

    The environment wins so an operator can move the port off a busy one
    without editing config.
    """
    env = os.environ if environ is None else environ
    raw = env.get(SOCKET_MASTER_PORT_ENV)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = configured
    if raw is None:
        return DEFAULT_SOCKET_MASTER_PORT
    try:
        port = int(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(f'TransferBench master port must be an integer, got {raw!r}')
    if not 1 <= port <= 65535:
        raise ValueError(f'TransferBench master port must be between 1 and 65535, got {port}')
    return port


def sudo_executable_argument(executable):
    """Render an executable argument that remains valid after ``sudo``.

    ``sudo`` may replace PATH with ``secure_path``. A configured path is
    already independent of PATH; a bare executable name is resolved by the
    outer SSH shell instead, while the cluster-file environment is still in
    effect.
    """
    if '/' in executable:
        return shlex.quote(executable)
    return f'"$(command -v {shlex.quote(executable)})"'


def rank_env(rank, num_ranks, master_addr, master_port=DEFAULT_SOCKET_MASTER_PORT):
    """Socket-comm environment for one rank, empty for a single-rank run."""
    if num_ranks <= 1:
        return {}
    return {
        'TB_NUM_RANKS': str(num_ranks),
        'TB_RANK': str(rank),
        'TB_MASTER_ADDR': str(master_addr),
        'TB_MASTER_PORT': str(master_port),
    }


def render_env_assignments(env):
    """Render ``KEY=VALUE`` assignments, quoting every value.

    A name cannot be quoted, because a quoted word is no longer an assignment,
    so an invalid one is rejected here. This repeats the check callers make on
    their own config because this is the point where the text becomes shell
    syntax, and not every caller validates.
    """
    rendered = []
    for key, value in env.items():
        if not isinstance(key, str) or not _ENV_VAR_NAME_RE.fullmatch(key):
            raise ValueError(f'Invalid environment variable name: {key!r}')
        rendered.append(f'{key}={shlex.quote(str(value))}')
    return rendered


class DispatchRefused(ValueError):
    """The dispatch will not start, and no rank has run.

    Its own class so a caller can report it as one more way the run produced
    no results, instead of letting it escape and abandon a run mid-flight.
    Still a ValueError, because that is what callers written before it was
    named already handle.
    """


class LaunchCapacityError(DispatchRefused):
    """The parallel layer cannot start every rank of a collective at once."""


class RankSetChanged(DispatchRefused):
    """A node named in the caller's rank set is no longer reachable."""


def build_command(
    binary,
    args,
    env,
    use_sudo=False,
    runtime_env_prefix='',
    sentinel=EXIT_SENTINEL,
    sudo_argv0='transferbench',
):
    """Render a complete shell command for one TransferBench rank.

    Environment assignments are placed **inside** the inner shell so the
    privileged child sees them; ``sudo`` otherwise sanitizes the calling
    shell's environment. The sentinel line lets the orchestrator recover the
    binary's exit code from stdout.

    Every interpolated value is quoted or validated, except
    ``runtime_env_prefix``, which is shell code by contract: pass only text
    built by ``build_env_prefix``, never a raw configured value.
    """
    if not isinstance(sentinel, str) or not _SENTINEL_RE.fullmatch(sentinel):
        raise ValueError(f'Invalid exit sentinel: {sentinel!r}')
    env_inline = ' '.join(render_env_assignments(env)).strip()

    # A command name must be resolved before sudo applies secure_path, so the
    # resolved path is passed as $1 to the privileged shell.
    invocation_binary = '"$1"' if use_sudo else shlex.quote(binary)
    binary_invocation = ' '.join([invocation_binary] + [shlex.quote(str(arg)) for arg in args]).strip()

    inner = f'{env_inline} {binary_invocation}' if env_inline else binary_invocation
    if runtime_env_prefix:
        inner = f'{runtime_env_prefix}; {inner}'
    inner_with_sentinel = f'{inner}; echo "{sentinel}=$?"'
    if use_sudo:
        # argv0 is quoted like every other interpolation: an unquoted value
        # containing a space would split, pushing the binary out of $1.
        argv0 = shlex.quote(str(sudo_argv0))
        return f'sudo bash -c {shlex.quote(inner_with_sentinel)} {argv0} {sudo_executable_argument(binary)}'
    return f'bash -c {shlex.quote(inner_with_sentinel)}'


def extract_exit_code(output, sentinel_re=EXIT_SENTINEL_RE):
    """Return the exit code echoed by the sentinel, or None when absent."""
    if not isinstance(output, str):
        return None
    match = None
    for match in sentinel_re.finditer(output):
        pass
    if match is None:
        return None
    return int(match.group('code'))


def resolve_master_node(reachable_hosts, preferred=None):
    """Pick the rank-0 node, preferring a caller-supplied one when reachable."""
    hosts = list(reachable_hosts)
    if preferred and preferred in hosts:
        return preferred
    if hosts:
        return sorted(hosts)[0]
    return None


def rank_order(reachable_hosts, master):
    """Order nodes by rank: master is rank 0, the rest follow sorted."""
    return [master] + sorted(host for host in reachable_hosts if host != master)


def launch_capacity_shortfall(handle, host_count):
    """Explain why these hosts cannot all be launched at once, or return None.

    Only process-sharded execution can queue a rank: it runs shards through a
    pool of worker processes, and a shard that does not get a worker waits,
    which is fine for independent commands and fatal for a collective one.
    Every other mode runs the whole fan-out in this process, so nothing can
    be held back.

    Whether that mode is in use is asked of the handle rather than re-derived
    from the environment. The handle decides it from its own config *and* its
    transport -- an HTTP agent, which is what managed compute uses, never
    shards however the environment is tuned -- so recomputing the answer here
    would both miss a real shortfall under a config override and refuse
    launches that were never at risk.

    The count is every reachable host, not just the ranked ones: shards are
    cut over the whole host list, so a rank can sit in a queued shard even
    when few hosts carry ranks. That makes the check conservative rather than
    exact, which is the right direction for a deadlock.
    """
    if getattr(handle, 'sharder', None) is None:
        return None
    config = getattr(handle, 'config', None)
    per_shard = getattr(config, 'hosts_per_shard', None)
    workers = getattr(config, 'max_workers', None)
    if not isinstance(per_shard, int) or not isinstance(workers, int):
        # Nothing legible to judge by. This guard's false positive refuses a
        # launch that would have worked, which is worse than the rare case it
        # catches, so anything it cannot read is let through.
        return None
    per_shard = max(1, per_shard)
    shards = -(-host_count // per_shard)
    if shards <= workers:
        return None
    return (
        f'{host_count} reachable hosts span {shards} SSH shards but only {workers} can run at once, '
        f'so a rank in a queued shard would never start while the started ranks wait for it. '
        f'Raise CVS_HOSTS_PER_SHARD (currently {per_shard}) or CVS_WORKERS_PER_CPU to launch every rank together.'
    )


def dispatch_multi_rank(orch, command_for_rank, timeout=None, preferred_master=None, hosts=None, executor=None):
    """Start one rank per participating node in a single parallel call.

    ``command_for_rank(rank, num_ranks, master_addr)`` renders one rank's shell
    command. All ranks must start together for the socket-comm bootstrap to
    complete, hence a single ``exec_cmd_list``.

    ``hosts`` is the rank order itself, not a set: element 0 is rank 0, and
    the sequence is used exactly as given. A caller whose payload addresses
    ranks by number (a TransferBench transfer file does) must pass the same
    sequence it numbered against, or the ranks it names resolve to other
    hosts; an unordered container cannot express that and is refused. Nodes
    outside it run a no-op and are left out of the result. Omitting it gives
    every reachable node a rank, ordered by ``rank_order``.

    ``executor`` is the handle the rank commands run through, and defaults to
    ``orch.all`` -- the bare-host handle, which is not container-aware. A
    caller whose discovery and staging go through the orchestrator's public
    interface must pass ``orch`` here, or the ranks run on the host while the
    file they read was staged inside the container. Preflight keeps the host
    handle because the rest of its probes use it too, and splitting the two
    would leave it reading a container's file from outside.

    This returns raw per-rank output; it does not interpret completion or
    success. ``exec_cmd_list`` discards exit codes, so a caller must recover
    completion from a sentinel embedded in the command ``command_for_rank``
    builds (``build_command`` already appends one) and must not treat
    non-empty output as success on its own.
    """
    reachable = list(orch.all.reachable_hosts)
    if not reachable:
        return {}
    # Every caller of this function is running the same socket-comm
    # collective, whether or not it numbers its own ranks, so the guard is
    # not keyed on that: the preflight smoketest dispatches the same way and
    # deadlocks the same way.
    shortfall = launch_capacity_shortfall(orch.all, len(reachable))
    if shortfall:
        # Socket-comm is collective: rank 0 waits for every other rank before
        # any transfer starts. If the parallel layer can only run some shards
        # at a time, the ranks in a queued shard never start, the started
        # ranks wait for them, and the whole call dies at its timeout with no
        # results. Refusing up front turns a silent multi-hour hang into a
        # message naming the setting to change.
        raise LaunchCapacityError(shortfall)
    if hosts is not None:
        # A set or a dict view has no element 0 to honour, so a caller that
        # passes one gets a rank order chosen by iteration order -- the same
        # silent mismatch the check below refuses, but surfacing as wrong
        # measurements instead of an error.
        if not isinstance(hosts, (list, tuple)):
            raise TypeError(f'hosts must be an ordered sequence of nodes, got {type(hosts).__name__}')
        if preferred_master is not None and hosts and preferred_master != hosts[0]:
            # Both say who rank 0 is; honouring either silently would
            # contradict the other, and the caller's numbering is already
            # baked into whatever it staged.
            raise ValueError(
                f'preferred_master {preferred_master!r} contradicts the given rank order, whose rank 0 is {hosts[0]!r}'
            )
        # The caller numbered these ranks and may already have staged a file
        # against that numbering. Re-deriving the order here would let a node
        # pruned in the window between the two shift every later rank, so the
        # file would name ranks belonging to other hosts. Refuse instead, and
        # say so, rather than leaving TransferBench to reject a dangling rank.
        lost = sorted(host for host in hosts if host not in set(reachable))
        if lost:
            raise RankSetChanged(
                f'{", ".join(lost)} stopped being reachable after the ranks were numbered, '
                'so the staged transfer file no longer matches the rank set'
            )
        ordered = list(hosts)
        if not ordered:
            return {}
        # rank_order puts the master first, which is how the caller numbered.
        master = ordered[0]
    else:
        participants = list(reachable)
        master = resolve_master_node(participants, preferred_master)
        if not master:
            return {}
        ordered = rank_order(participants, master)
    num_ranks = len(ordered)
    per_node = {}
    for rank, node in enumerate(ordered):
        per_node[node] = {
            'command': command_for_rank(rank, num_ranks, master),
            'output': '',
            'rank': rank,
        }

    # exec_cmd_list aligns commands to reachable_hosts positionally, so the
    # list is rebuilt in that order rather than in rank order. A reachable
    # host with no rank still needs its slot, and runs nothing.
    no_rank = [host for host in reachable if host not in per_node]
    cmd_by_reachable = [per_node[host]['command'] if host in per_node else 'true' for host in reachable]
    runner = executor if executor is not None else orch.all
    out_dict = runner.exec_cmd_list(cmd_by_reachable, timeout=timeout, print_console=False)
    for host, output in out_dict.items():
        # A host that ran the no-op has no result to report.
        if host in no_rank:
            continue
        if host not in per_node:
            # Not one of the ranks: the parallel layer appends every pruned
            # host to the result dict, carrying its unreachable marker. The
            # output is kept rather than dropped, but the record says it has
            # no rank, so a caller judging each rank's completion can tell it
            # apart from a rank that failed instead of reading it as one.
            per_node[host] = {'command': '', 'output': output, 'rank': None}
        per_node[host]['output'] = output
    return per_node
