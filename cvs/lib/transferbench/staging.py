"""Stage a generated TransferBench input file on cluster nodes.

TransferBench reads its transfer list from a file that every rank must be able
to open, so the file is created on each node rather than shipped from the head.
"""

import posixpath
import re
import shlex

from cvs.lib import globals

log = globals.log

# The prefix is quoted where it is interpolated, and held to characters that
# cannot alter the command even unquoted, so neither gate stands alone. A
# leading hyphen is excluded too: that is not shell syntax, but mktemp would
# read it as one of its own options.
_PREFIX_RE = re.compile(r'^[A-Za-z0-9_.][A-Za-z0-9_.-]*$')

# exec_cmd_list discards exit codes, so removal and appends report their own.
REMOVE_SENTINEL = '__CVS_TB_RM__'
APPEND_SENTINEL = '__CVS_TB_APPEND__'

# Linux caps one argv entry at MAX_ARG_STRLEN (128 KiB) however large ARG_MAX
# is, and the whole command is one `bash -c` argument. The budget is measured
# on the *quoted* bytes rather than the raw text, so content that quotes badly
# costs chunks instead of overrunning the cap.
#
# It bounds the chunk alone, not the command it lands in: the first chunk is
# embedded in the mktemp/trap/printf wrapper and the rest in an append, which
# is why the budget is not the full cap.
MAX_ARG_STRLEN = 128 * 1024

# The binding limit is the transport, not the kernel: libssh2 caps an SSH
# exec request at roughly 30 KB (see Pssh.upload_file), well below
# MAX_ARG_STRLEN. A command sized for the kernel limit is accepted by the
# container and HTTP-agent backends and silently too large over SSH, which
# is the shipped default -- so the smallest limit of any transport is the
# one that counts.
SSH_EXEC_REQUEST_LIMIT = 30 * 1024

# What the wrapper around the content needs: mktemp, the trap, printf, the
# staged path and the sentinel. It is a flat allowance, so it covers the
# container backend's re-quoting only for content that quotes cheaply --
# which transfer files do, carrying no quotes at all. Content that is itself
# quote-heavy expands multiplicatively through a second layer and can still
# exceed the transport cap; sizing for that needs a different model.
COMMAND_WRAPPER_RESERVE = 6 * 1024
MAX_QUOTED_CONTENT_BYTES = min(MAX_ARG_STRLEN, SSH_EXEC_REQUEST_LIMIT) - COMMAND_WRAPPER_RESERVE

# The staged path is echoed behind a marker because a login shell may print a
# banner or MOTD ahead of the command's own output.
PATH_MARKER = '__CVS_TB_PATH__'


def _validate_prefix(prefix):
    if not isinstance(prefix, str) or not _PREFIX_RE.fullmatch(prefix):
        raise ValueError(f'Staged file prefix must match {_PREFIX_RE.pattern}, got {prefix!r}')
    return prefix


def _validate_path(path, prefix):
    """Reject anything that is not the private file we just asked mktemp for."""
    if not path or '\n' in path:
        return False
    if not posixpath.isabs(path):
        return False
    return posixpath.basename(path).startswith(prefix)


def _extract_path(output):
    """Pull the marked path out of a node's output, ignoring any banner."""
    if not isinstance(output, str):
        return ''
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith(PATH_MARKER + '|'):
            return line[len(PATH_MARKER) + 1 :]
    return ''


def _quoted_size(text):
    return len(shlex.quote(text).encode())


def _split_for_argv(content, budget=MAX_QUOTED_CONTENT_BYTES):
    """Split content into pieces small enough to quote into one command.

    A cluster-sized transfer file passes MAX_ARG_STRLEN on its own, so it is
    written in bounded appends rather than embedded whole. Each append is one
    parallel round across the cluster, so the pieces are as large as the cap
    allows: measuring the quoted bytes is what makes a large piece safe, since
    the expansion is accounted for rather than guessed at.
    """
    if not content:
        return ['']
    chunks = []
    start = 0
    # Seeded from the previous chunk's measured expansion, not the whole
    # remainder, which would re-quote everything unsent on every pass. The
    # seed is a ratio rather than the last span so a region that quotes
    # expensively does not cap every chunk after it.
    span = len(content)
    while start < len(content):
        end = min(len(content), start + span)
        size = _quoted_size(content[start:end])
        while size > budget and end > start + 1:
            # Shrink in proportion to the overshoot rather than one character
            # at a time; a 10 MB file would otherwise take millions of passes.
            end = start + max(1, int((end - start) * budget / size))
            size = _quoted_size(content[start:end])
        chunks.append(content[start:end])
        span = max(1, int((end - start) * budget / max(size, 1)))
        start = end
    return chunks


def stage_file(orch, content, prefix, timeout=30):
    """Write ``content`` to a private 0600 temp file on every reachable node.

    Returns ``(paths_by_host, failures_by_host)``. A node that fails to stage is
    reported rather than raised so one bad node does not stop the run; the
    caller decides what that means for its results.

    ``timeout`` bounds each parallel round, not the whole call: content larger
    than one command is written in several appends, so a large transfer file
    takes that long per round in the worst case.
    """
    _validate_prefix(prefix)
    if not isinstance(content, str):
        raise ValueError('Staged file content must be a string')

    chunks = _split_for_argv(content)

    # umask 077 plus a random name means another user cannot pre-place or
    # redirect the file. The trap removes it if anything after mktemp fails
    # (e.g. a quota) or the session is dropped (bash also runs an EXIT trap
    # on SIGHUP/SIGTERM/SIGINT; only an unconditional kill bypasses it), and
    # is disarmed only once the file is written and its path reported.
    cmd = (
        '(umask 077 && f=$(mktemp -p "${TMPDIR:-/tmp}" ' + shlex.quote(prefix + 'XXXXXXXXXX') + ')'
        ' && trap \'rm -f -- "$f"\' EXIT'
        f' && printf %s {shlex.quote(chunks[0])} > "$f"'
        f' && printf \'{PATH_MARKER}|%s\\n\' "$f"'
        ' && trap - EXIT)'
    )
    result = orch.exec(cmd, timeout=timeout, detailed=True, print_console=False)

    paths = {}
    failures = {}
    for host, res in (result or {}).items():
        if not isinstance(res, dict) or res.get('exit_code') != 0:
            failures[host] = f'could not create staged file: {res!r}'
            continue
        path = _extract_path(res.get('output'))
        if not _validate_path(path, prefix):
            failures[host] = f'staged file path failed validation: {path!r}'
            continue
        paths[host] = path

    if len(chunks) > 1:
        log.info('staging %d bytes in %d rounds, each bounded by %ss', len(content), len(chunks), timeout)
    try:
        for index, chunk in enumerate(chunks[1:], start=2):
            if not paths:
                break
            paths, append_failures = _append_chunk(orch, paths, chunk, index, len(chunks), timeout)
            failures.update(append_failures)
    except BaseException:
        # BaseException, not Exception: a Ctrl-C during a multi-round stage is
        # exactly when this matters, and KeyboardInterrupt would otherwise skip
        # the cleanup below.
        # The first command disarmed its own EXIT trap as soon as it reported
        # the path, so nothing on the node will remove these now. The caller
        # never binds a return value when this raises, which leaves the files
        # referenced nowhere -- so they are removed here, and named if they
        # cannot be.
        _discard_staged(orch, paths, timeout)
        raise
    return paths, failures


def _discard_staged(orch, paths_by_host, timeout):
    """Best-effort cleanup on a path that is about to lose its only record."""
    if not paths_by_host:
        return
    try:
        leaked = remove_files(orch, paths_by_host, timeout=timeout)
    except Exception as exc:
        # Raised here it would replace the error that brought us in.
        leaked = sorted(paths_by_host)
        log.warning('staged files could not be removed (%s)', exc)
    for host in leaked:
        log.error('%s: staged file %s was left behind and must be removed by hand', host, paths_by_host[host])


def _append_chunk(orch, paths_by_host, chunk, index, total, timeout):
    """Append one chunk to each host's staged file.

    A host whose append fails keeps a half-written file that the first
    command's trap no longer guards, so it is removed here rather than left
    for a caller that has already been told the host failed.
    """
    hosts = list(orch.all.reachable_hosts)
    # exec_cmd_list pairs commands to reachable_hosts positionally, so a host
    # with nothing staged still needs its slot and runs a no-op.
    cmd_list = [
        f'printf %s {shlex.quote(chunk)} >> {shlex.quote(paths_by_host[host])}; echo "{APPEND_SENTINEL}=$?"'
        if host in paths_by_host
        else 'true'
        for host in hosts
    ]
    out_dict = orch.exec_cmd_list(cmd_list, timeout=timeout, print_console=False) or {}

    kept = {}
    failures = {}
    for host, path in paths_by_host.items():
        output = out_dict.get(host)
        if isinstance(output, str) and f'{APPEND_SENTINEL}=0' in output:
            kept[host] = path
            continue
        failures[host] = f'could not write staged file (chunk {index} of {total})'
    if failures:
        leaked = remove_files(orch, {host: paths_by_host[host] for host in failures}, timeout=timeout)
        # Saying only "the write failed" would hide a file still sitting on the
        # node, which is the part a caller may have to clean up by hand.
        for host in leaked:
            failures[host] += f'; the partial file {paths_by_host[host]} could not be removed'
            # Logged as well as returned: this host is about to be dropped from
            # kept, and if a later round raises, the failures dict never reaches
            # the caller -- leaving the file named nowhere.
            log.error('%s: staged file %s was left behind and must be removed by hand', host, paths_by_host[host])
    return kept, failures


def remove_files(orch, paths_by_host, timeout=30):
    """Delete staged files. Returns the hosts whose removal could not be confirmed."""
    if not paths_by_host:
        return []
    hosts = list(orch.all.reachable_hosts)
    if not hosts:
        # Nothing could be attempted, so every staged file is still out there;
        # saying "nothing outstanding" would lose the paths a retry needs.
        return sorted(paths_by_host)

    # exec_cmd_list pairs commands to reachable_hosts positionally; hosts with
    # nothing staged still need a slot. It also discards exit codes, so each
    # removal echoes its own status.
    cmd_list = []
    for host in hosts:
        path = paths_by_host.get(host)
        cmd_list.append(f'rm -f -- {shlex.quote(path)}; echo "{REMOVE_SENTINEL}=$?"' if path else 'true')

    out_dict = orch.exec_cmd_list(cmd_list, timeout=timeout, print_console=False)
    remaining = []
    for host in paths_by_host:
        output = (out_dict or {}).get(host)
        if not isinstance(output, str) or f'{REMOVE_SENTINEL}=0' not in output:
            remaining.append(host)
    return remaining
