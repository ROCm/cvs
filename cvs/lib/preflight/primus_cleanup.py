"""Cleanup of Primus launches left on the nodes by the Node Smoke tiers.

Tier 1/2 (``node_smoke``) and Tier 3 (``preflight``) start Primus over SSH.  When
the SSH call times out or the suite is cut short, only the channel is closed: the
launcher and its torchrun workers keep running and keep their GPUs, and the next
GPU job inherits them.

Every launch exports this run's ID, which the launcher, its ``torchrun`` workers
and any double-forked children inherit.  The sweep kills only processes carrying
that ID, so another preflight run by the same account on the same nodes is left
alone.
"""

import shlex
import uuid

RUN_ID_ENV = "CVS_PREFLIGHT_RUN_ID"
INCOMPLETE_MARKER = "CVS_PRIMUS_CLEANUP_INCOMPLETE:"

_RUN_ID = uuid.uuid4().hex

# A launcher can fork a worker after the process list is taken and before it is
# killed, so the sweep re-scans until nothing is left.  The pause after each kill
# gives the driver time to release the GPUs.
_SWEEP_ATTEMPTS = 5
_SETTLE_SEC = 2

_CLEANUP_TIMEOUT_SEC = 60


def primus_run_id():
    """Return the ID that marks every Primus process launched by this CVS run."""
    return _RUN_ID


def primus_run_env_export():
    """Return the shell ``export`` that tags a Primus launch with this run's ID."""
    return f"export {RUN_ID_ENV}={primus_run_id()}"


def build_primus_cleanup_command(proc_root="/proc"):
    """Build the remote command that kills the Primus processes launched by this run.

    The match is on the whole ``NAME=value`` environment entry, read from
    ``<proc_root>/<pid>/environ``.  The running shell is never matched because the
    ID is only in its arguments, not in its environment.  ``proc_root`` is
    ``/proc`` on the nodes; it is a parameter so the command can be exercised
    against a fake process tree.

    The command always exits 0.  Processes that survive every attempt are reported
    by printing ``INCOMPLETE_MARKER`` followed by their PIDs.
    """
    entry = shlex.quote(f"{RUN_ID_ENV}={primus_run_id()}")
    root = shlex.quote(proc_root)
    scan = f"grep -lsaxzF {entry} {root}/[0-9]*/environ 2>/dev/null | sed -e 's#/environ$##' -e 's#.*/##'"
    return (
        f"for attempt in $(seq 1 {_SWEEP_ATTEMPTS}); do "
        f"pids=$({scan}); "
        '[ -z "$pids" ] && break; '
        f"kill -9 $pids 2>/dev/null; sleep {_SETTLE_SEC}; "
        "done; "
        f"pids=$({scan}); "
        f'[ -z "$pids" ] || echo "{INCOMPLETE_MARKER}$(echo $pids)"; '
        "true"
    )


def cleanup_primus_processes(handle, warn):
    """Kill this run's leftover Primus processes on every host of ``handle``.

    A failed or incomplete sweep is reported through ``warn`` per host and never
    raised, so it cannot mask the result of the run it follows.  The parallel
    handles return an SSH failure or an unreachable host as a result rather than
    raising, so the detailed results are checked for a non-zero exit code.
    """
    try:
        results = handle.exec(build_primus_cleanup_command(), timeout=_CLEANUP_TIMEOUT_SEC, detailed=True)
    except Exception as exc:
        warn(f"Primus process cleanup failed: {exc!r}")
        return

    if not isinstance(results, dict):
        return
    for host, result in results.items():
        if not isinstance(result, dict):
            continue
        output = str(result.get("output", ""))
        if result.get("exit_code") != 0:
            warn(f"Primus process cleanup failed on {host}: {output.strip()[:300]}")
        for line in output.splitlines():
            if INCOMPLETE_MARKER in line:
                pids = line.split(INCOMPLETE_MARKER, 1)[1].strip()
                warn(f"Primus process cleanup incomplete on {host}: PIDs still running: {pids}")
