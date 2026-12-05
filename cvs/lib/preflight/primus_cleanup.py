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

_RUN_ID = uuid.uuid4().hex

_CLEANUP_TIMEOUT_SEC = 60


def primus_run_id():
    """Return the ID that marks every Primus process launched by this CVS run."""
    return _RUN_ID


def primus_run_env_export():
    """Return the shell ``export`` that tags a Primus launch with this run's ID."""
    return f"export {RUN_ID_ENV}={primus_run_id()}"


def build_primus_cleanup_command():
    """Build the remote command that kills the Primus processes launched by this run.

    The match is on the whole ``NAME=value`` environment entry, read from
    ``/proc/<pid>/environ``.  The running shell is never matched because the ID is
    only in its arguments, not in its environment.
    """
    entry = shlex.quote(f"{RUN_ID_ENV}={primus_run_id()}")
    return (
        f"pids=$(grep -lsaxzF {entry} /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3); "
        '[ -z "$pids" ] || kill -9 $pids 2>/dev/null; '
        "sleep 2; true"
    )


def cleanup_primus_processes(handle, warn):
    """Kill this run's leftover Primus processes on every host of ``handle``.

    A failed sweep is reported through ``warn`` and never raised, so it cannot mask
    the result of the run it follows.
    """
    try:
        handle.exec(build_primus_cleanup_command(), timeout=_CLEANUP_TIMEOUT_SEC)
    except Exception as exc:
        warn(f"Primus process cleanup failed: {exc!r}")
