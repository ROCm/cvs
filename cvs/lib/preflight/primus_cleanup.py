"""Cleanup of Primus launches left on the nodes by the Node Smoke tiers.

Tier 1/2 (``node_smoke``) and Tier 3 (``preflight``) start Primus over SSH.  When
the SSH call times out or the suite is cut short, only the channel is closed: the
launcher and its torchrun workers keep running and keep their GPUs, and the next
GPU job inherits them.
"""

import shlex

# The trailing character of each pattern's first word is bracketed so that
# ``pkill -f`` cannot match the shell that is running this very command.  Workers
# are started by relative path, so they are matched on their ``main.py`` command
# line rather than on the Primus checkout.
_PROCESS_PATTERNS = (
    r"runner/[p]rimus-cli.*-- ([p]reflight|[n]ode_smoke)( |$)",
    r"[p]rimus/cli/main\.py ([p]reflight|[n]ode_smoke)",
    r"-m [p]rimus\.tools\.preflight\.node_smoke",
)

_CLEANUP_TIMEOUT_SEC = 60


def build_primus_cleanup_command():
    """Build the remote command that kills leftover Primus preflight/node_smoke processes."""
    kills = "; ".join(f"pkill -9 -f {shlex.quote(pattern)}" for pattern in _PROCESS_PATTERNS)
    return f"{kills}; sleep 2; true"


def cleanup_primus_processes(handle, warn):
    """Kill leftover Primus preflight/node_smoke processes on every host of ``handle``.

    A failed sweep is reported through ``warn`` and never raised, so it cannot mask
    the result of the run it follows.
    """
    try:
        handle.exec(build_primus_cleanup_command(), timeout=_CLEANUP_TIMEOUT_SEC)
    except Exception as exc:
        warn(f"Primus process cleanup failed: {exc!r}")
