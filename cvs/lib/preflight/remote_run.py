"""Launch scaffolding shared by the Primus runs Node Smoke starts over SSH.

Tier 1/2 (``node_smoke``) and Tier 3 (``preflight --host --gpu --network``) start torchrun on
every node and wait on the SSH call. Without help, a run that outlives that call keeps its
workers on the node and holding GPUs. This module gives each launch:

* a per-run tag exported into the remote environment, which every descendant inherits however
  it is detached, so cleanup can find the run's processes without matching command lines and
  without touching a concurrent run by the same user;
* a remote time bound a little under the SSH timeout, so Primus is stopped on the node and the
  run fails cleanly with its output instead of being abandoned mid-flight;
* a host-level cleanup that kills whatever is still tagged once the SSH call returns.
"""

import shlex
import uuid

RUN_TAG_ENV = "CVS_PREFLIGHT_RUN_ID"
CLEANUP_GRACE_SEC = 3
CLEANUP_TIMEOUT_SEC = 60

# Appended by CVS, not Primus: ParallelHandle._process_output (cvs/lib/parallel/phandle.py)
# adds it to a host's output when that host's result carries a pssh Timeout, which the SSH
# read timeout and the HTTP agent's timeout both raise. A timeout reported any other way,
# such as a nonzero exit from a wrapper on the node, does not produce it.
SSH_TIMEOUT_MARKER = "ABORT: Timeout Error in Host"

# Printed by the remote command itself when ``timeout`` stopped Primus (see ``bounded_run``).
REMOTE_TIMEOUT_MARKER = "CVS_PREFLIGHT_REMOTE_TIMEOUT"

_KILL_AFTER_SEC = 5
_SSH_MARGIN_SEC = 10

# torchrun workers can outlive a dropped SSH channel, so the remote shell signals its process
# group on exit. TERM gets a no-op handler rather than being ignored: a handler is reset to
# default across exec, so the workers still die on TERM, while the shell survives its own kill
# and keeps the preflight exit status.
REMOTE_EXIT_TRAP = "trap ':' TERM; trap 'trap : TERM; kill 0' EXIT"


def new_run_id():
    return uuid.uuid4().hex


def run_tag_export(run_id):
    """Shell line that tags every process the launch spawns."""
    return f"export {RUN_TAG_ENV}={shlex.quote(run_id)}"


def remote_limit_sec(ssh_timeout):
    """Seconds the remote command may run, leaving room under the SSH timeout to finish cleanly."""
    ssh_timeout = int(ssh_timeout)
    return max(1, ssh_timeout // 2, ssh_timeout - _SSH_MARGIN_SEC)


def bounded_run(command, ssh_timeout):
    """Wrap ``command`` so ``timeout`` stops it before the SSH call gives up.

    Leaves the command's status in ``$rc`` and prints ``REMOTE_TIMEOUT_MARKER`` when ``timeout``
    stopped it (124 on TERM, 137 when it needed KILL). Follow it with ``exit $rc``.
    """
    limit = remote_limit_sec(ssh_timeout)
    return (
        f"timeout -k {_KILL_AFTER_SEC} {limit} {command}; rc=$?; "
        f"if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then echo '{REMOTE_TIMEOUT_MARKER}'; fi"
    )


def with_exit_trap(command):
    return f"{REMOTE_EXIT_TRAP}; {command}"


def timed_out(text):
    """True when the host's output shows the run was stopped by either timeout."""
    return REMOTE_TIMEOUT_MARKER in text or SSH_TIMEOUT_MARKER in text


def timeout_reason(config_section):
    return (
        f"timed out before the Primus run exited; raise {config_section}.ssh_timeout if the run was still progressing"
    )


def build_cleanup_command(run_id, grace_sec=CLEANUP_GRACE_SEC):
    """Build the shell command that kills the processes of one launch on a node.

    Matches ``CVS_PREFLIGHT_RUN_ID=<run_id>`` as an exact entry in ``/proc/<pid>/environ``, so it
    reaches workers whatever their command line or session, and leaves other runs by the same
    user alone. The cleanup shell never carries the tag, so it cannot match itself.
    """
    tag = shlex.quote(f"{RUN_TAG_ENV}={run_id}")
    scan = (
        f"scan() {{ grep -lazxF -- {tag} /proc/[0-9]*/environ 2>/dev/null | sed 's#/proc/\\([0-9]*\\)/environ#\\1#'; }}"
    )
    term = "for p in $(scan); do kill -TERM $p 2>/dev/null; done"
    kill = "for p in $(scan); do kill -KILL $p 2>/dev/null; done"
    return f"{scan}; {term}; sleep {grace_sec}; {kill}; true"


def cleanup_run(orch, hosts, run_id, log_warning):
    """Kill the processes of one launch that survived on ``hosts``.

    Runs on the host OS, like the launch through ``orch.all``: with the container backend
    ``orch.exec`` would run inside the container, where these processes do not exist, and
    raises when no container is running. A failed cleanup is logged, not raised.
    """
    try:
        orch.exec_on_host(
            f"bash -c {shlex.quote(build_cleanup_command(run_id))}",
            hosts=hosts,
            timeout=CLEANUP_TIMEOUT_SEC,
            print_console=False,
        )
    except Exception as exc:
        log_warning(f"process cleanup failed: {exc!r}")
