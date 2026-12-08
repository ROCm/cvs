"""Launch scaffolding shared by the Primus runs Node Smoke starts over SSH.

Tier 1/2 (``node_smoke``) and Tier 3 (``preflight --host --gpu --network``) start torchrun on
every node and wait on the SSH call. Without help, a run that outlives that call keeps its
workers on the node and holding GPUs. This module gives each launch:

* a per-run tag exported into the remote environment, which every descendant inherits however
  it is detached, so cleanup can find the run's processes without matching command lines and
  without touching a concurrent run by the same user;
* a remote time bound a little under the SSH timeout, so Primus and its process group are
  stopped on the node and the run fails cleanly with its output instead of being abandoned
  mid-flight;
* a host-level cleanup that rescans and kills whatever is still tagged once the SSH call
  returns, and reports any pids it could not remove.
"""

import re
import shlex
import uuid

RUN_TAG_ENV = "CVS_PREFLIGHT_RUN_ID"
CLEANUP_GRACE_SEC = 3
CLEANUP_MAX_ATTEMPTS = 5
_KILL_SETTLE_SEC = 1
CLEANUP_TIMEOUT_SEC = 60

# Appended by CVS, not Primus: ParallelHandle._process_output (cvs/lib/parallel/phandle.py)
# adds it to a host's output when that host's result carries a pssh Timeout, which the SSH
# read timeout and the HTTP agent's timeout both raise. A timeout reported any other way,
# such as a nonzero exit from a wrapper on the node, does not produce it.
SSH_TIMEOUT_MARKER = "ABORT: Timeout Error in Host"

# Printed by the remote command itself when ``timeout`` stopped Primus (see ``bounded_run``).
REMOTE_TIMEOUT_MARKER = "CVS_PREFLIGHT_REMOTE_TIMEOUT"

# Printed by the remote command for every nonzero exit of the Primus launcher. exec_cmd_list
# returns only output, so this is the one way the exit status reaches the parser. It is printed
# after a newline of its own: a launcher whose last line has no trailing newline would otherwise
# swallow the marker into that line, and the line-anchored match below would miss it.
EXIT_MARKER = "CVS_PREFLIGHT_EXIT"
_EXIT_RE = re.compile(rf"^{EXIT_MARKER}=(\d+)\s*$", re.MULTILINE)

# Printed by the cleanup command with the pids still tagged after its last attempt.
SURVIVORS_MARKER = "CVS_PREFLIGHT_SURVIVORS"
_SURVIVORS_RE = re.compile(rf"^{SURVIVORS_MARKER}=(.*?)\s*$", re.MULTILINE)

_KILL_AFTER_SEC = 5
_SSH_MARGIN_SEC = 10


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

    Leaves the command's status in ``$rc``. Prints ``EXIT_MARKER=<rc>`` on a line of its own for
    any nonzero status, and also ``REMOTE_TIMEOUT_MARKER`` when ``timeout`` stopped it. Status
    124 (TERM) and 137 (KILL) alone do not prove that: an OOM-killed Primus also exits 137, so
    the marker needs the run to have lasted the full limit as well. Follow it with ``exit $rc``.

    ``timeout`` puts the command in its own process group and signals the whole group on expiry,
    which stops torchrun and its workers. Anything that detached itself from that group, or a run
    whose SSH channel dropped, is left to the tag sweep in ``cleanup_run``.
    """
    limit = remote_limit_sec(ssh_timeout)
    return (
        f"_cvs_t0=$(date +%s); "
        f"timeout -k {_KILL_AFTER_SEC} {limit} {command}; rc=$?; "
        f"_cvs_elapsed=$(( $(date +%s) - _cvs_t0 )); "
        f"if [ $rc -ne 0 ]; then printf '\\n{EXIT_MARKER}=%s\\n' \"$rc\"; fi; "
        f"if {{ [ $rc -eq 124 ] || [ $rc -eq 137 ]; }} && [ $_cvs_elapsed -ge {limit} ]; "
        f"then echo '{REMOTE_TIMEOUT_MARKER}'; fi"
    )


def timed_out(text):
    """True when the host's output shows the run was stopped by either timeout."""
    return REMOTE_TIMEOUT_MARKER in text or SSH_TIMEOUT_MARKER in text


def launcher_exit_code(text):
    """Nonzero exit status the launcher reported through ``EXIT_MARKER``, else None."""
    codes = [int(code) for code in _EXIT_RE.findall(text) if int(code) != 0]
    return codes[-1] if codes else None


def exit_reason(code):
    reason = f"Primus launcher exited with status {code}"
    if code > 128:
        reason += f" (killed by signal {code - 128}, for example by the OOM killer)"
    return reason


def timeout_reason(config_section):
    return (
        f"timed out before the Primus run exited; raise {config_section}.ssh_timeout if the run was still progressing"
    )


def build_cleanup_command(run_id, grace_sec=CLEANUP_GRACE_SEC, max_attempts=CLEANUP_MAX_ATTEMPTS):
    """Build the shell command that kills the processes of one launch on a node.

    Matches ``CVS_PREFLIGHT_RUN_ID=<run_id>`` as an exact entry in ``/proc/<pid>/environ``, so it
    reaches workers whatever their command line or session, and leaves other runs by the same
    user alone. The cleanup shell never carries the tag, so it cannot match itself.

    Each attempt rescans, so a worker forked between a scan and its kill is caught by the next
    one. The first attempt sends TERM and waits ``grace_sec``; later attempts send KILL. It stops
    as soon as nothing is tagged or after ``max_attempts``, and prints ``SURVIVORS_MARKER=<pids>``
    for anything still tagged at the end.
    """
    tag = shlex.quote(f"{RUN_TAG_ENV}={run_id}")
    scan = (
        f"scan() {{ grep -lazxF -- {tag} /proc/[0-9]*/environ 2>/dev/null | sed 's#/proc/\\([0-9]*\\)/environ#\\1#'; }}"
    )
    attempt = (
        f"n=0; while [ $n -lt {int(max_attempts)} ]; do "
        'pids=$(scan); [ -z "$pids" ] && break; '
        f"if [ $n -eq 0 ]; then sig=TERM; wait_sec={int(grace_sec)}; else sig=KILL; wait_sec={_KILL_SETTLE_SEC}; fi; "
        "for p in $pids; do kill -$sig $p 2>/dev/null; done; "
        "sleep $wait_sec; n=$((n+1)); done"
    )
    report = f'left=$(scan | tr "\\n" " "); if [ -n "${{left%% }}" ]; then echo "{SURVIVORS_MARKER}=$left"; fi'
    return f"{scan}; {attempt}; {report}; true"


def survivors(text):
    """Pids a node's cleanup output reports as still tagged, else an empty list."""
    found = _SURVIVORS_RE.findall(str(text))
    return found[-1].split() if found else []


def _result_fields(result):
    """(output, exit_code) of one host's detailed result, or (None, None) if it is not one."""
    if not isinstance(result, dict):
        return None, None
    return str(result.get("output") or ""), result.get("exit_code")


def cleanup_run(orch, hosts, run_id, log_warning):
    """Kill the processes of one launch that survived on ``hosts``.

    Runs on the host OS, like the launch through ``orch.all``: with the container backend
    ``orch.exec`` would run inside the container, where these processes do not exist, and
    raises when no container is running.

    ``hosts`` are the nodes the launch targeted. The cleanup uses a handle of its own over all
    of them (``exec_on_host_isolated``), because the shared handle skips nodes pruned as
    unreachable during the launch and those are the ones most likely to still hold GPU
    processes. A cleanup that raises is logged, not raised, and so is every node that did not
    run it, exited nonzero, or still had tagged processes after the last attempt.
    """
    try:
        out_dict = orch.exec_on_host_isolated(
            f"bash -c {shlex.quote(build_cleanup_command(run_id))}",
            hosts=hosts,
            timeout=CLEANUP_TIMEOUT_SEC,
            detailed=True,
            print_console=False,
        )
    except Exception as exc:
        log_warning(f"process cleanup failed: {exc!r}")
        return
    if not isinstance(out_dict, dict):
        out_dict = {}
    for host in hosts:
        output, exit_code = _result_fields(out_dict.get(host))
        if output is None:
            log_warning(f"process cleanup returned no result for {host}; tagged processes may remain")
            continue
        if exit_code != 0:
            tail = output.strip().splitlines()[-1] if output.strip() else "no output"
            log_warning(
                f"process cleanup did not complete on {host} (exit {exit_code}): {tail}; tagged processes may remain"
            )
        pids = survivors(output)
        if pids:
            log_warning(f"process cleanup left {len(pids)} process(es) running on {host}: pids {' '.join(pids)}")
