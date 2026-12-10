"""Stops the processes one PyTorch training launch started.

job.py sends this file's text to the container as ``python3 -c <source> <variable> <run id>``,
so it may import only the standard library.

A process belongs to the launch when its environment holds the launch's run id. The command
line is not used: a child that never receives ``--output`` is still part of the launch, and an
unrelated process that merely reads the run's artifact is not. The process running this script
is never matched, because its own environment does not carry the id.
"""

import os
import signal
import sys
import time

POLLS_PER_SIGNAL = 20
POLL_INTERVAL_S = 0.25


def owned_pids(variable, run_id, proc_root="/proc"):
    """Return the pids whose environment sets ``variable`` to exactly ``run_id``."""
    marker = f"{variable}={run_id}".encode()
    own = str(os.getpid())
    pids = []
    for entry in os.listdir(proc_root):
        if not entry.isdigit() or entry == own:
            continue
        try:
            with open(f"{proc_root}/{entry}/environ", "rb") as handle:
                environment = handle.read().split(b"\0")
        except OSError:
            continue
        if marker in environment:
            pids.append(int(entry))
    return pids


class PidfdSignaller:
    """Signals one process through a pidfd, which names that process for as long as it is held.

    A bare pid can be reused by another process after it was checked, so the signal could
    land on the wrong process. A pidfd cannot be redirected that way.
    """

    def pin(self, pid):
        try:
            return os.pidfd_open(pid)
        except OSError:
            return None

    def signal(self, token, sig):
        signal.pidfd_send_signal(token, sig)

    def release(self, token):
        os.close(token)


def _carries(pid, variable, run_id, proc_root):
    try:
        with open(f"{proc_root}/{pid}/environ", "rb") as handle:
            return f"{variable}={run_id}".encode() in handle.read().split(b"\0")
    except OSError:
        return False


def _pin_owned(variable, run_id, proc_root, signaller):
    """Pin each process of the run and confirm ownership through the pin.

    The check runs again after the pin is taken: a process that was pinned under the id
    is signalled only if it still carries it, and the pin keeps it the same process.
    """
    pinned = []
    own = str(os.getpid())
    for entry in os.listdir(proc_root):
        if not entry.isdigit() or entry == own or not _carries(entry, variable, run_id, proc_root):
            continue
        token = signaller.pin(int(entry))
        if token is None:
            continue
        if _carries(entry, variable, run_id, proc_root):
            pinned.append((int(entry), token))
        else:
            signaller.release(token)
    return pinned


def _signal_and_wait(variable, run_id, sig, proc_root, signaller, sleep):
    for _pid, token in _pin_owned(variable, run_id, proc_root, signaller):
        try:
            signaller.signal(token, sig)
        except OSError:
            pass
        finally:
            signaller.release(token)
    for _ in range(POLLS_PER_SIGNAL):
        if not owned_pids(variable, run_id, proc_root):
            return True
        sleep(POLL_INTERVAL_S)
    return not owned_pids(variable, run_id, proc_root)


def stop(variable, run_id, proc_root="/proc", signaller=None, sleep=time.sleep):
    """Ask the launch's processes to exit, then force them. True once none is left."""
    signaller = signaller or PidfdSignaller()
    if not owned_pids(variable, run_id, proc_root):
        return True
    if _signal_and_wait(variable, run_id, signal.SIGTERM, proc_root, signaller, sleep):
        return True
    return _signal_and_wait(variable, run_id, signal.SIGKILL, proc_root, signaller, sleep)


def main(argv):
    variable, run_id = argv[1], argv[2]
    if stop(variable, run_id):
        return 0
    print(f"processes of run {run_id} are still alive after SIGKILL: {owned_pids(variable, run_id)}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
