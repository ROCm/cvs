'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.
'''

import shlex

REMOTE_TIMEOUT_MARGIN = 30
REMOTE_KILL_AFTER = 10


def bound_remote_command(cmd, timeout, marker, margin=REMOTE_TIMEOUT_MARGIN, kill_after=REMOTE_KILL_AFTER):
    """Wrap ``cmd`` in coreutils ``timeout`` so it expires before the CVS-side ``timeout``.

    A CVS-side exec timeout only stops waiting; the remote command keeps running. The
    remote bound (timeout - margin, then SIGKILL after kill_after) must expire first so
    the command's process group is gone before CVS gives up. Without ``--foreground``,
    ``timeout`` signals its whole process group, which reaches the processes ``cmd``
    spawned.

    On expiry the wrapper prints ``marker`` followed by ``<seconds>s rc=<code>`` so the
    cause shows up in the output and log. Exit 137 alone does not prove an expiry: a
    command killed by something else (the kernel OOM killer, a container memory limit)
    exits 137 too, so the marker is printed only when the elapsed time reached the limit.
    """
    if timeout <= margin:
        raise ValueError(f'timeout {timeout}s must exceed the remote timeout margin {margin}s')
    remote = int(timeout - margin)
    return (
        f'{{ _cvs_t0=$(date +%s); timeout -k {kill_after} {remote} bash -c {shlex.quote(cmd)}; rc=$?; '
        'if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then '
        f'if [ $(( $(date +%s) - _cvs_t0 )) -ge {remote} ]; then echo "{marker}{remote}s rc=$rc"; fi; fi; }}'
    )
