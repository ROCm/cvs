'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Start the cvs commands cvs accept is built from.

Every step runs as its own ``cvs`` process with the flags a person would type, so a crash in
one suite cannot take cvs accept down, and every step can be repeated by hand.
'''

import os
import shutil
import signal
import subprocess  # nosec B404 - runs the cvs entry point with an argument list, never a shell
import sys

STOP_GRACE_SECONDS = 60


def cvs_executable():
    """The ``cvs`` script of the environment this process runs in.

    The one next to the interpreter comes first, so the children run the same CVS as
    cvs accept itself even when another environment's ``cvs`` is earlier on ``PATH``.
    """
    beside = os.path.join(os.path.dirname(sys.executable), 'cvs')
    if os.path.isfile(beside) and os.access(beside, os.X_OK):
        return beside
    found = shutil.which('cvs')
    if found:
        return found
    raise FileNotFoundError('cannot find the cvs command next to the Python interpreter or on PATH')


def cvs_command(*args):
    return [cvs_executable(), *[str(arg) for arg in args]]


def generator_environment():
    """This environment with CVS_BETA set, for the ``cvs generate`` steps.

    The generators cvs accept calls may be beta commands, which cvs hides unless CVS_BETA is set.
    """
    return {**os.environ, 'CVS_BETA': '1'}


def pytest_environment():
    """This environment without PYTEST_ADDOPTS, for the pytest runs cvs accept starts.

    Options there would reach every collection and suite run: an extra -q changes the collected
    output that is parsed, and a -k would leave cases out without failing anything.
    """
    return {key: value for key, value in os.environ.items() if key != 'PYTEST_ADDOPTS'}


def run_cvs(*args, env=None, prefix=None, on_interrupt=None):
    """Run ``cvs <args>`` with the console passed through and return its exit code.

    ``prefix`` goes before the command, such as the srun options of a job step. On Ctrl-C,
    ``on_interrupt`` runs first (a job step is cancelled that way), the child is given time to
    stop on its own, so a suite can still write its results, then KeyboardInterrupt is raised
    again for the caller to record.
    """
    command = [*(prefix or []), *cvs_command(*args)]
    process = subprocess.Popen(command, env=env)  # nosec B603 - fixed executable, argument list
    try:
        return process.wait()
    except KeyboardInterrupt:
        if on_interrupt:
            on_interrupt()
        _stop(process)
        raise


def capture_cvs(*args, env=None, prefix=None):
    """Run ``cvs <args>`` and return ``(exit code, combined output)``, for short steps whose output is parsed."""
    return capture_command([*(prefix or []), *cvs_command(*args)], env=env)


def capture_command(command, env=None):
    """Run ``command`` and return ``(exit code, combined output)``.

    On Ctrl-C the child is stopped as run_cvs stops one, so a job step started this way gets the
    same time to end before KeyboardInterrupt is raised again.
    """
    process = subprocess.Popen(  # nosec B603 - argument list built by cvs accept, never a shell
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        stdout, stderr = process.communicate()
    except KeyboardInterrupt:
        _stop(process)
        raise
    return process.returncode, (stdout or '') + (stderr or '')


def _stop(process):
    # Ctrl-C at a terminal reaches the whole foreground group, so the child normally has the
    # signal already; it only needs SIGINT from here when cvs accept alone was signalled.
    for escalate in (lambda: None, lambda: process.send_signal(signal.SIGINT), process.kill):
        escalate()
        try:
            process.wait(timeout=STOP_GRACE_SECONDS)
            return
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass
