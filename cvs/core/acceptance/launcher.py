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
import subprocess  # nosec B404 - runs the cvs entry point with an argument list, never a shell
import sys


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


def run_cvs(*args):
    """Run ``cvs <args>`` with the console passed through and return its exit code."""
    return subprocess.run(cvs_command(*args), check=False).returncode  # nosec B603 - fixed executable, argument list
