'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import os

CLI_STATUSES = {
    "supported": "fully available",
    "beta": "complete, but not tested end to end",
    "preview": "partly built; may change or break",
}

STATUS_SWITCHES = {"beta": "CVS_BETA", "preview": "CVS_PREVIEW"}


def switch_enabled(name):
    """True when environment variable ``name`` is 1, true, yes or on (any case)."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def cli_status_enabled(status):
    """True when commands with this status are shown: supported always, beta with CVS_BETA, preview with CVS_PREVIEW.

    Raises ValueError for a status that is not a key of CLI_STATUSES.
    """
    if not isinstance(status, str) or status not in CLI_STATUSES:
        raise ValueError(f"unknown CLI status {status!r}; expected one of: {', '.join(CLI_STATUSES)}")
    switch = STATUS_SWITCHES.get(status)
    return switch is None or switch_enabled(switch)
