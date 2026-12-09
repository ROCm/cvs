'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import os

STATUSES = {
    "supported": "fully available",
    "beta": "complete, but not tested end to end",
    "preview": "partly built; may change or break",
}

UNSUPPORTED = "unsupported"

STATUS_SWITCHES = {"beta": "CVS_BETA", "preview": "CVS_PREVIEW"}


def switch_enabled(name):
    """True when environment variable ``name`` is 1, true, yes or on (any case)."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def cli_status_enabled(status):
    """True when commands with this status are shown: supported always, beta with CVS_BETA, preview with CVS_PREVIEW.

    Raises ValueError for a status that is not a key of STATUSES.
    """
    if not isinstance(status, str) or status not in STATUSES:
        raise ValueError(f"unknown CLI status {status!r}; expected one of: {', '.join(STATUSES)}")
    switch = STATUS_SWITCHES.get(status)
    return switch is None or switch_enabled(switch)


def enabled_switches():
    """The status switches that are on."""
    return {switch for switch in STATUS_SWITCHES.values() if switch_enabled(switch)}


def needed_switches(statuses):
    """Switches that parts with these statuses need together; None when any part is unsupported."""
    if UNSUPPORTED in statuses:
        return None
    return {STATUS_SWITCHES[s] for s in statuses if s in STATUS_SWITCHES}


def missing_switches(statuses):
    """Switches still off for parts with these statuses; None when any part is unsupported.

    An empty list means the combination is allowed.
    """
    needed = needed_switches(statuses)
    return None if needed is None else sorted(needed - enabled_switches())
