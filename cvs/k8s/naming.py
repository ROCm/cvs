'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import hashlib
import re
import secrets

DNS_LABEL_MAX = 63
RUN_LABEL = "cvs.amd.com/run"

_DNS_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_HASH_LEN = 6


class NamingError(ValueError):
    """A generated name that Kubernetes would reject."""


def new_run_id():
    """Eight lowercase hex characters: run directories are never deleted, so four would repeat too soon."""
    return secrets.token_hex(4)


def check_dns_label(name, what):
    if len(name) > DNS_LABEL_MAX or not _DNS_LABEL_RE.match(name):
        raise NamingError(
            f"{what} {name!r} is not a DNS label: at most {DNS_LABEL_MAX} lowercase letters, digits or '-', "
            "starting and ending with a letter or digit"
        )


def check_service_name(name):
    check_dns_label(name, "Service name")
    if not name[0].isalpha():
        raise NamingError(f"Service name {name!r} must start with a letter")


def _slug(text):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]", "-", text.lower())).strip("-")


def job_name(suite, run_id, nodes):
    """Return (name, shortened) for the run's Job, which also names its Service.

    Pod host names are '<job>-<index>', so the job name leaves room for the
    longest index. A name that does not fit keeps its run ID and replaces the
    cut part of the suite with a short hash of the full name.
    """
    full = f"cvs-{_slug(suite)}-{run_id}"
    limit = DNS_LABEL_MAX - 1 - len(str(nodes - 1))
    if len(full) <= limit:
        name, shortened = full, False
    else:
        digest = hashlib.sha256(full.encode()).hexdigest()[:_HASH_LEN]
        keep = limit - len(run_id) - _HASH_LEN - 2
        name = f"{full[:keep].rstrip('-')}-{digest}-{run_id}"
        shortened = True
    check_service_name(name)
    for index in (0, nodes - 1):
        check_dns_label(f"{name}-{index}", "Pod host name")
    return name, shortened


class RunNames:
    """Every name a run uses, derived from the suite, the run ID and the node count."""

    def __init__(self, suite, nodes, run_id=None):
        self.run_id = run_id or new_run_id()
        check_dns_label(self.run_id, "Run ID")
        self.job, self.shortened = job_name(suite, self.run_id, nodes)
        self.service = self.job
        self.network_policy = self.job
        self.config_map = f"{self.job}-config"
        self.ssh_secret = f"{self.job}-ssh"
        self.nodes = nodes

    def host_names(self):
        """Pod DNS names in rank order: '<job>-<index>.<service>'."""
        return [f"{self.job}-{index}.{self.service}" for index in range(self.nodes)]

    def labels(self):
        return {RUN_LABEL: self.run_id}
