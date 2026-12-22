'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import hashlib
import secrets

DNS_LABEL_MAX = 63
RUN_LABEL = "cvs.amd.com/run"

_HASH_LEN = 6


def new_run_id():
    """Eight lowercase hex characters: run directories are never deleted, so four would repeat too soon."""
    return secrets.token_hex(4)


def job_name(suite, run_id, nodes):
    """The run's Job and Service name; a suite name too long for the '<job>-<index>' pod host names is cut and hashed."""
    full = f"cvs-{suite.lower().replace('_', '-')}-{run_id}"
    limit = DNS_LABEL_MAX - 1 - len(str(nodes - 1))
    if len(full) <= limit:
        return full
    digest = hashlib.sha256(full.encode()).hexdigest()[:_HASH_LEN]
    keep = limit - len(run_id) - _HASH_LEN - 2
    return f"{full[:keep].rstrip('-')}-{digest}-{run_id}"


class RunNames:
    """Every name a run uses, derived from the suite, the run ID and the node count."""

    def __init__(self, suite, nodes, run_id=None):
        self.run_id = run_id or new_run_id()
        self.job = job_name(suite, self.run_id, nodes)
        self.service = self.job
        self.config_map = f"{self.job}-config"
        self.nodes = nodes

    def host_names(self):
        """Pod DNS names in rank order: '<job>-<index>.<service>'."""
        return [f"{self.job}-{index}.{self.service}" for index in range(self.nodes)]

    def labels(self):
        return {RUN_LABEL: self.run_id}
