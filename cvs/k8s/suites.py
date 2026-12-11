'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

from collections import namedtuple

from cvs.lib.suite_metadata import suite_metadata_lib as metadata

HOST = "host"
GPU = "gpu"

Suite = namedtuple("Suite", ["name", "profile", "gpus", "nics", "ssh", "node_count"])
Suite.__doc__ = """How a suite's pods are shaped on Kubernetes, from cvs/tests/suite_metadata.yaml.

profile: HOST (privileged cvs container with host access) or GPU (the suite's
    work runs in a second container from its own image).
gpus: the pod requests amd.com/gpu.
nics: the metadata NIC mode; see uses_nics.
ssh: the run starts sshd in the workload containers and gets the <job>-ssh Secret.
node_count: key path of the suite config's own node count, or None.
"""

_REFUSED = (
    ("bmc", "it needs SSH to every tray and BMC access, which Kubernetes runs do not provide"),
    ("host_software", "it needs software installed on the host, outside any container"),
    ("installs", "it installs software or keys on the nodes; on Kubernetes the tools ship in the CVS image"),
)


class UnsupportedSuite(ValueError):
    """A suite that cannot run on Kubernetes."""


def lookup(name):
    """Return the Suite for a `cvs list` name, or raise UnsupportedSuite with the reason."""
    entry = metadata.lookup(name)
    if entry is None:
        raise UnsupportedSuite(f"suite {name!r} cannot run on Kubernetes: it has no entry in {metadata.METADATA_FILE}")
    for key, reason in _REFUSED:
        if getattr(entry, key):
            raise UnsupportedSuite(f"suite {name!r} cannot run on Kubernetes: {reason}")
    return Suite(name, HOST if entry.host_access else GPU, entry.gpus, entry.nics, entry.ssh, entry.node_count)


def uses_nics(suite, nodes):
    """True when a run of this suite on that many nodes requests the NIC resource and needs an RDMA mode."""
    return suite.nics == metadata.NICS_PER_NODE or (suite.nics == metadata.NICS_MULTI_NODE and nodes > 1)
