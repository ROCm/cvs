'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

from collections import namedtuple

GPUS_PER_NODE = "gpus_per_node"
NIC_RESOURCE = "nic_resource"
QUEUE = "queue"
# Shown with its source only; the manifest takes the tolerations from RunSpec.
TOLERATIONS = "tolerations"

DEFAULT_SOURCE = "default"

Fact = namedtuple("Fact", ["value", "source"])

_DEFAULTS = {
    GPUS_PER_NODE: 8,
    NIC_RESOURCE: None,
    QUEUE: None,
    TOLERATIONS: None,
}


class ClusterFacts:
    """What generate knows about the cluster, with where each value came from.

    Every value starts as a default. Discovery or an explicit flag replaces it
    and names its source, so generate can print why it chose each value.
    """

    def __init__(self):
        self._facts = {name: Fact(value, DEFAULT_SOURCE) for name, value in _DEFAULTS.items()}

    def set(self, name, value, source):
        self._facts[name] = Fact(value, source)

    def value(self, name):
        return self._facts[name].value

    def source(self, name):
        return self._facts[name].source

    def is_default(self, name):
        return self._facts[name].source == DEFAULT_SOURCE

    def describe(self):
        """One 'name: value (source)' line per known fact, sorted by name."""
        return [
            f"{name}: {fact.value} ({fact.source})"
            for name, fact in sorted(self._facts.items())
            if fact.value is not None
        ]
