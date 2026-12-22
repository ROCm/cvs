'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

from collections import namedtuple

Suite = namedtuple("Suite", ["name", "gpus", "nics"])
Suite.__doc__ = """How a suite's pods are shaped, from the needs in its _metadata.yaml."""


class UnsupportedSuite(ValueError):
    """A suite that cvs k8s-job cannot run."""


def lookup(metadata, name):
    """The Suite for a `cvs list` name, from a SuiteMetadata."""
    try:
        needs = metadata.needs(name)
    except KeyError:
        raise UnsupportedSuite(f"unknown suite {name!r}; cvs list shows the suites") from None
    return Suite(name, needs["gpus"], needs["nics"])
