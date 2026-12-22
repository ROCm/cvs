'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Which installer suites a validation suite needs.

Installing a tool is a precondition for acceptance, not a result, so installers are never
mapped to requirements: cvs accept runs the ones its plan needs, once each, before any
validation suite starts.
'''

INSTALLERS = {
    'agfhc_cvs': ('install_agfhc',),
    'csp_qual_agfhc': ('install_agfhc',),
    'rvs_cvs': ('install_rvs',),
    'transferbench_cvs': ('install_transferbench',),
    'topology_validation': ('install_transferbench',),
    'rccl_perf': ('install_ompi', 'install_rccl_tests'),
    'rccl_pairwise': ('install_ompi', 'install_rccl_tests'),
    'rccl_regression': ('install_ompi', 'install_rccl_tests'),
    'ib_perf_bw_test': ('install_ibperf_tools',),
    'mori_benchmark_test': ('install_mori',),
}
PREFIX_INSTALLERS = (
    ('anc_test_', ('anc_installation',)),
    ('arc_test_', ('arc_installation',)),
)


def installers_for(suite):
    """The installers ``suite`` needs, in the order they must run."""
    if suite in INSTALLERS:
        return INSTALLERS[suite]
    for prefix, installers in PREFIX_INSTALLERS:
        if suite.startswith(prefix):
            return installers
    return ()


def installers_for_plan(suites):
    """Every installer the suites need, once each, in the order the suites first need them."""
    ordered = []
    for suite in suites:
        for installer in installers_for(suite):
            if installer not in ordered:
                ordered.append(installer)
    return ordered


def dependents(installer, suites):
    """The suites among ``suites`` that need ``installer``."""
    return [suite for suite in suites if installer in installers_for(suite)]
