'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Map each host readiness test to its config section and build its check from the
validated section.
'''

from cvs.lib import host_configs_rundeck
from cvs.lib.preflight.host_kernel_params import KernelParamsCheck


def _kernel_params(orch, settings, config_dict):
    return KernelParamsCheck(
        orch,
        required=settings.required,
        required_intel=settings.required_intel,
        required_amd=settings.required_amd,
        forbidden=settings.forbidden,
        drift_ignore=settings.drift_ignore,
        on_mismatch=settings.on_mismatch,
        drift=settings.drift,
        config_dict=config_dict,
    )


# check id -> (config section, builder)
HOST_READINESS_CHECKS = {
    host_configs_rundeck.HOST_KERNEL_PARAMS: ('kernel_params', _kernel_params),
}


def section_of(check_id):
    return HOST_READINESS_CHECKS[check_id][0]


def build_check(check_id, orch, settings, config_dict):
    return HOST_READINESS_CHECKS[check_id][1](orch, settings, config_dict)
