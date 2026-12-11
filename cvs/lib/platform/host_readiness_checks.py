'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Map each host readiness test to its config section and build its check from the
validated section.
'''

from cvs.lib import host_configs_rundeck
from cvs.lib.platform.gpu_idle_state import GpuIdleStateCheck
from cvs.lib.platform.host_env import PersistentEnvCheck
from cvs.lib.platform.host_inventory import HostInventoryCheck
from cvs.lib.platform.host_kernel_params import KernelParamsCheck
from cvs.lib.platform.host_os_tuning import OsTuningCheck
from cvs.lib.platform.host_platform_extras import PlatformExtrasCheck

HOST_READINESS_CHECKS = {
    host_configs_rundeck.GPU_IDLE_STATE: ('idle_state', GpuIdleStateCheck),
    host_configs_rundeck.HOST_KERNEL_PARAMS: ('kernel_params', KernelParamsCheck),
    host_configs_rundeck.HOST_OS_TUNING: ('os_tuning', OsTuningCheck),
    host_configs_rundeck.HOST_PERSISTENT_ENV: ('env', PersistentEnvCheck),
    host_configs_rundeck.HOST_INVENTORY: ('inventory', HostInventoryCheck),
    host_configs_rundeck.HOST_PLATFORM_EXTRAS: ('platform_extras', PlatformExtrasCheck),
}


def section_of(check_id):
    return HOST_READINESS_CHECKS[check_id][0]


def build_check(check_id, orch, settings):
    return HOST_READINESS_CHECKS[check_id][1](orch, settings)
