'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Map each host readiness test to its config section and build its check from the
validated section.
'''

from cvs.lib import host_configs_rundeck
from cvs.lib.preflight.gpu_idle_state import GpuIdleStateCheck
from cvs.lib.preflight.host_env import PersistentEnvCheck
from cvs.lib.preflight.host_inventory import HostInventoryCheck
from cvs.lib.preflight.host_kernel_params import KernelParamsCheck
from cvs.lib.preflight.host_os_tuning import OsTuningCheck
from cvs.lib.preflight.host_platform_extras import PlatformExtrasCheck
from cvs.lib.preflight.host_sku_profiles import group_resolver_from_config


def _idle_state(orch, settings, config_dict, export_dir):
    return GpuIdleStateCheck(
        orch,
        samples=settings.samples,
        interval_sec=settings.interval_sec,
        gfx_util_max_pct=settings.gfx_util_max_pct,
        mem_util_max_pct=settings.mem_util_max_pct,
        vram_used_max_pct=settings.vram_used_max_pct,
        temp_max_c=settings.temp_max_c.model_dump() if settings.temp_max_c else {},
        allowed_procs=settings.allowed_procs,
        fail_on_gpu_processes=settings.fail_on_gpu_processes,
        on_mismatch=settings.on_mismatch,
        config_dict=config_dict,
    )


def _kernel_params(orch, settings, config_dict, export_dir):
    return KernelParamsCheck(
        orch,
        required=settings.required,
        required_intel=settings.required_intel,
        required_amd=settings.required_amd,
        forbidden=settings.forbidden,
        drift_ignore=settings.drift_ignore,
        on_mismatch=settings.on_mismatch,
        drift=settings.drift,
        group_of=group_resolver_from_config(config_dict),
        config_dict=config_dict,
    )


def _os_tuning(orch, settings, config_dict, export_dir):
    return OsTuningCheck(
        orch,
        disable_idle_states_from=settings.disable_idle_states_from,
        max_cstate_params=settings.max_cstate_params,
        cpu_governor=settings.cpu_governor,
        on_mismatch=settings.on_mismatch,
        drift=settings.drift,
        group_of=group_resolver_from_config(config_dict),
        config_dict=config_dict,
    )


def _env(orch, settings, config_dict, export_dir):
    return PersistentEnvCheck(
        orch,
        required=settings.required,
        sources=settings.sources,
        check_session=settings.check_session,
        on_mismatch=settings.on_mismatch,
        drift=settings.drift,
        group_of=group_resolver_from_config(config_dict),
        config_dict=config_dict,
    )


def _inventory(orch, settings, config_dict, export_dir):
    backend = [name for name in (config_dict or {}).get('nic_link_interfaces') or [] if isinstance(name, str)]
    return HostInventoryCheck(
        orch,
        sku_profiles=[profile.model_dump() for profile in settings.sku_profiles],
        default_profile=settings.default_profile,
        backend_interfaces=backend,
        export_dir=export_dir if settings.export_json else None,
        on_mismatch=settings.on_mismatch,
        drift=settings.drift,
        config_dict=config_dict,
    )


def _platform_extras(orch, settings, config_dict, export_dir):
    return PlatformExtrasCheck(
        orch,
        large_bar=settings.large_bar,
        atomic_ops=settings.atomic_ops,
        cwsr_enable=settings.cwsr_enable,
        limits=settings.limits.model_dump() if settings.limits else None,
        rdma_modules=settings.rdma_modules,
        rocm_lib_deps=settings.rocm_lib_deps.model_dump(),
        rocm_path=settings.rocm_path,
        on_mismatch=settings.on_mismatch,
        config_dict=config_dict,
    )


# check id -> (config section, builder)
HOST_READINESS_CHECKS = {
    host_configs_rundeck.GPU_IDLE_STATE: ('idle_state', _idle_state),
    host_configs_rundeck.HOST_KERNEL_PARAMS: ('kernel_params', _kernel_params),
    host_configs_rundeck.HOST_OS_TUNING: ('os_tuning', _os_tuning),
    host_configs_rundeck.HOST_PERSISTENT_ENV: ('env', _env),
    host_configs_rundeck.HOST_INVENTORY: ('inventory', _inventory),
    host_configs_rundeck.HOST_PLATFORM_EXTRAS: ('platform_extras', _platform_extras),
}


def section_of(check_id):
    return HOST_READINESS_CHECKS[check_id][0]


def build_check(check_id, orch, settings, config_dict, export_dir=None):
    return HOST_READINESS_CHECKS[check_id][1](orch, settings, config_dict, export_dir)
