'''Unit tests for the registry that builds each host readiness check from its config section.'''

import unittest
from unittest.mock import MagicMock

from cvs.lib import host_configs_rundeck
from cvs.lib.platform.gpu_idle_state import GpuIdleStateCheck
from cvs.lib.platform.host_env import PersistentEnvCheck
from cvs.lib.platform.host_inventory import HostInventoryCheck
from cvs.lib.platform.host_kernel_params import KernelParamsCheck
from cvs.lib.platform.host_os_tuning import OsTuningCheck
from cvs.lib.platform.host_platform_extras import PlatformExtrasCheck
from cvs.lib.platform.host_readiness_base import section_settings
from cvs.lib.platform.host_readiness_checks import HOST_READINESS_CHECKS, build_check, section_of

EXPECTED = {
    host_configs_rundeck.GPU_IDLE_STATE: ('idle_state', GpuIdleStateCheck),
    host_configs_rundeck.HOST_KERNEL_PARAMS: ('kernel_params', KernelParamsCheck),
    host_configs_rundeck.HOST_OS_TUNING: ('os_tuning', OsTuningCheck),
    host_configs_rundeck.HOST_PERSISTENT_ENV: ('env', PersistentEnvCheck),
    host_configs_rundeck.HOST_INVENTORY: ('inventory', HostInventoryCheck),
    host_configs_rundeck.HOST_PLATFORM_EXTRAS: ('platform_extras', PlatformExtrasCheck),
}


def _build(check_id, section=None, config=None):
    config = dict(config or {})
    config.setdefault(section_of(check_id), section or {})
    settings, _ = section_settings(config, section_of(check_id))
    return build_check(check_id, MagicMock(), settings)


class TestRegistry(unittest.TestCase):
    def test_every_check_id_has_a_section_and_a_check_class(self):
        self.assertEqual(set(HOST_READINESS_CHECKS), set(EXPECTED))
        for check_id, (section, cls) in EXPECTED.items():
            self.assertEqual(section_of(check_id), section)
            self.assertIsInstance(_build(check_id), cls)

    def test_the_ids_follow_the_documented_column_order(self):
        self.assertEqual(
            list(HOST_READINESS_CHECKS),
            [
                'gpu_idle_state',
                'host_kernel_params',
                'host_os_tuning',
                'host_persistent_env',
                'host_inventory',
                'host_platform_extras',
            ],
        )
        self.assertEqual(list(host_configs_rundeck.CHECK_IDS[-6:]), list(HOST_READINESS_CHECKS))

    def test_settings_reach_the_check(self):
        check = _build(
            host_configs_rundeck.HOST_KERNEL_PARAMS, {'required': ['iommu=pt'], 'on_mismatch': 'warn', 'drift': 'fail'}
        )
        self.assertEqual((check.required, check.on_mismatch, check.drift), (['iommu=pt'], 'warn', 'fail'))

    def test_an_empty_section_gets_the_schema_defaults(self):
        check = _build(host_configs_rundeck.HOST_KERNEL_PARAMS)
        self.assertEqual((check.on_mismatch, check.drift), ('fail', 'warn'))
        self.assertIn('iommu=pt', check.required)
        self.assertEqual(check.required_intel, ['intel_iommu=on'])

    def test_os_tuning_and_env_settings_reach_their_checks(self):
        tuning = _build(host_configs_rundeck.HOST_OS_TUNING, {'cpu_governor': 'performance', 'drift': 'off'})
        self.assertEqual((tuning.cpu_governor, tuning.drift), ('performance', 'off'))
        env = _build(host_configs_rundeck.HOST_PERSISTENT_ENV, {'optional': {'HIP_X': '1'}, 'on_mismatch': 'warn'})
        self.assertEqual((env.optional, env.on_mismatch), ({'HIP_X': '1'}, 'warn'))

    def test_idle_state_extras_and_inventory_settings_reach_their_checks(self):
        idle = _build(host_configs_rundeck.GPU_IDLE_STATE, {'samples': 5, 'interval_sec': 1, 'on_mismatch': 'warn'})
        self.assertEqual((idle.samples, idle.on_mismatch, idle.drift), (5, 'warn', 'off'))
        self.assertEqual(idle.probe_timeout, 125)
        extras = _build(
            host_configs_rundeck.HOST_PLATFORM_EXTRAS,
            {'atomic_ops': False, 'rocm_lib_deps': {'enabled': True, 'timeout_sec': 30}},
        )
        self.assertEqual((extras.atomic_ops, extras.drift, extras.probe_timeout), (False, 'off', 150))
        inventory = _build(
            host_configs_rundeck.HOST_INVENTORY,
            {'default_profile': 'gpu', 'sku_profiles': [{'name': 'gpu', 'cpu_sockets': 2}], 'drift': 'fail'},
        )
        self.assertEqual((inventory.default_profile, inventory.drift), ('gpu', 'fail'))
        self.assertEqual(inventory.sku_profiles[0]['cpu_sockets'], 2)

    def test_only_the_sections_that_compare_nodes_have_drift(self):
        for check_id in (host_configs_rundeck.GPU_IDLE_STATE, host_configs_rundeck.HOST_PLATFORM_EXTRAS):
            self.assertEqual(_build(check_id).drift, 'off', check_id)
        for check_id in (
            host_configs_rundeck.HOST_KERNEL_PARAMS,
            host_configs_rundeck.HOST_OS_TUNING,
            host_configs_rundeck.HOST_PERSISTENT_ENV,
            host_configs_rundeck.HOST_INVENTORY,
        ):
            self.assertEqual(_build(check_id).drift, 'warn', check_id)


if __name__ == '__main__':
    unittest.main()
