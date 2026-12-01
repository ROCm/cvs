'''Unit tests for the registry that builds each host readiness check from its config section.'''

import unittest
from unittest.mock import MagicMock

from cvs.lib import host_configs_rundeck
from cvs.lib.preflight.gpu_idle_state import GpuIdleStateCheck
from cvs.lib.preflight.host_env import PersistentEnvCheck
from cvs.lib.preflight.host_inventory import HostInventoryCheck
from cvs.lib.preflight.host_kernel_params import KernelParamsCheck
from cvs.lib.preflight.host_os_tuning import OsTuningCheck
from cvs.lib.preflight.host_platform_extras import PlatformExtrasCheck
from cvs.lib.preflight.host_readiness_base import section_settings
from cvs.lib.preflight.host_readiness_checks import HOST_READINESS_CHECKS, build_check, section_of

EXPECTED = {
    host_configs_rundeck.GPU_IDLE_STATE: ('idle_state', GpuIdleStateCheck),
    host_configs_rundeck.HOST_KERNEL_PARAMS: ('kernel_params', KernelParamsCheck),
    host_configs_rundeck.HOST_OS_TUNING: ('os_tuning', OsTuningCheck),
    host_configs_rundeck.HOST_PERSISTENT_ENV: ('env', PersistentEnvCheck),
    host_configs_rundeck.HOST_INVENTORY: ('inventory', HostInventoryCheck),
    host_configs_rundeck.HOST_PLATFORM_EXTRAS: ('platform_extras', PlatformExtrasCheck),
}


def _build(check_id, section=None, config=None, export_dir=None):
    config = dict(config or {})
    config.setdefault('host_readiness', {})
    config['host_readiness'].setdefault(section_of(check_id), section or {})
    settings, _ = section_settings(config, section_of(check_id))
    return build_check(check_id, MagicMock(), settings, config, export_dir)


class TestRegistry(unittest.TestCase):
    def test_every_check_id_has_a_section_and_a_check_class(self):
        self.assertEqual(set(HOST_READINESS_CHECKS), set(EXPECTED))
        for check_id, (section, cls) in EXPECTED.items():
            self.assertEqual(section_of(check_id), section)
            self.assertIsInstance(_build(check_id), cls)

    def test_the_six_ids_follow_the_documented_column_order(self):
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

    def test_idle_defaults_and_null_temperatures(self):
        check = _build(host_configs_rundeck.GPU_IDLE_STATE)
        self.assertEqual(
            (check.samples, check.interval_sec, check.temp_max_c), (3, 2, {'hotspot': 85, 'mem': 85, 'edge': 85})
        )
        self.assertEqual(_build(host_configs_rundeck.GPU_IDLE_STATE, {'temp_max_c': None}).temp_max_c, {})

    def test_platform_extras_null_limits_and_defaults(self):
        check = _build(host_configs_rundeck.HOST_PLATFORM_EXTRAS)
        self.assertEqual(check.limits, {'memlock': 'unlimited', 'nofile_min': 1048576})
        self.assertIsNone(check.rocm_lib_deps)
        self.assertEqual(check.rdma_modules, ['ib_core', 'ib_uverbs', 'rdma_ucm', 'rdma_cm'])
        self.assertIsNone(_build(host_configs_rundeck.HOST_PLATFORM_EXTRAS, {'limits': None}).limits)

    def test_env_defaults(self):
        check = _build(host_configs_rundeck.HOST_PERSISTENT_ENV)
        self.assertEqual(check.required, {'HIP_FORCE_DEV_KERNARG': '1', 'HSA_OVERRIDE_CPU_AFFINITY_DEBUG': '0'})
        self.assertEqual(check.sources, ['/etc/environment'])
        self.assertTrue(check.check_session)


class TestDriftGroups(unittest.TestCase):
    def _config(self):
        return {
            'host_readiness': {
                'inventory': {
                    'enabled': False,
                    'sku_profiles': [{'name': 'gpu-a', 'nodes': ['n1']}],
                    'default_profile': 'gpu-a',
                }
            }
        }

    def test_drift_checks_group_by_the_inventory_profiles_even_when_inventory_is_disabled(self):
        for check_id in (
            host_configs_rundeck.HOST_KERNEL_PARAMS,
            host_configs_rundeck.HOST_OS_TUNING,
            host_configs_rundeck.HOST_PERSISTENT_ENV,
        ):
            check = _build(check_id, config=self._config())
            self.assertEqual(check.group_of('n1', ''), 'gpu-a', check_id)

    def test_without_an_inventory_section_there_is_one_group(self):
        check = _build(host_configs_rundeck.HOST_KERNEL_PARAMS)
        self.assertIsNone(check.group_of('n1', ''))


class TestInventoryBuild(unittest.TestCase):
    def test_profiles_and_default_reach_the_check(self):
        section = {'sku_profiles': [{'name': 'gpu-a', 'dimm_count': 24}], 'default_profile': 'gpu-a'}
        check = _build(host_configs_rundeck.HOST_INVENTORY, section)
        self.assertEqual(check.default_profile, 'gpu-a')
        self.assertEqual(check.sku_profiles[0]['name'], 'gpu-a')
        self.assertEqual(check.sku_profiles[0]['dimm_count'], 24)
        self.assertIsNone(check.sku_profiles[0]['cpu_sockets'])

    def test_export_directory_is_used_unless_export_json_is_false(self):
        self.assertEqual(_build(host_configs_rundeck.HOST_INVENTORY, export_dir='/x').export_dir, '/x')
        self.assertIsNone(
            _build(host_configs_rundeck.HOST_INVENTORY, {'export_json': False}, export_dir='/x').export_dir
        )

    def test_backend_interfaces_come_from_nic_link_interfaces(self):
        config = {'nic_link_interfaces': ['rdma0', 'rdma1']}
        self.assertEqual(
            _build(host_configs_rundeck.HOST_INVENTORY, config=config).backend_interfaces, ['rdma0', 'rdma1']
        )
        self.assertEqual(_build(host_configs_rundeck.HOST_INVENTORY).backend_interfaces, [])


if __name__ == '__main__':
    unittest.main()
