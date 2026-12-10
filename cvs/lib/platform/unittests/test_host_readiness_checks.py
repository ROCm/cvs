'''Unit tests for the registry that builds each host readiness check from its config section.'''

import unittest
from unittest.mock import MagicMock

from cvs.lib import host_configs_rundeck
from cvs.lib.platform.host_env import PersistentEnvCheck
from cvs.lib.platform.host_kernel_params import KernelParamsCheck
from cvs.lib.platform.host_os_tuning import OsTuningCheck
from cvs.lib.platform.host_readiness_base import section_settings
from cvs.lib.platform.host_readiness_checks import HOST_READINESS_CHECKS, build_check, section_of

EXPECTED = {
    host_configs_rundeck.HOST_KERNEL_PARAMS: ('kernel_params', KernelParamsCheck),
    host_configs_rundeck.HOST_OS_TUNING: ('os_tuning', OsTuningCheck),
    host_configs_rundeck.HOST_PERSISTENT_ENV: ('env', PersistentEnvCheck),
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
                'host_kernel_params',
                'host_os_tuning',
                'host_persistent_env',
            ],
        )
        self.assertEqual(list(host_configs_rundeck.CHECK_IDS[-3:]), list(HOST_READINESS_CHECKS))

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


if __name__ == '__main__':
    unittest.main()
