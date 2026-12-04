'''Unit tests for the registry that builds each host readiness check from its config section.'''

import unittest
from unittest.mock import MagicMock

from cvs.lib import host_configs_rundeck
from cvs.lib.preflight.host_kernel_params import KernelParamsCheck
from cvs.lib.preflight.host_readiness_base import section_settings
from cvs.lib.preflight.host_readiness_checks import HOST_READINESS_CHECKS, build_check, section_of

EXPECTED = {
    host_configs_rundeck.HOST_KERNEL_PARAMS: ('kernel_params', KernelParamsCheck),
}


def _build(check_id, section=None, config=None):
    config = dict(config or {})
    config.setdefault('host_readiness', {})
    config['host_readiness'].setdefault(section_of(check_id), section or {})
    settings, _ = section_settings(config, section_of(check_id))
    return build_check(check_id, MagicMock(), settings, config)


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
            ],
        )
        self.assertEqual(list(host_configs_rundeck.CHECK_IDS[-1:]), list(HOST_READINESS_CHECKS))

    def test_settings_reach_the_check(self):
        check = _build(
            host_configs_rundeck.HOST_KERNEL_PARAMS, {'required': ['iommu=pt'], 'on_mismatch': 'warn', 'drift': 'fail'}
        )
        self.assertEqual((check.required, check.on_mismatch, check.drift), (['iommu=pt'], 'warn', 'fail'))


class TestDriftGroups(unittest.TestCase):
    def test_drift_compares_the_whole_cluster_as_one_group(self):
        self.assertIsNone(_build(host_configs_rundeck.HOST_KERNEL_PARAMS).group_of('n1', ''))


if __name__ == '__main__':
    unittest.main()
