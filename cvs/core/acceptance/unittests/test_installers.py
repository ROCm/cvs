import unittest

from cvs.core.acceptance import installers


class TestInstallers(unittest.TestCase):
    def test_table_and_prefixes(self):
        self.assertEqual(installers.installers_for('rvs_cvs'), ('install_rvs',))
        self.assertEqual(installers.installers_for('rocblas_cvs'), ('install_rocblas',))
        self.assertEqual(installers.installers_for('rccl_perf'), ('install_ompi', 'install_rccl_tests'))
        self.assertEqual(installers.installers_for('anc_test_gemm'), ('anc_installation',))
        self.assertEqual(installers.installers_for('arc_test_flows'), ('arc_installation',))
        self.assertEqual(installers.installers_for('host_configs_cvs'), ())

    def test_plan_order_is_first_need_and_deduplicated(self):
        order = installers.installers_for_plan(
            ['host_configs_cvs', 'rvs_cvs', 'csp_qual_agfhc', 'agfhc_cvs', 'rccl_perf', 'rccl_pairwise']
        )
        self.assertEqual(order, ['install_rvs', 'install_agfhc', 'install_ompi', 'install_rccl_tests'])

    def test_empty_plan(self):
        self.assertEqual(installers.installers_for_plan([]), [])

    def test_dependents(self):
        suites = ['rvs_cvs', 'rccl_perf', 'rccl_regression', 'host_configs_cvs']
        self.assertEqual(installers.dependents('install_ompi', suites), ['rccl_perf', 'rccl_regression'])
        self.assertEqual(installers.dependents('install_mori', suites), [])


if __name__ == '__main__':
    unittest.main()
