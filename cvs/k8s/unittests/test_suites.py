import unittest

from cvs.k8s.suites import GPU, HOST, UnsupportedSuite, lookup, uses_nics


class TestLookup(unittest.TestCase):
    def test_host_access_suites_get_the_host_profile(self):
        for name in ("rvs_cvs", "agfhc_cvs", "transferbench_cvs", "preflight_checks", "ib_perf_bw_test"):
            with self.subTest(name=name):
                suite = lookup(name)
                self.assertEqual((suite.profile, suite.gpus), (HOST, True))

    def test_host_only_suite_requests_no_gpus(self):
        self.assertFalse(lookup("host_configs_cvs").gpus)

    def test_other_suites_get_the_gpu_profile(self):
        suite = lookup("rccl_perf")
        self.assertEqual((suite.profile, suite.nics, suite.ssh), (GPU, "multi_node", True))
        self.assertFalse(lookup("mori_benchmark_test").ssh)

    def test_node_count_comes_from_the_metadata(self):
        self.assertEqual(lookup("rccl_perf").node_count, ("rccl", "mpi_params", "no_of_nodes"))
        self.assertIsNone(lookup("rccl_pairwise").node_count)

    def test_unsupported_suites_name_the_reason(self):
        cases = {
            "install_rvs": "ship in the CVS image",
            "ssh_keys_distribution": "installs software or keys",
            "anc_test_gpu": "installed on the host",
            "arc_test_flows": "BMC access",
            "arc_installation": "BMC access",
            "no_such_suite": "has no entry in .*suite_metadata.yaml",
        }
        for name, reason in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(UnsupportedSuite, reason):
                lookup(name)


class TestUsesNics(unittest.TestCase):
    def test_per_node_suites_always_use_nics(self):
        self.assertTrue(uses_nics(lookup("ib_perf_bw_test"), 1))

    def test_multi_node_suites_use_nics_only_across_nodes(self):
        suite = lookup("rccl_perf")
        self.assertEqual((uses_nics(suite, 1), uses_nics(suite, 2)), (False, True))

    def test_suites_without_nics_never_use_them(self):
        self.assertFalse(uses_nics(lookup("vllm_single"), 4))


if __name__ == "__main__":
    unittest.main()
