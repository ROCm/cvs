import unittest

from cvs.core.feature.suite_metadata import SuiteMetadata
from cvs.core.feature.unittests.test_metadata_files import CONFIG_DIR, TESTS_DIR, _core_suites
from cvs.k8s.suites import Suite, UnsupportedSuite, lookup


class TestLookup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = SuiteMetadata.load([TESTS_DIR], [CONFIG_DIR], _core_suites())

    def test_shipped_needs_shape_the_suites(self):
        for name, gpus, nics in (
            ("rvs_cvs", True, False),
            ("host_configs_cvs", False, False),
            ("ib_perf_bw_test", True, True),
        ):
            with self.subTest(name=name):
                self.assertEqual(lookup(self.metadata, name), Suite(name, gpus, nics))

    def test_unknown_suite_is_refused(self):
        with self.assertRaisesRegex(UnsupportedSuite, "unknown suite 'no_such_suite'"):
            lookup(self.metadata, "no_such_suite")


if __name__ == "__main__":
    unittest.main()
