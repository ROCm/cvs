import unittest

from cvs.k8s.naming import DNS_LABEL_MAX, RUN_LABEL, RunNames, job_name, new_run_id


class TestJobName(unittest.TestCase):
    def test_run_id_is_eight_hex_characters(self):
        self.assertRegex(new_run_id(), r"^[0-9a-f]{8}$")

    def test_short_name_unchanged(self):
        self.assertEqual(job_name("rvs_cvs", "0123abcd", 2), "cvs-rvs-cvs-0123abcd")

    def test_long_name_is_cut_and_hashed_to_fit_the_longest_pod_host_name(self):
        base = "a_very_long_suite_name_that_does_not_fit_in_a_dns_label_at_all_"
        for nodes in (1, 10, 1000):
            with self.subTest(nodes=nodes):
                name = job_name(base + "one", "0123abcd", nodes)
                self.assertRegex(name, r"^cvs-a-very-long.*-[0-9a-f]{6}-0123abcd$")
                self.assertLessEqual(len(f"{name}-{nodes - 1}"), DNS_LABEL_MAX)
                self.assertEqual(name, job_name(base + "one", "0123abcd", nodes))
                self.assertNotEqual(name, job_name(base + "two", "0123abcd", nodes))


class TestRunNames(unittest.TestCase):
    def test_names_follow_the_job(self):
        names = RunNames("rvs_cvs", 2, run_id="7f3a0b1c")
        self.assertEqual(
            (names.job, names.service, names.config_map),
            ("cvs-rvs-cvs-7f3a0b1c",) * 2 + ("cvs-rvs-cvs-7f3a0b1c-config",),
        )
        self.assertEqual(names.labels(), {RUN_LABEL: "7f3a0b1c"})
        self.assertEqual(
            names.host_names(),
            ["cvs-rvs-cvs-7f3a0b1c-0.cvs-rvs-cvs-7f3a0b1c", "cvs-rvs-cvs-7f3a0b1c-1.cvs-rvs-cvs-7f3a0b1c"],
        )


if __name__ == "__main__":
    unittest.main()
