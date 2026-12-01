import re
import unittest

from cvs.k8s.naming import (
    DNS_LABEL_MAX,
    RUN_LABEL,
    NamingError,
    RunNames,
    check_dns_label,
    check_service_name,
    job_name,
    new_run_id,
)


class TestRunId(unittest.TestCase):
    def test_eight_hex_characters(self):
        self.assertRegex(new_run_id(), r"^[0-9a-f]{8}$")

    def test_unique(self):
        self.assertEqual(len({new_run_id() for _ in range(100)}), 100)


class TestChecks(unittest.TestCase):
    def test_dns_label(self):
        check_dns_label("cvs-rvs-0", "x")
        for bad in ("", "Upper", "a_b", "-a", "a-", "a" * (DNS_LABEL_MAX + 1)):
            with self.subTest(name=bad), self.assertRaisesRegex(NamingError, "DNS label"):
                check_dns_label(bad, "x")

    def test_service_starts_with_letter(self):
        check_service_name("cvs-a")
        with self.assertRaisesRegex(NamingError, "start with a letter"):
            check_service_name("1cvs")


class TestJobName(unittest.TestCase):
    def test_short_name_unchanged(self):
        self.assertEqual(job_name("rvs_cvs", "0123abcd", 2), ("cvs-rvs-cvs-0123abcd", False))

    def test_long_name_shortened_with_hash(self):
        suite = "xdit_wan22_i2v_14b_diffusers_distributed_with_a_much_longer_name"
        name, shortened = job_name(suite, "0123abcd", 1024)
        self.assertTrue(shortened)
        self.assertTrue(name.startswith("cvs-xdit-wan22"))
        self.assertTrue(name.endswith("-0123abcd"))
        self.assertLessEqual(len(f"{name}-1023"), DNS_LABEL_MAX)
        self.assertRegex(name, r"-[0-9a-f]{6}-0123abcd$")

    def test_shortening_is_deterministic_and_distinct(self):
        base = "a_very_long_suite_name_that_does_not_fit_in_a_dns_label_at_all_"
        first = job_name(base + "one", "0123abcd", 8)[0]
        self.assertEqual(first, job_name(base + "one", "0123abcd", 8)[0])
        self.assertNotEqual(first, job_name(base + "two", "0123abcd", 8)[0])

    def test_room_for_longest_index(self):
        suite = "s" * 50
        for nodes in (1, 10, 100, 1000):
            name, _ = job_name(suite, "0123abcd", nodes)
            self.assertLessEqual(len(f"{name}-{nodes - 1}"), DNS_LABEL_MAX)

    def test_invalid_characters_replaced(self):
        name, _ = job_name("Odd__Suite.Name", "0123abcd", 1)
        self.assertEqual(name, "cvs-odd-suite-name-0123abcd")


class TestRunNames(unittest.TestCase):
    def test_names_follow_job(self):
        names = RunNames("rvs_cvs", 3, run_id="7f3a0b1c")
        self.assertEqual(names.job, "cvs-rvs-cvs-7f3a0b1c")
        self.assertEqual(names.service, names.job)
        self.assertEqual(names.config_map, "cvs-rvs-cvs-7f3a0b1c-config")
        self.assertEqual(names.ssh_secret, "cvs-rvs-cvs-7f3a0b1c-ssh")
        self.assertEqual(names.labels(), {RUN_LABEL: "7f3a0b1c"})

    def test_host_names_in_rank_order(self):
        names = RunNames("rvs_cvs", 2, run_id="7f3a0b1c")
        self.assertEqual(
            names.host_names(),
            ["cvs-rvs-cvs-7f3a0b1c-0.cvs-rvs-cvs-7f3a0b1c", "cvs-rvs-cvs-7f3a0b1c-1.cvs-rvs-cvs-7f3a0b1c"],
        )

    def test_generates_run_id(self):
        self.assertTrue(re.match(r"^[0-9a-f]{8}$", RunNames("rvs_cvs", 1).run_id))

    def test_rejects_bad_run_id(self):
        with self.assertRaisesRegex(NamingError, "Run ID"):
            RunNames("rvs_cvs", 1, run_id="Bad_ID")


if __name__ == "__main__":
    unittest.main()
