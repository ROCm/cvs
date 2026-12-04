import unittest

from cvs.k8s.resources import cvs_resources, parse_quantity


class TestQuantity(unittest.TestCase):
    def test_cpu_and_memory(self):
        self.assertEqual(parse_quantity("500m"), 0.5)
        self.assertEqual(parse_quantity("2"), 2)
        self.assertEqual(parse_quantity("1.5"), 1.5)
        self.assertEqual(parse_quantity("2Gi"), 2 * 2**30)
        self.assertEqual(parse_quantity("1G"), 1e9)

    def test_rejects_garbage(self):
        for text in ("", "2 Gi", "abc", "-1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_quantity(text)


class TestCvsResources(unittest.TestCase):
    def test_requests_only_by_default(self):
        self.assertEqual(cvs_resources(0, 2), ({"requests": {"cpu": "1", "memory": "2Gi"}}, None))

    def test_gpus_are_a_limit(self):
        resources, cpu_count = cvs_resources(8, 2)
        self.assertEqual(resources["limits"], {"amd.com/gpu": 8})
        self.assertIsNone(cpu_count)

    def test_limit_range_max_wins_over_default(self):
        limit_range = {"max": {"cpu": "16"}, "default": {"cpu": "4", "memory": "8Gi"}}
        resources, cpu_count = cvs_resources(0, 1, limit_range=limit_range)
        self.assertEqual(resources["limits"], {"cpu": "16", "memory": "8Gi"})
        self.assertEqual(cpu_count, 16)

    def test_limit_range_min_raises_request(self):
        resources, _ = cvs_resources(0, 1, limit_range={"min": {"memory": "4Gi"}})
        self.assertEqual(resources, {"requests": {"cpu": "1", "memory": "4Gi"}})

    def test_request_lowered_to_small_limit(self):
        resources, cpu_count = cvs_resources(0, 1, limit_range={"max": {"cpu": "500m", "memory": "1Gi"}})
        self.assertEqual(resources["requests"], {"cpu": "500m", "memory": "1Gi"})
        self.assertEqual(cpu_count, 1)

    def test_quota_split_evenly_across_pods(self):
        resources, cpu_count = cvs_resources(8, 4, quota_remaining={"cpu": "100", "memory": "400Gi"})
        self.assertEqual(resources["limits"], {"cpu": "25000m", "memory": "102400Mi", "amd.com/gpu": 8})
        self.assertEqual(cpu_count, 25)

    def test_quota_wins_over_limit_range(self):
        resources, _ = cvs_resources(0, 2, limit_range={"max": {"cpu": "64"}}, quota_remaining={"cpu": "8"})
        self.assertEqual(resources["limits"]["cpu"], "4000m")


if __name__ == "__main__":
    unittest.main()
