import unittest

from cvs.k8s.facts import DEFAULT_SOURCE, GPUS_PER_NODE, ClusterFacts


class TestClusterFacts(unittest.TestCase):
    def test_defaults_name_their_source(self):
        facts = ClusterFacts()
        self.assertEqual(facts.value(GPUS_PER_NODE), 8)
        self.assertEqual(facts.source(GPUS_PER_NODE), DEFAULT_SOURCE)

    def test_set_replaces_value_and_source(self):
        facts = ClusterFacts()
        facts.set(GPUS_PER_NODE, 4, "node allocatable")
        self.assertEqual((facts.value(GPUS_PER_NODE), facts.source(GPUS_PER_NODE)), (4, "node allocatable"))

    def test_describe(self):
        facts = ClusterFacts()
        facts.set("queue", "team-a", "--queue")
        self.assertEqual(facts.describe(), ["gpus_per_node: 8 (default)", "queue: team-a (--queue)"])

    def test_is_default_until_set(self):
        facts = ClusterFacts()
        self.assertTrue(facts.is_default(GPUS_PER_NODE))
        facts.set(GPUS_PER_NODE, 4, "node allocatable")
        self.assertFalse(facts.is_default(GPUS_PER_NODE))


if __name__ == "__main__":
    unittest.main()
