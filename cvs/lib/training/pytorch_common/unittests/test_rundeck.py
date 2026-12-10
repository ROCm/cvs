import unittest

from cvs.lib.training.pytorch_common.rundeck import flat_train_res, sweep_record

METRICS = (("rate", "items/s"), ("state_match", "bool"), ("final_loss", "-"))


class TestSweepRecord(unittest.TestCase):
    def test_returns_the_named_sweep_or_none(self):
        class Variant:
            def sweep(self, name):
                if name != "a":
                    raise KeyError(name)
                return "record-a"

        self.assertEqual(sweep_record(Variant(), "a"), "record-a")
        self.assertIsNone(sweep_record(Variant(), "b"))
        self.assertIsNone(sweep_record(object(), "a"))
        self.assertIsNone(sweep_record(None, "a"))


class TestFlatTrainRes(unittest.TestCase):
    def test_first_host_finite_metrics_and_loss_curve(self):
        results = {
            "cell": {
                "node0": {"training.rate": 10.5, "training.state_match": 1.0, "training.final_loss": float("nan")},
                "node1": {"training.rate": 99.0},
            }
        }
        flat = flat_train_res(results, METRICS, {"cell": [(1, 2.0), (2, float("inf")), (3,), "x", (4, 1.5)]})
        self.assertEqual(
            flat, {"cell": {"rate": ["10.5"], "state_match": ["1.0"], "_loss_curve": [[1, 2.0], [4, 1.5]]}}
        )

    def test_booleans_unknown_metrics_and_empty_hosts_are_skipped(self):
        results = {
            "cell": {"node0": {"training.rate": True, "training.other": 1.0}},
            "empty": {},
            "bare": {"node0": "text"},
        }
        self.assertEqual(flat_train_res(results, METRICS), {"cell": {}})
        self.assertEqual(flat_train_res(None, METRICS), {})


if __name__ == "__main__":
    unittest.main()
