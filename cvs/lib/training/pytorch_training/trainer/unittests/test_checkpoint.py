import tempfile
import types
import unittest
from pathlib import Path

try:
    import torch

    from cvs.lib.training.pytorch_training.trainer.checkpoint import (
        _REPLICATED_FILE,
        checkpoint_roundtrip,
        _load_replicated,
        _merge_replicated,
        _split_replicated,
    )
except ModuleNotFoundError:
    torch = None


class _Payload:
    pass


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestReplicatedState(unittest.TestCase):
    def _optimizer_state(self):
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
        model(torch.ones(3, 4)).sum().backward()
        optimizer.step()
        return {"optim": optimizer.state_dict()}

    def test_the_replicated_optimizer_state_round_trips_through_a_weights_only_load(self):
        template = self._optimizer_state()
        sharded, replicated = _split_replicated(template)
        with tempfile.TemporaryDirectory() as directory:
            torch.save(replicated, Path(directory) / _REPLICATED_FILE)
            restored = _merge_replicated(sharded, _load_replicated(directory), template)
        self.assertEqual(restored["optim"]["param_groups"], template["optim"]["param_groups"])
        for index, state in template["optim"]["state"].items():
            for key, value in state.items():
                torch.testing.assert_close(restored["optim"]["state"][index][key], value)

    def test_a_file_holding_an_arbitrary_object_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.save({"step": _Payload()}, Path(directory) / _REPLICATED_FILE)
            with self.assertRaisesRegex(Exception, "Weights only load failed"):
                _load_replicated(directory)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestRoundtripArguments(unittest.TestCase):
    def test_a_round_trip_with_no_replayed_step_is_refused_before_anything_is_written(self):
        args = types.SimpleNamespace(resume_steps=0, checkpoint_dir="/must/not/be/created")
        with self.assertRaisesRegex(ValueError, "resume_steps >= 1, got 0"):
            checkpoint_roundtrip(None, None, None, None, 0, args, 0, 0, 1, "cpu")
        self.assertFalse(Path(args.checkpoint_dir).exists())


if __name__ == "__main__":
    unittest.main()
