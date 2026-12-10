import tempfile
import unittest
from pathlib import Path

try:
    import torch

    from cvs.lib.training.pytorch_training.train import (
        _REPLICATED_FILE,
        _dequantize,
        _load_replicated,
        _merge_replicated,
        _split_replicated,
    )
except ModuleNotFoundError:
    torch = None


class _Payload:
    pass


@unittest.skipIf(torch is None, "needs torch")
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


@unittest.skipIf(torch is None, "needs torch")
class TestDequantize(unittest.TestCase):
    def test_an_fp8_weight_is_multiplied_by_its_scale_and_the_scales_are_dropped(self):
        raw = torch.tensor([[1.0, -2.0], [0.5, 4.0]]).to(torch.float8_e4m3fn)
        embed = torch.ones(3, 2, dtype=torch.bfloat16)
        state = {
            "model.layers.0.mlp.down_proj.weight": raw,
            "model.layers.0.mlp.down_proj.weight_scale": torch.tensor(0.25),
            "model.layers.0.mlp.down_proj.input_scale": torch.tensor(1.0),
            "model.layers.0.self_attn.kv_scale": torch.tensor(1.0),
            "model.embed_tokens.weight": embed,
        }
        _dequantize(state)
        self.assertEqual(set(state), {"model.layers.0.mlp.down_proj.weight", "model.embed_tokens.weight"})
        torch.testing.assert_close(
            state["model.layers.0.mlp.down_proj.weight"], torch.tensor([[0.25, -0.5], [0.125, 1.0]])
        )
        self.assertIs(state["model.embed_tokens.weight"], embed)


if __name__ == "__main__":
    unittest.main()
