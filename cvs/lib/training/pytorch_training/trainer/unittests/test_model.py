import copy
import math
import os
import tempfile
import unittest
from types import SimpleNamespace

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp

    from cvs.lib.training.pytorch_training.trainer.model import (
        _apply_tensor_parallel,
        _dequantize,
        build_optimizer,
        mesh_layout,
        tensor_parallel_plan,
    )
except ModuleNotFoundError:
    torch = None

LLAMA_PLAN = {
    "layers.*.self_attn.q_proj": "colwise",
    "layers.*.self_attn.k_proj": "colwise",
    "layers.*.self_attn.v_proj": "colwise",
    "layers.*.self_attn.o_proj": "rowwise",
    "layers.*.mlp.gate_proj": "colwise",
    "layers.*.mlp.up_proj": "colwise",
    "layers.*.mlp.down_proj": "rowwise",
}


def _config(**overrides):
    config = {
        "base_model_tp_plan": LLAMA_PLAN,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
    }
    config.update(overrides)
    return SimpleNamespace(**config)


def _args(tensor_parallel, gpus_per_node=8, fsdp_strategy="full_shard", micro_batch_size=2, ga=2):
    return SimpleNamespace(
        tensor_parallel=tensor_parallel,
        gpus_per_node=gpus_per_node,
        fsdp_strategy=fsdp_strategy,
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=ga,
    )


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestTensorParallelPlan(unittest.TestCase):
    def test_llama_plan_maps_to_layer_paths(self):
        plan = tensor_parallel_plan(_config(), 8)
        self.assertEqual(plan["self_attn.q_proj"], "colwise")
        self.assertEqual(plan["mlp.down_proj"], "rowwise")
        self.assertEqual(len(plan), 7)

    def test_rejects_moe(self):
        with self.assertRaisesRegex(ValueError, "dense models"):
            tensor_parallel_plan(_config(num_local_experts=8), 2)

    def test_rejects_indivisible_heads(self):
        with self.assertRaisesRegex(ValueError, "num_key_value_heads=8"):
            tensor_parallel_plan(_config(), 16)

    def test_rejects_unknown_styles_and_missing_plans(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            tensor_parallel_plan(_config(base_model_tp_plan={"layers.*.mlp.gate": "colwise_rep"}), 2)
        with self.assertRaisesRegex(ValueError, "no base_model_tp_plan"):
            tensor_parallel_plan(_config(base_model_tp_plan=None), 2)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestMeshLayout(unittest.TestCase):
    def test_no_tp_keeps_the_fsdp_mesh(self):
        self.assertEqual(mesh_layout(_args(1), 16), ((16,), ("shard",)))
        self.assertEqual(mesh_layout(_args(1, fsdp_strategy="hybrid_shard"), 16), ((2, 8), ("replicate", "shard")))

    def test_tp_is_the_innermost_dim(self):
        self.assertEqual(mesh_layout(_args(4), 16), ((4, 4), ("shard", "tp")))
        self.assertEqual(
            mesh_layout(_args(2, fsdp_strategy="hybrid_shard"), 16), ((2, 4, 2), ("replicate", "shard", "tp"))
        )

    def test_single_node_hybrid_falls_back_to_full_shard(self):
        self.assertEqual(mesh_layout(_args(2, fsdp_strategy="hybrid_shard"), 8), ((4, 2), ("shard", "tp")))


def _tp_worker(rank, world_size, init_file):
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import LlamaConfig, LlamaForCausalLM

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        config = LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            attn_implementation="sdpa",
        )
        torch.manual_seed(0)
        reference = LlamaForCausalLM(config)
        sharded = copy.deepcopy(reference)
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
        _apply_tensor_parallel(sharded, config, mesh["tp"], "BF16")
        inputs = torch.randint(0, config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(1))
        losses = []
        for model in (reference, sharded):
            logits = model(input_ids=inputs[:, :-1], use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), inputs[:, 1:].reshape(-1))
            loss.backward()
            losses.append(loss.detach())
        torch.testing.assert_close(losses[1], losses[0], rtol=1e-5, atol=1e-5)
        expected = dict(reference.named_parameters())
        for name, param in sharded.named_parameters():
            if not hasattr(param, "full_tensor"):
                raise AssertionError(f"{name} is not on the tensor-parallel mesh")
            torch.testing.assert_close(param.grad.full_tensor(), expected[name].grad, rtol=1e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestTensorParallelNumerics(unittest.TestCase):
    def test_tp2_matches_the_unsharded_model(self):
        try:
            import transformers  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("transformers is only installed in the benchmark container")
        with tempfile.TemporaryDirectory() as tmp:
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            mp.spawn(_tp_worker, args=(2, os.path.join(tmp, "init")), nprocs=2, join=True)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestOptimizerSchedule(unittest.TestCase):
    def _run(self, **overrides):
        args = SimpleNamespace(
            learning_rate=1.0,
            adam_beta1=0.9,
            adam_beta2=0.95,
            weight_decay=0.1,
            lr_schedule="cosine",
            lr_warmup_steps=2,
            warmup_steps=3,
            steps=5,
            min_learning_rate_ratio=0.1,
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        optimizer, scheduler = build_optimizer(torch.nn.Linear(4, 4), args)
        lrs = []
        for _ in range(args.warmup_steps + args.steps):
            lrs.append(scheduler.get_last_lr()[0])
            optimizer.step()
            scheduler.step()
        return lrs, scheduler

    def test_the_ramp_climbs_to_the_base_rate_and_the_cosine_ends_at_the_floor(self):
        lrs, scheduler = self._run()
        self.assertAlmostEqual(lrs[0], 0.5)
        self.assertAlmostEqual(lrs[1], 1.0)
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 0.1)
        self.assertAlmostEqual(lrs[-1], 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 5 / 6)))

    def test_warmup_iterations_advance_the_decay_so_it_is_not_at_the_base_rate_when_measuring_starts(self):
        lrs, _ = self._run()
        measured_start = lrs[3]
        self.assertLess(measured_start, 1.0)
        self.assertGreater(measured_start, 0.1)
        self.assertEqual(lrs[2:], sorted(lrs[2:], reverse=True))

    def test_constant_schedule_keeps_the_base_rate(self):
        lrs, _ = self._run(lr_schedule="constant", lr_warmup_steps=0)
        self.assertEqual(lrs, [1.0] * 8)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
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
