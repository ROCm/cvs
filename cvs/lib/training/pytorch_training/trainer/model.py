"""Model build, precision, parallelism and optimizer of the in-container LLM trainer."""

import math
import re
from pathlib import Path

import torch


def _decoder_layers(model):
    return list(_layer_container(model))


def _expert_count(config):
    for name in ("num_local_experts", "num_experts", "n_routed_experts"):
        value = getattr(config, name, None)
        if value:
            return int(value)
    return 0


def training_flops_per_token(model, config, seq_len):
    """6 x active non-embedding parameters plus the attention score and value matmuls.

    Attention counts the full causal context per layer (the TorchTitan and
    Megatron convention), clipped to the window on sliding-window layers. MoE
    expert weights count at top_k / num_experts, since a token visits only
    its routed experts.
    """
    total = expert = embed = 0
    for name, param in model.named_parameters():
        count = param.numel()
        total += count
        if re.search(r"\.experts\.", name):
            expert += count
        if name.endswith("embed_tokens.weight") or name.endswith("wte.weight"):
            embed += count
    active = total
    if not getattr(config, "tie_word_embeddings", False):
        active -= embed
    experts = _expert_count(config)
    top_k = getattr(config, "num_experts_per_tok", None)
    if expert and experts and top_k:
        active -= expert * (1.0 - float(top_k) / experts)
    layers = int(config.num_hidden_layers)
    heads = int(config.num_attention_heads)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
    qk_dim = (getattr(config, "qk_nope_head_dim", 0) or 0) + (getattr(config, "qk_rope_head_dim", 0) or 0)
    qk_dim = qk_dim or head_dim
    v_dim = getattr(config, "v_head_dim", None) or head_dim
    layer_types = getattr(config, "layer_types", None) or ["full_attention"] * layers
    window = getattr(config, "sliding_window", None)
    attention = 0.0
    for layer_type in layer_types:
        context = min(seq_len, window) if layer_type == "sliding_attention" and window else seq_len
        attention += 6.0 * heads * (qk_dim + v_dim) * context
    return 6.0 * active + attention, int(total), float(active)


def _linear_filter(module, fqn):
    # The output head and router stay in high precision: torchao's own
    # recipes skip them, and their shapes are rarely multiples of 16.
    if not isinstance(module, torch.nn.Linear):
        return False
    if "lm_head" in fqn or fqn.endswith(".gate") or "router" in fqn:
        return False
    return module.in_features % 16 == 0 and module.out_features % 16 == 0


def _apply_precision(model, args):
    if args.precision == "BF16":
        return {"recipe": "bf16"}
    if args.precision == "FP8":
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        config = Float8LinearConfig.from_recipe_name("tensorwise")
        convert_to_float8_training(model, config=config, module_filter_fn=_linear_filter)
        converted = sum(1 for m in model.modules() if type(m).__name__ == "Float8Linear")
        if not converted:
            raise RuntimeError("FP8 requested but no Linear layer was converted to Float8Linear")
        return {"recipe": "torchao-float8-tensorwise", "float8_linears": converted}
    from torchao.prototype.mx_formats import MXLinearConfig
    from torchao.quantization import quantize_

    element = torch.float8_e4m3fn if args.precision == "MXFP8" else torch.float4_e2m1fn_x2
    quantize_(model, config=MXLinearConfig(elem_dtype=element, block_size=32), filter_fn=_linear_filter)
    return {"recipe": f"torchao-mx-{args.precision.lower()}"}


def _layer_container(model):
    for path in ("model.layers", "model.decoder.layers", "transformer.h"):
        parent, _, attr = path.rpartition(".")
        node = model
        for part in parent.split("."):
            node = getattr(node, part, None)
            if node is None:
                break
        if node is not None and hasattr(node, attr):
            return getattr(node, attr)
    raise RuntimeError(f"cannot locate the decoder layers of {type(model).__name__}")


def _apply_activation_checkpointing(model, every):
    """Recompute every ``every``-th decoder layer in backward; 0 disables.

    Checkpointing a subset spends spare HBM on stored activations instead of
    a second forward through every layer.
    """
    if every <= 0:
        return
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    layers = _layer_container(model)
    for index in range(len(layers)):
        if index % every == 0:
            layers[index] = checkpoint_wrapper(layers[index], preserve_rng_state=False)


def _has_experts(module):
    return any(hasattr(m, "experts") for m in module.modules())


def _compile_layer(layer):
    """Compile one decoder layer, leaving any MoE expert block eager.

    HF MoE blocks loop over experts in Python with data-dependent token
    counts, so compiling them recompiles on every new routing and a
    DeepSeek-V2-Lite warmup step never finished.

    ``Module.compile()`` works in place: it swaps the module's call path and
    returns nothing, so the layer object itself is what gets compiled.
    """
    inner = getattr(layer, "_checkpoint_wrapped_module", layer)
    if not _has_experts(inner):
        layer.compile()
        return
    for child in inner.children():
        if not _has_experts(child):
            child.compile()


def _touch_all_experts(module, inputs, output):
    # HF MoE blocks skip experts that received no tokens, leaving their
    # gradients None on that rank only; FSDP2 then reduce-scatters a
    # different gradient set per rank and the collectives deadlock. A zero
    # term gives every expert a (zero) gradient on every rank.
    anchor = sum(p.reshape(-1)[0] for p in module.experts.parameters()) * 0.0
    if isinstance(output, tuple):
        return (output[0] + anchor.to(output[0].dtype),) + tuple(output[1:])
    return output + anchor.to(output.dtype)


def _register_expert_anchors(model):
    for module in model.modules():
        if isinstance(getattr(module, "experts", None), torch.nn.Module):
            module.register_forward_hook(_touch_all_experts)


_TP_LAYER_PREFIX = "layers.*."


def tensor_parallel_plan(config, size):
    """The model's own HF TP plan, keyed by module path inside one decoder layer.

    Raises ValueError for a model this path cannot shard over ``size`` ranks:
    MoE experts (those need expert parallelism), plan styles other than
    colwise/rowwise, or head counts and MLP widths that do not divide.
    """
    if _expert_count(config):
        raise ValueError("tensor_parallel > 1 supports dense models; MoE experts need expert parallelism")
    plan = getattr(config, "base_model_tp_plan", None) or {}
    if not plan:
        raise ValueError(f"{type(config).__name__} declares no base_model_tp_plan")
    layer_plan = {}
    for pattern, style in plan.items():
        if not pattern.startswith(_TP_LAYER_PREFIX) or style not in ("colwise", "rowwise"):
            raise ValueError(f"unsupported tensor-parallel plan entry {pattern!r}: {style!r}")
        layer_plan[pattern[len(_TP_LAYER_PREFIX) :]] = style
    for name in ("num_attention_heads", "num_key_value_heads", "intermediate_size"):
        value = getattr(config, name, None)
        if value and value % size:
            raise ValueError(f"{name}={value} is not divisible by tensor_parallel={size}")
    return layer_plan


def _replicate_inputs(module, inputs, mesh):
    from torch.distributed.tensor import DTensor, Replicate

    return tuple(
        DTensor.from_local(x, mesh, [Replicate()], run_check=False) if isinstance(x, torch.Tensor) else x
        for x in inputs
    )


def _local_outputs(module, outputs, mesh):
    return outputs.to_local() if hasattr(outputs, "to_local") else outputs


def _apply_tensor_parallel(model, config, tp_mesh, precision):
    """Megatron-style TP of every decoder layer with torch.distributed.tensor.parallel.

    Column-parallel q/k/v/gate/up feed row-parallel o/down, so attention runs
    on the local heads and each layer all-reduces twice per pass. Every other
    parameter (embeddings, norms, the output head) is replicated over the
    group, which keeps the whole model on one (data, tensor) mesh for FSDP
    and gradient clipping.
    """
    from torch.distributed.tensor import DTensor, distribute_module
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

    styles = {"colwise": ColwiseParallel, "rowwise": RowwiseParallel}
    if precision == "FP8":
        from torchao.float8.float8_tensor_parallel import Float8ColwiseParallel, Float8RowwiseParallel

        styles = {"colwise": Float8ColwiseParallel, "rowwise": Float8RowwiseParallel}
    plan = tensor_parallel_plan(config, tp_mesh.size())
    for layer in _decoder_layers(model):
        parallelize_module(layer, tp_mesh, {path: styles[style]() for path, style in plan.items()})
    for name, module in model.named_modules():
        own = list(module.parameters(recurse=False))
        if not own or all(isinstance(p, DTensor) for p in own):
            continue
        if any(True for child in module.children() for _ in child.parameters()):
            raise RuntimeError(f"cannot replicate {name}: it holds parameters beside parameterized children")
        distribute_module(module, tp_mesh, input_fn=_replicate_inputs, output_fn=_local_outputs)


def _init_random_weights(model, config):
    std = float(getattr(config, "initializer_range", 0.02) or 0.02)
    touched = set()
    with torch.no_grad():
        for module in model.modules():
            name = type(module).__name__.lower()
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)) or hasattr(module, "in_features"):
                weight = getattr(module, "weight", None)
                if weight is not None:
                    weight.normal_(mean=0.0, std=std)
                    touched.add(id(weight))
                bias = getattr(module, "bias", None)
                if bias is not None:
                    bias.zero_()
                    touched.add(id(bias))
            elif "norm" in name:
                for pname, param in module.named_parameters(recurse=False):
                    if pname == "weight":
                        param.fill_(1.0)
                    else:
                        param.zero_()
                    touched.add(id(param))
        # Fused expert banks (GPT-OSS), attention sinks, and the like.
        for param in model.parameters():
            if id(param) in touched:
                continue
            if param.dim() >= 2:
                param.normal_(mean=0.0, std=std)
            else:
                param.zero_()


def _dequantize(state):
    """Fold each FP8 weight's scale into the weight and drop the inference-only scales.

    A quantized checkpoint (Llama-3.3-70B-FP8) stores every linear as FP8 values
    plus a separate weight_scale; the values alone are off by that factor, and a
    non-strict load would skip the scale keys without complaint.
    """
    for key in [k for k in state if k.endswith(".weight_scale")]:
        scale = state.pop(key)
        weight = key.removesuffix("_scale")
        state[weight] = state[weight].to(torch.float32) * scale.to(torch.float32)
    for key in [k for k in state if k.endswith((".input_scale", ".kv_scale"))]:
        del state[key]
    return state


def _load_pretrained(model, args, rank):
    from safetensors.torch import load_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

    state = {}
    if rank == 0:
        files = sorted(Path(args.model_path).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"init=pretrained but {args.model_path} has no safetensors weights")
        dtype = torch.float32 if args.master_weights == "fp32" else torch.bfloat16
        for path in files:
            state.update(load_file(str(path)))
        _dequantize(state)
        for key in list(state):
            state[key] = state[key].to(dtype)
    options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False)
    result = set_model_state_dict(model, state, options=options)
    missing = [k for k in getattr(result, "missing_keys", []) if "lm_head" not in k]
    if missing:
        raise RuntimeError(f"pretrained weights are missing {len(missing)} tensors, e.g. {missing[:5]}")


def build_model(args, device, mesh, rank):
    from accelerate import init_empty_weights
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(args.model_path, local_files_only=True)  # nosec B615 # local model directory, no hub download
    # A quantized checkpoint's config (Llama-3.3-70B-FP8, GPT-OSS MXFP4) would
    # make from_config build inference-only quantized layers.
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    config.use_cache = False
    dtype = torch.float32 if args.master_weights == "fp32" else torch.bfloat16
    # Parameters on meta so no rank ever holds the full model; buffers (rotary
    # inv_freq) stay real on the CPU because to_empty would discard them.
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=dtype, attn_implementation=args.attn_implementation
        )
    buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}
    flops, total_params, active_params = training_flops_per_token(model, config, args.seq_len)
    precision_info = _apply_precision(model, args)
    _register_expert_anchors(model)
    data_mesh = mesh
    if args.tensor_parallel > 1:
        _apply_tensor_parallel(model, config, mesh["tp"], args.precision)
        data_mesh = mesh[tuple(name for name in mesh.mesh_dim_names if name != "tp")]
    _apply_activation_checkpointing(model, args.activation_checkpointing_every)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in _decoder_layers(model):
        if args.compile:
            # Per layer, as TorchTitan does: one graph per block reuses the
            # compiled code for every layer and fuses the norm, rotary, and
            # gated-MLP elementwise kernels that eager HF code runs one by one.
            _compile_layer(layer)
        fully_shard(layer, mesh=data_mesh, mp_policy=policy)
    fully_shard(model, mesh=data_mesh, mp_policy=policy)
    model.to_empty(device=device)
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name in buffers:
                buf.copy_(buffers[name].to(device=buf.device, dtype=buf.dtype))
    if args.init == "pretrained":
        _load_pretrained(model, args, rank)
    else:
        torch.manual_seed(args.seed)
        _init_random_weights(model, config)
    model.train()
    info = {
        "architecture": type(model).__name__,
        "parameters_total": total_params,
        "parameters_active": active_params,
        "vocab_size": int(config.vocab_size),
        **precision_info,
    }
    return model, config, flops, info


def build_mesh(args, world_size):
    from torch.distributed.device_mesh import init_device_mesh

    shape, names = mesh_layout(args, world_size)
    return init_device_mesh("cuda", shape, mesh_dim_names=names)


def mesh_layout(args, world_size):
    """Device-mesh shape and dim names, data-parallel dims first.

    "tp" is innermost, so a tensor-parallel group is consecutive local ranks
    and its all-reduces never leave the node.
    """
    tp = args.tensor_parallel
    nodes = world_size // args.gpus_per_node
    if args.fsdp_strategy == "hybrid_shard" and nodes > 1:
        shape, names = (nodes, args.gpus_per_node // tp), ("replicate", "shard")
    else:
        shape, names = (world_size // tp,), ("shard",)
    if tp > 1:
        shape, names = shape + (tp,), names + ("tp",)
    return shape, names


def build_optimizer(model, args):
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        groups, lr=args.learning_rate, betas=(args.adam_beta1, args.adam_beta2), eps=1e-8, foreach=True
    )
    # The schedule clock is one tick per train_step, and the untimed
    # warmup iterations tick it too, so the decay has warmup_steps + steps
    # ticks. lr_warmup_steps is a separate, LR-only ramp length.
    total = max(1, args.warmup_steps + args.steps)

    def factor(step):
        if args.lr_schedule == "constant":
            return 1.0
        if args.lr_warmup_steps and step < args.lr_warmup_steps:
            return float(step + 1) / args.lr_warmup_steps
        progress = min(1.0, (step - args.lr_warmup_steps) / max(1, total - args.lr_warmup_steps))
        floor = args.min_learning_rate_ratio
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    return optimizer, scheduler
