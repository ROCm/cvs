.. meta::
  :description: PyTorch Training (LLM) configuration and threshold reference
  :keywords: CVS, PyTorch, FSDP2, LLM, config schema

*****************************
PyTorch Training (LLM)
*****************************

The PyTorch Training suites use the same configuration split as the other
training suites:

- the cluster file contains SSH access and the selected node(s)
- ``*_config.json`` contains the container and training workload
- the sibling ``*_threshold.json`` contains per-sweep metric gates

Files live in ``cvs/input/config_file/training/pytorch_training/`` and are
named ``<gpu>_pytorch_training_<model>-<precision>_<mode>_<profile>_config.json``
with a matching ``_threshold.json``. Every shipped threshold gates
``checkpoint_state_match`` (at least 1). The rest start as ``"kind": "info"``
(record-only) until repeated measured runs set real gates.

Shipped smoke configs
=====================

The shipped smoke configs cover these scorecard workloads. Every one runs 10
steps with evaluation and the checkpoint round trip.

.. list-table::
   :header-rows: 1
   :widths: 8 42 50

   * - Id
     - Workload
     - Recipe
   * - W1
     - DeepSeek-V2-Lite (MoE), BF16
     - SL4096, MBS10, GBS80
   * - W2
     - Llama-3.1-8B, BF16
     - SL8192, MBS4, GBS128; single and two-node configs
   * - W3
     - Llama-3.1-8B, FP8
     - SL8192, MBS4, GBS128
   * - W6
     - Llama-3.3-70B, FP8
     - SL8192, MBS1, GBS16
   * - W7
     - Llama-3.3-70B, BF16
     - SL8192, MBS3, GBS96
   * - W8/W9
     - Llama-3.1-405B, BF16 or FP8
     - SL8192, MBS1, GA1; distributed only, five MI325X nodes
   * - W10
     - Mixtral-8x22B (MoE), BF16
     - SL4096, MBS1; distributed only, two nodes
   * - W11
     - Qwen2.5-72B, BF16
     - SL2048, MBS16, GBS256
   * - W12
     - Qwen3-30B-A3B (MoE), BF16
     - SL4096, MBS8, GBS512
   * - W13/W14
     - GPT-OSS-20B (MoE), BF16 or FP8
     - SL4096, MBS8, GBS640

W4 and W5 (Llama-3.1-8B MXFP8 and MXFP4) need MI355X. W8 and W9 use about 254
and 261 GB of each GPU's 256 GiB, so they do not fit with a larger micro batch.

Top-level fields
================

- ``framework``: must be ``pytorch_training``.
- ``gpu_name``: ``MI300X``, ``MI325X``, or ``MI355X``. MXFP8 and MXFP4 sweeps
  are rejected unless it is ``MI355X``.
- ``enforce_thresholds`` and ``threshold_json``: as in the other suites.
- ``paths``: ``shared_fs``, ``models_dir``, ``log_dir``, and
  ``hf_token_file``. Results go to
  ``{log_dir}/pytorch_training/<sweep-label>/<run-id>/``.
- ``model``: the HuggingFace id of the primary model; ``remote`` stays ``0``.
- ``container``: lifecycle, image, and runtime mounts. The shipped configs
  mount the models directory at ``/models`` and the corpus at ``/data``
  (both read-only), the token cache at ``/tokens``, node-local scratch at
  ``/scratch``, and the log directory. They run unprivileged with
  ``mount_host_ssh: false``. ``name`` is a prefix the suite extends with a
  per-run id.

Training block
==============

- ``workload``: scorecard id (``W1``-``W14``), recorded in and checked against
  the result artifact.
- ``distributed``: ``false`` for ``pytorch_training_single``, ``true`` for
  ``pytorch_training_distributed``. ``master_port`` is the rendezvous port on
  the first cluster host for multi-node runs.
- ``enabled`` and ``allow_long_run``: safety switches. ``soak`` needs both
  ``allow_long_run`` and ``max_duration_seconds``.
- ``phase`` and ``run_mode``: ``smoke`` and ``smoke``, ``performance`` and ``perf``,
  ``accuracy`` and ``train_5k`` or ``finetune``, and ``soak`` and ``soak``.
  Accuracy modes need ``eval_enabled`` and ``warmup_steps: 0``. ``smoke`` is
  shipped and runs 10 steps with evaluation and the checkpoint round trip;
  ``perf`` measures 30 steps after warmup with evaluation off; ``train_5k``
  trains 5,000 steps from random weights and reports eval loss, perplexity,
  and the loss at steps 100, 500, 1,000, and 5,000; ``finetune`` runs a short
  run from pretrained weights with optional ``benchmarks``; ``soak`` runs to
  ``max_duration_seconds``.
- ``gpus_per_node``, ``warmup_steps``, ``steps``, ``seed``.
- ``eval_enabled``, ``eval_every_steps`` (0 evaluates once, after training),
  ``eval_batches``: each evaluation forward reads one held-out window per
  data-parallel rank.
- ``milestone_steps``: steps whose loss is reported as ``loss_step_<N>``.
- ``learning_rate``, ``min_learning_rate_ratio``, ``lr_schedule``
  (``constant`` or ``cosine``), ``lr_warmup_steps``, ``weight_decay``,
  ``adam_beta1``, ``adam_beta2``, ``grad_clip_norm``: AdamW settings.
- ``fsdp_strategy``: ``full_shard`` or ``hybrid_shard`` (shard within a node,
  replicate across nodes).
- ``timeout_s``, ``startup_timeout_s``, ``startup_retries``,
  ``setup_timeout_s``: launch limits. A launch that fails before warmup ends
  is relaunched up to ``startup_retries`` times.
- ``peak_tflops_per_gpu``: dense peak per sweep precision, for MFU.
- ``checkpoint``: ``directory`` (container path on node-local disk), ``keep``
  (default ``false`` deletes it after each sweep, including on failure), and
  ``resume_steps``. The sweep saves model and optimizer state, trains
  ``resume_steps`` more steps, reloads, and replays them; the checkpoint needs
  12 bytes per parameter on every node's local disk.
- ``data``: ``source`` (WikiText parquet directory), ``text_column``,
  ``train_split``, ``eval_split`` (default ``test``), ``cache_dir``, and
  ``append_eos``. Tokens are cached once per tokenizer under ``cache_dir``.
- ``loss_curve``: as in the other training suites.
- ``convergence``: ``enabled`` with ``target_train_loss`` or
  ``target_eval_loss``. The run records the step and time of the first loss
  at or below the target and still trains every step.
- ``scaling_baseline``: ``tokens_per_sec_total`` and ``num_nodes`` of a
  measured reference run, plus an optional ``eval_loss`` for scale parity.
  A sweep's own ``scaling_baseline`` overrides this one. Scaling efficiency is
  omitted while ``tokens_per_sec_total`` is 0. Scale parity compares eval loss
  only when ``eval_batches`` times the total GPU count is the same in both
  runs, so a four-node run compared with a one-node run that used
  ``eval_batches: 4`` sets it to 1.
- ``codecarbon``: energy tracking through amd-smi; ``required`` fails the run
  when no energy is reported. The tracker runs in a separate process started
  by rank 0, because its amd-smi polling thread crashed rank 0 when it ran
  inside the trainer.
- ``benchmarks``: lm-evaluation-harness tasks scored on the trained
  checkpoint (``mmlu_pro_pct``, ``bbh_pct``, ``math_lvl5_pct``, ``gpqa_pct``,
  ``musr_pct``, ``gsm8k_pct``, ``hellaswag_pct``), with ``limit``,
  ``batch_size``, ``data_parallel``, and ``timeout_s``. The harness
  downloads its datasets, so ``env_vars`` must set ``HF_HUB_OFFLINE`` to 0
  and ``HF_TOKEN_PATH``, for example to ``{paths.hf_token_file}``. GPQA is gated: the token's account needs
  access to ``Idavidrein/gpqa``.
- ``host_libibverbs``: container path of the host's ``libibverbs.so.1``,
  bind-mounted by the config, which replaces the image's copy before the RDMA
  device check. For fabrics whose kernel driver needs a newer library than the
  image ships. Distributed runs with ``container.lifetime: per_run`` only;
  unset uses the image's library. The shipped distributed configs set it and
  mount the host's Broadcom ``libbnxt_re-rdmav34.so`` and ``libibverbs.so.1``
  read-only; delete both mounts and this key on nodes without that library,
  because ``docker run`` fails when a mounted host path is missing.
  Every distributed run opens each device in
  ``NCCL_IB_HCA`` before training, whether or not this is set.
- ``env_vars`` and ``error_patterns``: exported variables and log signatures
  that fail a run early.
- ``sweeps`` and ``enabled_sweep_list``.

Sweep fields
============

- ``name`` and ``label``: unique ids; the label names the result directory.
- ``model`` and ``model_path``: short architecture id and the container path
  of the HuggingFace snapshot.
- ``init``: ``random`` (default) or ``pretrained``.
- ``precision``: ``BF16``, ``FP8`` (torchao tensorwise float8), ``MXFP8``, or
  ``MXFP4``. ``lm_head`` and MoE routers stay in BF16.
- ``seq_len`` and ``micro_batch_size``.
- ``global_batch_size`` or ``gradient_accumulation_steps``: exactly one. A
  global batch fixes the tokens per step on any topology and must divide by
  ``micro_batch_size x world_size / tensor_parallel``.
- ``tensor_parallel``: ranks per tensor-parallel group (default 1, none). It
  must divide ``training.gpus_per_node``, so a group never spans nodes.
  Dense models only, in ``BF16`` or ``FP8``: the run stops while building the
  model for an MoE model, and when a head count or the MLP width does not
  divide by ``tensor_parallel``.
- ``activation_checkpointing_every``: recompute every Nth decoder layer
  (1 = all, 0 = none).
- ``master_weights``: ``fp32`` (default) or ``bf16``. Qwen2.5-72B on one node
  sets ``bf16``, because fp32 parameters, gradients, and Adam state need 144 GB
  per GPU on 8 GPUs and leave no room for MBS16 activations.
- ``attn_implementation``: ``flash_attention_2`` (default), ``flex_attention``,
  ``sdpa``, or ``eager``. GPT-OSS must use ``flex_attention``: the
  ``flash_attention_2`` path in transformers 4.57 drops its attention sinks
  without an error.
- ``compile``: ``torch.compile`` each decoder layer (default ``true``). The MoE
  expert block stays eager, because its loop over experts has data-dependent
  token counts.
- ``loss_chunk_tokens``: compute the loss over this many tokens at a time
  (0 = all at once). Set it for large vocabularies such as Qwen (152k) and
  GPT-OSS (201k), whose fp32 logits otherwise need tens of GB at the recipe
  micro batch.
- ``data_mode``: ``tokens`` (default) or ``synthetic``.
- ``training_flops_per_token``: overrides the FLOPs per token derived from
  the model config.
- ``scaling_baseline``: per-sweep reference run.

See :doc:`/how-to/test-suites/training/pytorch_training` for how to run the
suites.
