.. meta::
  :description: Run the PyTorch Vision training CVS test suites
  :keywords: CVS, PyTorch, torchvision, ResNet-50, rocAL, ImageNet, training

**************************
PyTorch Vision training
**************************

``pytorch_vision_single`` and ``pytorch_vision_distributed`` run public
torchvision training workloads in an AMD ROCm PyTorch container and gate the
run on performance and correctness metrics with a PASS/FAIL HTML report.

Overview
========

The suites drive a vision training job inside a container on one or more
cluster nodes, then parse the rank-zero result artifact to produce metrics and
verdicts. The shipped configs cover these scorecard workloads:

.. list-table::
   :header-rows: 1
   :widths: 8 42 20 30

   * - Id
     - Workload
     - Harness
     - Profiles
   * - W1/W2
     - ResNet-50 on ImageNet-1k, one node / multi-node
     - ``native``
     - smoke, perf, train-5k, to-accuracy (W1 one node, W2 four nodes),
       precision-parity (W1)
   * - W3
     - ViT-B/16 on ImageNet-1k
     - ``native``
     - smoke, perf, train-5k
   * - W4
     - DETR-ResNet-50 on COCO 2017
     - ``task`` (detection)
     - smoke, perf, finetune
   * - W5
     - Vision Mamba (Vim-S) on ImageNet-1k
     - ``native`` (``mamba`` backend)
     - smoke, perf, train-5k
   * - W6
     - ViT-base-patch16-224 on ImageNet-1k, HF ``Trainer`` + FSDP
     - ``hf_trainer``
     - smoke, perf, train-5k, FSDP strategies
   * - W7
     - ResNet-18 on CIFAR-10, one GPU
     - ``native``
     - smoke, one epoch, perf
   * - W8
     - ViT-base fine-tune on Food-101
     - ``native`` (``transformers`` backend)
     - smoke, perf, finetune
   * - W9
     - SegFormer-B0 on ADE20K
     - ``task`` (segmentation)
     - smoke, perf, train-5k
   * - W10
     - Qwen2.5-VL-7B multimodal SFT on ChartQA, one node
     - ``task`` (vlm_sft)
     - smoke, perf, finetune
   * - W11
     - Qwen2.5-VL-72B multimodal SFT on ChartQA, multi-node
     - ``task`` (vlm_sft)
     - smoke (1N reference and multi-node), perf, finetune, scale-parity

They provide:

#. **Config-selected workload** — the model, FLOPs/image, optimizer, and
   scorecard workload id all come from the config, so the same suite code
   serves every row above without modification.
#. **Three training harnesses** — ``training.harness`` selects ``native`` (our
   own DDP loop with rocAL input), ``hf_trainer`` (HuggingFace Trainer with
   FSDP, W6), or ``task`` (detection, segmentation, and multimodal SFT loops,
   W4/W9-W11). All emit the same result artifact so their scorecard rows stay
   comparable.
#. **Two suites** — ``pytorch_vision_single`` (one node) and
   ``pytorch_vision_distributed`` (two or more nodes, one ``torchrun`` rank
   group per node).
#. **Parameter sweeps** — one full training run per enabled sweep (microbatch
   size, gradient accumulation, rocAL CPU vs GPU decode, standard vs heavy
   augmentation), each with its own result rows.
#. **Metric gating** — per-sweep, per-metric PASS/FAIL against a threshold
   file.
#. **Loss curve** — a per-sweep training-loss PNG plus a decreasing-trend
   check.
#. **Training-log error scanning** — configurable regex signatures (NCCL, GPU
   HW, OOM, segfault) fail a run early with a clear reason.
#. **HTML report + console summary** — per-test rows, a consolidated metric
   results page, per-sweep loss curves, and the full metric table.

The mode (single vs distributed) is reflected in the suite name, the metric
results HTML title, and the loss-curve titles and artifact names.

Quick start
===========

Single-node run:

.. code-block:: bash

   cvs run pytorch_vision_single \
     --cluster_file ./mi325x_1n_cluster.json \
     --config_file cvs/input/config_file/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_perf_config.json \
     --html ./logs/pytorch_vision_single.html --self-contained-html --capture=tee-sys

Distributed (multi-node) run:

.. code-block:: bash

   cvs run pytorch_vision_distributed \
     --cluster_file ./mi325x_2n_cluster.json \
     --config_file cvs/input/config_file/training/pytorch_vision/mi325x_pytorch_vision_resnet50_distributed_perf_config.json \
     --html ./logs/pytorch_vision_distributed.html --self-contained-html --capture=tee-sys

Use a **single-node** config with ``pytorch_vision_single`` and a
**distributed** config with ``pytorch_vision_distributed``. The config's
``training.distributed`` flag must match the suite and the cluster node count,
or the run fails immediately — a distributed config launched under the
single-node suite would otherwise train on one node and report it as a scaled
result.

The two suites
==============

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Suite (``cvs run <name>``)
     - File
     - Use with
   * - ``pytorch_vision_single``
     - ``pytorch_vision_single.py``
     - single-node config (``distributed: false``), exactly one cluster node
   * - ``pytorch_vision_distributed``
     - ``pytorch_vision_distributed.py``
     - multi-node config (``distributed: true``), two or more cluster nodes

Both suites share their implementations from ``_common.py``; sweep
parametrization and all fixtures and hooks live in ``conftest.py``.
``_common.py`` and ``conftest.py`` are helpers, not runnable suites.

Test lifecycle (report rows)
============================

Tests run in this pinned order. ``[sweep]`` = one row per enabled sweep.

.. list-table::
   :header-rows: 1
   :widths: 8 35 20 37

   * - Order
     - Test
     - Runs on
     - Purpose
   * - 1
     - ``test_stage_dataset``
     - once, when enabled
     - Copy the dataset volume onto every node (``training.dataset_staging``)
   * - 2
     - ``test_launch_container``
     - once
     - Launch and verify the container on every node
   * - 3
     - ``test_support_matrix_gate``
     - once
     - Stop the run when a sweep's model or precision is unsupported on the detected GPU architecture or ROCm version
   * - 4
     - ``test_verify_environment``
     - once
     - Verify torch, torchvision, HIP, GPU count, and GPU architecture
   * - 5
     - ``test_real_data_smoke[sweep]``
     - smoke profiles
     - Prove real ImageNet flows end to end before longer profiles are trusted
   * - 6
     - ``test_training[sweep]``
     - per sweep
     - Stage, train, scan the log, and parse the result artifact
   * - 7
     - ``test_rocal_overhead_comparisons``
     - once
     - Require a GPU-standard baseline for every CPU-decode and heavy-augmentation sweep
   * - 8
     - ``test_metric[sweep]``
     - per sweep
     - Threshold verdict for every metric, shown as a collapsible per-metric panel
   * - 9
     - ``test_loss_curve[sweep]``
     - per sweep
     - Render loss PNG; gate on downward trend
   * - 10
     - ``test_convergence[sweep]``
     - per sweep
     - Steps and wall-clock time to the configured accuracy target
   * - 11
     - ``test_print_results_table``
     - once
     - Console table + metric results HTML
   * - 12
     - ``test_teardown``
     - once
     - Tear the container down and confirm the image ID is unchanged

The suite never modifies the image. It starts a container from it and stages
the trainer scripts into that container's ``/tmp``. With ``container.lifetime``
``per_run`` (the default) teardown removes the container and everything in it.
With ``persistent`` or ``no_launch`` the container survives, so teardown
deletes the staged scripts first, except an image trainer
(``training.trainer`` ``image``), which belongs to the image. Teardown then
compares each node's image ID with the one read at launch and fails the run if
they differ. Run logs, results, and checkpoints written under mounted host
paths are not removed.

On a training failure or timeout, lingering ranks are killed so the next sweep
does not launch on top of them. A training failure is isolated to that sweep's
``test_training`` row; other sweeps still run, and that sweep's downstream
``test_metric`` and ``test_loss_curve`` rows are skipped.

Multi-node topology
===================

``torchrun`` is launched once per node, each with its own ``--node-rank``,
because a single broadcast command cannot carry per-node identity. The first
host in the cluster file is the rendezvous endpoint on
``training.master_port``; single-node runs use ``--standalone`` instead and
reserve no port.

``NNODES`` and ``NODE_RANK`` are exported by the launcher after any
``training.env_vars``, so a single-node pair left in a config cannot silently
collapse a multi-node launch to one rank.

The dataset path must resolve identically on every node, and rank zero owns the
result artifact.

Ranks leave together. NCCL sends are asynchronous, so a rank that exits right
after its last collective can cut off data a peer is still receiving; a final
broadcast ended that way on four nodes, with the peers decoding garbage after
a 120-second timeout. Each rank therefore synchronizes its GPU and checks in
through the rendezvous store, and none exits until all have checked in.

The node count is never declared in the config. Sweep names encode only
per-device dimensions, so one distributed config runs unchanged on 2, 4, or
more nodes; ``world_size`` and the effective global batch are derived as
``gpus_per_node x nodes`` at run time and cross-checked against the artifact.
This mirrors jaxmaxtext, whose sweep keys likewise omit topology.

Energy is measured by CodeCarbon on rank zero's node only, so on a multi-node
run ``energy_kwh`` and ``images/kWh`` are per-node figures; images are scaled
to that node's share so the ratio stays comparable across topologies.

Distributed configs bind-mount the host Thor2 provider,
``/usr/local/lib/libbnxt_re-rdmav34.so``, and the host ``libibverbs.so.1``.
Before training, the suite copies that host library over the copy baked into
the container and opens every rail. The baked provider does not match the TW
kernel, and the provider alone segfaults against the image's older
``libibverbs``. The data path is all eight rails (``NCCL_IB_HCA=rdma0``
through ``rdma7``, RoCE GID 3). ``eno0`` is only the TCP bootstrap. These
nodes share that layout, so the values are set in the distributed configs
rather than left as placeholders.

``NCCL_DMABUF_ENABLE`` stays ``0``. With it set to ``1``, four-node ResNet-50
runs on these nodes segfaulted inside ``libdrm_amdgpu`` while RCCL registered
GPU memory, on four separate sweeps of one perf run, always on the same node.
The same primary sweep with DMA-BUF registration off completed both repeats
(41,790 and 42,930 images/s on four nodes).

A start can still fail with DMA-BUF off. A 32-rank NCCL start on these nodes
segfaults one rank in ``amdgpu_bo_query_info`` (``libdrm_amdgpu``, ROCm 7.2.4)
about one time in ten: 4 of 40 with ``NCCL_CUMEM_ENABLE=1``, 3 of 38 with it
set to ``0``, and 1 of 11 with ``RCCL_USE_AMD_SMI_LIB=0``, on whichever node.
The surviving ranks then waited in NCCL teardown until the 40-minute launch
timeout. Each rank now proves its start with one all-reduce within
``training.startup_timeout_s`` (default 300 seconds), and exits at once if it
fails. The same segfault also hit FSDP and HF Trainer runs during warmup,
when they create their remaining communicators. A launch that ends before
warmup finishes is relaunched up to ``training.startup_retries`` times; the
distributed configs allow 3, and the test fails if the last attempt also ends
early. The failed attempt's logs are kept as
``startup_failure<N>.node<R>.log``, and the relaunch count appears in the
report as ``startup_retries``. Each attempt's kernel-log scan covers that
attempt only. A failure inside the measured window is never relaunched.

Scaling efficiency needs a calibrated reference. Set
``training.scaling_baseline.images_per_sec_total`` from a prior single-node
run's ``results.json``, and ``num_nodes`` to that run's node count, before the
metric appears. Left at ``0.0`` it is omitted rather than reported as a
misleading zero, so a distributed run never claims an efficiency it cannot
substantiate. A sweep that differs in throughput from the workload baseline
sets its own ``scaling_baseline`` from a single-node run of that same sweep,
and the sweep's baseline is the one used.

Scale parity compares quality rather than throughput. Set
``scaling_baseline.accuracy_metric`` (``top1_accuracy_pct``, ``map_50_95``,
``miou_pct``, or ``vlm_benchmark_score``) and ``accuracy_value`` from the same
reference run, and the distributed run reports
``scale_parity_accuracy_delta``: its own value minus the reference, in points.
Both keys must be set together.

The reference must train on the same global batch, or the delta measures the
batch change instead of the node count. The W11 scale-parity profile runs the
finetune recipe on four nodes against the same recipe on two nodes with
``gradient_accumulation_steps`` 2, which keeps the per-GPU batch at 1. Changing
the per-GPU batch instead also changes padding and loss weighting.

Training crop
=============

Training decodes the full frame, then applies rocAL's random resized crop
with the torchvision defaults (area 8% to 100%, aspect 3:4 to 4:3) and a
horizontal flip. The previous train path used ``image_slice``, which crops a
random window and stretches it to 224. A 90-epoch ResNet-50 run on that path
finished at 13.1% Top-1 against the 75.5% qualification target. Evaluation is
unchanged: shorter side 256, then a 224 center crop.

Training sampling
=================

Every rank reads the whole training set in its own seeded order, which rocAL
reshuffles on each pass. One epoch is each rank's share of the set
(``ceil(N / world_size)`` images), so a rank's full pass spans ``world_size``
epochs. rocAL shards are contiguous runs of the class-sorted file list and it
shuffles only within a shard, so a sharded loader hands each of 8 ranks a fixed
block of about 125 classes. BatchNorm batch statistics then encode which block a
batch came from: a 5,000-step ResNet-50 run on sharded input reached train loss
2.6 at 5.8% validation Top-1. Evaluation still shards, because it must see each
validation image exactly once.

A full validation pass uses the largest number of ranks that divides the
sample count, so every evaluating rank gets an equal shard and builds its
pipeline once: 25 of 32 ranks at 2,000 images each for ImageNet on four nodes.
Unequal shards made rocAL rebuild the pipeline on every pass, and each
retired pipeline kept its GPU memory until a four-node run failed to
allocate. The forward runs on the unwrapped model, because DDP's buffer
broadcast is a collective that the idle ranks would never join; every rank
first takes rank zero's BatchNorm statistics, as that broadcast would.

Large-batch recipe
==================

The four-node target-accuracy profile trains at 8,192 images per step, four
times W1's 2,048. The W1 recipe with the learning rate scaled linearly to 3.2
(Goyal et al., 2017) finished 90 epochs at 75.12% Top-1 and 92.32% Top-5,
short of the 75.5 and 92.5 targets. ``zero_init_residual`` starts every
residual block as the identity and raised that to 75.27 and 92.55. Adding
``label_smoothing: 0.1`` reached 75.60 and 92.59 at epoch 81, and 75.66 and
92.70 on a repeat. The single-node
profile keeps the plain recipe, which already passes at its batch size.

Evaluation label correctness
============================

Every evaluation records a per-class label histogram as
``eval_label_classes_observed`` plus ``eval_label_min_per_class`` and
``eval_label_max_per_class``, and fails outright on any label outside
``[0, num_classes)``. Sample count alone cannot detect a bad label mapping: a
truncated or scrambled label space still totals the right number of images.

On a full ImageNet-1k validation set a correct pass reports 1000 classes with
min == max == 50.

The evaluation batch size is chosen automatically as the largest divisor of
the per-rank shard that does not exceed the training batch size, so evaluation
never leaves a partial batch. This matters because rocAL's default
``LAST_BATCH_FILL`` pads a partial final batch with extra samples, and those
extras land in the accuracy numbers.

When the evaluation set does not divide by the world size (Food-101's 25,250
images over 8 ranks), the shards differ by one image. rocAL starts shard ``i``
at ``floor(i * N / shards)`` and fills the short batch by reading on into the
next shard, so each rank keeps exactly the images between its own boundaries.
Ranks that finish early keep joining the per-batch collective without fetching
until every rank is done. Measured on Food-101: trimming to these boundaries
yields 250 images in every class, where the earlier "first ranks take the
remainder" rule gave 249-251. Measured over 8 shards at batch 128
(6,250 per shard): ``FILL`` yielded 50,176 samples with 50-72 images per class,
``LAST_BATCH_PARTIAL`` 48,976 with 16 classes missing entirely, and
``LAST_BATCH_DROP`` 48,128 with 32 missing. Sizing the batch to divide exactly
yields 50,000 with a uniform 50 per class. Evaluation throughput is not a
reported metric, so the batch size costs nothing.

Threshold files for the full-evaluation profiles gate
``eval_label_classes_observed`` at 1000 so a regression in this path fails the
run rather than quietly skewing accuracy. Smoke profiles cap evaluation with
``eval_steps`` and therefore cannot observe every class, so they record the
value without gating it.

Metrics and PASS/FAIL
=====================

Each ``test_metric[sweep]`` compares every parsed metric against its threshold
spec in the sweep's cell of the threshold file. The pytest HTML report shows the
per-metric verdicts in a collapsible panel under that row, and the sweep's
``metric_results.html`` lists them as one of the statuses below. Every metric is
checked even after one fails; the test then fails once, listing every failure.

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Status
     - Meaning
   * - PASS
     - value satisfies the threshold
   * - FAIL
     - value violates the threshold
   * - RECORD
     - no threshold, an ``info`` threshold, or ``enforce_thresholds`` is false — value logged, not gated

A metric the run did not produce shows as skipped, unless the threshold file
gates it (any kind other than ``info``) or the run mode requires it, which
fails the test. With
``enforce_thresholds`` on, a gated metric with no threshold also fails.

Metrics surfaced (namespace ``training.*``): ``images_per_sec``,
``images_per_sec_per_gpu``, ``tflops_per_sec_per_gpu``, ``mfu_pct``,
``step_time_ms_{mean,p50,p95}``,
``peak_memory_{allocated,reserved,used}_mb``,
``data_loader_images_per_sec``, ``checkpoint_{save,load}_seconds``,
``checkpoint_state_match``, ``checkpoint_loss_delta``,
``gradient_accumulation_overhead_pct``, ``augmentation_overhead_pct``,
``rocal_cpu_overhead_pct``, ``loss_{initial,final}``,
``loss_step_{100,500,1000,5000}``, ``top1_accuracy_pct``,
``top5_accuracy_pct``, ``eval_loss``, ``eval_sample_count``,
``convergence_{step,time_seconds}``, ``energy_kwh``, ``images_per_kwh``,
``scaling_efficiency_pct``, ``scale_parity_accuracy_delta``,
``precision_parity_{loss,grad_norm}_delta_pct``.

The precision-parity profile runs ResNet-50 for ten steps twice from the same
seed on the same fixed synthetic batch, once in FP32 and once under BF16
autocast. Non-perf runs log the gradient norm at every loss sample; perf runs
skip it so the extra reduction stays out of the measured step. The BF16 sweep
reports the mean per-step relative difference of loss and gradient norm
against the FP32 sweep with the same model, batch, data path and augmentation.
Both values are recorded rather than gated, because no accepted bound exists
yet.

The profile uses synthetic data because rocAL's ImageNet order is not
reproducible across runs: two FP32 runs on it differed as much as FP32 and
BF16 did. On the synthetic batch, two FP32 runs agree to within about 1% on
gradient norm over the first ten steps. Longer windows are not useful, because
the model memorizes the batch and relative loss differences grow as the loss
nears zero. Synthetic sweeps have no validation split, so non-perf profiles
made only of synthetic sweeps run without evaluation.

Task workloads replace Top-1/Top-5 with their own quality metric:
``map_50_95`` and ``map_50`` (W4, COCO), ``miou_pct`` and
``pixel_accuracy_pct`` (W9, ADE20K), and ``vlm_benchmark_score`` (W10/W11,
ChartQA relaxed accuracy). Multimodal runs add ``multimodal_samples_per_sec``
and ``tokens_per_sec``, and report TFLOPS from ``6 x parameters x tokens``.
The quality metric is required whenever the profile evaluates, so a run that
silently skips evaluation fails rather than passing without it.

``images_per_sec`` covers training only: evaluation passes inside the measured
window are subtracted, so a smoke profile's full validation pass does not
deflate its throughput.

Gating is threshold-driven and requires ``enforce_thresholds: true``. A
threshold entry with ``"kind": "info"`` always passes (record-only).

Reports and logs
================

- **Results table** — one row per test; metric rows show PASS/FAIL from the
  threshold check.
- **Metric Results** — every ``test_metric`` row links to a single shared
  ``metric_results.html`` (Sweep | Metric | Expected | Actual | Unit |
  Status), titled with the mode.
- **Loss Curve** — each ``test_loss_curve`` row links to and inlines a
  per-sweep PNG.
- **Result artifacts** — rank zero writes ``results.json``, and each node
  writes ``training.node<R>.log``, below
  ``{paths.log_dir}/pytorch_vision/<sweep-label>/<run-id>/``.
- **Run Deck** — ``pytest --html`` also writes ``pytorch_vision_run_deck.html``,
  ``.json``, and ``pytorch_vision_run_deck_viewer.html`` next to the pytest
  report. Both ``pytorch_vision_single`` and ``pytorch_vision_distributed``
  share ``cvs/lib/report/profiles/pytorch_vision.json``. Cells are the sweep
  names (model, precision, microbatch, gradient accumulation, resolution, and
  rocAL data path). The headline metric is images/s/GPU. Single-node runs omit
  scaling efficiency. Each ``test_metric`` row expands to the same collapsible
  pass/fail panel the other training suites use, and still links to
  ``metric_results.html``.
- **Loss curve on the deck** — sampled ``(step, loss)`` points are copied into
  the deck cell, so the viewer can draw loss against step. The PNG linked from
  ``test_loss_curve`` is unchanged.

Prerequisites
=============

- Passwordless SSH from the control host to each cluster node (key in the
  cluster file), and Docker available on the nodes.
- A container image bundling PyTorch and rocAL for ROCm
  (``container.image``). The public ``rocm/pytorch`` images do **not** ship
  rocAL; see ``build_tools/pytorch_vision/`` for the image build.
- ImageNet-1k reachable at the same path on every node, laid out as
  ``train/<label>/*.JPEG`` and ``val/<label>/*.JPEG``. CVS does not download
  it, because its distribution requires separate access terms.
- Every ``.JPEG`` must be a real JPEG. ImageNet-1k train ships one PNG under
  a ``.JPEG`` name (n02105855_2933, class index 230), and rocAL aborts the whole
  run when it reaches it: a segfault in ``libjpeg`` or ``libstdc++`` partway
  through any profile long enough to decode that file. Run
  ``build_tools/pytorch_vision/sanitize_imagefolder.py <root>`` once to find
  such files, and add ``--fix --backup-dir <dir>`` to re-encode them as RGB
  JPEGs with the originals kept. On the CVS copy it flagged that single file;
  its 86 JPEGs with very large metadata segments decode correctly and are left
  alone.
- No side may exceed 8000 pixels. rocAL decodes into a buffer of at most
  1000x1000 and TurboJPEG scales down by at most 1/8, so a longer side overruns
  the buffer and segfaults inside ``libjpeg``. ImageNet-1k train has one such
  file (9331x2105, class index 718); the sanitizer flags it as ``oversize`` and
  ``--fix`` shrinks it to fit. After both fixes every training image passed two
  random-crop passes through the training pipeline without a fault.
- The W4-W11 data and weights live under one host directory, mounted at
  ``/datasets/cvs_vision`` and set through the
  ``<changeme-cvs-vision-host-path>`` placeholder. It holds the HuggingFace cache
  (``hub/``) and the prepared datasets: ``cifar10/`` and ``food101/`` as
  ImageFolder trees, ``coco/`` (``train2017``, ``val2017``, ``annotations``),
  and ``ade20k/ADEChallengeData2016``. Runs set ``HF_HUB_OFFLINE=1``, so every
  model must already be in the cache.

See also :doc:`/how-to/run-tests/index` for common ``cvs run`` flags and
workflow, and
:doc:`/reference/configuration-files/training/pytorch_vision` for the
variable-by-variable config reference.

FSDP sharding strategy
======================

``training.fsdp_strategy`` selects ``full_shard`` (the default, parameters
spread over every rank) or ``hybrid_shard`` (shard within a node, replicate
across nodes). The choice depends on the cross-node fabric. Before the
distributed configs pinned NCCL to the 400G rails, four-node W6 measured 11,616
images/s with ``full_shard`` against 24,059 with ``hybrid_shard``, because
``full_shard``'s cross-node all-gathers cost more than the added parallelism.
On the eight 400G RoCE rails the gap is 3-5%: 32,440 against 33,450 to 34,150. ``hybrid_shard`` stays the faster choice for a model
that fits in one node's memory.


Sweep ordering and page-cache warming
=====================================

Sweeps in a profile run back to back against the same ImageNet shards on the
shared filesystem, so later sweeps read data the earlier ones have already
pulled into the page cache. For workloads whose step time is bounded by input
throughput this dominates the measurement: running W2's five sweeps in reverse
moved the same ``MBS=128`` rocAL-GPU sweep from 18,096 to 34,351 images/s, and
the ``MBS=256`` sweep from 21,997 to 47,266, purely by position. The
rocAL-CPU-decode sweep was unaffected (13,746 against 13,437) because its
bottleneck is decode rather than I/O, which is what identifies the cause.

The consequence is that cross-sweep comparisons within a loader-bound profile
are not trustworthy as measured: W2's accumulation, augmentation, and CPU-decode
overhead rows came out negative, implying the more expensive configuration was
faster. Treat them as unreliable rather than as results.

Compute-bound profiles are far less exposed. W3's five sweeps spread about 19%
against W2's 190%, and its overhead rows are plausible (1.65% accumulation,
9.64% CPU decode, 3.39% heavy augmentation).

``training.sweep_repeats`` addresses this. With a value above 1 the suite runs
every enabled sweep once per round, reshuffling the order each round with
``training.sweep_order_seed``, and reports the median throughput and step time.
Every sweep therefore takes a turn in each cache state instead of one sweep
always reading cold. Repeating a sweep consecutively would not work, because it
would leave that sweep in the same cache state for all of its repeats.

Checks take the worst repeat rather than the median: a checkpoint round trip
that fails in one repeat fails the sweep, and peak memory and the checkpoint
deltas are the largest any repeat produced. The schedule runs once. A sweep
that fails is reported on its own row and drops out of later rounds while the
other sweeps finish.

W1 and W2's perf profiles use three repeats. On W2 this moved the CPU-decode
overhead from -24.4% to 23.1% and the accumulation overhead from -3.6% to 41.3%,
both of which are now the right sign and the right order of magnitude. The
augmentation row remains slightly negative at -5.7%, so it is closer to noise
than to a measurement; more repeats would tighten it further.

Dataset staging
===============

ResNet-50 is limited by input, not by the GPUs. On one MI325X node with batch
256 per GPU it trained at 38,411 images/s on synthetic data, 12,016 images/s
reading ImageNet from the shared filesystem, and 24,211 images/s reading the
same files from ``/dev/shm``. Top-1 after 5,000 steps was unchanged (40.10%
against 39.06%). Raising ``rocal_num_threads`` from 8 to 16 lowered throughput
to 19,505 images/s, because eight ranks then ask for more decode threads than
the node's 120 CPUs.

``training.dataset_staging`` makes that local copy part of the run. When it is
enabled, ``test_stage_dataset`` copies the ``source`` directory to
``destination`` on every node in parallel, verifies the copy's file count and
total bytes against the source, and the container mounts the copy in place of
the source volume:

.. code-block:: json

   "dataset_staging": {
     "enabled": true,
     "source": "<changeme-imagenet-host-path>",
     "destination": "/dev/shm/cvs-imagenet-1k"
   }

ImageNet-1k (1,331,476 files, 154 GB) copied into ``/dev/shm`` in 57 seconds
on an MI325X node, plus about 40 seconds to summarise the source. A later run
finds the verified copy and reuses it after the same summary, so the copy is
paid once per node until the source changes. A destination that holds files
CVS did not stage is left untouched and the run fails instead.

``/dev/shm`` holds the copy in RAM: about 146 GB of each 3 TB MI325X node,
alongside about 100 GB used by a training run, and the nodes have no swap. On
smaller or shared nodes point ``destination`` at local NVMe. The copy stays
after the run so later runs can reuse it; set ``remove_after_run: true`` to
delete it in ``test_teardown`` instead, at the cost of copying again next
time. A reboot clears ``/dev/shm``. The W1 and W2 perf, train-5k, and
target-accuracy configs enable staging, and they share one destination, so a
node holds a single copy. Other ImageNet profiles can add the same block where
storage is the bottleneck; W6's ``ImageFolder`` loader is bound by CPU decode
and gained 2-4%, so its configs leave staging off.


The ``hf_trainer`` harness (W6)
===============================

W6 runs ViT-base-patch16-224 through the HuggingFace ``Trainer`` with FSDP
rather than our own DDP loop. It differs from W3 in more than node count:

* **Image** — ``transformers``, ``accelerate``, and ``datasets`` are not in the
  rocAL image. W6 uses ``cvs/pytorch-vision-hf``, built by
  ``build_tools/pytorch_vision/Dockerfile.hf-7.2.4`` on top of the rocAL image
  so both harnesses share one ROCm/PyTorch baseline.
* **Data** — ``Trainer`` builds its own ``DataLoader`` from a torchvision
  ``ImageFolder``, so the rocAL pipeline is not used. The data loader
  throughput row is filled by timing that loader in isolation instead.
* **Sharding** — FSDP with ``transformer_layer_cls_to_wrap=["ViTLayer"]``,
  replacing the parameter replication DDP performs in W1-W3.
* **Checkpoints** — FSDP shards parameters, so save/resume parity is verified
  against a gathered ``FULL_STATE_DICT`` rather than each rank's local shard.
* **Weights** — ``sweep.pretrained`` selects the initialization. The smoke
  profile loads ``google/vit-base-patch16-224`` and reports real accuracy from
  the first step; the perf and ``train_5k`` profiles train the same
  architecture from scratch so the loss curve, loss milestones, and convergence
  rows carry information and stay comparable with W3. Fine-tuning a converged
  checkpoint makes those rows meaningless, which is why they are split across
  profiles rather than taken from a single run.

``full_shard`` spreads the 86M-parameter model across every rank, so its
scaling depends on cross-node all-gather bandwidth. See
`FSDP sharding strategy`_ for the ``hybrid_shard`` comparison.

Because ``Trainer`` owns the loop, it also owns the optimizer and LR schedule.
The ``training.lr_schedule`` block and the learning-rate trajectory assertion
apply to the ``native`` harness only; for W6 the scheduler actually used is
recorded in the artifact as ``hf_lr_scheduler_type``.


The ``task`` harness (W4, W9, W10, W11)
=======================================

Detection, segmentation, and multimodal SFT do not fit a classification loop,
so ``training.harness: task`` with ``training.task`` set to ``detection``,
``segmentation``, or ``vlm_sft`` runs them through ``tasks.py``, staged next to
the benchmark script. Each task owns its dataset, collate, loss, and
evaluation; the harness owns everything the scorecard compares across
workloads: warmup, the timed window, gradient accumulation, the loss curve and
milestones, CodeCarbon, the checkpoint round trip, and the result artifact.
These sweeps use ``data_mode: dataset`` and ``backend: transformers``, and
``training.task_options`` carries the per-task settings below.

* **W4 DETR** — ``facebook/detr-resnet-50`` on COCO train2017 with DDP. The
  evaluation runs ``post_process_object_detection`` on each rank's slice of
  val2017 and scores the gathered detections with ``pycocotools`` on rank
  zero. ``pad_multiple`` rounds each batch's padded canvas up to a bucket, and
  the configs set ``MIOPEN_FIND_MODE=FAST``: DETR batches change shape every
  step, and a MIOpen kernel search per new shape otherwise dominated the run.
  The smoke profile measured 44.1 mAP@0.5:0.95 on 200 val images, against
  42.0 published for this checkpoint on the full set.
* **W9 SegFormer** — ADE20K with ``reduce_labels`` (background is ignored).
  Training uses random scale, flip, and 512 crops; evaluation resizes to the
  crop and upsamples the logits. Smoke loads the ADE-fine-tuned checkpoint,
  while perf and train-5k start from the ImageNet ``nvidia/mit-b0`` encoder.
* **W10/W11 Qwen2.5-VL** — ChartQA SFT under FSDP with activation
  checkpointing. Rank zero loads the weights and the other ranks build an
  empty model, so the 72B checkpoint is read once per node rather than once
  per GPU. Prompt tokens are masked from the loss. Evaluation reports the
  validation loss and ChartQA relaxed accuracy (5% numeric tolerance) from
  batched ``generate`` with ``synced_gpus``. ``max_pixels`` caps the image
  tokens; at the shipped 401,408 the 7B model scored 73.4 on a 64-sample smoke
  evaluation, below the published figure, which uses a much higher image
  resolution.

The ``finetune`` run mode covers W4, W8, W10, and W11: an accuracy-phase run
from a pretrained checkpoint with evaluation required and the loss curve
recorded, but without the 5,000-step milestone rows of ``train_5k``.

Vision Mamba and HF backbones on the native harness
===================================================

W5 and W8 use the native rocAL loop with a different model builder.
``model: vim_small`` with ``backend: mamba`` builds Vision Mamba (bidirectional
selective scan, middle class token) and, with ``task_options.pretrained_file``,
loads ``hustvl/Vim-small-midclstok``. The smoke profile reproduces the
checkpoint's accuracy: 80.35% Top-1 on the full ImageNet validation set against
80.5% published. ``sweep.model_id`` with ``backend: transformers`` wraps any HF
image classifier; W8 sets ``task_options.input_normalization: half`` because
the ViT checkpoints were trained on inputs scaled to ``[-1, 1]``.

Both need the task image, ``cvs/pytorch-vision-tasks``, built by
``build_tools/pytorch_vision/Dockerfile.tasks-7.2.4`` on top of the HF image. It
adds timm, pycocotools, and ``mamba_ssm`` from upstream main. The last release
does not build on ROCm 7, and ``MAMBA_KEEP_CUDA_BUILD`` keeps the Mamba-1
``selective_scan`` kernel Vision Mamba needs. ``HIP_ARCHITECTURES`` must be set
because ``docker build`` has no GPU to probe.

Measured on MI325X (8 GPUs per node)
=====================================

Single node, one run of the primary sweep unless noted:

* **W1**, reading the staged ``/dev/shm`` copy: perf 26,718 images/s (GPU
  decode, batch 128, median of three repeats) and 31,661 at batch 256, against
  13,400 and 13,242 from the shared filesystem. CPU decode held 14,403, so it
  is bound by decode rather than storage. Train-5k from scratch: 39.26% Top-1,
  65.77% Top-5, 24,219 images/s (39.06% at 12,016 from the shared filesystem).
  To-accuracy: 75.85% Top-1 and 92.62% Top-5 (targets 75.5 and 92.5), reached
  at epoch 81 after 3,371 seconds at 32,678 images/s, 58 minutes for the whole
  run. Smoke of the pretrained weights is a separate profile and scores the
  published checkpoint.
* **W3** train-5k from scratch: 27.13% Top-1 at 11,190 images/s.
* **W4** smoke 44.14 mAP@0.5:0.95 (200 images) at 40.7 images/s; perf 76.6
  images/s at batch 4 and 54.4 at batch 2; a short fine-tune scored 39.96 mAP.
* **W5** smoke 80.35% Top-1 on the full validation set. Perf about 2,000-2,360
  images/s. Train-5k from scratch: 43.84% Top-1 at 2,356 images/s.
* **W6** single-node perf: 9,724 and 9,522 images/s on the two standard sweeps,
  6,123 images/s with heavy augmentation. A staged copy moved these by 2-4%
  (9,872, 9,886, and 6,292), so the W6 configs read the shared filesystem.
* **W7** one epoch: 40.45% Top-1. Perf 11,600-13,000 images/s on one GPU's
  worth of the node measurement.
* **W8** fine-tune: 88.17% Top-1 (target 85) at 10,100 images/s. Smoke of the
  fresh 101-way head after 10 steps was 6.68% Top-1 with 250 images in every class.
* **W9** smoke 28.07 mIoU and 80.21% pixel accuracy at 1,553 images/s. Perf
  1,978 and 1,681 images/s. Train-5k from the ImageNet encoder: 25.84 mIoU at
  1,726 images/s.
* **W10** smoke ChartQA relaxed accuracy 73.4 on 64 samples, 8.84 samples/s
  and 4,599 tokens/s. Perf 10.1 samples/s (5,235 tokens/s) and 7.9 samples/s.
  Fine-tune scored 75.6.
* **W11** single-node smoke: 1.78 samples/s, 898 tokens/s.

Four nodes, DMA-BUF registration off, every distributed profile passing:

* **W2**, reading the staged copy: perf, median of three repeats, 84,995
  images/s on the primary sweep (79.5% scaling efficiency), 113,457 at batch
  256, 81,361 with heavy augmentation, 64,784 with GA=4, and 24,436 with CPU
  decode. Train-5k reached 51.34% Top-1 and 76.41% Top-5 at 88,073 images/s
  (90.9%), with the loss falling from 7.09 to 2.10 and all 1,000 validation
  classes present. Two perf sweeps relaunched after a failed NCCL start.
  To-accuracy: 75.66% Top-1 and 92.70% Top-5 at epoch 81, converged after
  1,043 seconds at 111,523 images/s (85.3% of four times W1's to-accuracy
  rate, 0.19 points below its Top-1), 18 minutes for the whole run.
* **W6** perf: 32,740 and 33,970 images/s on the standard sweeps (85.8% and
  89.0% of four times the single-node reference) and 22,800 with heavy
  augmentation. ``full_shard`` held 32,440 images/s on all three of its sweeps
  and ``hybrid_shard`` 33,450 to 34,150. Train-5k reached 32.35% Top-1 at
  30,078 images/s (78.8%).
* **W11** smoke: 7.17 samples/s, 3,739 tokens/s, ChartQA relaxed accuracy 78.1
  on the smoke sample. Perf: 9.42 samples/s (4,892 tokens/s) and 4.04
  samples/s. Fine-tune: 6.54 samples/s, 3,395 tokens/s, ChartQA 73.0.

Two nodes, four runs of every distributed profile across two node pairs:
training throughput varied by under 2% between runs. W2 train-5k ranged from
39.45% to 47.66% Top-1, W6 train-5k held 25.7%, and W11 fine-tune scored
ChartQA 80.08 at 4.06 samples/s. These runs and three more at four nodes set
the shipped ``by_nodes`` gates.
