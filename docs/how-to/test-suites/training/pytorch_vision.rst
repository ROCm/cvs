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
verdicts. The shipped configs cover this scorecard workload:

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

The trainer also implements the ``hf_trainer`` and ``task`` harnesses and the
Vision Mamba and Hugging Face model builders that later scorecard workloads use.
Their configs are not part of this release.

The suites provide:

#. **Config-selected workload** — the model, FLOPs/image, optimizer, and
   scorecard workload id all come from the config, so the same suite code
   serves every workload without modification.
#. **Three training harnesses** — ``training.harness`` selects ``native`` (our
   own DDP loop with rocAL input), ``hf_trainer`` (HuggingFace Trainer with
   FSDP), or ``task`` (detection, segmentation, and multimodal SFT loops). All
   emit the same result artifact so their scorecard rows stay comparable. The
   shipped ResNet-50 configs use ``native``.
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
through ``rdma7``, RoCE GID 3). ``eno0`` is only the TCP bootstrap. Those
values, and the two host library paths, belong to one site's NICs, so the
distributed samples ship ``NCCL_IB_HCA``, ``NCCL_IB_GID_INDEX``,
``NCCL_SOCKET_IFNAME`` and both mounts as ``<changeme>`` placeholders and the
config does not load until you replace them. ``rdma0`` through ``rdma7``, GID 3
and ``eno0`` are the values of the Broadcom Thor2 nodes this was measured on.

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
batch change instead of the node count. A scale-parity run compares the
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
``map_50_95`` and ``map_50`` (detection), ``miou_pct`` and
``pixel_accuracy_pct`` (segmentation), and ``vlm_benchmark_score`` (multimodal
SFT, ChartQA relaxed accuracy). Multimodal runs add ``multimodal_samples_per_sec``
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
  JPEGs with the originals kept. Use a separate ``--backup-dir`` for each
  dataset root: the run stops before changing any image if a backup already
  there holds different contents. On the CVS copy it flagged that single file;
  its 86 JPEGs with very large metadata segments decode correctly and are left
  alone.
- No side may exceed 8000 pixels. rocAL decodes into a buffer of at most
  1000x1000 and TurboJPEG scales down by at most 1/8, so a longer side overruns
  the buffer and segfaults inside ``libjpeg``. ImageNet-1k train has one such
  file (9331x2105, class index 718); the sanitizer flags it as ``oversize`` and
  ``--fix`` shrinks it to fit. After both fixes every training image passed two
  random-crop passes through the training pipeline without a fault.

See also :doc:`/how-to/run-tests/index` for common ``cvs run`` flags and
workflow, and
:doc:`/reference/configuration-files/training/pytorch_vision` for the
variable-by-variable config reference.

FSDP sharding strategy
======================

``training.fsdp_strategy`` selects ``full_shard`` (the default, parameters
spread over every rank) or ``hybrid_shard`` (shard within a node, replicate
across nodes) for the ``hf_trainer`` harness. The choice depends on the
cross-node fabric: ``full_shard``'s cross-node all-gathers can cost more than
the added parallelism, and ``hybrid_shard`` stays the faster choice for a model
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

Compute-bound profiles, where storage is not the bottleneck, are far less exposed.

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
``destination`` on every node in parallel, verifies the copy against a manifest
of the source, and the container mounts the copy in place of the source volume.
The manifest lists every file's relative path, size and modification time and
every directory name, so a file moved to another class, replaced by one of the
same size, or an added empty class directory all count as a change:

.. code-block:: json

   "dataset_staging": {
     "enabled": true,
     "source": "<changeme-imagenet-host-path>",
     "destination": "/dev/shm/cvs-imagenet-1k"
   }

ImageNet-1k (1,331,476 files, 154 GB) copied into ``/dev/shm`` in 57 seconds
on an MI325X node. Building its manifest takes under a minute. A later run
builds the same manifest, finds a copy whose marker matches it and reuses the
copy, so the copy is paid once per node until the source changes. The copy keeps
modification times, which is what lets it be checked against the same manifest.
A change that keeps both the size and the modification time, such as
``rsync -t`` over a file of equal length, is not detected. A destination that
holds files CVS did not stage is left untouched and the run fails instead.

``/dev/shm`` holds the copy in RAM: about 146 GB of each 3 TB MI325X node,
alongside about 100 GB used by a training run, and the nodes have no swap. On
smaller or shared nodes point ``destination`` at local NVMe. By default the copy
stays after the run so later runs can reuse it. Concurrent runs on a node share
that one copy, so do not change the source while a run is reading it. Set
``remove_after_run: true`` for a disposable copy: it goes in its own
``<destination>-<run id>`` directory, so removing it in ``test_teardown`` can
never delete files another run is reading, at the cost of copying again next
time. A run that dies before teardown removes its per-run copy when the
container fixture is torn down. A reboot clears ``/dev/shm``. The W1 and W2
perf, train-5k, and target-accuracy configs enable staging, and they share one
destination, so a node holds a single copy. Other ImageNet profiles can add the same block where
storage is the bottleneck; a loader bound by CPU decode gains little from it.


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

Two nodes, four runs of every distributed profile across two node pairs:
training throughput varied by under 2% between runs. W2 train-5k ranged from
39.45% to 47.66% Top-1. These runs and three more at four nodes set the shipped
``by_nodes`` gates.
