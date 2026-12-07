.. meta::
  :description: PyTorch Vision training configuration and threshold reference
  :keywords: CVS, PyTorch, torchvision, rocAL, ImageNet, config schema

**************************
PyTorch Vision training
**************************

The PyTorch Vision suites use the same configuration split as JAX MaxText:

- the cluster file contains SSH access and the selected node(s)
- ``*_config.json`` contains the container and training workload
- the sibling ``*_threshold.json`` contains per-sweep metric gates

Files live in ``cvs/input/config_file/training/pytorch_vision/`` and are named
``<gpu>_pytorch_vision_<model>_<mode>_<profile>_config.json`` with a matching
``_threshold.json``.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Config
     - Purpose
   * - ``mi325x_pytorch_vision_resnet50_single_smoke_config.json``
     - 5-step real-data smoke check
   * - ``mi325x_pytorch_vision_resnet50_single_perf_config.json``
     - 50-step performance sweeps: GA, rocAL CPU vs GPU, standard vs heavy augmentation
   * - ``mi325x_pytorch_vision_resnet50_single_train5k_config.json``
     - 5,000-step loss-curve and accuracy profile
   * - ``mi325x_pytorch_vision_resnet50_single_to-accuracy_config.json``
     - Protected train-to-target-accuracy profile (needs ``allow_long_run``)
   * - ``mi325x_pytorch_vision_resnet50_distributed_to-accuracy_config.json``
     - The same target on four nodes with the large-batch recipe
   * - ``mi325x_pytorch_vision_resnet50_single_synthetic_config.json``
     - Synthetic on-GPU input; measures model, optimizer, and DDP without storage
   * - ``mi325x_pytorch_vision_resnet50_single_precision-parity_config.json``
     - Ten-step FP32 against BF16 comparison on one fixed synthetic batch
   * - ``mi325x_pytorch_vision_resnet50_distributed_smoke_config.json``
     - Multi-node real-data smoke check
   * - ``mi325x_pytorch_vision_resnet50_distributed_perf_config.json``
     - Multi-node scaling pair for the single-node MBS=128 GPU-standard cell
   * - ``mi325x_pytorch_vision_resnet50_distributed_train5k_config.json``
     - Multi-node 5,000-step loss-curve and accuracy profile

Top-level fields
================

- ``framework``: must be ``pytorch_vision_training``.
- ``gpu_name``: device family expected inside the container, one of ``MI300X``,
  ``MI325X``, ``MI355X`` (uppercased on load). Exposed internally as
  ``gpu_arch`` for the shared report layer, matching Megatron and TorchTitan.
- ``enforce_thresholds``: gates every configured metric when ``true``.
- ``threshold_json``: sibling threshold filename.
- ``paths``: shared model, log, and token locations.
- ``model``: public model identity; ``remote`` remains ``0`` because the suites
  use random torchvision weights.
- ``container``: lifecycle, image, and runtime mounts and devices.

Training block
==============

- ``workload``: scorecard workload id (``W1`` ResNet-50 on one node, ``W2`` ResNet-50 on several nodes).
  Recorded in the result artifact and cross-checked on parse, so a result
  cannot be attributed to the wrong scorecard row. It also scopes the staged
  script path, letting two workloads share a host without colliding.
- ``optimizer``: ``sgd`` (default) or ``adamw``. Transformer backbones do not
  train usefully under SGD at these learning rates; ``momentum`` is ignored
  when ``adamw`` is selected.
- ``distributed``: ``false`` for ``pytorch_vision_single``, ``true`` for
  ``pytorch_vision_distributed``. Must match the suite and the cluster node
  count.
- ``master_port``: rendezvous port on the first cluster host. Multi-node only;
  single-node runs use ``--standalone`` and reserve no port.
- ``enabled``: module-level safety switch. Disabled profiles skip before
  container launch.
- ``allow_long_run``: second explicit opt-in for target-accuracy training.
- ``phase``: ``smoke``, ``performance``, or ``accuracy``.
- ``run_mode``: ``smoke``, ``perf``, ``train_5k``, or ``train_to_accuracy``.
- ``gpus_per_node``: expected visible GPU count and ``torchrun`` rank count per
  node.
- ``steps``: measured optimizer steps.
- ``warmup_steps``: untimed optimizer steps before performance measurement.
  Accuracy profiles require zero, because those updates are not part of the
  declared epoch or step count.
- ``max_epochs``, ``max_duration_seconds``: safety caps for target-accuracy
  training.
- ``eval_enabled``, ``eval_every_epochs``, ``eval_steps``: streaming validation
  cadence and optional validation-step cap.
- ``milestone_steps``: optimizer steps whose losses are copied into the
  artifact.
- ``num_classes``, ``channels_last``: classifier outputs and NHWC-compatible
  tensor storage.
- ``zero_init_residual``: starts the last BatchNorm scale of every residual
  block at zero (Goyal et al., 2017), which large-batch ResNet training relies
  on. Torchvision ResNets on the native harness only; default ``false``. The
  four-node target-accuracy config sets it, with ``label_smoothing`` 0.1 and
  ``learning_rate`` 3.2 (Goyal et al., 2017); the single-node profile keeps the
  plain recipe, which already passes at its batch size.
- ``label_smoothing``: cross-entropy label smoothing for the training loss, in
  ``[0, 1)``. The reported validation loss stays plain cross-entropy. Native
  harness only; default ``0``.
- ``learning_rate``, ``momentum``, ``weight_decay``: SGD settings.
- ``lr_schedule``: constant or epoch-based multistep decay, with optional
  linear warmup and explicit epoch milestones.
- ``trainer``: ``staged`` (default) copies this repository's ``benchmark.py``
  into the container. ``image`` runs ``image_script``, a file already in the
  container, and does not copy ours. That file has to accept this suite's
  arguments. ``container.image`` chooses the image independently: the public
  ROCm PyTorch image (and the rocAL image built on it) or
  ``rocm/frameworks-internal``. The frameworks-internal tags ship torch and
  torchvision and do not ship a trainer, so they use ``staged``.
- ``sweep_repeats``, ``sweep_order_seed``: sweeps in a profile read the same
  ImageNet shards back to back, so a sweep's position decides how warm the page
  cache is, and loader-bound sweeps move with it. With ``sweep_repeats`` above
  1 (default 1, the shipped perf profiles use 3), every enabled sweep runs once
  per round in an order reshuffled by ``sweep_order_seed``, and the suite
  reports the median throughput and step time. Checks take the worst repeat:
  a checkpoint round trip that fails in one repeat fails the sweep, and peak
  memory and the checkpoint deltas are the largest any repeat produced. A sweep
  that fails is reported on its own row and drops out of later rounds.
- ``timeout_s``: hard ``torchrun`` timeout.
- ``startup_timeout_s``, ``startup_retries``: NCCL startup (init and one
  all-reduce) must finish within ``startup_timeout_s`` (default 300). A launch
  that ends before warmup finishes is relaunched up to ``startup_retries``
  times (default 0, at most 5), keeping the failed attempt's logs and
  recording the count. A failure in the measured window is not relaunched.
- ``setup_timeout_s``: how long ranks wait for each other after per-rank setup
  (building data loaders, reading datasets, rank 0 loading model weights)
  before the first collective (default 1800). A node reading the dataset from
  a cold cache can take minutes longer than the others. The same limit covers
  work rank 0 does alone after training (COCO evaluation and checkpoint round
  trips), while the other ranks wait for it outside NCCL's collective timeout.
- ``omp_num_threads``: CPU threads per rank.
- ``verify_dmesg``: enables host-kernel error scanning. Each launch attempt
  writes its own start and end markers to the kernel log, so a relaunched
  sweep is judged only on its own attempt.
- ``peak_tflops_per_gpu``: dense-precision hardware peak used for MFU.
- ``checkpoint_enabled``, ``checkpoint_keep_file``: save/load and resume-parity
  validation. The resume-parity bound is the ``training.checkpoint_loss_delta``
  threshold in the threshold file, the single place the tolerance is set.
- ``loss_curve``: sampling cadence, minimum points, and decreasing-slope check.
- ``accuracy``: explicit final Top-1 and Top-5 qualification targets.
- ``convergence``: targets for time-to-convergence, following the same
  definition as ``cvs.lib.training.jaxmaxtext``'s ``compute_convergence`` -
  every configured target must hold, an unset target is not a criterion, and a
  target never reached reports nothing rather than a partial result.
  ``target_train_loss`` is checked at every sampled training step, so
  convergence is measurable in a short run and with evaluation disabled;
  ``target_top1_pct`` and ``target_eval_loss`` are checked at eval cadence.
  With both kinds set, convergence is the later point. ``stop_when_reached``
  ends the run at that point.
- ``scaling_baseline``: reference throughput for scaling efficiency %.
  ``images_per_sec_total`` is the TOTAL images/sec from a prior run on
  ``num_nodes`` nodes, taken from that run's ``results.json``. Efficiency % =
  throughput_N / ((N / num_nodes) x images_per_sec_total) x 100, matching the
  JAX MaxText definition so the two suites are comparable. Leave
  ``images_per_sec_total`` at ``0.0`` to disable it; the metric is then omitted
  rather than reported as a misleading zero. A sweep may set its own
  ``scaling_baseline``, and that one is used for the sweep. A sweep without
  one uses this workload-level baseline. Set the workload baseline to ``0.0``
  when the sweeps differ in throughput, so a sweep without its own baseline
  reports nothing instead of a number computed against a different cell.
- ``codecarbon``: CodeCarbon 3.2.4 AMDSMI activation, sampling, and
  required/optional policy. The tracker runs in a separate process started by
  rank 0, so its AMDSMI polling thread never shares the trainer's heap.
- ``dataset_staging``: copies a dataset volume onto each node before the
  container starts and mounts the copy in its place. ``enabled`` (default
  ``false``); ``source``, the host side of one ``container.runtime.args.volumes``
  entry; ``destination``, a dedicated directory on node-local storage such as
  ``/dev/shm/cvs-imagenet-1k``; ``parallel_copies`` (default 48) and
  ``timeout_s`` (default 3600). The destination must not contain the source or
  sit inside it. ``remove_after_run`` (default ``false``) makes the copy disposable: it is
  staged to ``<destination>-<run id>`` and deleted in ``test_teardown``. Left
  off, the copy keeps ``destination`` and stays for later runs, which reuse it
  while its manifest (paths, sizes, modification times, directory names) still
  matches the source; a change that keeps both size and modification time is
  not detected. Concurrent runs on a node share that one copy, so do not change
  the source while a run is reading it. ``/dev/shm`` holds the copy in RAM
  (about 146 GB for ImageNet-1k) and a reboot clears it; use node-local NVMe on
  smaller nodes. A destination that holds files CVS did not stage is left
  untouched and the run fails instead.
- ``env_vars``: exported only for the training process. ``NNODES`` and
  ``NODE_RANK`` are overwritten per node by the launcher.
- ``error_patterns``: named regular expressions checked against every node's
  ``training.node<R>.log``.
- ``sweeps``: full training runs. Each ``name`` must match a threshold cell.
- ``enabled_sweep_list``: exact sweep names to execute; omit or empty runs all.

Sweep fields
============

- ``name``: canonical threshold cell key. Include topology and material
  workload dimensions so results cannot be compared against the wrong gate.
- ``label``: compact unique pytest identifier, also the log directory name.
- ``model``: torchvision model factory name.
- ``backend``: currently ``torchvision``.
- ``precision``: ``BF16``, ``FP16``, or ``FP32``.
- ``batch_size``: local images per GPU.
- ``image_size``: square input resolution.
- ``gradient_accumulation_steps``: microbatches per optimizer step. In perf
  mode a sweep above 1 needs an enabled GA=1 sweep with the same global
  batch, which ``gradient_accumulation_overhead_pct`` is measured against.
  Other modes use it alone, for example to keep the global batch fixed
  across node counts for scale parity.
- ``training_flops_per_image``: forward+backward FLOPs used for TFLOPS/s/GPU.
  ResNet-50 uses 4.1 GMAC forward x two FLOPs per multiply-add x three for
  training = 24.6 GFLOP/image, measured in-container with
  ``torch.utils.flop_counter``.
- ``data_mode``: ``synthetic`` or ``rocal``.
- ``dataset_path``: container-visible ImageNet root for rocAL.
- ``rocal_device``: ``cpu`` or ``gpu``.
- ``augmentation``: ``standard`` or ``heavy`` for controlled A/B sweeps.
- ``rocal_num_threads``, ``loader_warmup_steps``, ``loader_benchmark_steps``:
  input-pipeline settings and the isolated loader benchmark window.

Thresholds
==========

Each threshold file maps a sweep ``name`` to a cell of metric specs. Supported
kinds are ``min``, ``max``, ``max_ms``, and ``info``; ``info`` always passes and
records the value. Start with ``info`` while calibrating and enable numeric
gates only after repeated runs with the same image, model, hardware, and batch
shape.

Multi-node cells are shared by every node count, so a spec can carry one bound
per node count under ``by_nodes``:

.. code-block:: json

   "training.images_per_sec_per_gpu": {
     "kind": "min",
     "by_nodes": {"2": {"value": 3800}, "4": {"value": 3300}}
   }

The entry for the cluster file's node count is used. On a node count with no
entry, the spec's own ``value`` applies if it has one; otherwise the metric is
recorded without a gate.

The shipped configs enforce bounds measured on MI325X: at least three passing
runs per single-node profile, each on a different node, and three or four runs
per node count for the 2-node and 4-node distributed profiles. Throughput
floors are 90% of the slowest run, widened when run-to-run variation exceeds
5%. P95 step time and peak memory ceilings are 1.25 and 1.10 times the highest
run, and quality floors sit 2 points under the lowest, widened the same way.
Smoke profiles gate correctness only, because a few steps are too few to
measure throughput. Data-loader throughput stays ``info`` because it follows
filesystem cache state rather than training speed. Distributed runs on other
node counts record without a gate.

``checkpoint_state_match`` requires a bit-exact save and restore. The loss and
parameter deltas from repeating one step after the restore measure kernel
nondeterminism instead, so the loss delta is bounded at 0.01 and the parameter
deltas are recorded. Storage and fabric behaviour affect throughput, so
recalibrate on the target filesystem and fabric before relying on the shipped
bounds elsewhere.

.. _pytorch-vision-metrics:

Metrics and verdicts
====================

Each ``test_metric[sweep]`` compares every parsed metric against its spec in the
sweep's threshold cell. Every metric is checked even after one fails; the test
then fails once, listing every failure.

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Status
     - Meaning
   * - PASS
     - the value satisfies the threshold
   * - FAIL
     - the value violates the threshold
   * - RECORD
     - no threshold, an ``info`` threshold, or ``enforce_thresholds`` is false:
       the value is logged, not gated

A metric the run did not produce is skipped, unless the threshold file gates it
(any kind other than ``info``) or the run mode requires it, which fails the
test. With ``enforce_thresholds`` on, a gated metric with no threshold also
fails. A threshold file must name only metrics the suite registers (the list below is
not exhaustive) and give each spec
a ``kind`` and, for every kind except ``info``, a numeric ``value``; a
misspelled metric or field fails at load, naming the cell and metric.

Metrics include, in the ``training.*`` namespace: ``images_per_sec``,
``images_per_sec_per_gpu``, ``tflops_per_sec_per_gpu``, ``mfu_pct``,
``step_time_ms_{mean,p50,p95}``, ``peak_memory_{allocated,reserved,used}_mb``,
``data_loader_images_per_sec``, ``checkpoint_{save,load}_seconds``,
``checkpoint_state_match``, ``checkpoint_loss_delta``,
``gradient_accumulation_overhead_pct``, ``augmentation_overhead_pct``,
``rocal_cpu_overhead_pct``, ``loss_{initial,final}``,
``loss_step_{100,500,1000,5000}``, ``top1_accuracy_pct``,
``top5_accuracy_pct``, ``eval_loss``, ``eval_sample_count``,
``eval_label_classes_observed``, ``convergence_{step,time_seconds}``,
``energy_kwh``, ``images_per_kwh``, ``scaling_efficiency_pct`` and
``precision_parity_{loss,grad_norm}_delta_pct``.

``images_per_sec`` covers training only: evaluation passes inside the measured
window are subtracted. Every evaluation counts the images per class and fails
on a label outside ``[0, num_classes)``, because a correct sample total cannot
show a scrambled label mapping. The full-evaluation profiles gate
``eval_label_classes_observed`` at 1000; smoke profiles cap evaluation with
``eval_steps`` and record it instead.

The precision-parity profile trains ten steps twice from the same seed on one
fixed synthetic batch, once in FP32 and once under BF16 autocast, and reports
the mean per-step relative difference of loss and gradient norm. Both values
are recorded rather than gated, because no accepted bound exists yet.

Adding a sweep
==============

Add the sweep object, add its exact ``name`` to ``enabled_sweep_list``, and add
a matching top-level cell to the threshold file.

How to run these suites:
:doc:`/how-to/test-suites/training/pytorch_vision`.
