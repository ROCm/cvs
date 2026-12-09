.. meta::
  :description: Run PyTorch Vision training benchmarks with CVS to validate single-node ResNet-50 throughput, accuracy, and checkpoint metrics on AMD Instinct GPUs.
  :keywords: CVS, PyTorch, torchvision, ResNet-50, rocAL, ImageNet, training, benchmark, AMD Instinct, ROCm, AMD, GPU

*******************************************************
Run PyTorch Vision training benchmarks with CVS
*******************************************************

PyTorch Vision validates single-node ResNet-50 training on AMD Instinct GPUs. CVS drives training inside a container, parses the result artifact, and records throughput, memory, data-loader, loss-curve, accuracy, and checkpoint metrics. A metric gates the run only when the threshold file gives it a bound.

The shipped smoke sample gates correctness, not performance. A passing run shows that the evaluation completed on a positive number of samples, that a checkpoint saved and restored with matching state and a loss delta within 0.01, and that CodeCarbon tracking was active. Throughput, step time, memory, data-loader rate, and the checkpoint resume deltas are recorded without a bound. No Top-1 or Top-5 target is configured, and the loss-curve stage checks that the run recorded the configured minimum number of loss samples, not that the loss decreases. The loss-curve plot is an optional report artifact that is attached on a best-effort basis, so a run can pass without an HTML report or PNG. Throughput floors, accuracy targets, and convergence checks need a config of your own.

The ``pytorch_vision_single`` suite runs single-node configs (``training.distributed: false``). Each config selects one profile; the smoke profile is shipped. Every enabled sweep in a profile is a full training run with its own result rows.

Prerequisites
=============

In addition to the :ref:`common training prerequisites <training-common-prerequisites>`:

- A container image that bundles PyTorch and rocAL for ROCm (``container.image``). The public ``rocm/pytorch`` images do not ship rocAL; ``build_tools/pytorch_vision/`` has the image recipes.
- ImageNet-1k at the same path on every node, laid out as ``train/<label>/*.JPEG`` and ``val/<label>/*.JPEG``. CVS does not download it, because its distribution requires separate access terms.
- Every ``.JPEG`` must be a real JPEG no larger than 8000 pixels on a side, or rocAL aborts the run when it reaches the file. ImageNet-1k train ships one PNG named ``.JPEG`` and one oversized image. Run ``python3 build_tools/pytorch_vision/sanitize_imagefolder.py <root>`` once to list such files, then add ``--fix --backup-dir <dir>`` to re-encode them with the originals kept. Use a separate ``--backup-dir`` for each dataset root: the run stops before changing any image if a backup already there holds different contents.

.. _pytorch-vision-set-up-config:

Set up config
=============

Follow these steps to set up the PyTorch Vision configuration.

1. List available configuration files:

   .. code:: bash

     cvs config list training/pytorch_vision

2. Copy the configuration file you need, for example:

   .. code:: bash

     cvs config copy training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_smoke_config.json --output ~/cvs_workspace/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_smoke_config.json

   Copy the sibling ``*_threshold.json`` file next to it.

3. Replace every ``<changeme>``. The config does not load while any remains. Set the ImageNet host path, and create the log directory (``paths.log_dir``) before the run: it is the only writable mount, and Docker would otherwise create it owned by root. The suite adds a run id to the ``per_run`` container name, so overlapping runs of one config do not remove each other's container.
4. Edit the sibling ``*_threshold.json`` file if you gate on performance metrics. The shipped smoke thresholds bound correctness only; calibrate any throughput or memory bound on your own hardware, filesystem, and fabric before enabling it.
5. Optional: set ``training.dataset_staging`` to copy ImageNet onto node-local storage before the run. ResNet-50 is input-bound, so reading from ``/dev/shm`` instead of a shared filesystem raises throughput considerably. ``/dev/shm`` holds the copy in RAM (about 146 GB for ImageNet-1k); point ``destination`` at local NVMe on smaller nodes.

Full parameter list: :doc:`/reference/configuration-files/training/pytorch_vision`.

.. _pytorch-vision-run-tests:

Run tests
=========

List available stages
---------------------

.. code:: bash

  cvs list pytorch_vision_single

.. code:: text

  Available tests in pytorch_vision_single:
    - test_stage_dataset
    - test_launch_container
    - test_support_matrix_gate
    - test_verify_environment
    - test_real_data_smoke[...]
    - test_training[...]
    - test_rocal_overhead_comparisons
    - test_metric[...]
    - test_loss_curve[...]
    - test_convergence[...]
    - test_print_results_table
    - test_teardown

Single-node example
-------------------

.. code:: bash

  cvs run pytorch_vision_single \
    --cluster_file <path/to/your/cluster.json> \
    --config_file ~/cvs_workspace/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_smoke_config.json \
    -vvv -s

Run a single stage
------------------

``cvs run`` runs only the test functions you name, so a stage that needs the container has to be selected together with the stages that start and remove it. To check the image without training, run the launch, verify and teardown stages. Use your prepared copies, with every placeholder filled in, as in the steps above, not the shipped templates under ``cvs/input/``:

.. code:: bash

  cvs run pytorch_vision_single test_launch_container test_verify_environment test_teardown \
    --cluster_file <path/to/your/cluster.json> \
    --config_file ~/cvs_workspace/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_smoke_config.json

Run on managed compute
----------------------

Follow :doc:`/how-to/run-on-managed-compute` to run PyTorch Vision on managed compute.

Results
=======

``test_metric[<sweep>]`` checks every parsed metric against the sweep's threshold cell and shows each verdict in a collapsible panel under its row. See :ref:`pytest-html-report-and-bundle` for the report, attachments, and bundle, and :ref:`pytorch-vision-metrics` for how verdicts work and which metrics exist.

The suite never modifies the image. With the default ``container.lifetime: per_run``, teardown removes the container. Run logs and ``results.json`` stay under ``{paths.log_dir}/pytorch_vision/<sweep-label>/<run-id>/``. The checkpoint is written to ``training.checkpoint_dir`` when it is set, and otherwise to that run directory. It is kept only when ``training.checkpoint_keep_file`` is ``true``; the shipped smoke config sets it to ``false``, so the checkpoint is removed after its save-and-restore round trip and only the logs and ``results.json`` remain.
