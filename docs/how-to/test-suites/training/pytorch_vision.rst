.. meta::
  :description: Run PyTorch Vision training benchmarks with CVS to validate single-node and multi-node ResNet-50 throughput, accuracy, and checkpoint metrics on AMD Instinct GPUs.
  :keywords: CVS, PyTorch, torchvision, ResNet-50, rocAL, ImageNet, training, benchmark, AMD Instinct, ROCm, AMD, GPU, distributed, RDMA

*******************************************************
Run PyTorch Vision training benchmarks with CVS
*******************************************************

PyTorch Vision validates single-node and multi-node ResNet-50 training on AMD Instinct GPUs. CVS drives training inside a container, parses the result artifact, and gates on throughput, loss-curve, accuracy, and checkpoint metrics.

There are two suites:

- ``pytorch_vision_single`` — single-node configs (``training.distributed: false``)
- ``pytorch_vision_distributed`` — multi-node configs (``training.distributed: true``), one ``torchrun`` rank group per node

Each config selects one profile: smoke, perf, train-5k, train-to-accuracy, precision-parity, or synthetic input. Every enabled sweep in a profile is a full training run with its own result rows.

Prerequisites
=============

In addition to the :ref:`common training prerequisites <training-common-prerequisites>`:

- A container image that bundles PyTorch and rocAL for ROCm (``container.image``). The public ``rocm/pytorch`` images do not ship rocAL; ``build_tools/pytorch_vision/`` has the image recipes.
- ImageNet-1k at the same path on every node, laid out as ``train/<label>/*.JPEG`` and ``val/<label>/*.JPEG``. CVS does not download it, because its distribution requires separate access terms.
- Every ``.JPEG`` must be a real JPEG no larger than 8000 pixels on a side, or rocAL aborts the run when it reaches the file. ImageNet-1k train ships one PNG named ``.JPEG`` and one oversized image. Run ``build_tools/pytorch_vision/sanitize_imagefolder.py <root>`` once to list such files, then add ``--fix --backup-dir <dir>`` to re-encode them with the originals kept. Use a separate ``--backup-dir`` for each dataset root: the run stops before changing any image if a backup already there holds different contents.
- For a distributed run, Broadcom Thor2 NICs: the suite copies the host's RDMA provider and ``libibverbs.so.1`` over the container's before training, so both must be mounted, and ``NCCL_IB_HCA`` names must look like ``rdma0`` or ``bnxt_re0``.

.. _pytorch-vision-set-up-config:

Set up config
=============

Follow these steps to set up the PyTorch Vision configuration.

1. List available configuration files:

   .. code:: bash

     cvs config list training/pytorch_vision

2. Copy the configuration file you need, for example:

   .. code:: bash

     cvs config copy training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_perf_config.json --output ~/cvs_workspace/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_perf_config.json

   Copy the sibling ``*_threshold.json`` file next to it.

3. Replace every ``<changeme>``. The config does not load while any remains. Set the ImageNet host path, and on distributed configs the fabric settings (``NCCL_IB_HCA``, ``NCCL_IB_GID_INDEX``, ``NCCL_SOCKET_IFNAME``) and the two host library mounts for your NICs.
4. Edit the sibling ``*_threshold.json`` file if you gate on performance metrics. The shipped bounds were measured on MI325X; recalibrate them for other hardware, filesystems, or fabrics.
5. Optional: set ``training.dataset_staging`` to copy ImageNet onto node-local storage before the run. ResNet-50 is input-bound, so reading from ``/dev/shm`` instead of a shared filesystem raises throughput considerably. ``/dev/shm`` holds the copy in RAM (about 146 GB for ImageNet-1k); point ``destination`` at local NVMe on smaller nodes.
6. Optional: on distributed runs, set ``training.scaling_baseline`` from a single-node run to report scaling efficiency.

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

``pytorch_vision_distributed`` lists the same stages.

Single-node example
-------------------

.. code:: bash

  cvs run pytorch_vision_single \
    --cluster_file input/cluster_file/cluster.json \
    --config_file input/config_file/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_perf_config.json \
    -vvv -s

Distributed example
-------------------

.. code:: bash

  cvs run pytorch_vision_distributed \
    --cluster_file input/cluster_file/cluster.json \
    --config_file input/config_file/training/pytorch_vision/mi325x_pytorch_vision_resnet50_distributed_perf_config.json \
    -vvv -s

The first host in the cluster file is the rendezvous endpoint on ``training.master_port``, so that port must be reachable from every node. The node count is read from the cluster file, so one distributed config runs on 2, 4, or more nodes.

Run a single stage
------------------

.. code:: bash

  cvs run pytorch_vision_single test_verify_environment \
    --cluster_file input/cluster_file/cluster.json \
    --config_file input/config_file/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_perf_config.json

Use a single-node config with ``pytorch_vision_single`` and a distributed config with ``pytorch_vision_distributed``. ``training.distributed`` must match the suite and the cluster's node count, or the run fails immediately.

The train-to-accuracy profiles are protected long runs. They need ``training.enabled`` and ``training.allow_long_run`` both set to ``true``.

Run on managed compute
----------------------

Follow :doc:`/how-to/run-on-managed-compute` to run PyTorch Vision on managed compute.

Results
=======

``test_metric[<sweep>]`` checks every parsed metric against the sweep's threshold cell and shows each verdict in a collapsible panel under its row. See :ref:`pytest-html-report-and-bundle` for the report, attachments, and bundle, and :ref:`pytorch-vision-metrics` for how verdicts work and which metrics exist.

The suite never modifies the image. With the default ``container.lifetime: per_run``, teardown removes the container. Run logs, ``results.json`` and checkpoints stay under ``{paths.log_dir}/pytorch_vision/<sweep-label>/<run-id>/``.
