.. meta::
  :description: Run PyTorch Vision training benchmarks with CVS to validate single-node and multi-node classification, detection, segmentation, and vision-language training on AMD Instinct GPUs.
  :keywords: CVS, PyTorch, torchvision, ResNet-50, ViT, DETR, SegFormer, Qwen2.5-VL, rocAL, ImageNet, training, benchmark, AMD Instinct, ROCm, AMD, GPU, distributed, RDMA

*******************************************************
Run PyTorch Vision training benchmarks with CVS
*******************************************************

PyTorch Vision validates single-node and multi-node training of the PyTorch Vision workload matrix (ResNet-50, ViT, DETR detection, SegFormer segmentation, and Qwen2.5-VL fine-tuning) on AMD Instinct GPUs. CVS drives training inside a container, parses the result artifact, and records throughput, memory, data-loader, loss-curve, accuracy, and checkpoint metrics. A metric gates the run only when the threshold file gives it a bound.

The shipped smoke samples gate correctness, not performance. A passing run shows that the evaluation completed on a positive number of samples, that a checkpoint saved and restored with matching state, and that CodeCarbon tracking was active. On the native harness (W1 to W3, W5, W7 and W8) the run also resumes one training step from the checkpoint and the loss delta must be within 0.01; the task and HF Trainer harnesses (W4, W6, W9 to W11) check the restored state only. W5, W7 and W8 also require every evaluation class to appear. Throughput, step time, memory, data-loader rate, the checkpoint resume deltas, and the quality readings (Top-1, mAP, mIoU, the ChartQA score) are recorded without a bound. No accuracy target is configured, and the loss-curve stage checks that the run recorded the configured minimum number of loss samples, not that the loss decreases. The loss-curve plot is an optional report artifact that is attached on a best-effort basis, so a run can pass without an HTML report or PNG. Throughput floors, accuracy targets, and convergence checks need a config of your own.

There are two suites:

- ``pytorch_vision_single`` — single-node configs (``training.distributed: false``)
- ``pytorch_vision_distributed`` — multi-node configs (``training.distributed: true``), one ``torchrun`` rank group per node

Each config selects one profile; the smoke profile is shipped. Every enabled sweep in a profile is a full training run with its own result rows.

Each shipped smoke config runs one workload. The image column names the tag the config expects; see :ref:`pytorch-vision-images`.

.. list-table::
  :header-rows: 1

  * - Workload
    - Config (``mi325x_pytorch_vision_<name>_smoke_config.json``)
    - Suite
    - Harness and task
    - Image
    - Data and model
  * - W1 ResNet-50
    - ``resnet50_single``
    - single
    - native
    - rocAL
    - ImageNet-1k
  * - W2 ResNet-50, multi-node
    - ``resnet50_distributed``
    - distributed
    - native
    - rocAL
    - ImageNet-1k
  * - W3 ViT-B/16
    - ``vit-b-16_single``
    - single
    - native
    - rocAL
    - ImageNet-1k
  * - W4 DETR-ResNet-50
    - ``detr-r50-coco_single``
    - single
    - task, detection
    - tasks
    - COCO 2017, ``facebook/detr-resnet-50``
  * - W5 Vision Mamba-S
    - ``vim-s_single``
    - single
    - native
    - tasks
    - ImageNet-1k, ``hustvl/Vim-small-midclstok``
  * - W6 ViT-base, multi-node
    - ``vit-base-hf_distributed``
    - distributed
    - hf_trainer (FSDP)
    - HF
    - ImageNet-1k, ``google/vit-base-patch16-224``
  * - W7 ResNet-18, one GPU
    - ``resnet18-cifar10_single``
    - single
    - native
    - rocAL
    - CIFAR-10
  * - W8 ViT-base fine-tune
    - ``vit-base-food101_single``
    - single
    - native
    - tasks
    - food101, ``google/vit-base-patch16-224``
  * - W9 SegFormer-B0
    - ``segformer-b0-ade20k_single``
    - single
    - task, segmentation
    - tasks
    - ADE20K, ``nvidia/segformer-b0-finetuned-ade-512-512``
  * - W10 Qwen2.5-VL-7B SFT
    - ``qwen2.5-vl-7b-chartqa_single``
    - single
    - task, vlm_sft (FSDP)
    - tasks
    - ChartQA, ``Qwen/Qwen2.5-VL-7B-Instruct``
  * - W11 Qwen2.5-VL-72B SFT, multi-node
    - ``qwen2.5-vl-72b-chartqa_distributed``
    - distributed
    - task, vlm_sft (FSDP)
    - tasks
    - ChartQA, ``Qwen/Qwen2.5-VL-72B-Instruct``

``training.harness`` selects the training loop. ``native`` is the suite's own DDP loop for classification. ``task`` runs detection, segmentation or vision-language fine-tuning (``training.task``). ``hf_trainer`` hands the loop to the Hugging Face Trainer with FSDP. All three write the same result artifact, so the stages and reports are the same.

.. _pytorch-vision-images:

Images
------

The three images build on each other, in this order, so every workload runs the same PyTorch and ROCm stack:

.. list-table::
  :header-rows: 1

  * - Image
    - Dockerfile in ``build_tools/pytorch_vision/``
    - Tag the configs expect
    - Adds
  * - rocAL
    - ``Dockerfile.rocal-7.2.4``
    - ``cvs/pytorch-rocal:rocm7.2.4-py3.12-torch2.10-rocal2.5.0``
    - rocAL and CodeCarbon on ``rocm/pytorch``
  * - HF
    - ``Dockerfile.hf-7.2.4``
    - ``cvs/pytorch-vision-hf:rocm7.2.4-py3.12-torch2.10-hf``
    - Transformers, Accelerate and Datasets
  * - tasks
    - ``Dockerfile.tasks-7.2.4``
    - ``cvs/pytorch-vision-tasks:rocm7.2.4-py3.12-torch2.10-tasks``
    - timm, pycocotools, scipy, einops, and the Vision Mamba kernels

``build_tools/pytorch_vision/README.md`` gives the build commands. Build all three on the same builder, and compare image IDs (``docker image inspect -f '{{.Id}}' <tag>``) on the builder and every GPU node before a run.

Prerequisites
=============

In addition to the :ref:`common training prerequisites <training-common-prerequisites>`:

- A container image that bundles PyTorch and rocAL for ROCm (``container.image``). The public ``rocm/pytorch`` images do not ship rocAL; ``build_tools/pytorch_vision/`` has the image recipes.
- ImageNet-1k at the same path on every node, laid out as ``train/<label>/*.JPEG`` and ``val/<label>/*.JPEG``. CVS does not download it, because its distribution requires separate access terms.
- Every ``.JPEG`` must be a real JPEG no larger than 8000 pixels on a side, or rocAL aborts the run when it reaches the file. ImageNet-1k train ships one PNG named ``.JPEG`` and one oversized image. Run ``python3 build_tools/pytorch_vision/sanitize_imagefolder.py <root>`` once to list such files, then add ``--fix --backup-dir <dir>`` to re-encode them with the originals kept. Use a separate ``--backup-dir`` for each dataset root: the run stops before changing any image if a backup already there holds different contents.
- For W4 to W11, one directory at the same path on every node, mounted read-only at ``/datasets/cvs_vision``. It holds ``coco/`` (COCO 2017 with ``annotations/``), ``ade20k/ADEChallengeData2016``, and ``cifar10/`` and ``food101/`` as ``train/<label>/`` and ``val/<label>/`` image folders, plus a Hugging Face cache (``hub/``) with ChartQA and every model the configs name. The Hugging Face workloads run offline (``HF_HUB_OFFLINE=1``), so nothing is downloaded during a run. W10 and W11 write their sharded checkpoint to ``training.checkpoint_dir`` (``/checkpoints``), the one writable mount besides the log directory, because a checkpoint of that size does not belong in the log directory.
- For a distributed run, RDMA NICs with their devices listed in ``NCCL_IB_HCA``, and rdma-core (``libibverbs``) in the image. Before training, every node opens each listed device and the run stops if one does not open. If your NIC's kernel driver needs a newer ``libibverbs`` than the image ships, mount the host's library and its provider into the container read-only and set ``training.host_libibverbs`` to the library's container path; the suite then replaces the image's copy before the check. This needs ``container.lifetime: per_run``.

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

3. Replace every ``<changeme>``. The config does not load while any remains. Set the dataset, model-cache and checkpoint host paths the config names, on distributed configs the fabric settings (``NCCL_IB_HCA``, ``NCCL_IB_GID_INDEX``, and ``NCCL_SOCKET_IFNAME``), and create the log directory (``paths.log_dir``) before the run: it holds the logs and results, and Docker would otherwise create it owned by root. The suite adds a run id to the ``per_run`` container name, so overlapping runs of one config do not remove each other's container.
4. Edit the sibling ``*_threshold.json`` file if you gate on performance metrics. The shipped smoke thresholds bound correctness only; calibrate any throughput or memory bound on your own hardware, filesystem, and fabric before enabling it.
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
    --cluster_file <path/to/your/cluster.json> \
    --config_file ~/cvs_workspace/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_smoke_config.json \
    -vvv -s

Distributed example
-------------------

.. code:: bash

  cvs run pytorch_vision_distributed \
    --cluster_file <path/to/your/cluster.json> \
    --config_file ~/cvs_workspace/training/pytorch_vision/mi325x_pytorch_vision_resnet50_distributed_smoke_config.json \
    -vvv -s

The first host in the cluster file is the rendezvous endpoint on ``training.master_port``, so that port must be reachable from every node. The node count is read from the cluster file, so one config runs on any node count. The shipped distributed smoke configs (W2, W6, W11) are validated on two MI325X nodes, the supported topology, and also ran on five. ``paths.log_dir`` must be on a filesystem every node shares, because each node reads rank zero's result artifact from it.

Run a single stage
------------------

``cvs run`` runs only the test functions you name, so a stage that needs the container has to be selected together with the stages that start and remove it. To check the image without training, run the launch, verify and teardown stages. Use your prepared copies, with every placeholder filled in, as in the steps above, not the shipped templates under ``cvs/input/``:

.. code:: bash

  cvs run pytorch_vision_single test_launch_container test_verify_environment test_teardown \
    --cluster_file <path/to/your/cluster.json> \
    --config_file ~/cvs_workspace/training/pytorch_vision/mi325x_pytorch_vision_resnet50_single_smoke_config.json

Use a single-node config with ``pytorch_vision_single`` and a distributed config with ``pytorch_vision_distributed``. ``training.distributed`` must match the suite and the cluster's node count, or the run fails immediately.

The train-to-accuracy profiles are protected long runs. They need ``training.enabled`` and ``training.allow_long_run`` both set to ``true``.

Run on managed compute
----------------------

Follow :doc:`/how-to/run-on-managed-compute` to run PyTorch Vision on managed compute.

Results
=======

``test_metric[<sweep>]`` checks every parsed metric against the sweep's threshold cell and shows each verdict in a collapsible panel under its row. See :ref:`pytest-html-report-and-bundle` for the report, attachments, and bundle, and :ref:`pytorch-vision-metrics` for how verdicts work and which metrics exist.

The suite never modifies the image. With the default ``container.lifetime: per_run``, teardown removes the container. Run logs and ``results.json`` stay under ``{paths.log_dir}/pytorch_vision/<sweep-label>/<run-id>/``. The checkpoint is written to ``training.checkpoint_dir`` when it is set, and otherwise to that run directory. It is kept only when ``training.checkpoint_keep_file`` is ``true``; the shipped smoke config sets it to ``false``, so the checkpoint is removed after its save-and-restore round trip and only the logs and ``results.json`` remain.
