.. meta::
  :description: Run PyTorch Training (LLM) benchmarks with CVS to validate single-node and multi-node FSDP2 training of large language models on AMD Instinct GPUs.
  :keywords: CVS, PyTorch, FSDP2, LLM, Llama, DeepSeek, Qwen, GPT-OSS, Mixtral, training, benchmark, AMD Instinct, ROCm, AMD, GPU, distributed, RDMA

*****************************
PyTorch Training (LLM)
*****************************

PyTorch Training validates single-node and multi-node training of HuggingFace causal language models (Llama, DeepSeek, Mixtral, Qwen, and GPT-OSS) with PyTorch FSDP2 on AMD Instinct GPUs. CVS drives training inside a container, parses the result artifact, and records throughput, memory, loss, checkpoint, and energy metrics. A metric gates the run only when the threshold file gives it a bound.

The shipped smoke samples gate correctness, not performance. A passing run shows that a checkpoint saved and restored with an exact state match and an unchanged loss on replay. Throughput, step time, memory, and the loss readings are recorded without a bound. Throughput floors, accuracy targets, and convergence checks need a config of your own.

There are two suites:

- ``pytorch_training_single`` — single-node configs (``training.distributed: false``)
- ``pytorch_training_distributed`` — multi-node configs (``training.distributed: true``), one ``torchrun`` rank group per node

Each config selects one profile with ``training.run_mode``; the smoke profile is shipped. The shipped models and the other profiles are listed in :doc:`/reference/configuration-files/training/pytorch_training`.

Prerequisites
=============

In addition to the :ref:`common training prerequisites <training-common-prerequisites>`:

- The image built by ``build_tools/pytorch_training/Dockerfile.primus-26.3``; ``build_tools/pytorch_training/README.md`` gives the build commands.
- A models directory with one HuggingFace snapshot per model: ``config.json`` and the tokenizer, plus the safetensors weights for ``init: pretrained``. It is mounted read-only at ``/models``.
- The WikiText-103 parquet files, mounted read-only at ``/data``.
- A token cache directory, mounted at ``/tokens``. The prepare stage writes it, and for a distributed run it must be one directory every node shares.
- Node-local scratch space for checkpoints, mounted at ``/scratch``: 12 bytes per parameter, so about 840 GB for a 70B model. The checkpoint is deleted when its sweep ends unless ``checkpoint.keep`` is ``true``.
- For the ``train_5k`` profile, FineWeb-Edu shards as ``train-*.parquet`` and ``test-*.parquet`` under ``datasets/fineweb-edu/sample-10BT`` in the training data directory.
- For a distributed run, RDMA NICs with their devices listed in ``NCCL_IB_HCA``, and rdma-core (``libibverbs``) in the image. Before training, every node opens each listed device and the run stops if one does not open. If your NIC's kernel driver needs a newer ``libibverbs`` than the image ships, mount the host's library and its provider into the container read-only and set ``training.host_libibverbs`` to the library's container path; the suite then replaces the image's copy before the check. This needs ``container.lifetime: per_run``.

.. _pytorch-training-set-up-config:

Set up config
=============

Follow these steps to set up the PyTorch Training configuration.

1. List available configuration files:

   .. code:: bash

     cvs config list training/pytorch_training

2. Copy the configuration file you need, for example:

   .. code:: bash

     cvs config copy training/pytorch_training/mi325x_pytorch_training_llama-3.1-8b-bf16_single_smoke_config.json --output ~/cvs_workspace/training/pytorch_training/mi325x_pytorch_training_llama-3.1-8b-bf16_single_smoke_config.json

   Copy the sibling ``*_threshold.json`` file next to it.

3. Replace every ``<changeme>``. The config does not load while any remains; ``cvs/input/config_file/training/pytorch_training/README.md`` lists them. Set the models, training data, token cache, and scratch host paths, on distributed configs the fabric settings (``NCCL_IB_HCA``, ``NCCL_IB_GID_INDEX``, and ``NCCL_SOCKET_IFNAME``), and create the log directory (``paths.log_dir``) before the run: it holds the logs and results, and Docker would otherwise create it owned by root. The suite adds a run id to the ``per_run`` container name, so overlapping runs of one config do not remove each other's container.
4. Edit the sibling ``*_threshold.json`` file if you gate on performance metrics. The shipped smoke thresholds bound correctness only; calibrate any throughput or memory bound on your own hardware, filesystem, and fabric before enabling it.
5. Optional: on distributed runs, set ``training.scaling_baseline`` from a single-node run to report scaling efficiency.

Full parameter list: :doc:`/reference/configuration-files/training/pytorch_training`.

.. _pytorch-training-run-tests:

Run tests
=========

List available stages
---------------------

.. code:: bash

  cvs list pytorch_training_single

.. code:: text

  Available tests in pytorch_training_single:
    - test_launch_container
    - test_support_matrix_gate
    - test_verify_environment
    - test_prepare_data[...]
    - test_training[...]
    - test_ga_overhead_pairs
    - test_metric[...]
    - test_loss_curve[...]
    - test_convergence[...]
    - test_print_results_table
    - test_teardown

``pytorch_training_distributed`` lists the same stages.

Single-node example
-------------------

.. code:: bash

  cvs run pytorch_training_single \
    --cluster_file <path/to/your/cluster.json> \
    --config_file ~/cvs_workspace/training/pytorch_training/mi325x_pytorch_training_llama-3.1-8b-bf16_single_smoke_config.json \
    -vvv -s

Distributed example
-------------------

.. code:: bash

  cvs run pytorch_training_distributed \
    --cluster_file <path/to/your/cluster.json> \
    --config_file ~/cvs_workspace/training/pytorch_training/mi325x_pytorch_training_llama-3.1-8b-bf16_distributed_smoke_config.json \
    -vvv -s

The first host in the cluster file is the rendezvous endpoint on ``training.master_port``, so that port must be reachable from every node. The node count is read from the cluster file. The shipped distributed smoke configs need two MI325X nodes (Llama-3.1-8B and Mixtral-8x22B) or five (Llama-3.1-405B). ``paths.log_dir`` must be on a filesystem every node shares.

Run a single stage
------------------

``cvs run`` runs only the test functions you name, so a stage that needs the container has to be selected together with the stages that start and remove it. To check the image and the environment without training, run the launch, verify and teardown stages. Use your prepared copies, with every placeholder filled in, as in the steps above, not the shipped templates under ``cvs/input/``:

.. code:: bash

  cvs run pytorch_training_single test_launch_container test_verify_environment test_teardown \
    --cluster_file <path/to/your/cluster.json> \
    --config_file ~/cvs_workspace/training/pytorch_training/mi325x_pytorch_training_llama-3.1-8b-bf16_single_smoke_config.json

Use a single-node config with ``pytorch_training_single`` and a distributed config with ``pytorch_training_distributed``. ``training.distributed`` must match the suite and the cluster's node count, or the run fails immediately.

The soak profile is a protected long run. It needs ``training.allow_long_run`` and ``training.max_duration_seconds``.

Run on managed compute
----------------------

Follow :doc:`/how-to/run-on-managed-compute` to run PyTorch Training on managed compute.

Results
=======

``test_metric[<sweep>]`` checks every parsed metric against the sweep's threshold cell and shows each verdict in a collapsible panel under its row. See :ref:`pytest-html-report-and-bundle` for the report, attachments, and bundle.

Every shipped threshold fails the sweep when ``checkpoint_state_match`` is 0, which means the reloaded checkpoint did not match the saved state bit for bit. ``checkpoint_loss_delta`` is the largest difference between the original and the replayed losses.

The suite never modifies the image. With the default ``container.lifetime: per_run``, teardown removes the container. Run logs and ``results.json`` stay under ``{paths.log_dir}/pytorch_training/<sweep-label>/<run-id>/``.
