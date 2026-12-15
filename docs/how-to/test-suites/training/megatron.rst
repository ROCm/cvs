.. meta::
  :description: Run Megatron Llama and DeepSeek training benchmarks with CVS to validate pre-training throughput and correctness on AMD Instinct GPU clusters with ROCm.
  :keywords: CVS, Megatron, training, benchmark, AMD Instinct, ROCm, AMD, GPU, Llama, DeepSeek, distributed, RDMA

************************************************************
Run Megatron Llama and DeepSeek training benchmarks with CVS
************************************************************

Cluster validation that runs Megatron-LM or Primus pre-training on AMD Instinct GPUs (single-node or multi-node) and gates the run on performance and correctness metrics with a PASS/FAIL HTML report.

The suite drives a training job inside a Docker container on one or more cluster nodes, then parses the training log to produce metrics and verdicts. It provides:

- **Two suites** — ``megatron_single`` (single-node) and ``megatron_distributed`` (multi-node, adds RDMA and NIC setup).
- **Megatron-LM or Primus** — if ``container.image`` contains ``primus`` (case-insensitive), the suite uses Primus; otherwise Megatron-LM. Llama 3.1 8B, Llama 3.3 70B, and DeepSeek V2 Lite support both backends. Llama 3.1 405B is Primus only (distributed). Primus reads YAML from ``examples/megatron/configs/{gpu_arch}/`` inside the image.
- **Parameter sweeps** — one full training run per enabled combo (for example FP8 and BF16), each with its own result rows in the report.
- **Loss curve** — a per-combo decreasing-trend check on ``lm_loss`` at steps 100 / 500 / 1k / 5k.
- **Training-log error scanning** — NCCL, GPU HW faults, OOM, and other signatures fail a run early with a clear reason.
- **HTML report and Run Deck** — per-test rows with linked logs, pytest metric subtest panels, a consolidated metric results page, and the Megatron Run Deck summary.

The mode is which suite you invoke (``megatron_single`` vs ``megatron_distributed``). Use a ``*_single.json`` config with the single-node suite and a ``*_distributed.json`` config with the distributed suite.

Prerequisites
=============

In addition to the :ref:`common training prerequisites <training-common-prerequisites>`:

- A Megatron-LM image must provide Megatron-LM at ``/workspace/Megatron-LM``. A
  Primus image, whose name contains ``primus``, uses the in-image YAML under
  ``examples/megatron/configs/{gpu_arch}/``.
- ``paths.hf_token_file`` is read inside the container on each node when the
  tokenizer download or training command runs. CVS does not read the file on
  the machine running ``cvs run``. The path must be mounted into the container.
  The packaged ``/home/{user-id}/.hf_token`` path works when that home directory
  is bind-mounted. If the file is not visible inside the container, Megatron
  fails that stage and sets ``lifecycle.failed``, so later stages are skipped.
  Primus exports an empty ``HF_TOKEN`` and the run continues. The nodes need
  network access to download the tokenizer.
  Gated models such as LLaMA and DeepSeek also need access granted on
  huggingface.co.
- For a distributed run, use a shared filesystem reachable from every node for
  ``paths.data_cache_dir``, logs, and scripts.

.. _megatron-set-up-config:

Set up config
=============

Follow these steps to set up the training configuration.

1. List available training configuration files:

   .. code:: bash

     cvs config list training/megatron

2. Copy the configuration file and the SKU-specific threshold file, for example:

   .. code:: bash

     cvs config copy training/megatron/mi3xx_megatron_llama-3.1-8b_single.json --output ~/cvs_workspace/training/megatron/mi3xx_megatron_llama-3.1-8b_single.json
     cvs config copy training/megatron/mi300x_megatron_llama-3.1-8b_single_threshold.json --output ~/cvs_workspace/training/megatron/mi300x_megatron_llama-3.1-8b_single_threshold.json
     # or mi325x_megatron_llama-3.1-8b_single_threshold.json for MI325X

3. Replace every ``<changeme>`` with cluster-specific values. For MI300X/MI325X shared templates, set ``gpu_name`` to ``MI300X`` or ``MI325X`` and ``threshold_json`` to the matching ``mi300x_*`` or ``mi325x_*`` threshold file. Also set ``container.image`` and the ``container.env`` NIC fields (templates ship example interface/HCA/GID/debug strings that still contain ``<changeme>`` — keep or edit the example and remove the placeholder). Packaged ``sweep.combinations`` cells already set ``training_iterations`` to ``"20"`` (that overlay wins over ``train_params.training_iterations``). Change the overlay per combo if needed. ``train_params.primus_cli_overrides`` is optional and only applies to Primus runs (string or key/value map). Do not add ``NNODES``; the suite sets it from the cluster host count at ``docker run``. Distributed configs also need ``MASTER_ADDR``, ``NCCL_IB_HCA``, and a shared ``paths.data_cache_dir``.
4. Change any other parameters relevant to your testing requirements.

The same folder also has DeepSeek V2 Lite (single and distributed; Megatron-LM or Primus) and Llama 3.1 405B (distributed, **Primus only**). See `Config and threshold files`_ for the full inventory.

Full parameter list: :doc:`/reference/configuration-files/training/megatron`.

Primus vs Megatron-LM
=====================

The same ordered test stages run for both backends. ``_make_training_job`` in ``megatron_single.py`` / ``megatron_distributed.py`` picks the job class from ``container.image`` (substring ``primus``, case-insensitive). Llama 3.1 8B, Llama 3.3 70B, and DeepSeek V2 Lite support **both** Megatron-LM and Primus. Llama 3.1 405B is **Primus only** (distributed).

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Stage
     - Megatron-LM (image does not contain ``primus``)
     - Primus (image contains ``primus``)
   * - ``test_launch_container``
     - Launch the Docker container on all suite hosts
     - Same
   * - ``test_backend_nic_speed``
     - Verify every discovered backend NIC is linked at 400 Gbps before training starts
     - Same
   * - ``test_download_tokenizer``
     - Downloads ``tokenizer.model`` into ``data_cache_dir`` for DeepSeek/Mixtral. Llama/Qwen skip (HF repo ID is enough)
     - Always a no-op (``_needs_local_tokenizer()`` is false; Primus takes HF repo IDs in YAML)
   * - ``test_smoke``
     - Runs the cell from the config ``smoke`` block (default 10 iters) using the Megatron-LM training script under ``/workspace/Megatron-LM``. Skipped when ``smoke.enabled`` is ``false``
     - Same cell using ``primus-cli direct -- train pretrain --config examples/megatron/configs/{gpu_arch}/{model}-{precision}-pretrain.yaml``. If the MI325X YAML is missing, Primus retries ``MI300X``. Skipped when ``smoke.enabled`` is ``false``
   * - ``test_checkpoint``
     - Skipped (``checkpoint test is Primus-only``)
     - Runs only when ``checkpoint.enforce`` is ``true``. Uses ``smoke`` MBS/GBS/precision. Single-node writes under ``{log_dir}/ckpt_primus``. Distributed requires ``checkpoint.checkpoint_dir`` on a shared filesystem
   * - ``test_training[combo]``
     - Wrapper script + Megatron-LM shell. Distributed also runs ``exec_nic_setup_scripts()`` (Broadcom ``libbnxt_re`` copy when the GPU-derived NIC type is Thor/Broadcom: ``thor2`` on MI300X/MI325X, ``ainic`` on MI355X). After the copy, ``ibv_devinfo`` is matched against the library default HCA prefixes ``bnxt_|rocep``. NCCL, socket, and ``MASTER_ADDR`` come from ``container.env`` (``docker run -e``); ``NNODES`` is set from the cluster host count into that same env. The wrapper re-exports ``NCCL_IB_GID_INDEX`` after Broadcom NIC setup.
     - Wrapper script + ``primus-cli``. Same ``docker run -e`` env (including ``NNODES``). The wrapper sets ``NODE_RANK`` per host; it does not re-export ``NNODES`` or NCCL/socket keys. No Broadcom lib copy
   * - ``test_metric`` and ``test_loss_curve``
     - Parse Megatron-LM log metrics
     - Parse Primus log metrics (same ``training.*`` names)
   * - ``test_print_results_table``
     - Render the combined metric results table
     - Same
   * - ``test_teardown``
     - Tear down the container
     - Same

Logs for both backends use per-node files: ``<log_dir>/{megatron-logs|primus-logs}/<combo_id>/out-node<N>/training.log``. On disk ``<combo_id>`` is the sweep key with ``=`` and ``,`` replaced by ``_`` (for example ``MBS_4_GBS_128_PRECISION_FP8``).

For Primus 405B distributed runs, CVS auto-adds
``--decoder_first_pipeline_num_layers`` and
``--decoder_last_pipeline_num_layers`` only when 126 layers are not evenly
divisible by ``train_params.pipeline_parallelism`` (pipeline stage count).
Example: with ``pipeline_parallelism=4``, it appends ``31`` and ``31`` so
middle stages get ``32`` and ``32``. ``pipeline_parallelism`` may differ from
cluster node count when data parallelism is greater than 1. If you set either
decoder split flag in ``train_params.primus_cli_overrides``, your value is
used as-is.

.. _megatron-run-tests:

Run tests
=========

You can list all available test stages using the CLI:

.. code:: bash

  cvs list megatron_single

.. code:: text

  Available tests in megatron_single:
    - test_launch_container
    - test_backend_nic_speed
    - test_download_tokenizer
    - test_smoke
    - test_checkpoint
    - test_training
    - test_metric
    - test_loss_curve
    - test_print_results_table
    - test_teardown

.. code:: bash

  cvs list megatron_distributed

.. code:: text

  Available tests in megatron_distributed:
    - test_launch_container
    - test_backend_nic_speed
    - test_download_tokenizer
    - test_smoke
    - test_checkpoint
    - test_training
    - test_metric
    - test_loss_curve
    - test_print_results_table
    - test_teardown

Use a ``*_single.json`` config with ``megatron_single`` and a ``*_distributed.json`` config with ``megatron_distributed``.

- ``--cluster_file`` — JSON describing the node(s); see :doc:`/how-to/configure/cluster-config`.
- ``--config_file`` — one of the files under ``input/config_file/training/megatron/``; field reference: :doc:`/reference/configuration-files/training/megatron`.
- ``--html`` / ``--self-contained-html`` — optional HTML path override. The report layout is described in :ref:`pytest-html-report-and-bundle`.

Single-node — MI300X or MI325X
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the shared ``mi3xx_`` template. Set ``gpu_name`` and ``threshold_json`` to the SKU before running.

.. code:: bash

  cvs run megatron_single \
    --cluster_file input/cluster_file/cluster.json \
    --config_file input/config_file/training/megatron/mi3xx_megatron_llama-3.1-8b_single.json \
    -vvv -s

Single-node — MI355X
~~~~~~~~~~~~~~~~~~~~

.. code:: bash

  cvs run megatron_single \
    --cluster_file input/cluster_file/cluster.json \
    --config_file input/config_file/training/megatron/mi355x_megatron_llama-3.1-8b_single.json \
    -vvv -s

Distributed — MI300X or MI325X
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the shared ``mi3xx_`` template. Set ``gpu_name`` and ``threshold_json`` to the SKU before running.

.. code:: bash

  cvs run megatron_distributed \
    --cluster_file input/cluster_file/cluster.json \
    --config_file input/config_file/training/megatron/mi3xx_megatron_llama-3.3-70b_distributed.json \
    -vvv -s

Run a specific stage
~~~~~~~~~~~~~~~~~~~~

.. code:: bash

  cvs run megatron_single test_smoke \
    --cluster_file input/cluster_file/cluster.json \
    --config_file input/config_file/training/megatron/mi3xx_megatron_llama-3.1-8b_single.json

Run on managed compute
~~~~~~~~~~~~~~~~~~~~~~

Follow :doc:`/how-to/run-on-managed-compute` to run Megatron on managed compute.

Test lifecycle
==============

Tests run in this pinned order. ``[combo]`` = one row per enabled sweep combo.

.. list-table::
   :header-rows: 1
   :widths: 8 28 12 52

   * - Order
     - Test
     - Runs on
     - Purpose
   * - 0
     - ``test_launch_container``
     - once
     - Launch and verify the container
   * - 1
     - ``test_backend_nic_speed``
     - once
     - Verify every discovered backend NIC is linked at 400 Gbps before training starts
   * - 2
     - ``test_download_tokenizer``
     - once
     - Megatron-LM: download ``tokenizer.model`` for DeepSeek/Mixtral. Primus: always skip (HF repo IDs).
   * - 3
     - ``test_smoke``
     - once
     - Small run from the ``smoke`` config block confirming the model loads and trains without error. Skipped when ``smoke.enabled`` is ``false``
   * - 4
     - ``test_checkpoint``
     - once
     - Primus-only checkpoint save + resume with loss continuity at the first resume step. Uses the ``smoke`` block for MBS, GBS, and precision. Skipped when ``checkpoint.enforce: false`` or the image name does not contain ``primus``.
   * - 5
     - ``test_training[combo]``
     - per combo
     - Build cmd, train, poll logs, parse results; GPU memory freed between combos
   * - 6
     - ``test_metric[combo]``
     - per combo
     - Threshold PASS/FAIL per metric
   * - 7
     - ``test_loss_curve[combo]``
     - per combo
     - Gate on downward ``lm_loss`` trend at steps 100 / 500 / 1k / 5k
   * - 8
     - ``test_print_results_table``
     - once
     - Render all sweep verdicts into one linked metric-results table
   * - 9
     - ``test_teardown``
     - once
     - Tear the container down

A training failure is isolated to that combo's ``test_training`` row; other combos still run. When a combo's training does not complete, its downstream ``test_metric`` and ``test_loss_curve`` rows are skipped. If an early lifecycle stage fails, all subsequent stages are skipped via ``lifecycle.failed``. ``test_teardown`` still runs.

On Megatron, a token file that is missing, empty, or not mounted inside the container is one of those early failures. DeepSeek and Mixtral fail in ``test_download_tokenizer``; other models fail in ``test_smoke``. If ``smoke.enabled`` is ``false``, the same check runs in ``test_training`` instead: that combo fails without setting ``lifecycle.failed``, its metric and loss-curve rows are skipped, and other combos still run. Primus exports an empty ``HF_TOKEN`` and does not fail the suite when the file is not visible.

On a training failure, lingering GPU processes are killed (``stop_training_processes``) so the next combo does not launch on top of them.

Sweeps
======

A sweep combo is one full training run declared in ``sweep.combinations``. Each combination key must be ``MBS=<micro_batch_size>,GBS=<global_batch_size>,PRECISION=<precision>``; the suite parses those values from the key, so they are not repeated in the combination body. Packaged templates use this body (other ``train_params`` overlays such as ``tensor_parallelism`` and ``pipeline_parallelism`` are optional)::

    "MBS=4,GBS=128,PRECISION=BF16": {
      "training_iterations": "20"
    }

``sweep.runs`` is the ordered list of combination keys to execute; set it to a subset to run only selected combos without editing ``combinations``. An empty ``runs`` list with a non-empty ``combinations`` dict fails at load.

Omitting ``sweep`` (or leaving ``combinations`` empty) runs one implicit cell named ``default``. ``train_params`` must then set ``micro_batch_size``, ``global_batch_size``, and ``precision`` (load fails if any are missing). The threshold file must then have a top-level ``default`` cell when ``enforce_thresholds`` is ``true``. When ``enforce_thresholds`` is ``false``, that cell is optional (load warns; metrics are record-only). Packaged configs already declare a ``sweep`` and keep ``MBS=…`` threshold keys; they do not use ``default``.

Pytest parametrizes ``sweep_name`` (one row per ``sweep.runs`` entry, or ``default`` when there is no sweep) for ``test_training``, ``test_metric``, and ``test_loss_curve``. The combo ID (for example ``MBS=4,GBS=128,PRECISION=FP8``) is that pytest ID and the threshold cell key.

Metrics and PASS/FAIL
=====================

Each ``test_metric[combo]`` compares every parsed metric against its threshold spec. The pytest HTML report renders those metric verdicts as a collapsible subtest-style panel under the combo's ``test_metric`` row, so one parent row shows each metric as ``PASS``, ``FAIL``, ``RECORD``, or ``SKIPPED``. The parent ``test_metric`` fails only when a gated metric violates its threshold.

Metric verdicts report one of:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Status
     - Meaning
   * - PASS
     - value satisfies the threshold
   * - FAIL
     - value violates the threshold (row is red; aggregated in the summary)
   * - RECORD
     - no threshold defined, or ``enforce_thresholds: false`` — value logged, not gated
   * - SKIPPED
     - spec has ``optional: true`` and the metric is missing or None (for example Primus ``mem_usage``)

Metrics surfaced (namespace ``training.*``):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Metric
     - Description
   * - ``training.throughput_per_gpu``
     - TFLOP/s per GPU
   * - ``training.tokens_per_gpu``
     - Tokens per GPU per second
   * - ``training.elapsed_time_per_iteration``
     - Wall time per training step (ms)
   * - ``training.mem_usage``
     - GPU memory usage (Megatron-LM ``mem usages:``). Primus does not emit this line; threshold specs set ``optional: true`` so ``test_metric`` skips instead of fails.
   * - ``training.scaling_efficiency_pct``
     - Multi-node scaling efficiency % vs single-node baseline (distributed only). Packaged specs use ``kind: info`` and ``optional: true`` so a missing value is skipped, not failed.

Gating requires ``enforce_thresholds: true`` in the config. Set to ``false`` for record-only runs.

Scaling efficiency (distributed only)
=====================================

``test_training`` computes scaling efficiency as:

.. code:: text

  efficiency % = (actual_total_tok/s / (actual_nodes / baseline_nodes)) / baseline_total_tok/s × 100

Populate ``scaling_baseline.tokens_per_sec_total`` in the config from a completed single-node run (``tok/s/GPU × 8``). Set to ``0.0`` to disable and collect data only.

Loss curve
==========

``test_loss_curve[combo]`` fits a least-squares line to ``lm_loss`` samples collected at ``loss_curve.milestone_steps`` (plus every ``loss_curve.sample_every`` steps) and passes when the slope is below ``loss_curve.max_slope``. A value of ``0.0`` means any downward trend passes.

Set ``loss_curve.enforce: false`` to record the slope without gating.

Convergence
===========

``test_metric[combo]`` also reports a convergence check when ``convergence.target_value > 0``. It compares the final training loss (or eval loss when eval runs) against ``convergence.target_value``. Set ``target_value <= 0`` to disable (record-only). ``target_metric: "auto"`` selects eval loss when available, otherwise training loss.

Checkpoint save and resume
==========================

``test_checkpoint`` runs only for Primus images (``container.image`` contains ``primus``) and only when ``checkpoint.enforce`` is ``true``. Megatron-LM images skip this stage. Batch size and precision come from the ``smoke`` block (same resolution as ``test_smoke``). Step counts come from ``checkpoint.save_iters`` / ``save_interval`` / ``resume_iters``. When it runs, the suite launches the training job twice:

1. **Save phase** — trains to ``checkpoint.save_iters`` steps, saving a checkpoint every ``checkpoint.save_interval`` steps. Single-node uses ``{log_dir}/ckpt_primus``. Distributed uses ``checkpoint.checkpoint_dir`` (required; must be a shared path such as NFS).
2. **Resume phase** — resumes from the saved checkpoint and trains to ``checkpoint.resume_iters`` steps.

The suite passes when:

1. **Step counter** — the resume phase starts at ``last_ckpt_step + 1``.
2. **Loss continuity** — the loss at that first resume step does not exceed the checkpoint-step loss by more than ``checkpoint.loss_rtol`` (relative tolerance).

Checkpoint I/O duration is parsed from the **node-0** Primus training log (informational; a parse miss logs a warning and does not fail the test):

- **Save** — timestamps on ``saving checkpoint at iteration N`` / ``successfully saved checkpoint from iteration N``.
- **Load start (single-node)** — ``loading checkpoint from ...``
- **Load start (distributed)** — ``loading distributed checkpoint from ...``
- **Load end (both)** — ``successfully loaded checkpoint from ...``

Non-zero ranks (for example rank 15 of 16) typically omit those load lines, so distributed ``test_checkpoint`` uses ``out-node0/training.log``.

Training-log error detection
============================

During polling, each node's ``training.log`` is scanned for known error patterns. Defaults cover:

- NCCL errors and timeouts
- GPU hardware faults and hangs
- PyTorch distributed errors

A match fails that combo's ``test_training`` with the matched pattern name and the last lines of the log.

Reports and logs
================

The following artifacts are created for each run.

- **Results table** — one row per test; metric rows show PASS/FAIL from the threshold check.
- **Pytest metric subtests** — each ``test_metric[combo]`` row expands to show one verdict per parsed metric, with pass/fail/skip counts reflected in the pytest HTML filter summary.
- **Megatron Run Deck** — ``megatron_run_deck.html``,
  ``megatron_run_deck.json``, and the optional
  ``megatron_run_deck_viewer.html``. See
  :ref:`pytest-html-report-and-bundle` for generic Run Deck behavior and
  packaging. The deck includes the run card, lifecycle timeline, sweep
  analytics, gate matrix, per-combo cells, and full results table.
- **Full log** — each test row links to its own captured log.
- **Training logs** — Megatron-LM writes ``<log_dir>/megatron-logs/<combo_id>/out-node<N>/training.log``. Primus writes ``<log_dir>/primus-logs/<combo_id>/out-node<N>/training.log``. Folder names use the sanitized combo ID (see the table below).

Each placeholder in the log path resolves as follows.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Placeholder
     - Source
   * - ``<log_dir>``
     - ``paths.log_dir`` in the config file
   * - ``<combo_id>``
     - Sweep run ID (for example ``MBS=4,GBS=128,PRECISION=FP8``). On disk, ``=`` and ``,`` in that ID are replaced with ``_``.
   * - ``out-node<N>``
     - One directory per node; ``out-node0`` for single-node

Config and threshold files
==========================

Located in |cvs-input-config-file-training-megatron|_. Field-level schema: :doc:`/reference/configuration-files/training/megatron`.

``container.env`` NIC fields include example values plus ``<changeme>``. ``NNODES`` is not a JSON field. Every config except Llama 3.1 405B supports Megatron-LM or Primus; 405B is Primus only.

MI300X or MI325X (shared config)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One ``mi3xx_`` config per model and mode. Set ``gpu_name`` to ``MI300X`` or ``MI325X`` and ``threshold_json`` to the matching SKU file.

.. list-table::
   :header-rows: 1
   :widths: 34 28 28 10

   * - Config
     - MI300X threshold
     - MI325X threshold
     - Mode
   * - ``mi3xx_megatron_deepseek-v2-lite_single.json``
     - ``mi300x_megatron_deepseek-v2-lite_single_threshold.json``
     - ``mi325x_megatron_deepseek-v2-lite_single_threshold.json``
     - single-node
   * - ``mi3xx_megatron_deepseek-v2-lite_distributed.json``
     - ``mi300x_megatron_deepseek-v2-lite_distributed_threshold.json``
     - ``mi325x_megatron_deepseek-v2-lite_distributed_threshold.json``
     - distributed
   * - ``mi3xx_megatron_llama-3.1-8b_single.json``
     - ``mi300x_megatron_llama-3.1-8b_single_threshold.json``
     - ``mi325x_megatron_llama-3.1-8b_single_threshold.json``
     - single-node
   * - ``mi3xx_megatron_llama-3.1-8b_distributed.json``
     - ``mi300x_megatron_llama-3.1-8b_distributed_threshold.json``
     - ``mi325x_megatron_llama-3.1-8b_distributed_threshold.json``
     - distributed
   * - ``mi3xx_megatron_llama-3.1-405b_distributed.json``
     - ``mi300x_megatron_llama-3.1-405b_distributed_threshold.json``
     - ``mi325x_megatron_llama-3.1-405b_distributed_threshold.json``
     - distributed (Primus)
   * - ``mi3xx_megatron_llama-3.3-70b_single.json``
     - ``mi300x_megatron_llama-3.3-70b_single_threshold.json``
     - ``mi325x_megatron_llama-3.3-70b_single_threshold.json``
     - single-node
   * - ``mi3xx_megatron_llama-3.3-70b_distributed.json``
     - ``mi300x_megatron_llama-3.3-70b_distributed_threshold.json``
     - ``mi325x_megatron_llama-3.3-70b_distributed_threshold.json``
     - distributed

MI355X
~~~~~~

MI355X ships Llama 3.1 8B and Llama 3.3 70B configs for single-node runs.

.. list-table::
   :header-rows: 1
   :widths: 45 45 10

   * - Config
     - Threshold
     - Mode
   * - ``mi355x_megatron_llama-3.1-8b_single.json``
     - ``mi355x_megatron_llama-3.1-8b_single_threshold.json``
     - single-node
   * - ``mi355x_megatron_llama-3.3-70b_single.json``
     - ``mi355x_megatron_llama-3.3-70b_single_threshold.json``
     - single-node


.. |cvs-input-config-file-training-megatron| replace:: ``cvs/input/config_file/training/megatron/``
.. _cvs-input-config-file-training-megatron: https://github.com/ROCm/cvs/tree/release/cvs-0.4.0/cvs/input/config_file/training/megatron/
