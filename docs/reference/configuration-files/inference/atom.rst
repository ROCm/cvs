.. meta::
  :description: Reference for the ATOM inference benchmark configuration in CVS, covering drivers, sweep cells, threshold files, and multi-node pipeline parallelism for AMD GPUs.
  :keywords: CVS, ATOM, inference, ROCm, LLM, benchmark, AMD Instinct, GPU, threshold, vLLM, SGLang, JSON, multinode

******************************************************************************
ATOM inference benchmark configuration file for Cluster Validation Suite (CVS)
******************************************************************************

The ATOM suite validates LLM serving on AMD Instinct GPUs. One suite name, ``atom``, covers native ATOM, vLLM-ATOM, and SGLang. ``atom.driver`` selects the stack: ``atom``, ``vllm_atom``, or ``sglang``. The config uses the shared inference names, as the vLLM configuration does; see :ref:`atom-old-keys` for the 0.3.0 names.

Run the suite with:

.. code:: bash

  cvs run atom --cluster_file <cluster.json> --config_file <config.json>

For a step-by-step first run of the packaged DeepSeek-R1 FP8 single-node files, see :doc:`/how-to/test-suites/inference/atom`.

Lifecycle
=========

Each stage is an independent test, so every stage is its own row in the HTML report. The suite orders the stages explicitly:

.. list-table::
   :widths: 1 3 6
   :header-rows: 1

   * - Order
     - Test
     - Purpose
   * - 1
     - ``test_launch_container``
     - Start the container on every node.
   * - 2
     - ``test_setup_sshd``
     - In-container sshd for multinode SSH. Passes without starting sshd on one host and on a managed-compute step.
   * - 3
     - ``test_discover_topology``
     - Resolve InfiniBand HCAs and the socket interface. No-op when ``nnodes`` is 1.
   * - 4
     - ``test_model_fetch``
     - Check that ``paths.models_dir`` contains bytes.
   * - 5
     - ``test_openai_compatible_smoke``
     - OpenAI-compatible API probe.
   * - 6
     - ``test_server_health``
     - ``/health``, ``/v1/models``, and a one-token completion.
   * - 7
     - ``test_atom_inference``
     - One benchmark cell. The row id looks like ``isl1024_osl1024-conc128``.
   * - 8
     - ``test_cell_metrics``
     - One metric tier per cell (``throughput``, ``ttft``, ``tpot``, ``health``, ``scaling``, ``record``).
   * - 9
     - ``test_accuracy_eval``
     - One lm-eval task, when ``accuracy.lm_eval.tasks`` is set.
   * - 10
     - ``test_atom_long_context_accuracy``
     - One long-context cell, for each ``niah`` entry in ``accuracy.custom_eval``.
   * - 11
     - ``test_atom_mtp_quality``
     - MTP acceptance checks when ``accuracy.mtp_quality.enabled`` is true, or ``server_params.engine_args.method`` is ``mtp``.
   * - 12
     - ``test_atom_quant_parity``
     - Short completion probe when ``accuracy.quant_parity.enabled`` is true.
   * - 13
     - ``test_verify_dmesg``
     - Kernel-log scan for the run window.
   * - 14
     - ``test_print_results_table``
     - Console summary.
   * - 15
     - ``test_teardown``
     - Stop the container.

A failed stage skips later stages with ``a prior lifecycle stage failed``. Teardown still runs. Stages whose config block is off are skipped with a reason that names the block, for example ``mtp_quality not enabled for this variant``.

File layout
===========

Shipped files live under |cvs-input-config-file-inference-atom|_:

Config stems use ``mi3xx_*`` (gfx942) or ``mi355x_*`` (gfx950). ``mi3xx_*`` configs name an ``mi325x_*`` threshold file. ``mi355x_*`` configs name an ``mi355x_*`` threshold file. ``threshold_json`` is that filename, resolved next to the config. It is not passed through placeholder substitution. A missing sibling falls back to the packaged file of the same name, with a warning. A config with an empty ``threshold_json`` records every metric without gating and logs a warning.

Each config file is one run shape, with one threshold file. The 0.3.0 ``profiles`` layout is not read as profiles: CVS runs its ``default_profile``, warns, and expects each profile to move into its own file named ``<stem>_<profile>.json`` with its own threshold file.

Top-level keys that start with ``_`` (for example ``_comment``) are ignored.

Shipped model inventory
=======================

List the directory with ``cvs config list inference/atom``. Each config's ``threshold_json`` names the sibling to copy beside it.

.. list-table::
   :widths: 4 3 3
   :header-rows: 1

   * - Config stem
     - Files
     - Driver
   * - ``mi3xx_atom_deepseek-r1_fp8``
     - ``_single_perf``, ``_single_mtp3``
     - ``atom``
   * - ``mi355x_atom_deepseek-r1_fp8``
     - ``_single_perf``, ``_single_mtp3``
     - ``atom``
   * - ``mi3xx_atom_qwen3.5-397b-a17b_fp8``
     - ``_single_perf``, ``_single_mtp3``
     - ``atom``
   * - ``mi355x_atom_qwen3.5-397b-a17b_fp8``
     - ``_single_perf``, ``_single_mtp3``
     - ``atom``
   * - ``mi355x_atom_kimi-k27-code_mxfp4``
     - ``_single``
     - ``atom``
   * - ``mi355x_atom_deepseek-v4-pro``
     - ``_single``
     - ``atom``
   * - ``mi3xx_atom_vllm_deepseek-r1_fp8``
     - ``_single``, ``_distributed``
     - ``vllm_atom``
   * - ``mi355x_atom_vllm_deepseek-r1_fp8``
     - ``_single``, ``_distributed``
     - ``vllm_atom``
   * - ``mi3xx_atom_vllm_gpt-oss-120b_mxfp4``
     - ``_single``
     - ``vllm_atom``
   * - ``mi3xx_atom_vllm_glm-5.1_fp8``
     - ``_single``, ``_distributed``
     - ``vllm_atom`` (TP8; distributed is PP=2)
   * - ``mi3xx_atom_vllm_deepseek-v4-flash_fp8``
     - ``_single``
     - ``vllm_atom``
   * - ``mi3xx_atom_glm-5.2_fp8``
     - ``_single_perf``, ``_single_mtp3``
     - ``atom`` (TP8)
   * - ``mi3xx_atom_vllm_glm-5.2_fp8``
     - ``_single``, ``_distributed``
     - ``vllm_atom`` (TP8; distributed is PP=2)
   * - ``mi3xx_atom_sglang_glm-5.2_fp8``
     - ``_single``, ``_distributed``
     - ``sglang`` (TP8; distributed is PP=2)
   * - ``mi3xx_atom_vllm_qwen3.5-397b-a17b_fp8``
     - ``_single``, ``_distributed``
     - ``vllm_atom``
   * - ``mi355x_atom_vllm_qwen3.5-397b-a17b_fp8``
     - ``_single``, ``_distributed``
     - ``vllm_atom``
   * - ``mi3xx_atom_sglang_deepseek-r1_fp8``
     - ``_single``, ``_distributed``
     - ``sglang``
   * - ``mi355x_atom_sglang_deepseek-r1_fp8``
     - ``_single``, ``_distributed``
     - ``sglang``
   * - ``mi3xx_atom_sglang_qwen3.5-397b-a17b_fp8``
     - ``_single``, ``_distributed``
     - ``sglang``
   * - ``mi355x_atom_sglang_qwen3.5-397b-a17b_fp8``
     - ``_single``, ``_distributed``
     - ``sglang``

A stem listed with ``_single_perf`` and ``_single_mtp3`` has one config file and one threshold file for each. The ``_mtp3`` file adds MTP-3 speculative decode (``method`` ``mtp``, ``num_speculative_tokens`` ``3``). These stems' 0.3.0 threshold files no longer ship, so a 0.3.0 copy of one of their configs loads only with its 0.3.0 threshold file beside it; otherwise run the ``_single_perf`` file.

Native Qwen threshold files omit ``_single`` in the filename, for example ``mi325x_atom_qwen3.5-397b-a17b_fp8_perf_threshold.json``.

No profile option
=================

``cvs run atom`` has no ``--config_profile`` option. Give each run shape its own config file and point ``--config_file`` at it. A leftover ``CVS_CONFIG_PROFILE`` variable stops the run with ``CVS_CONFIG_PROFILE is no longer read``, so unset it. A 0.3.0 file with ``profiles`` loads its ``default_profile`` with a deprecation warning that says so.

Fields you must customize
=========================

Replace these before a run. The first-run walkthrough for the DeepSeek single-node file is :doc:`/how-to/test-suites/inference/atom`.

.. list-table::
   :widths: 3 4
   :header-rows: 1

   * - Where
     - Change to
   * - ``container.image``
     - Image on the GPU nodes that provides the selected driver. Shipped files use ``<changeme>``.
   * - ``container.runtime.args.volumes`` (``<changeme>``)
     - Host directory of weights, mounted read-only at ``/models``.
   * - Cluster file
     - SSH user, private key, and node addresses. Host count matches ``nnodes``.
   * - Cluster file
     - The first host is the multinode master address, so it must be reachable from every node.
   * - Threshold values
     - Measured limits for your hardware, before you set ``enforce_thresholds`` to ``true``.

Placeholder substitution
========================

- ``{user-id}`` becomes the cluster ``username``, or the local login name when that field is empty.
- ``{shared_fs}`` expands inside ``paths``.
- ``{paths.models_dir}`` and other ``{paths.*}`` expand anywhere else in the file.
- ``<changeme>`` is a literal string you replace, in ``container.image`` and in the models mount volume. It is not substituted, and a config that still holds one fails at load.
- ``{head-node-ip}`` is not substituted. Replace it in copied multinode configs.
- ``threshold_json`` is a literal filename.

Stage the weights on the host mount; the suite does not download them.

Configuration schema
====================

An ATOM config is the shared inference config plus an ``atom`` block, so every block below has the meaning it has for vLLM. The vLLM reference describes the shared ones: :ref:`container <vllm-container>`, :ref:`paths <vllm-paths>`, :ref:`timeouts <vllm-timeouts>`, :ref:`thresholds <vllm-thresholds>` and :ref:`accuracy <vllm-accuracy>`. Every block forbids unknown keys, and keys that start with ``_`` are comments.

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Field
     - Required
     - Meaning
   * - ``enforce_thresholds``
     - no (default ``true``)
     - ``false`` records metrics and asserts no threshold spec. Packaged files set ``false``.
   * - ``threshold_json``
     - no
     - Sibling threshold filename. Empty records without gating.
   * - ``paths``
     - yes
     - ``shared_fs``, ``models_dir``, ``log_dir``, ``hf_token_file``. ``hf_token_file`` may be empty when ``server_params.model`` is a local checkpoint path (starting with ``/``); a set path is mounted and must exist on every GPU node.
   * - ``container``
     - yes
     - Image, lifetime, Docker runtime, and ``env``, which is the server environment. ``runtime.args.env`` is rejected.
   * - ``server_params``
     - yes
     - Model, parallelism, port, node count, and the server's own flags in ``engine_args``. See :ref:`atom-server-params`.
   * - ``benchmark_params``
     - yes
     - Client workload and the client's own flags in ``client_args``. See :ref:`atom-benchmark-params`.
   * - ``atom``
     - no
     - ``driver``. See :ref:`atom-block`.
   * - ``timeouts``
     - no
     - ``server_ready_s`` and ``client_s`` totals in seconds. Null keeps the 0.3.0 waits.
   * - ``sweeps``
     - yes
     - Map of cell keys to client options for that cell.
   * - ``runs``
     - yes
     - Cell keys to execute, in order.
   * - ``accuracy``
     - no
     - ``lm_eval.tasks``, ``custom_eval`` (``niah`` long-context cells), ``quant_parity`` and ``mtp_quality``.
   * - ``ib_hca_devices``, ``ib_netdev``
     - no
     - ``auto`` (default) or an explicit list, resolved by ``test_discover_topology``. A value that looks like ``mlx5_*`` in ``ib_netdev`` is treated as ``auto``.

The GPU architecture is not a field. The Run Deck takes it from the ``{gpu}_atom_*`` prefix of the config file name.

.. _atom-block:

``atom``
--------

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Field
     - Default
     - Meaning
   * - ``driver``
     - ``atom``
     - ``atom``, ``vllm_atom``, or ``sglang``. See `Drivers`_.

The job keeps the server across cells that share model, shape, and server arguments. On a multinode run, the coordinator is the first host in the cluster file.

.. _atom-server-params:

``server_params``
-----------------

.. list-table::
   :widths: 3 2 5
   :header-rows: 1

   * - Field
     - Default
     - Meaning
   * - ``model``
     - none
     - Model name the server loads, and the name the client requests.
   * - ``tp``
     - none
     - Tensor-parallel size. Appears as ``TP=`` in cell keys.
   * - ``pp``
     - ``1``
     - Pipeline-parallel size. Appears as ``PP=``. ``2`` on shipped distributed stems.
   * - ``nnodes``
     - null (one node)
     - Node count. Must match the number of hosts in the cluster file. It is not part of the cell key.
   * - ``port``
     - ``8000``
     - Server port.
   * - ``master_port``
     - ``29501``
     - Coordinator port on a multinode run.
   * - ``max_model_length``
     - ``8192``
     - The bound on the client's length ratio, and on ``atom`` and ``vllm_atom`` the server's context length. The ``sglang`` server takes its context length only from ``context_length`` in ``engine_args``.
   * - ``engine_args``
     - ``{}``
     - Every other server flag of the selected driver, in snake case. See below.
   * - ``dp``, ``ep``, ``prefill_nnodes``, ``prefill_engine_args``,
       ``decode_engine_args``, ``kv_transfer_backend``
     - defaults
     - Shared fields ATOM does not run yet. Any other value fails at load with a not-implemented error naming ATOM and the field.

``engine_args`` is written as command-line flags: a scalar writes ``--flag value``, ``true`` writes a bare flag, a list writes the flag and its values, and a mapping writes compact JSON. A name is written with dashes on every driver, so ``kv_cache_dtype`` becomes ``--kv-cache-dtype``; the ATOM server accepts that spelling for the flags it defines with underscores. ``engine_args`` cannot name a flag the job writes itself, such as ``max_model_len``, ``tensor_parallel_size``, ``master_addr`` or ``node_rank``; the load refuses them. On the ``atom`` driver, ``-tp`` comes from ``tp``, and vLLM's distributed flags in ``engine_args`` are not passed. On ``vllm_atom``, ``block-size`` ``64`` and ``no-enable-prefix-caching`` are the defaults unless ``engine_args`` sets them.

.. _atom-benchmark-params:

``benchmark_params``
--------------------

.. list-table::
   :widths: 3 5
   :header-rows: 1

   * - Field
     - Meaning
   * - ``num_prompts``
     - Prompts per cell.
   * - ``random_range_ratio``, ``seed``, ``request_rate``, ``burstiness``, ``random_prefix_len``, ``tokenizer_mode``
     - Client workload.
   * - ``scaling_baseline_output_throughput``
     - Single-node output tok/s used to compute ``scaling_efficiency_pct`` on multinode runs.
   * - ``client_args``
     - Every other client flag, in snake case, written like ``engine_args``. ``dataset_name`` (default ``random``) selects the dataset and is not written as a flag.

The client always uses the ``vllm`` backend at ``http://0.0.0.0``, with ttft, tpot, itl, and e2el percentiles at 95 and 99. No field sets these.

.. _atom-old-keys:

0.3.0 config names
------------------

A 0.3.0 ATOM config and its threshold file still load. CVS converts each old key and logs one deprecation warning that names it. Old keys will be removed in a future release.

.. list-table::
   :widths: 5 5
   :header-rows: 1

   * - 0.3.0
     - Now
   * - ``params.driver``, ``server_params.backend``
     - ``atom.driver``
   * - ``model.id``
     - ``server_params.model``
   * - ``tensor_parallelism``, ``pipeline_parallel_size`` or ``pipeline_parallelism``
     - ``server_params.tp``, ``server_params.pp``
   * - ``nnodes``, ``master_port``, ``port_no``
     - ``server_params.nnodes``, ``server_params.master_port``, ``server_params.port``
   * - ``master_addr``, ``reuse_server_across_sweep``
     - Dropped. Delete them; the job uses the first cluster host and always reuses the server. ``reuse_server_across_sweep`` set to ``false`` fails at load.
   * - ``atom_args``, ``serve_args``, ``add_flags`` or ``sglang_args``
     - ``server_params.engine_args``, in snake case. ``-tp`` must equal ``server_params.tp`` and moves out. A context-length flag in ``atom_args`` or ``serve_args`` moves to ``server_params.max_model_length``; one in ``add_flags`` stays in ``engine_args``.
   * - ``roles.server.env``, ``server_params.env``, ``runtime.args.env``
     - ``container.env``
   * - ``roles.server.ib_hca_devices``, ``roles.server.ib_netdev``
     - ``ib_hca_devices``, ``ib_netdev``
   * - ``bench_extra_args``, ``data_set_name``
     - ``benchmark_params.client_args``
   * - ``max_model_length``, ``context_length``
     - ``server_params.max_model_length``
   * - Wait and poll settings
     - ``timeouts.server_ready_s`` and ``timeouts.client_s``
   * - ``accuracy.tasks``, ``long_context_accuracy.cells``
     - ``accuracy.lm_eval.tasks``, ``accuracy.custom_eval``
   * - ``quant_parity``, ``mtp_quality``
     - ``accuracy.quant_parity``, ``accuracy.mtp_quality``
   * - ``functional.api_smoke``, ``functional.health_check``, ``platform.dmesg_scan``, ``platform.gpu_metrics_poll``
     - Dropped. The job always runs the API smoke, the health check, the kernel-log scan and the GPU metrics poll. ``api_smoke``, ``health_check`` and ``gpu_metrics_poll`` set to ``false`` fail at load.
   * - ``profiles``
     - One config file per profile.
   * - ``gpu_arch``, ``model.remote``, ``model.precision``
     - Dropped. The GPU comes from the file name, and weights are always local. For ``mxfp4`` on a gfx942 file name, the Triton variables that ``model.precision`` added move into ``container.env``.

Sweep cells
-----------

A cell key is:

.. code:: text

  ISL=<isl>,OSL=<osl>,TP=<tp>,PP=<pp>,CONC=<concurrency>

``PP=1`` on single-node cells. ``runs`` lists the keys to execute. ``TP`` and ``PP`` must equal ``server_params.tp`` and ``server_params.pp``. The pytest row id shortens the key to ``isl<isl>_osl<osl>-conc<concurrency>``.

Per-cell logs:

.. code:: text

  <log_dir>/atom/out-node<rank>/isl<isl>_osl<osl>_conc<concurrency>/
    atom_server.log          # driver atom
    vllm_serve_server.log    # driver vllm_atom
    sglang_server.log        # driver sglang
    client.log
    results

Drivers
-------

.. list-table::
   :widths: 2 3 3
   :header-rows: 1

   * - Driver
     - When
     - Server
   * - ``atom``
     - Native single-node
     - Native ATOM OpenAI server
   * - ``vllm_atom``
     - Shipped vLLM stems, including 2-node pipeline parallel
     - ``vllm serve`` with the ATOM image environment
   * - ``sglang``
     - Shipped SGLang stems, including 2-node pipeline parallel
     - SGLang launch server

Native ``atom`` with ``nnodes`` greater than 1 is data parallel. ``pp`` greater than 1 on that driver is rejected. ``vllm_atom`` and ``sglang`` require ``pp`` greater than 1 when ``nnodes`` is greater than 1, unless ``engine_args`` sets ``distributed_executor_backend`` to ``ray``. ``pp`` greater than 1 also requires ``nnodes`` greater than 1.

Threshold files
===============

A threshold file maps cell keys at the top level, and holds one run shape. Each cell maps a metric name, the same name the results use, to ``{kind, value}``. The 0.3.0 names ``output_tput_per_gpu`` and ``scaling.efficiency_pct`` are renamed on load with a deprecation warning. A 0.3.0 file with ``profiles.<name>`` loads the profile its config selects.

With ``enforce_thresholds`` true, every gated metric in a cell needs a spec. Metrics absent from the benchmark artifact are skipped. A tier whose gated metrics are all absent fails that ``test_cell_metrics`` row. The ``scaling`` tier skips when ``nnodes`` is 1.

Gated tiers:

.. list-table::
   :widths: 2 6
   :header-rows: 1

   * - Tier
     - Metric names
   * - ``throughput``
     - ``total_token_throughput``, ``output_throughput``, ``per_gpu_throughput``, ``output_throughput_per_gpu``
   * - ``ttft``
     - ``mean_ttft_ms``, ``p99_ttft_ms``
   * - ``tpot``
     - ``mean_tpot_ms``, ``p99_tpot_ms``
   * - ``health``
     - ``success_rate``, ``failed``
   * - ``scaling``
     - ``scaling_efficiency_pct`` (multinode)
   * - ``record``
     - Remaining client metrics. Logged, and not gated.

Threshold kinds:

.. list-table::
   :widths: 2 4
   :header-rows: 1

   * - ``kind``
     - Passes when
   * - ``min``
     - Actual is greater than or equal to ``value``.
   * - ``max``
     - Actual is less than or equal to ``value``.
   * - ``max_ms``, ``min_tok_s``
     - Deprecated 0.3.0 names for ``max`` and ``min``. They load with a deprecation warning; write ``max`` or ``min``.
   * - ``within``
     - Actual is inside the tolerance fields on the spec.
   * - ``min_ratio``
     - Actual meets the ratio against the reference metric named on the spec.
   * - ``info``
     - Always recorded.

Example single-node cell:

.. code:: json

  "ISL=1024,OSL=1024,TP=8,PP=1,CONC=128": {
    "output_throughput": {"kind": "min", "value": 1500},
    "p99_ttft_ms": {"kind": "max", "value": 5000},
    "success_rate": {"kind": "min", "value": 1},
    "failed": {"kind": "max", "value": 0}
  }

Example multinode cell:

.. code:: json

  "ISL=1024,OSL=1024,TP=8,PP=2,CONC=128": {
    "output_throughput": {"kind": "min", "value": 2500},
    "scaling_efficiency_pct": {"kind": "min", "value": 80}
  }

The ``accuracy`` key in the same file holds ``lm_eval``, ``custom_eval``, ``quant_parity`` and ``mtp_quality`` specs. They are consulted only when ``enforce_thresholds`` is true and that stage is enabled.

``mtp_quality`` specs name ``spec_acceptance_rate``, ``mtp_quality.empty_or_repeat_ratio`` and ``mtp_quality.chat_template_match``. Each ``custom_eval`` entry holds a ``pass_rate`` spec. The 0.3.0 names ``mtp.acceptance_rate``, ``mtp.empty_or_repeat_ratio``, ``accuracy.chat_template_ok`` and ``accuracy.niah_pass_rate__<id>`` are renamed on load with a deprecation warning, and a section that sets both an old name and its new name fails.

Errors
======

.. list-table::
   :widths: 4 6
   :header-rows: 1

   * - Message
     - What to change
   * - ``CVS_CONFIG_PROFILE is no longer read``
     - Unset the variable, and give each profile its own config file.
   * - ``default_profile … is not one of the profiles``
     - A 0.3.0 file with ``profiles`` needs a ``default_profile`` that names one. Split each profile into its own file.
   * - ``threshold_json not found``
     - Copy the named sibling next to the config.
   * - ``atom.driver='atom' with nnodes>1 uses ATOM SPMD data parallel``
     - Pipeline parallel needs ``vllm_atom`` or ``sglang``.
   * - ``requires server_params.pp>1``
     - Raise ``server_params.pp``, or set ``distributed_executor_backend`` to ``ray`` in ``engine_args``.
   * - ``server_params.pp=… > 1 requires nnodes > 1``
     - Add hosts until ``nnodes`` matches the pipeline width.
   * - ``not implemented`` naming ATOM and a field
     - The config sets a shared field ATOM does not run yet. Remove it.
   * - ``server did not become ready before timeout``
     - Read ``atom_server.log``, ``vllm_serve_server.log``, or ``sglang_server.log`` under ``paths.log_dir``.
   * - ``atom server warmup did not complete before timeout``
     - Same server log. Raise ``timeouts.server_ready_s`` if the model is still loading.
   * - ``client did not complete before poll cap``
     - Read ``client.log`` in the same per-cell directory.
   * - ``client failed:``
     - The client log names the failed requests.
   * - ``no threshold specs for tier``
     - Add that tier's metrics to the cell, or leave ``enforce_thresholds`` false.
   * - ``no assertable threshold specs for tier``
     - The benchmark artifact omitted every gated metric for that tier.

Related resources
=================

- :doc:`/how-to/test-suites/inference/atom` — first run of the packaged DeepSeek-R1 FP8 single-node files
- :doc:`/reference/cluster/cluster-file` — cluster file schema
- :doc:`/how-to/run-with-containers` — container backend
- :mod:`cvs.lib.inference.atom.atom_config_loader` — config model and loader
- :mod:`cvs.lib.inference.atom.atom_parsing` — metric tiers and parsing


.. |cvs-input-config-file-inference-atom| replace:: ``cvs/input/config_file/inference/atom/``
.. _cvs-input-config-file-inference-atom: https://github.com/ROCm/cvs/tree/release/cvs-0.4.0/cvs/input/config_file/inference/atom/

.. |cvs-input-cluster-file-atom-cluster-json| replace:: ``cvs/input/cluster_file/atom_cluster.json``
.. _cvs-input-cluster-file-atom-cluster-json: https://github.com/ROCm/cvs/blob/release/cvs-0.4.0/cvs/input/cluster_file/atom_cluster.json
