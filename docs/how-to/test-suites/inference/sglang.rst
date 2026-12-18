.. meta::
  :description: Run SGLang LLM inference benchmarks with CVS on AMD Instinct GPU clusters, covering single-node, distributed, and disaggregated prefill-and-decode topologies.
  :keywords: CVS, SGLang, inference, benchmark, AMD Instinct, ROCm, AMD, GPU, LLM, disaggregated, distributed, Llama

***********************************************************************
Run SGLang LLM inference benchmarks with Cluster Validation Suite (CVS)
***********************************************************************

CVS provides three SGLang suites under |cvs-tests-inference-sglang|_. Each suite is a
separate pytest module; pick the one that matches your topology, then point ``--config_file``
at a template from |cvs-input-config-file-inference-sglang|_.

For the full configuration schema, threshold format, and parameter reference, see
:doc:`/reference/configuration-files/inference/sglang`.

Test suites
===========

CVS ships three SGLang suite variants, one per deployment topology.

.. list-table::
   :widths: 2 3 5
   :header-rows: 1

   * - CVS suite name
     - Source module
     - What it runs
   * - ``sglang_single``
     - ``sglang_single.py``
     - One unified ``sglang.launch_server`` on the first host in ``cluster.json`` (local TP). Extra hosts are ignored.
   * - ``sglang_distributed``
     - ``sglang_distributed.py``
     - One unified multi-node server. The first ``server_params.nnodes`` hosts in ``cluster.json`` are the ranks. Rank 0 is the benchmark node.
   * - ``sglang_disagg_distributed``
     - ``sglang_disagg_distributed.py``
     - Disaggregated prefill/decode. The first even ``nnodes`` hosts are split into equal prefill and decode groups. Rank 0 is prefill coordinator, proxy, and benchmark. Rank 1 is decode coordinator.

.. _sglang-set-up-config:

Set up config
=============

Follow these steps to set up the SGLang configuration:

1. List available SGLang templates:

   .. code:: bash

     cvs config copy --list | grep inference/sglang

2. Copy the configuration (and threshold file, if you edit thresholds locally):

   .. code:: bash

     cvs config copy inference/sglang/mi3xx_sglang_llama_70b_single.json \
       --output ~/cvs_workspace/mi3xx_sglang_llama_70b_single.json

     cvs config copy inference/sglang/mi325_sglang_llama_70b_threshold.json \
       --output ~/cvs_workspace/mi325_sglang_llama_70b_threshold.json

3. Copy a cluster file (container backend recommended):

   .. code:: bash

     cvs config copy cluster_container.json --output ~/cvs_workspace/cluster.json

4. Edit the config — replace every ``<changeme>`` (including ``container.image``) with
   cluster-specific values, and ensure ``threshold_json`` resolves to your threshold JSON.
   The suite assigns hosts and roles from ``cluster.json`` ``node_dict`` order and
   ``server_params.nnodes``.

Templates are named ``<gpu>_sglang_<model>_<topology>.json``. MI30x configs use the
``mi325_sglang_*_threshold.json`` files and MI35x configs the ``mi355_sglang_*_threshold.json``
files. The shipped models are listed in :doc:`/reference/configuration-files/inference/sglang`.

.. list-table::
   :widths: 2 3
   :header-rows: 1

   * - Topology suffix
     - Suite
   * - ``single``
     - ``sglang_single``
   * - ``distributed``
     - ``sglang_distributed``
   * - ``disaggregated``
     - ``sglang_disagg_distributed``

.. note::

  Each file is one workload. ``runs`` selects which ``ISL,OSL,TP,PP,CONC`` cells
  to parametrize; it names at least one ``sweeps`` key.
  Order the hosts in ``cluster.json`` the way the suite should assign ranks.
  Disaggregated ``nnodes`` must be even. ``server_params.port`` is the client port
  (MI35x multi-node templates use ``8010``). ``HSA_FORCE_FINE_GRAIN_PCIE`` is read from
  ``container.env`` and defaults to ``1`` when the key is omitted or blank.

.. _sglang-run-tests:

Run tests
=========

List stages in a suite:

.. code:: bash

  cvs list sglang_single

``sglang_single`` stages
------------------------

.. code:: text

  Available tests in sglang_single:
    - test_launch_container
    - test_rms_norm
    - test_launch_server
    - test_poll_for_server_ready
    - test_scan_inference_logs_for_failure
    - test_openai_compatible_http_endpoints
    - test_run_lm_eval_hellaswag_benchmark_test
    - test_run_lm_eval_gsm8k_benchmark_test
    - test_run_performance_benchmark_test
    - test_verify_dmesg_after_benchmark
    - test_scan_inference_logs_after_workload
    - test_print_results_table
    - test_teardown

``test_run_performance_benchmark_test`` is parametrized once per cell in ``runs``
(for example ``isl1024-osl1024-c64``). Each run needs a threshold cell with the same key.

Example run:

.. code:: bash

  cvs run sglang_single \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/mi3xx_sglang_llama_70b_single.json \
    -vvv

``sglang_distributed`` stages
-----------------------------

.. code:: text

  Available tests in sglang_distributed:
    - test_launch_container
    - test_wide_ep_preflight
    - test_rms_norm
    - test_launch_server
    - test_poll_for_server_ready
    - test_scan_inference_logs_for_failure
    - test_openai_compatible_http_endpoints
    - test_run_lm_eval_hellaswag_benchmark_test
    - test_run_lm_eval_gsm8k_benchmark_test
    - test_run_performance_benchmark_test
    - test_verify_dmesg_after_benchmark
    - test_distributed_gpu_topology
    - test_scan_inference_logs_after_workload
    - test_print_results_table
    - test_teardown

Example run:

.. code:: bash

  cvs run sglang_distributed \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/mi3xx_sglang_llama_70b_distributed.json \
    -vvv

Run wide expert parallelism (wide-EP) with the same suite. Set ``server_params.ep`` to
``true`` and ``server_params.dp`` equal to ``server_params.tp`` in a distributed config, as
``mi3xx_sglang_deepseek_v4_flash_distributed.json`` and
``mi35x_sglang_deepseek_v4_flash_distributed.json`` do. These templates serve
``deepseek-ai/DeepSeek-V4-Flash-Base``. The run card shows EP in place of PP for a
wide-EP run. Without ``ep``, the suite runs plain distributed serving and
``test_wide_ep_preflight`` is skipped; ``engine_args`` still applies, so remove
``moe_a2a_backend`` for a run without MoRI. See :ref:`sglang-wide-ep-config` for the layout rules.

``sglang_disagg_distributed`` stages
------------------------------------

.. code:: text

  Available tests in sglang_disagg_distributed:
    - test_launch_container
    - test_rms_norm
    - test_launch_prefill_servers
    - test_launch_decode_servers
    - test_poll_for_server_ready
    - test_scan_inference_logs_for_failure
    - test_launch_proxy_router
    - test_openai_compatible_http_endpoints
    - test_run_long_context_accuracy
    - test_run_lm_eval_hellaswag_benchmark_test
    - test_run_lm_eval_gsm8k_benchmark_test
    - test_run_performance_benchmark_test
    - test_verify_dmesg_after_benchmark
    - test_disagg_gpu_topology
    - test_scan_inference_logs_after_workload
    - test_print_results_table
    - test_teardown

Example run:

.. code:: bash

  cvs run sglang_disagg_distributed \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/mi3xx_sglang_llama_70b_disaggregated.json \
    -vvv

Direct pytest invocation
------------------------

Each module can also be run with pytest:

.. code:: bash

  pytest cvs/tests/inference/sglang/sglang_single.py \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/mi3xx_sglang_llama_70b_single.json \
    --html ~/cvs_results/sglang_single.html

Run on managed compute
----------------------

Follow :doc:`/how-to/run-on-managed-compute` to run SGLang on managed compute.

Read the results
================

``cvs run`` writes the pytest HTML report and Run Deck described in
:ref:`pytest-html-report-and-bundle`. SGLang names its interactive viewer
``sglang_run_deck.html`` and builds it with the shared ``sglang`` report
profile.

Key lifecycle stages to watch:

- **Container launch** — ``test_launch_container`` starts the containers and resets ``paths.log_dir``.
  Cleanup uses ``sudo -n`` when passwordless sudo is available, and a plain ``rm`` otherwise.
- **Server ready** — ``test_poll_for_server_ready`` waits until the server log contains
  ``server is fired up and ready to roll``. ``test_scan_inference_logs_for_failure`` runs only
  when that poll fails.
- **Smoke** — ``test_openai_compatible_http_endpoints`` probes the OpenAI-compatible API.
- **Long context** — ``test_run_long_context_accuracy`` (disaggregated only) runs once per
  ``accuracy.custom_eval`` NIAH entry. Shipped templates have none, so the stage skips.
- **Performance** — ``test_run_performance_benchmark_test`` runs ``sglang.benchmark.serving``
  (``sglang.bench_serving`` on older images) for each selected sweep cell. Set top-level ``enforce_thresholds: false`` to record metrics
  without failing on uncalibrated gates. It does not affect accuracy, which is always gated.
- **Accuracy** — ``test_run_lm_eval_hellaswag_benchmark_test`` and
  ``test_run_lm_eval_gsm8k_benchmark_test`` run lm-eval tasks configured in ``accuracy.lm_eval.tasks``.
- **Logs and GPUs** — after the benchmark, the suite scans dmesg and the inference logs.
  Distributed and disaggregated runs also record GPU occupancy with ``amd-smi metric --json``
  on the host (no sudo).
- **Summary** — ``test_print_results_table`` prints throughput, latency, and accuracy.
- **Teardown** — ``test_teardown`` stops containers even when a prior stage failed.

Logs are written under ``paths.log_dir`` from the config (default ``/home/{user-id}/LOGS/sglang``).


.. |cvs-tests-inference-sglang| replace:: ``cvs/tests/inference/sglang/``
.. _cvs-tests-inference-sglang: https://github.com/ROCm/cvs/tree/release/cvs-0.4.0/cvs/tests/inference/sglang/

.. |cvs-input-config-file-inference-sglang| replace:: ``cvs/input/config_file/inference/sglang/``
.. _cvs-input-config-file-inference-sglang: https://github.com/ROCm/cvs/tree/release/cvs-0.4.0/cvs/input/config_file/inference/sglang/
