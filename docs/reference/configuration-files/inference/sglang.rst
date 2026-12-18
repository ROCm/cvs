.. meta::
  :description: Reference for CVS SGLang inference benchmark configuration, covering single-node, distributed, and disaggregated prefill-decode topology and threshold files.
  :keywords: CVS, SGLang, inference, ROCm, LLM, GPU, AMD, distributed, disaggregated, prefill, decode, JSON, benchmark

*************************************************************************
SGLang inference benchmark configuration for Cluster Validation Suite (CVS)
*************************************************************************

CVS ships three SGLang inference suites for AMD MI30x and MI35x clusters. Each suite reads a JSON
configuration file from |cvs-input-config-file-inference-sglang|_ and a matching
threshold file referenced by top-level ``threshold_json``. Hosts come from ``cluster.json``
``node_dict`` order. SGLang configs use the shared inference config names described in
:doc:`vllm`; this page covers what SGLang adds or runs differently.

.. list-table::
   :widths: 2 3 5
   :header-rows: 1

   * - CVS suite
     - Test module
     - Topology
   * - ``sglang_single``
     - |cvs-tests-inference-sglang-single-py|_
     - One unified ``sglang.launch_server`` on the first ``cluster.json`` host (TP across local GPUs). Extra hosts are ignored.
   * - ``sglang_distributed``
     - |cvs-tests-inference-sglang-distributed-py|_
     - One unified multi-node server. The first ``server_params.nnodes`` hosts are the ranks. Rank 0 is the benchmark node.
   * - ``sglang_disagg_distributed``
     - |cvs-tests-inference-sglang-disagg-distributed-py|_
     - Disaggregated prefill/decode. The first even ``nnodes`` hosts split into equal prefill and decode groups. Rank 0 is prefill coordinator, proxy, and benchmark. Rank 1 is decode coordinator.

See :doc:`/how-to/test-suites/inference/sglang`  for more information on running these tests.

Run any suite with:

.. code:: bash

  cvs run <suite> \
    --cluster_file cvs/input/cluster_file/<cluster>.json \
    --config_file cvs/input/config_file/inference/sglang/<config>.json

Copy a template locally:

.. code:: bash

  cvs config list inference/sglang
  cvs config copy inference/sglang/mi3xx_sglang_llama_70b_single.json \
    --output ~/cvs_workspace/inference/sglang/mi3xx_sglang_llama_70b_single.json
  cvs config copy inference/sglang/mi325_sglang_llama_70b_threshold.json \
    --output ~/cvs_workspace/inference/sglang/mi325_sglang_llama_70b_threshold.json

.. note::

  - ``{user-id}`` in path strings is resolved to the current username at runtime.
  - Shipped files mark each value to fill with a bare ``<changeme>``, with a ``_..._example``
    sibling key showing a sample value. A ``<changeme>`` left in any value fails config load,
    naming each field.
  - A 0.3.x SGLang config and its threshold file still load: CVS converts the old keys and logs
    one deprecation warning naming each of them. A config older than 0.3.0 fails at load.

Configuration files
===================

All SGLang templates live under |cvs-input-config-file-inference-sglang|_.

Model and topology templates
----------------------------

Templates are named ``<gpu>_sglang_<model>_<topology>.json``. ``<model>`` is
``llama_70b``, ``deepseek_r1_0528``, ``deepseek_v4_flash``, or
``qwen35_397b``. ``<topology>`` is ``single``, ``distributed``, or ``disaggregated``.

.. list-table::
   :widths: 2 3 3
   :header-rows: 1

   * - Config prefix
     - Threshold prefix
     - GPU family
   * - ``mi3xx_sglang_``
     - ``mi325_sglang_``
     - MI30x
   * - ``mi35x_sglang_``
     - ``mi355_sglang_``
     - MI35x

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

Threshold files
---------------

Performance cells and pass-or-fail limits are stored separately. Each workload points at its
threshold file through top-level ``threshold_json`` (a filename beside the config).

.. list-table::
   :widths: 3 5
   :header-rows: 1

   * - Threshold file
     - Referenced by
   * - ``mi325_sglang_llama_70b_threshold.json``
     - MI30x Llama 3.1 70B configs (single, distributed, disaggregated)
   * - ``mi325_sglang_deepseek_r1_0528_threshold.json``
     - MI30x DeepSeek-R1-0528 configs (single, distributed, disaggregated)
   * - ``mi325_sglang_deepseek_v4_flash_threshold.json``
     - MI30x DeepSeek-V4-Flash-Base wide-EP distributed config
   * - ``mi325_sglang_deepseek_v4_flash_tp8_threshold.json``
     - MI30x DeepSeek-V4-Flash-Base single and disaggregated configs
   * - ``mi325_sglang_qwen35_397b_threshold.json``
     - MI30x Qwen3.5-397B configs (single, distributed, disaggregated)
   * - ``mi355_sglang_llama_70b_threshold.json``
     - MI35x Llama 3.1 70B configs (single, distributed, disaggregated)
   * - ``mi355_sglang_deepseek_r1_0528_threshold.json``
     - MI35x DeepSeek-R1-0528 configs (single, distributed, disaggregated)
   * - ``mi355_sglang_deepseek_v4_flash_threshold.json``
     - MI35x DeepSeek-V4-Flash-Base wide-EP distributed config
   * - ``mi355_sglang_deepseek_v4_flash_tp8_threshold.json``
     - MI35x DeepSeek-V4-Flash-Base single and disaggregated configs
   * - ``mi355_sglang_qwen35_397b_threshold.json``
     - MI35x Qwen3.5-397B configs (single, distributed, disaggregated)

A threshold file shared by several configs holds a cell for every run each of them can select (see
:ref:`sglang-thresholds`). The distributed configs' ``PP=2`` cells, and the ``TP=16`` cells in
``mi325_sglang_qwen35_397b_threshold.json``, copy the single-node bars. The ``TP=8`` cells in the
DeepSeek-V4-Flash-Base ``*_tp8_threshold.json`` files are starting values. All of these are
placeholders while the shipped configs keep ``enforce_thresholds`` false; measure them before turning
enforcement on.

File structure
==============

The following table describes each top-level key in a SGLang configuration file. Shared keys
mean what they mean for vLLM; follow the link for the full description.

.. list-table::
   :widths: 2 6
   :header-rows: 1

   * - Key
     - Description
   * - ``hf_id``
     - The model's Hugging Face repo ID, as ``org/name``, read by the hardware support matrix. The
       weights path goes in ``server_params.model``.
   * - ``enforce_thresholds``
     - When ``false``, performance metrics are recorded but do not fail the run. When ``true``,
       results are compared against the threshold file. Does not gate lm-eval accuracy.
   * - ``threshold_json``
     - Filename of the threshold JSON in the same directory. Without it, every metric records
       without gating and CVS logs a warning. See :ref:`vllm-threshold-file`.
   * - ``paths``
     - ``shared_fs``, ``models_dir``, ``log_dir``, ``hf_token_file``. See :ref:`vllm-paths`.
   * - ``container``
     - Image, name, lifetime, ``env`` and ``runtime.args`` (volumes, devices). See :ref:`vllm-container`.
   * - ``server_params``
     - Model, ``tp``, ``pp``, ``nnodes``, ports, long-context settings, and ``engine_args``. See
       :ref:`sglang-server-params`.
   * - ``benchmark_params``
     - ``num_prompts`` and ``random_range_ratio`` for ``sglang.benchmark.serving``.
   * - ``timeouts``
     - ``server_ready_s``, the wait in seconds for the server to come up, and ``client_s``, the wait for one
       cell's client run. Unset, each wait is as in 0.3.0.
   * - ``sweeps``
     - Canonical run-cell keys mapped to client options for that cell. See :ref:`vllm-sweep`.
   * - ``runs``
     - Ordered list of the sweep cells to run; it names at least one ``sweeps`` key.
   * - ``accuracy``
     - ``lm_eval.tasks`` (``lm_eval_hellaswag``, ``lm_eval_gsm8k``) and, for disaggregated runs,
       ``custom_eval`` NIAH entries. See :ref:`sglang-accuracy`.
   * - ``sglang``
     - MFU inputs: ``model_num_params`` and ``peak_gpu_tflops``. Unset, CVS uses 70e9 parameters
       and 1300 TFLOPS.

CVS detects the SGLang image's CLI forms (cuda-graph flags, proxy router, benchmark module) in the
container, so the same config runs on ROCm 10 ``sgl-dev`` v0.5.23 images and older ones.

A shared field SGLang does not run yet, such as ``benchmark_params.request_rate`` or
``benchmark_params.client_args``, fails at load with a not-implemented error naming it.

Example: single-node template
=============================

.. dropdown:: ``mi3xx_sglang_llama_70b_single.json`` (abbreviated)

  .. code:: json

    {
        "hf_id": "meta-llama/Llama-3.1-70B-Instruct",
        "enforce_thresholds": false,
        "threshold_json": "mi325_sglang_llama_70b_threshold.json",
        "paths": {
            "shared_fs": "/home/{user-id}",
            "models_dir": "/root/models",
            "log_dir": "{shared_fs}/LOGS/sglang",
            "hf_token_file": "{shared_fs}/.hf_token"
        },
        "container": {
            "lifetime": "per_run",
            "name": "sglang_container",
            "_image_example": "rocm/sgl-dev:v0.5.23-rocm10-mi30x-20261120",
            "image": "<changeme>",
            "env": {
                "NCCL_DEBUG": "ERROR",
                "SGLANG_USE_AITER": "1"
            },
            "runtime": {
                "name": "docker",
                "args": {
                    "network": "host",
                    "ipc": "host",
                    "privileged": true,
                    "shm_size": "128G",
                    "volumes": [
                        "/home/{user-id}:/home/{user-id}",
                        "/data/models:/root/models"
                    ],
                    "devices": [ "/dev/dri", "/dev/kfd" ]
                }
            }
        },
        "server_params": {
            "model": "meta-llama/Llama-3.1-70B-Instruct",
            "tp": 8,
            "pp": 1,
            "port": 8000,
            "master_port": 40001,
            "nnodes": 1,
            "engine_args": {
                "attention_backend": "aiter",
                "mem_fraction_static": 0.85,
                "log_level": "info"
            }
        },
        "benchmark_params": { "num_prompts": 25, "random_range_ratio": 0.5 },
        "timeouts": { "client_s": 1500 },
        "sweeps": { "ISL=1024,OSL=1024,TP=8,PP=1,CONC=64": {} },
        "runs": [ "ISL=1024,OSL=1024,TP=8,PP=1,CONC=64" ],
        "accuracy": {
            "lm_eval": {
                "tasks": [
                    { "id": "lm_eval_hellaswag", "tasks": "hellaswag", "num_fewshot": 0, "limit": 100 },
                    { "id": "lm_eval_gsm8k", "tasks": "gsm8k", "num_fewshot": 5, "limit": 100 }
                ]
            }
        },
        "sglang": { "model_num_params": 70000000000, "peak_gpu_tflops": 2615 }
    }

.. _sglang-server-params:

``server_params``
=================

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Parameter
     - Example
     - Description
   * - ``model``
     - ``meta-llama/Llama-3.1-70B-Instruct``
     - HuggingFace ID or container path (for example ``/root/models/DeepSeek-R1-0528``).
   * - ``tp``, ``pp``
     - ``8``, ``1`` or ``2``
     - TP size across the whole server (``16`` on two 8-GPU nodes); PP across nodes for distributed runs.
   * - ``nnodes``
     - ``1``, ``2``, ``4``, …
     - How many hosts to take from ``cluster.json``, in ``node_dict`` order. Single-node configs use ``1``. Distributed configs need at least ``2``. Disaggregated configs need an even count of at least ``2``.
   * - ``port``
     - ``8000`` or ``8010``
     - Client HTTP port. On disaggregated runs this is the proxy port. Prefill and decode stay on ``30001`` and ``30002``, and their coordinators on ``40001`` and ``40002``.
   * - ``master_port``
     - ``40001``
     - Distributed init port on rank 0.
   * - ``dp``, ``ep``
     - ``16``, ``true``
     - Wide expert parallelism, distributed only. See :ref:`sglang-wide-ep-config`.
   * - ``max_model_length``
     - ``205000``
     - Server context length (``--context-length``). On its own it does not turn long context on. Disaggregated long-context runs default to ``131072``. For long-context single or distributed runs, set it with ``chunked_prefill_size`` (and optionally ``max_prefill_tokens``) in ``engine_args``.
   * - ``engine_args``
     - ``{"attention_backend": "aiter"}``
     - Other ``sglang.launch_server`` options in snake case, flattened as in vLLM (see :ref:`vllm-backends`). ``false`` is rejected. Shipped templates set ``attention_backend``, ``mem_fraction_static`` and ``log_level`` here.

.. _sglang-per-model-knobs:

Per-model launch settings
-------------------------

Per-model settings go in the same blocks as for vLLM (see :ref:`vllm-per-model-knobs`). SGLang differs here:

- ``benchmark_params.client_args`` is not run yet and fails at load.
- Client options for one cell: ``num_prompts`` and ``random_range_ratio`` in ``sweeps.<cell>``. SGLang ignores any other key in a cell.
- Older configs put launch flags in ``server_params.add_flags``, for example ``"--attention-backend aiter"``.
  CVS reads them as ``engine_args`` when it loads the config and does not rewrite your file, so new configs should set ``engine_args`` directly.

Single-node only (``sglang_single``)
------------------------------------

The suite uses the first host in ``cluster.json`` and ignores the rest. ``server_params.nnodes`` must be ``1``.

Unified multi-node (``sglang_distributed``)
-------------------------------------------

The suite takes the first ``nnodes`` hosts from ``cluster.json``. Rank 0 is the dist-init master and the benchmark node. If ``nnodes`` is larger than the cluster, the suite fails at load time.

.. list-table::
   :widths: 3 5
   :header-rows: 1

   * - Parameter
     - Description
   * - ``NCCL_IB_HCA``, ``NCCL_IB_GID_INDEX``
     - RDMA device names as ``ibv_devinfo -l`` lists them, present on every node, and the GID table row every selected NIC uses; on RoCE, the ``RoCE v2`` row (``container.env``).
   * - ``NCCL_SOCKET_IFNAME``, ``GLOO_SOCKET_IFNAME``
     - The network interface NCCL bootstraps over and PyTorch's Gloo process group uses; the other nodes must reach its address. ``GLOO_TCP_IFNAME`` is exported from ``GLOO_SOCKET_IFNAME``.
   * - ``SGLANG_HACK_FLASHMLA_BACKEND``
     - Set to ``triton`` in the DeepSeek-V4-Flash templates (``container.env``). CVS passes it to the container unchanged.
   * - ``HSA_FORCE_FINE_GRAIN_PCIE``
     - Exported into every server, proxy, and benchmark script. Blank or omitted values become ``1``.

.. _sglang-wide-ep-config:

Wide expert parallelism (``server_params.ep``)
----------------------------------------------

Set ``server_params.ep`` to ``true`` and ``server_params.dp`` equal to ``server_params.tp`` in a
``sglang_distributed`` config to launch the server with ``--ep-size`` and attention data parallelism.
Newer SGLang images take ``--attn-dp-size``; older images take ``--dp-size`` with
``--enable-dp-attention``. CVS reads the image's ``sglang.launch_server --help`` and uses the form
it accepts. Without ``ep``, ``dp`` must stay ``1``.

The shipped wide-EP templates serve ``deepseek-ai/DeepSeek-V4-Flash-Base``. ``deepseek-ai/DeepSeek-V4.1-Flash``
is not shipped as a wide-EP template: its vision-enabled architecture rejects the MoRI all-to-all
backend in the SGLang images CVS has been tested against.

.. list-table::
   :widths: 3 5
   :header-rows: 1

   * - Parameter
     - Description
   * - ``engine_args.moe_a2a_backend``
     - The all-to-all backend, for example ``mori``.
   * - ``engine_args.deepep_mode``
     - ``normal``, ``low_latency`` or ``auto``. Unset, CVS uses ``normal``.

``engine_args`` must not set the flags CVS derives (``model_path``, ``tp_size``, ``pp_size``,
``ep_size``, ``dp_size``, ``attn_dp_size``, ``enable_dp_attention`` and ``dist_init_addr``). Also required: ``pp`` of ``1`` and ``tp`` divisible by ``nnodes``.

``test_wide_ep_preflight`` runs before the server launch and fails the run when a node has fewer
than ``tp / nnodes`` GPUs, when ``import mori`` fails in the container (checked only when
``moe_a2a_backend`` is ``mori``), or when ``config.json`` is missing under an absolute model path.

Disaggregated prefill-decode (``sglang_disagg_distributed``)
------------------------------------------------------------

Uses the multi-node network env fields above. The suite assigns roles from the first ``nnodes`` hosts:

1. Rank 0 is the prefill coordinator, the proxy router, and the benchmark node.
2. Rank 1 is the decode coordinator.
3. The remaining hosts split in half: the first half joins prefill, the second half joins decode.

``nnodes`` must be even and at least 2, and the cluster must contain at least that many hosts.

.. list-table::
   :widths: 3 5
   :header-rows: 1

   * - Parameter
     - Description
   * - ``server_params.kv_transfer_backend``
     - Required. The library that moves the KV cache from prefill to decode: ``mooncake``, ``mori`` or ``nixl``. CVS passes it as ``--disaggregation-transfer-backend``, so ``engine_args`` cannot set that flag. The ``mi3xx`` templates set ``mori`` and the ``mi35x`` templates ``mooncake``.
   * - ``server_params.prefill_engine_args``
     - Flags for the prefill servers only, in the same form as ``engine_args``. SGLang takes ``chunked_prefill_size`` and ``max_prefill_tokens`` here, each a positive integer; any other flag fails at load as not implemented. Either one, or a NIAH entry, turns on long-context mode, which then needs ``chunked_prefill_size``.
   * - ``server_params.decode_engine_args``
     - Flags for the decode servers only. SGLang does not run any yet, so any flag here fails at load as not implemented.
   * - ``MC_GID_INDEX``, ``MC_DISABLE_HIP``
     - Mooncake Transfer Engine settings on MI35x disaggregated templates (``container.env``). ``MC_GID_INDEX`` is the RoCEv2 GID index shared by the configured HCAs. ``MC_DISABLE_HIP=1`` keeps cross-node KV transfer on RDMA.

.. _sglang-thresholds:

Thresholds
==========

Threshold keys use the form ``ISL=<n>,OSL=<n>,TP=<n>,PP=<n>,CONC=<n>``. Each cell maps a metric
name to a ``min``, ``max`` or ``info`` spec with a ``value``, as in :ref:`vllm-thresholds`:

.. code:: json

    {
      "ISL=1024,OSL=1024,TP=8,PP=1,CONC=64": {
        "output_throughput": {"kind": "min", "value": 900},
        "mean_ttft_ms": {"kind": "max", "value": 60000},
        "success_rate": {"kind": "min", "value": 0.99},
        "mfu": {"kind": "min", "value": 0.02}
      },
      "accuracy": {
        "lm_eval": {
          "lm_eval_gsm8k": {"gsm8k.exact_match__flexible-extract": {"kind": "min", "value": 0.95}}
        }
      }
    }

With a threshold file, every selected run needs a cell with its exact key, whether or not
``enforce_thresholds`` is true. A spec in a selected run's cell for a metric SGLang does not report in
that mode, ``info`` included, fails at load. lm-eval and NIAH specs take kind ``min``. An lm-eval
score passes when it is within 5% of the spec's value, above or below. See :ref:`sglang-metrics` for
the metric names each mode reports.

A cell that sets at least one spec also gets an ``info`` spec for each metric the shipped vLLM
threshold files gate that SGLang reports in that mode and the cell leaves out. P90, P95 and P99
E2E latency are left out, because ``sglang.bench_serving`` before v0.5.14 does not print all
three. An empty cell gets no ``info`` specs, so with ``enforce_thresholds`` true it fails. An
``info`` spec never gates its value, but a metric the client does not print fails its row, as it
does for ``min`` and ``max`` specs. With ``enforce_thresholds`` true, a metric with no value fails
its row too, such as ``success_rate`` when a run completes no requests.

.. _sglang-accuracy:

Accuracy tests
==============

``accuracy.lm_eval.tasks`` (``lm_eval_hellaswag``, ``lm_eval_gsm8k``)
  Accuracy tasks using lm-eval. Each task's threshold lives in the threshold file under
  ``accuracy.lm_eval.<id>``, with metric names of the form ``<task>.<metric>__<filter>``.
  Accuracy thresholds take ``kind: "min"`` and are scored as a strict floor without a tolerance
  band (``tolerance_frac`` is ignored for ``min``: scores above ``value`` pass and scores below
  ``value`` fail). Accuracy thresholds are always enforced when configured.

``accuracy.custom_eval`` (disaggregated only)
  Needle-in-a-haystack entries, each ``{"type": "niah", "id": ..., "isl": ...}`` with optional ``osl``
  (default ``32``), ``num_prompts`` (default ``8``), ``seed`` and ``enable_thinking``. The ``id`` names
  the entry's bar in the threshold file. ``test_run_long_context_accuracy``
  runs one cell per entry, gated by ``accuracy.custom_eval.<id>.pass_rate`` in the threshold file.
  The single and distributed suites refuse ``custom_eval`` entries in the config, but load the
  threshold file's ``custom_eval`` section, so one threshold file serves all three suites. The
  shipped threshold files hold a bar for ``niah_isl131072_osl1024``.

  A non-empty ``custom_eval`` turns NIAH on, so the shipped disaggregated configs keep these two
  blocks as ``accuracy._custom_eval_example`` and ``server_params._long_context_example``, and NIAH
  stays off. To run it, copy both into place. The probe sends 131072 input tokens, so the server needs
  the longer context length:

  .. code:: json

      {
          "server_params": {
              "max_model_length": 163840,
              "prefill_engine_args": { "chunked_prefill_size": 8192, "max_prefill_tokens": 8192 }
          },
          "accuracy": {
              "custom_eval": [
                  {
                      "type": "niah",
                      "id": "niah_isl131072_osl1024",
                      "isl": 131072,
                      "osl": 1024,
                      "num_prompts": 6,
                      "seed": 42,
                      "enable_thinking": false
                  }
              ]
          }
      }

  The entry's bar lives in the threshold file:

  .. code:: json

      { "accuracy": { "custom_eval": { "niah_isl131072_osl1024": { "pass_rate": { "kind": "min", "value": 0.8 } } } } }

.. _sglang-volume-mounts:

Volume mounts
=============

**Single-node** configs mount only user home and model storage.

**MI30x distributed and disaggregated** configs add Thor/Broadcom RDMA mounts:

.. code:: json

    {
        "volumes": [
            "/dev/infiniband:/dev/infiniband",
            "/usr/local/lib/libbnxt_re-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so:ro",
            "/usr/lib/x86_64-linux-gnu/libibverbs.so.1:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro",
            "/lib/libibverbs.d:/lib/libibverbs.d"
        ]
    }

**MI35x distributed and disaggregated** configs mount the Ionic RDMA libraries instead:

.. code:: json

    {
        "volumes": [
            "/dev/infiniband:/dev/infiniband",
            "/usr/lib/x86_64-linux-gnu/libionic.so.1:/usr/lib/x86_64-linux-gnu/libionic.so.1:ro",
            "/usr/lib/x86_64-linux-gnu/libionic.so:/usr/lib/x86_64-linux-gnu/libionic.so:ro",
            "/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro",
            "/etc/libibverbs.d/ionic.driver:/etc/libibverbs.d/ionic.driver:ro"
        ]
    }

Those host paths must exist on every participating node. Change the mount source if the library
lives somewhere else. Shipped files with a models mount to fill show sample entries in
``_volumes_example``.

Disaggregated architecture overview
====================================

SGLang disaggregated prefill-decode separates inference into:

1. **Prefill nodes** — process prompts and build KV cache.
2. **Decode nodes** — autoregressive token generation from cached KV states.
3. **Proxy router** — routes requests between prefill and decode clusters.

Use ``sglang_disagg_distributed`` with a ``*_disaggregated.json`` template. Unified
multi-node serving (no PD split) uses ``sglang_distributed``. The node split follows
``cluster.json`` order and ``server_params.nnodes``, as described above.

.. _sglang-metrics:

Performance metrics
===================

The results table and threshold files use the shared inference metric names:

- **Output throughput** (``output_throughput``) — output tokens per second.
- **TTFT** (``mean_ttft_ms``) — mean time to first token.
- **TPOT** (``mean_tpot_ms``) — mean time per output token.
- **E2E latency** (``mean_e2el_ms``) — end-to-end request latency.
- **Success rate** (``success_rate``) — fraction of successful requests.
- **MFU** (``mfu``) — model FLOPs utilization derived from ``sglang.model_num_params`` and
  ``sglang.peak_gpu_tflops``.

A threshold cell can gate any metric SGLang reports in its mode. A spec for any other metric fails
at load.

- **Every mode:** ``output_throughput``, ``request_throughput``, ``mean_ttft_ms``,
  ``median_ttft_ms``, ``p99_ttft_ms``, ``mean_tpot_ms``, ``median_tpot_ms``, ``p99_tpot_ms``,
  ``mean_e2el_ms``, ``median_e2el_ms``, ``p99_e2el_ms``, ``success_rate``, ``mfu`` and
  ``benchmark_duration``, plus the counts ``successful_requests``, ``total_requests``,
  ``total_input_tokens`` and ``total_generated_tokens``.
- **Disaggregated only:** ``mean_itl_ms``, ``median_itl_ms``, ``p99_itl_ms``, ``p90_e2el_ms``,
  ``p95_e2el_ms`` and ``output_throughput_per_gpu``.

Troubleshooting
===============

**Container launch**
  Verify ``container.image`` on all nodes, ``devices`` GPU paths, and ``shm_size``. Single-node
  runs need only ``/dev/dri`` and ``/dev/kfd``. Put ROCm/SGLang knobs in ``container.env``
  (``SGLANG_USE_AITER``, ``GPU_ARCHS``, ``HSA_FORCE_FINE_GRAIN_PCIE``, ...).
  ``test_launch_container`` deletes and recreates ``paths.log_dir``, so earlier logs there are lost.
  If ``paths.log_dir`` is owned by root and passwordless sudo is unavailable, the cleanup
  ``rm`` fails.

**Multi-node networking**
  Match ``NCCL_IB_HCA`` to the fabric. MI30x templates expect Broadcom ``bnxt`` mounts and
  ``rdma*`` devices. MI35x templates expect Ionic library mounts and ``ionic_*`` devices.
  Confirm the mounted ``.so`` files exist on the host before the container starts.

**Host selection**
  Put hosts in ``cluster.json`` in rank order. The config does not choose nodes.
  ``sglang_single`` uses the first host. ``sglang_distributed`` uses the first ``nnodes``
  hosts. ``sglang_disagg_distributed`` needs an even ``nnodes`` and splits that prefix
  into equal prefill and decode groups.

**Sweep collection**
  Each run in ``runs`` must be declared in ``sweeps`` and, with a threshold file, have a
  threshold cell with the same key.

**Model access**
  Set ``paths.hf_token_file`` for HuggingFace models or mount local weights under ``/root/models`` using
  ``volumes``.


.. |cvs-input-config-file-inference-sglang| replace:: ``cvs/input/config_file/inference/sglang/``
.. _cvs-input-config-file-inference-sglang: https://github.com/ROCm/cvs/tree/release/cvs-0.4.0/cvs/input/config_file/inference/sglang/

.. |cvs-tests-inference-sglang-single-py| replace:: ``cvs/tests/inference/sglang/sglang_single.py``
.. _cvs-tests-inference-sglang-single-py: https://github.com/ROCm/cvs/blob/release/cvs-0.4.0/cvs/tests/inference/sglang/sglang_single.py

.. |cvs-tests-inference-sglang-distributed-py| replace:: ``cvs/tests/inference/sglang/sglang_distributed.py``
.. _cvs-tests-inference-sglang-distributed-py: https://github.com/ROCm/cvs/blob/release/cvs-0.4.0/cvs/tests/inference/sglang/sglang_distributed.py

.. |cvs-tests-inference-sglang-disagg-distributed-py| replace:: ``cvs/tests/inference/sglang/sglang_disagg_distributed.py``
.. _cvs-tests-inference-sglang-disagg-distributed-py: https://github.com/ROCm/cvs/blob/release/cvs-0.4.0/cvs/tests/inference/sglang/sglang_disagg_distributed.py
