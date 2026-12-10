.. meta::
  :description: Run vLLM LLM inference tests with CVS on AMD Instinct GPUs, covering single-node and multinode distributed serving with ROCm and InfiniBand.
  :keywords: CVS, vLLM, inference, benchmark, AMD Instinct, ROCm, AMD, GPU, LLM, multinode, InfiniBand, RDMA

****************************************************************
Run vLLM LLM inference tests with Cluster Validation Suite (CVS)
****************************************************************

The vLLM suites measure LLM serving throughput, latency, and accuracy on AMD Instinct GPUs. ``vllm_single`` runs on the first cluster host and ignores additional hosts. ``vllm_distributed`` uses every host in the cluster file. One host does not raise an error: the run becomes a single-node serve, and the multi-host flags are left off. ``vllm_disagg_distributed`` splits the hosts into a prefill group and a decode group (see :ref:`vllm-disaggregated`). Packaged distributed recipes are laid out for two hosts (tensor parallel 8, pipeline parallel 2). Their threshold numbers are zeros, not measured pass/fail limits.

For a mapping-style ``node_dict``, "first cluster host" is the first JSON key
in insertion order. ``vllm_single`` rewrites ``head_node_dict.mgmt_ip`` to that
host, so put the intended single-node target first in ``node_dict``.

This page walks through a first run of the packaged Llama 3.3 70B FP8 files. For the full schema, every metric, and the threshold grammar, see :doc:`/reference/configuration-files/inference/vllm`.

Prerequisites
=============

In addition to the :ref:`common inference prerequisites <inference-common-prerequisites>`:

- The container image must provide ``vllm`` on ``PATH``. The suite runs
  ``vllm serve`` and ``vllm bench serve`` inside the container.
- Stage the model weights on the host before the run. The suite does not download models.

For a multinode run, also identify:

- The head-node address reachable from every worker. CVS takes this from the cluster head.
- The HCA names on every node (``ibv_devinfo -l`` inside the image, or ``/sys/class/infiniband``).
- The Linux netdev for ``NCCL_SOCKET_IFNAME``, and the frontend interfaces for ``GLOO_SOCKET_IFNAME`` and ``TP_SOCKET_IFNAME``.
  Find netdevs with ``ip -br addr`` on a node.

.. _vllm-set-up-config:

Run vLLM tests
==============

Copy a config template, fill in your cluster details and model paths, then
run the suite. CVS produces a pytest HTML report with per-cell metric rows
and threshold verdicts.

Copy a configuration file
--------------------------

List the shipped vLLM configs to find the template for your GPU and topology:

.. code:: bash

  cvs config list inference/vllm

Copy the Llama 3.3 70B FP8 pair that matches your topology. ``threshold_json``
is a filename relative to the config, so put the threshold file in the same
directory if you want to edit it. If that sibling is missing, CVS warns and
uses the packaged copy.

.. code:: bash

  # Single node
  cvs config copy inference/vllm/mi3xx_vllm_llama33-70b_fp8_single.json \
    --output /tmp/cvs/mi3xx_vllm_llama33-70b_fp8_single.json
  cvs config copy inference/vllm/mi325x_vllm_llama33-70b_fp8_single_threshold.json \
    --output /tmp/cvs/mi325x_vllm_llama33-70b_fp8_single_threshold.json

  # Two-host layout
  cvs config copy inference/vllm/mi3xx_vllm_llama33-70b_fp8_distributed.json \
    --output /tmp/cvs/mi3xx_vllm_llama33-70b_fp8_distributed.json
  cvs config copy inference/vllm/mi325x_vllm_llama33-70b_fp8_distributed_threshold.json \
    --output /tmp/cvs/mi325x_vllm_llama33-70b_fp8_distributed_threshold.json

  # Disaggregated prefill and decode (DeepSeek-R1-0528)
  cvs config copy inference/vllm/mi3xx_vllm_deepseek-r1-0528_fp8_disaggregated.json \
    --output /tmp/cvs/mi3xx_vllm_deepseek-r1-0528_fp8_disaggregated.json
  cvs config copy inference/vllm/mi325x_vllm_deepseek-r1-0528_fp8_disaggregated_threshold.json \
    --output /tmp/cvs/mi325x_vllm_deepseek-r1-0528_fp8_disaggregated_threshold.json

Copy a cluster file. Use the container template, since the vLLM suite always
runs inside a container:

.. code:: bash

  cvs config copy cluster_container.json --output /tmp/cvs/cluster.json

Fill in the placeholders
-------------------------

Replace every ``<changeme>`` before the run. ``{user-id}`` is not a
``<changeme>``: it is replaced with the login name of the ``cvs run`` process
unless the cluster file sets ``username``.

In the **cluster file**, set your SSH user, private key path, and node
addresses. Unresolved ``<changeme>`` strings in the cluster file stop
startup. A ``<changeme>`` left in the workload file fails when it loads,
before any container starts, and the error names every such field.
See :doc:`/how-to/run-with-containers` for the cluster-file walkthrough.

In the **Llama single-node file**, replace these placeholders:

.. list-table::
   :header-rows: 1
   :widths: 4 6

   * - Placeholder
     - What to put there
   * - ``container.image``
     - Full image reference that provides ``vllm``. The file ships
       ``<changeme>``, not a tag.
   * - ``server_params.model``
     - Model path inside the container. With the packaged mount, this is a
       path under ``/models``.
   * - First ``<changeme>`` in ``container.runtime.args.volumes``
     - Host directory that holds the weights, mounted read-only at
       ``/models``, as in ``/data/models:/models:ro`` from
       ``_volumes_example``.
   * - Second ``<changeme>`` in ``container.runtime.args.volumes``
     - The versioned Ionic soname from ``readlink -f
       /usr/lib/x86_64-linux-gnu/libionic.so.1`` on the nodes, mounted at the
       same path, as ``_volumes_example`` shows. Delete the Ionic volume lines if the nodes have no Ionic
       stack. Delete the ``libbnxt_re-rdmav34.so`` line if they have no
       Broadcom Thor2 library. ``docker run`` fails when a listed host path
       is missing.

Leave these paths as shipped unless you are changing the layout:

.. list-table::
   :header-rows: 1
   :widths: 3 7

   * - Key
     - Packaged meaning
   * - ``paths.shared_fs``
     - ``/home/{user-id}`` on the nodes. Not a ``<changeme>``.
   * - ``paths.models_dir``
     - ``/models``, the in-container Hugging Face cache. CVS exports it as
       ``HF_HUB_CACHE`` and checks that the directory contains bytes. This
       is not the host weight path.
   * - ``paths.hf_token_file``
     - ``/home/{user-id}/.hf_token`` after substitution. CVS does not read
       this file on the machine running ``cvs run``. Each node reads it
       inside the container when the server env script is sourced. The home
       volume makes the host file visible at the same path. A missing or
       empty file continues the run with an empty token.
   * - ``paths.log_dir``
     - ``/home/{user-id}/LOGS``. The same home volume bind-mounts it into
       the container. ``lifetime`` is ``per_run``, so teardown runs
       ``docker rm -f`` and deletes the container writable layer. Files
       under this host path remain.

The single-node file also runs one lm-eval task (``gsm8k_flex``) after the
sweep. Remove the ``accuracy`` block to skip accuracy evaluation on the first
run.

For the **distributed** file, replace the same image, model, models mount,
and NIC lines, and also replace:

- ``container.env.NCCL_SOCKET_IFNAME``, ``GLOO_SOCKET_IFNAME``,
  ``TP_SOCKET_IFNAME``, and ``NCCL_IB_GID_INDEX`` (each is ``<changeme>``).
- ``container.env.NCCL_IB_HCA`` if the nodes do not expose ``rdma0``
  through ``rdma7``. This value is not a ``<changeme>``; a wrong name fails
  HCA preflight.

The **disaggregated** file has the same placeholders as the distributed file.

.. _vllm-thresholds-first-run:

Threshold file
~~~~~~~~~~~~~~

Both Llama threshold files set every ``value`` to ``0`` — an uncalibrated
placeholder, including ``max`` limits. The paired configs set
``enforce_thresholds`` to ``false``, so those zeros are not applied.

The single-node sibling has two cells
(``ISL=1024,OSL=1024,TP=8,PP=1,CONC=16`` and
``ISL=1024,OSL=1024,TP=8,PP=1,CONC=32``). The distributed sibling has one
cell (``ISL=1024,OSL=1024,TP=8,PP=2,CONC=16``). Each cell lists the same
32 metrics. Copy the sibling beside the config before editing it. Replace
the zeros with measured limits before setting ``enforce_thresholds`` to
``true``.

.. _vllm-run-tests:

Run the suite
--------------

.. code:: bash

  cvs run vllm_single \
    --cluster_file /tmp/cvs/cluster.json \
    --config_file /tmp/cvs/mi3xx_vllm_llama33-70b_fp8_single.json

Use ``vllm_distributed`` to run one service across the cluster file:

.. code:: bash

  cvs run vllm_distributed \
    --cluster_file /tmp/cvs/cluster.json \
    --config_file /tmp/cvs/mi3xx_vllm_llama33-70b_fp8_distributed.json

Use ``vllm_disagg_distributed`` to serve prefill and decode on separate hosts (see
:ref:`vllm-disaggregated`):

.. code:: bash

  cvs run vllm_disagg_distributed \
    --cluster_file /tmp/cvs/cluster.json \
    --config_file /tmp/cvs/mi3xx_vllm_deepseek-r1-0528_fp8_disaggregated.json

.. note::

  ``cvs run`` writes the pytest HTML report described in
  :ref:`pytest-html-report-and-bundle`. Any flag CVS does not recognize is
  passed straight through to pytest, so options such as ``-vvv`` and
  ``--capture=tee-sys`` work as usual.

Run on managed compute
~~~~~~~~~~~~~~~~~~~~~~

Follow :doc:`/how-to/run-on-managed-compute` to run vLLM as a Slurm or
SPUR job step.

Read the results
-----------------

Open the HTML report. Each lifecycle stage and benchmark cell is its own
row. The row names correspond to the test functions:

.. list-table::
   :header-rows: 1
   :widths: 4 6

   * - Row
     - What it covers
   * - ``test_launch_container``
     - Start the container.
   * - ``test_support_matrix_gate``
     - Stop the run when the model is unsupported on the detected GPU
       architecture or ROCm version.
   * - ``test_setup_sshd``
     - Always skipped. vLLM uses the host network and does not need an
       inter-container sshd.
   * - ``test_wide_ep_mori``, ``test_disagg_mori``
     - ``test_wide_ep_mori`` is in ``vllm_distributed`` only and ``test_disagg_mori``
       in ``vllm_disagg_distributed`` only. Check that every node's container can
       import ``mori``. Skipped unless wide-EP uses a MoRI all-to-all backend or
       ``vllm_disagg_distributed`` sets ``server_params.kv_transfer_backend`` to ``mori``. See
       :ref:`vllm-wide-ep-run`.
   * - ``test_discover_topology``
     - HCA preflight on two or more hosts. With wide-EP on, also checks the GPU
       count on every node, on one host too. ``vllm_disagg_distributed`` always
       checks the GPU count of each role's hosts.
   * - ``test_model_fetch``
     - Verify that ``paths.models_dir`` (``/models`` in the packaged file)
       contains bytes inside the container.
   * - ``test_launch_prefill_servers``, ``test_launch_decode_servers``
     - ``vllm_disagg_distributed`` only. Launch the prefill and decode instances
       for the first benchmark cell.
   * - ``test_poll_for_server_ready``
     - ``vllm_disagg_distributed`` only. Wait until both instances answer.
   * - ``test_launch_proxy_router``
     - ``vllm_disagg_distributed`` only. Start the proxy on the first prefill host.
   * - ``test_openai_compatible_smoke``
     - Short-lived server; the OpenAI-compatible API must respond. In
       ``vllm_disagg_distributed``, the API must respond through the live proxy.
   * - ``test_vllm_inference[<cell>]``
     - One benchmark cell. ``<cell>`` is the canonical key, for example
       ``ISL=1024,OSL=1024,TP=8,PP=1,CONC=16``.
   * - ``test_accuracy_eval[<task id>]``
     - One lm-eval task, if ``accuracy`` is configured.
   * - ``test_print_results_table``
     - Console summary.
   * - ``test_teardown``
     - Stop the container.

Expand a benchmark row to see the metric table. With ``enforce_thresholds``
false, every recorded metric's status is set to ``pass`` and the HTML
Result column shows **Passed**. No threshold subtest is emitted. The Note
column shows one of:

- ``metric produced without a configured threshold`` — the cell has no spec
  for that metric.
- ``threshold enforcement disabled; no threshold asserted`` — a spec exists
  and the actual value is finite.
- ``<metric>: unavailable or non-finite actual recorded; no threshold
  asserted`` — a spec exists but the actual value is missing or not finite.

A configured gate appears as ``reference: min 0`` or ``reference: max 0``,
not as a failure. With enforcement on, each configured spec becomes one
subtest, and a missed threshold fails that cell's row without skipping
later cells.

The console summary columns are: Model, GPU, ISL, OSL, Policy, Conc, Host,
Req/s, Total tok/s, Mean TTFT (ms), P95 TTFT (ms), Mean TPOT (ms), P95
TPOT (ms), P99 ITL (ms), and Goodput (req/s). The GPU column is blank. The
Policy column is the full cell key.

Per-cell logs land under ``paths.log_dir``. For the packaged file that is
``/home/<you>/LOGS`` on the host, which is why they persist after
``docker rm -f``::

  <log_dir>/vllm/out-node<rank>/isl<isl>_osl<osl>_conc<conc>/
    vllm_serve_server.log
    client.log
    results

.. important::

  When a run fails, read ``vllm_serve_server.log`` on the node, not just
  the CVS client log. GPU exceptions, weight-loading failures, and
  out-of-memory kills appear only in the server log.

Packaged time budget
~~~~~~~~~~~~~~~~~~~~

These sleeps are in addition to model load and the benchmark itself. The
server path always waits 30 seconds for the log to appear
(``_precheck_wait``), then the warmup, then one sleep after every
unreadiness poll including the last one.

.. list-table::
   :header-rows: 1
   :widths: 3 4 5

   * - File
     - Server sleeps before timeout
     - Client sleeps before timeout
   * - Llama single
     - 30 s + ``timeouts.server_ready_s`` 3930 (330 s, then 60 polls of
       60 s) = 3960 s
     - ``timeouts.client_s`` 5520 (120 s, then 90 polls of 60 s)
   * - Llama distributed
     - 30 s + ``server_ready_s`` 3630 (30 s, then 360 polls of 10 s) = 3660 s
     - ``client_s`` 5410 (10 s, then 540 polls of 10 s)

Timeout errors:

- ``vllm server did not become ready before timeout``
- ``client did not complete before poll cap``

A cell also stops when failed requests exceed 1% of completed plus failed
requests. The error starts with ``client failed:`` and includes
``Failed requests: <n>/<total> (<percent>)``. At or below 1%, the cell
continues and logs a warning.

.. _vllm-disaggregated:

Disaggregated prefill and decode
================================

``vllm_disagg_distributed`` serves prefill and decode on separate hosts. The first half
of the cluster hosts runs one prefill instance and the second half runs one decode
instance, so the host count must be even. ``server_params.prefill_nnodes`` is refused for
vLLM. Each instance is configured like a ``vllm_distributed``
service, so a role with more than one host needs ``server_params.pp`` greater than 1
(or data parallelism) and ``container.env.NCCL_SOCKET_IFNAME``, as in
:ref:`vllm-multinode-requirements`.

A proxy on the first prefill host listens on ``server_params.port``. It runs each
request on the prefill instance and sends it on to the decode instance together with
the KV-cache transfer parameters the prefill instance returned. The benchmark client and
the accuracy tasks talk to the proxy. The instances move the KV cache with the connector
that ``server_params.kv_transfer_backend`` names: ``nixl`` for ``NixlConnector`` (the
shipped default, which needs the ROCm NIXL package with UCX in the container image),
``mori`` for ``MoRIIOConnector`` (which needs ``amd_mori`` in the image), or ``mooncake``
for ``MooncakeConnector``, which needs an image that ships ``mooncake-transfer-engine``.

Copy and edit the DeepSeek-R1-0528 pair as described in :ref:`vllm-set-up-config`, and
start it with the command in :ref:`vllm-run-tests`.

``server_params.engine_args`` applies to both instances and must not set
``kv_transfer_config``; CVS writes it for each role from ``server_params.kv_transfer_backend``.
The disaggregated keys sit in ``server_params`` beside the shared fields.
``server_params.prefill_port`` and ``decode_port`` give each role its own port,
``prefill_engine_args`` and ``decode_engine_args`` add role-specific options, for example
a larger ``max_num_seqs`` on decode. Field meanings are in
:doc:`/reference/configuration-files/inference/vllm`. The shipped file is
a starting point; tune its engine arguments for your image and fabric. The threshold
file holds zeros, like the other shipped vLLM files.

The report has the same rows as ``vllm_distributed``. Server logs are under
``<log_dir>/vllm/prefill`` and ``<log_dir>/vllm/decode``, and the proxy log is under
``<log_dir>/vllm/proxy``. Throughput per GPU divides by the GPUs of both instances.

.. _vllm-multinode-requirements:

Going multinode
===============

``vllm_distributed`` with one host calls ``resolve_vllm_topology`` and gets an effective ``single`` topology. That path does not raise. ``vllm serve`` is the single-node command: no ``--node-rank``, ``--master-addr``, ``--master-port``, ``--nnodes``, or ``--distributed-executor-backend``. ``--pipeline-parallel-size`` is added only when ``server_params.pp`` is greater than 1. Ray is not started.

Two or more hosts on the default ``mp`` backend require ``server_params.pp`` greater than 1, unless wide-EP is on (see :ref:`vllm-wide-ep-run`). The exact error is:

.. code:: text

  vllm_distributed requires server_params.pp>1 unless vllm.distributed_executor_backend=ray

Set ``vllm.distributed_executor_backend`` to the lowercase string ``"ray"`` to take the Ray path, or raise ``server_params.pp``. Other strings are rejected when the config loads.

Multi-host runs also require a socket interface. The exact error is:

.. code:: text

  vllm_distributed requires container.env.NCCL_SOCKET_IFNAME on multi-host clusters

A legacy top-level ``ib_netdev`` also satisfies that check. Set ``GLOO_SOCKET_IFNAME`` and ``TP_SOCKET_IFNAME`` as well: if you set any one of the three, the config load requires all three.

HCA preflight
-------------

``test_discover_topology`` checks HCAs only when the effective host list has two or more hosts. With wide-EP on, it also runs on one host and checks GPUs: each node must have ``tp`` divided by the host count, and a short node fails before launch.

On a multi-host run it checks:

- Each node has a non-empty HCA list, from ``ibv_devinfo -l``, or from ``/sys/class/infiniband`` when that command is missing or empty.
- The discovered name lists match across nodes.
- Every name in ``container.env.NCCL_IB_HCA`` (or a legacy ``ib_hca_devices`` list) is present on every node. A miss fails with ``ib_discovery preflight: requested HCA devices <missing> not found on <host>. Available: <devs>``.

It does not check that the socket-interface names exist, that ``NCCL_IB_GID_INDEX`` is valid, or that the links are up. When ``NCCL_IB_HCA`` is set, preflight does not rewrite it; the container environment keeps the value you wrote.

Using the default backend (mp)
------------------------------

If you set nothing else, the suite uses ``mp``. Two or more hosts require pipeline parallelism:

.. code:: json

    {
      "container": {
        "env": {
          "NCCL_IB_HCA": "rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7",
          "NCCL_SOCKET_IFNAME": "eno0",
          "GLOO_SOCKET_IFNAME": "eno0",
          "TP_SOCKET_IFNAME": "eno0",
          "NCCL_IB_GID_INDEX": "3"
        }
      },
      "server_params": {
        "tp": 8,
        "pp": 2
      },
      "vllm": {
        "distributed_executor_backend": "mp"
      }
    }

CVS launches ``vllm serve`` on every node with the correct rank, adding ``--headless`` to every rank above 0. The client base URL is always ``http://0.0.0.0`` plus ``server_params.port`` (8888 in the packaged file). You cannot set ``base_url`` in the config; it is a reserved benchmark key.

Using ray
---------

Ray is opt-in. Set ``vllm.distributed_executor_backend`` to ``"ray"``:

.. code:: json

    {
      "server_params": {
        "tp": 8,
        "pp": 1
      },
      "vllm": {
        "distributed_executor_backend": "ray"
      }
    }

CVS then bootstraps a Ray cluster before serving: ``ray start --head --port=<master_port>`` on rank 0, ``ray start --address=<head>:<master_port>`` on each worker, and ``ray stop`` at teardown. Only the head node runs ``vllm serve``, so worker nodes produce no server log. ``--pipeline-parallel-size`` is added only when ``server_params.pp`` is greater than 1.

.. note::

  Ray is not required for multinode. ``mp`` is the default and works across nodes when ``server_params.pp`` is greater than 1. Ray removes that requirement, so ``server_params.pp`` 1 is valid. Use ray for pure tensor-parallel serving across nodes.

  Only the exact lowercase string ``"ray"`` selects it.

.. _vllm-wide-ep-run:

Using wide expert parallelism (wide-EP)
---------------------------------------

Wide-EP serves a mixture-of-experts model across several data-parallel ranks.
This is the layout of the packaged two-host config, with ``server_params``
set as below:

.. code:: json

    {
      "server_params": {
        "tp": 16,
        "pp": 1,
        "dp": 16,
        "ep": true
      },
      "vllm": {
        "distributed_executor_backend": "mp"
      }
    }

The meaning of each field, the rules CVS checks when the config loads, the
flags it passes to ``vllm serve``, and the GPU and MoRI checks are in
:ref:`vllm-wide-ep`.

Troubleshooting
===============

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Problem
     - Cause and fix
   * - Validation error on startup
     - Every block rejects unknown keys. Other snake_case vLLM options go in
       ``server_params.engine_args``, ``benchmark_params.client_args`` or a
       sweep cell. Keys such as ``image_tar``,
       ``registry``, ``shm_size``, and ``cap_add`` belong on the cluster
       file, not in the vLLM config. See :doc:`/reference/cluster/cluster-file`.
   * - ``vllm_distributed requires server_params.pp>1 unless
       vllm.distributed_executor_backend=ray``
     - Two or more hosts are configured on ``mp`` without pipeline
       parallelism or wide-EP. Raise ``server_params.pp``, set
       ``vllm.distributed_executor_backend`` to ``"ray"``, or turn on wide-EP.
   * - ``vllm_distributed requires container.env.NCCL_SOCKET_IFNAME on
       multi-host clusters``
     - Set the socket interface. If you set any of
       ``NCCL_SOCKET_IFNAME``, ``GLOO_SOCKET_IFNAME``, or
       ``TP_SOCKET_IFNAME``, set all three.
   * - ``Container image not specified in config``
     - ``container.image`` is empty. The orchestrator logs this, then
       ``test_launch_container`` fails because ``setup_containers()``
       returned false. The vLLM schema requires ``image``, so omitting
       the key fails validation instead. An empty string overwrites a
       cluster-file image. The packaged Llama files ship ``<changeme>``
       — not a real image until you replace it.
   * - ``env`` placed under ``container.runtime.args``
     - ``RuntimeArgs`` rejects unknown keys, so placing ``env`` there
       fails config load. Move ``env`` to ``container``, not
       ``container.runtime.args``.
   * - ``actual must be a finite built-in int or float``
     - The gated datasource did not produce a valid value for that
       metric. Inspect the raw benchmark artifact, GPU telemetry, or
       server metrics for that cell. The suite owns benchmark percentile
       collection; workload configuration cannot override it.
   * - Sweep is slower than expected
     - Cells that differ only in concurrency reuse the running server.
       Changing ISL, OSL, TP, PP, or any server argument forces a
       restart and a weight reload. Order ``runs`` so concurrency varies
       fastest to avoid needless reloads. The packaged single-node file
       already does this (concurrency 16, then 32).
   * - ``runtime.name`` is not ``docker``
     - The vLLM schema accepts only ``"docker"`` as the runtime name.
   * - ``server_params.dp > 1 requires ...``
     - A wide-EP setting is inconsistent. Set ``server_params.ep`` to
       ``true``, ``server_params.pp`` to 1,
       ``vllm.distributed_executor_backend`` to ``"mp"``, and
       ``server_params.tp`` to a multiple of ``server_params.dp``. See
       :ref:`vllm-wide-ep-run`.
   * - ``mori check failed``
     - The container on the named node cannot import ``mori``. The message
       ends with the import error. Use an image that includes ``amd_mori``.
   * - ``wide-EP GPU count check failed``
     - A node reports fewer GPUs than ``tp`` divided by the host count. The
       message gives the count the node reported. Lower ``tp``, or run on
       hosts with enough GPUs. ``could not read the GPU
       count`` means ``python3`` or ``torch`` did not load in the container;
       the message ends with that output.
   * - ``disaggregated GPU count check failed``
     - A node in the prefill or decode group reports fewer GPUs than ``tp``
       times ``pp`` divided by that group's host count. Each line starts with
       the group and gives the count the node reported. Lower ``tp`` or ``pp``,
       or run on hosts with enough GPUs.
   * - A ``vllm_disagg_distributed`` request through the proxy waits a long time
     - The proxy sets no timeout of its own. If the prefill request fails, it
       cancels the decode request and returns the error. If the KV-cache
       transfer fails after the prefill instance answers, the decode instance
       waits until vLLM's connector gives up. Check the prefill and decode
       logs under ``<log_dir>/vllm/prefill`` and ``<log_dir>/vllm/decode``, and
       the proxy log under ``<log_dir>/vllm/proxy``. A prefill failure after
       decode has answered reaches the client only as decode's response, so the
       proxy log is the only place it is recorded.

Related resources
=================

- :doc:`/reference/configuration-files/inference/vllm` — full configuration schema, metrics, and thresholds
- :doc:`/reference/cluster/cluster-file` — cluster file schema and orchestrator container keys
- :doc:`/how-to/run-with-containers` — container backend in depth
- :doc:`/how-to/test-suites/index` — running other CVS suites
