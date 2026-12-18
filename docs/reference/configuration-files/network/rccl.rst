.. meta::
  :description: Reference for RCCL test configuration files in CVS, covering collective benchmarks, regression sweeps, environment scripts, and heatmap generation for AMD GPU clusters.
  :keywords: CVS, RCCL, ROCm, benchmark, collective, InfiniBand, RDMA, GPU, AMD, JSON, configuration, network, heatmap

**********************************************************************
ROCm Communication Collectives Library (RCCL) test configuration files
**********************************************************************

RCCL tests in CVS validate distributed GPU communication performance across AMD GPU clusters. The suites run RCCL collectives, optionally validate against expected thresholds, and generate HTML artifacts (graph and heatmap reports).

RCCL test suites
================

CVS provides the following RCCL suites:

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Test suite
     - What it does
   * - ``rccl_perf``
     - User-facing performance suite that runs configured collectives with environment script staging.
   * - ``rccl_regression``
     - Regression suite with Cartesian product sweep using environment variable combinations from JSON configuration.

All suites also collect host/network information before performance runs. ``rccl_perf``, ``rccl_regression`` and ``rccl_acceptance`` stop the ``ufw`` firewall on every node only when ``cvs_params.disable_firewall`` is ``"True"``.

Run RCCL test commands
======================

See :doc:`/how-to/test-suites/network/rccl` for ``cvs run`` examples, environment script staging, and heatmap generation.

.. note::

  Update expected thresholds in ``results`` for your platform and cluster size before relying on pass-or-fail status.
  Placeholders such as ``{user-id}`` in config paths are resolved by CVS at runtime.

``rccl_config.json``
====================

Main config file used by ``rccl_perf`` and ``rccl_regression``:

.. dropdown:: ``rccl_config.json`` (example)

  .. code:: json

    {
      "rccl": {
        "env_source_script": "/home/{user-id}/thor2_env_script.sh",
        "mpi_params": {
          "no_of_nodes": "2",
          "no_of_local_ranks": "8",
          "mpi_pml": "auto",
          "mpi_dir": "/home/{user-id}/openmpi/bin",
          "mpi_oob_port": "eth0"
        },
        "rccl_test_params": {
          "rccl_collective": ["all_reduce_perf", "all_gather_perf", "broadcast_perf"],
          "rccl_tests_dir": "/home/{user-id}/rccl-tests/build",
          "start_msg_size": "1024",
          "end_msg_size": "8g",
          "step_function": "2",
          "warmup_iterations": "10",
          "no_of_iterations": "20",
          "data_types": ["float"]
        },
        "cvs_params": {
          "verify_bus_bw": "True",
          "verify_bw_dip": "False",
          "verify_lat_dip": "False",
          "cluster_snapshot_debug": "False",
          "report_ecc_delta": "False",
          "rccl_result_file": "/home/{user-id}/rccl_result_file.json"
        },
        "results": {}
      }
    }

.. dropdown:: ``rccl_config.json`` with regression (example)

  .. code:: json

    {
      "rccl": {
        "env_source_script": "/home/{user-id}/thor2_env_script.sh",
        "mpi_params": {
          "no_of_nodes": "2",
          "no_of_local_ranks": "8",
          "mpi_pml": "auto",
          "mpi_dir": "/home/{user-id}/openmpi/bin"
        },
        "rccl_test_params": {
          "rccl_collective": ["all_reduce_perf"],
          "rccl_tests_dir": "/home/{user-id}/rccl-tests/build",
          "start_msg_size": "1024",
          "end_msg_size": "8g",
          "step_function": "2",
          "warmup_iterations": "10",
          "no_of_iterations": "20"
        },
        "regression": {
          "NCCL_ALGO": ["Ring", "Tree"],
          "NCCL_PROTO": ["Simple"],
          "NCCL_IB_QPS_PER_CONNECTION": ["1", "2"],
          "NCCL_PXN_DISABLE": ["0", "1"],
          "NCCL_MIN_NCHANNELS": ["8", "16"],
          "NCCL_MAX_NCHANNELS": ["8", "16"]
        },
        "cvs_params": {
          "verify_bus_bw": "True",
          "verify_bw_dip": "False",
          "verify_lat_dip": "False",
          "rccl_result_file": "/home/{user-id}/rccl_result_file.json"
        },
        "results": {}
      }
    }

Parameters
----------

Configuration parameters for RCCL suites:

**Core Configuration:**

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Configuration parameter
     - Example/default
     - Description
   * - ``env_source_script``
     - ``"/home/{user-id}/thor2_env_script.sh"``
     - Environment script sourced before test execution (contains RCCL/NCCL/UCX tuning parameters).
   * - ``rccl_collective``
     - ``["all_reduce_perf", "all_gather_perf"]``
     - RCCL collectives to execute.
   * - ``rccl_result_file``
     - ``"/tmp/rccl_result.json"``
     - Base path for RCCL result JSON. Perf writes per-collective files named ``<stem>_<collective>[_<dtype>|_aggregated|_topology_check].json`` beside it; regression writes ``<stem>_<collective>[_<case-hash>].json``. The regression hash identifies sorted environment overrides. Characters outside the unreserved filename set are percent-encoded, and colliding derived perf paths fail before launch.
   * - ``start_msg_size``
     - ``"1024"``
     - Start message size for sweep.
   * - ``end_msg_size``
     - ``"8g"``
     - End message size for sweep. Must reach every size in ``results``; the guide size is 8 GiB (8589934592 bytes).
   * - ``regression``
     - ``{"NCCL_ALGO": ["Ring", "Tree"], "NCCL_PROTO": ["Simple"]}``
     - Cartesian product sweep using NCCL/RCCL environment variable combinations (rccl_regression only).

**MPI Parameters (mpi_params):**

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Configuration parameter
     - Example/default
     - Description
   * - ``mpi_pml``
     - ``"auto"``
     - MPI point-to-point messaging layer (auto, ucx, ob1). ``auto`` uses UCX when the OpenMPI build includes it, but uses ``ob1`` when any node running ranks for this job has AMD Pensando AINIC (``ionic_*``) RDMA devices, because UCX's UD transport aborts every rank on them with ``ud_ep.c: Fatal: UD endpoint unhandled timeout`` (exit 134). ``ucx`` forces UCX and only logs a warning on AINIC nodes.
   * - ``mpi_extra_args``
     - ``["--report-bindings"]``
     - Extra ``mpirun`` arguments, appended before the rank command. Each entry is parsed into shell words and quoted, so one entry can hold a flag and value. Do not repeat MCA keys CVS sets; use ``mpi_pml`` and ``mpi_oob_port``. Ignored under managed compute.

**RCCL Test Parameters (rccl_test_params):**

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Configuration parameter
     - Example/default
     - Description
   * - ``warmup_iterations``
     - ``"10"``
     - Warmup iteration count before measured iterations.
   * - ``no_of_iterations``
     - ``"20"``
     - Number of measured iterations.
   * - ``step_function``
     - ``"2"``
     - Message-size progression rule.

**CVS Parameters (cvs_params):**

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Configuration parameter
     - Example/default
     - Description
   * - ``verify_bus_bw``
     - ``"True"``
     - Enforce bus-bandwidth thresholds in ``results``. On by default; set ``"False"`` only for runs that are not qualification. Check the ``results`` entries for your GPU, NIC and rank count.
   * - ``nic_model``
     - ``"thor"``
     - Selects NIC-keyed ``results.<nic>`` references for scale-out runs.
   * - ``fabric``
     - ``"scale_out"``
     - ``scale_out`` or ``scale_up``; selects the ``results`` namespace.
   * - ``bus_bw_tolerance``
     - ``"1.0"``
     - Fraction in (0, 1] of the reference bus bandwidth a measurement must reach. Default 1.0 (no slack); a lower value lets results under the published bar pass and logs a warning. An invalid value fails the test. Dip checks keep a fixed 5% tolerance.
   * - ``verify_bw_dip``
     - ``"False"``
     - Enable bandwidth-dip validation.
   * - ``verify_lat_dip``
     - ``"False"``
     - Enable latency-dip validation.
   * - ``cluster_snapshot_debug``
     - ``"False"``
     - Enables before/after cluster metric snapshots around tests.
   * - ``disable_firewall``
     - ``"False"``
     - Perf, regression and acceptance only. ``"True"`` runs ``sudo service ufw stop`` on every node before the performance tests and fails any node where ``ufw`` is still running. It needs passwordless sudo on every node and is skipped with a warning when a node lacks it. Left at ``"False"``, CVS does not change the firewall. It runs ``systemctl is-active ufw``, which needs no sudo, and logs a warning naming each node where ``ufw`` is active. Set it when ``ufw`` is active and blocks the MPI traffic between the nodes.
   * - ``report_ecc_delta``
     - ``"False"``
     - Capture ``amd-smi metric -g all --json`` before and after each RCCL test. After the test, logs one INFO table per node with UMC, SDMA, GFX, MMHUB, PCIE_BIF, HDP, and XGMI_WAFL counters (CE/UE/DE before, after, and Delta). Warns if any counter increases. Does not fail the test. Skipped without passwordless sudo. Independent of ``cluster_snapshot_debug``. Raw ``amd-smi`` JSON and capture one-liners are DEBUG.
   * - ``report_ecc_blocks``
     - ``[]``
     - Optional block list used when ``report_ecc_delta`` is true. Empty means all blocks.
   * - ``dmesg_during_test``
     - ``"False"``
     - Perf and regression only. Scan each node's dmesg between the ``Starting Test`` and ``End of Test`` markers CVS writes around each test, instead of the clock window taken from the first node. Use it when node clocks are not tightly synchronized. A node whose start marker is no longer in dmesg is scanned over the clock window; a node with no end marker is scanned to the end of dmesg. Skipped without passwordless sudo.

Expected results format
-----------------------

The ``results`` section is a sibling of ``cvs_params`` under ``rccl``. Values are keyed by collective and message size (bytes), with expected bus bandwidth in GB/s. NIC/rank keys have the form ``<nic>.<collective>-<data_types>-<total ranks>``; ``cvs_params.nic_model`` selects ``ainic``, ``thor`` or ``connectx``. A matching NIC/rank entry takes precedence over the flat entry. The shipped ``thor`` entries cover the MI350X/MI355X scale-out guide range of 2–16 nodes at 8 ranks per node: total rank keys 16 through 128 in steps of 8 use the 350 GB/s all_reduce bar at 8589934592 bytes. It is enforced exactly. MI300X clusters must set each all_reduce entry to 304. The guide lists both 304 and 350 for MI355X, an open question; its "8 GB" is interpreted as 8 GiB (8589934592 bytes), also open. The other nine collectives have null entries over the same rank range because no guide bar is published. Other thor platforms must override the all_reduce entries. Flat values are generic two-node examples, compared without slack and enforced by default. Other NICs and unlisted total-rank counts fall back to these examples. Since keys use total ranks, another topology with a covered count also resolves to the guide entry and must override it.

``verify_bus_bw`` defaults to ``"True"`` and requires actual bandwidth to reach ``bus_bw × cvs_params.bus_bw_tolerance``. The tolerance defaults to 1.0, must be a fraction in (0, 1], and an invalid value fails the test. For perf and regression, a missing collective threshold fails with a message naming every searched path; pairwise logs a warning naming the missing NIC/rank key and skips the bus-bandwidth gate for that sub-run. A configured size without a matching in-place result row (out-of-place for alltoall/alltoallv) fails; ensure ``start_msg_size`` and ``end_msg_size`` cover every configured size. A ``null`` entry marks a collective with no published threshold, logs ``No published threshold for <collective>; bus_bw not gated``, and skips its bus-bandwidth gate. Invalid entries fail with their full ``rccl.results.<nic>.<key>.<size>`` path. Verification is on by default. Other NICs and rank counts use the flat examples, MI300X needs 304, and regression uses the same entries while pairwise uses only NIC/rank entries, so check the results for your GPU, NIC and rank count before running. Set ``verify_bw_dip`` or ``verify_lat_dip`` to ``"True"`` to check for bandwidth or latency dips at the configured message sizes; either check can fail the test. An enabled dip check with no resolved reference fails.

Each enabled check is reported per message size and data type as a pytest sub-test, and the parent row in the HTML report expands into one row per check with its actual value and threshold.
A missing reference or an invalid ``bus_bw_tolerance`` is reported as one failing case for its check.

.. dropdown:: ``results`` snippet

  .. code:: json

    "results": {
      "all_reduce_perf": {
        "bus_bw": {
          "8589934592": "330.00"
        }
      }
    }

.. dropdown:: NIC/rank-keyed results snippet

  .. code:: json

    "results": {
      "thor": {
        "all_reduce_perf-float-16": {
          "8589934592": {"bus_bw": "350.00"}
        },
        "all_gather_perf-float-16": null
      }
    }

Single-node guide configs
-------------------------

``mi300x_rccl_single_node_config.json`` requires 304 GB/s and ``mi350x_rccl_single_node_config.json`` requires 350 GB/s. Both are for ``rccl_perf`` only: ``all_reduce_perf``, 8 GiB, in-place, float, 1 node with 8 ranks, with ``fabric`` set to ``scale_up``, ``verify_bus_bw`` set to ``"True"``, and ``bus_bw_tolerance`` set to ``"1.0"``.

.. code:: json

  "scale_up": {"all_reduce_perf-float-8": {"8589934592": {"bus_bw": "350"}}}

The scale_up key's rank suffix follows the GPU count, e.g. ``all_reduce_perf-float-4`` for a 4-GPU tray.

Single-node entries in ``rccl_config.json``
-------------------------------------------

The shipped ``rccl_config.json`` also has an 8-rank entry (``all_reduce_perf-float-8``) under the default ``scale_out`` fabric, which ``rccl_perf``, ``rccl_regression`` and the ``rccl_pairwise`` Phase 0 confidence run read: 362.90 GB/s for MI350X under ``results.thor`` and 303.70 GB/s for MI300X with a ConnectX NIC under ``results.connectx``. They are calibration values rather than guide bars. Each is 95% of the median in-place bus bandwidth at 8589934592 bytes measured on one healthy 8-GPU node (382 and 319.7 GB/s). Add or override the entry for other GPU and NIC combinations. A missing entry fails ``rccl_perf`` and ``rccl_regression`` when ``verify_bus_bw`` is on; Phase 0 logs a warning and is not gated on bus bandwidth.

No ``results.connectx`` entries are shipped for 2 or more nodes, because the MI300X multi-node bars depend on your fabric and are left for you to fill in: add ``all_reduce_perf-float-<total ranks>`` entries calibrated for your cluster. Until you do, ``rccl_perf`` and ``rccl_regression`` on a ConnectX platform use the generic flat examples, and ``rccl_pairwise``, which ignores the flat table, logs a warning naming the missing NIC/rank key and does not gate pairs on bus bandwidth. Phase 2 still applies ``pairwise_min_bw``.

.. note::

  The guide gives both 304 and 350 GB/s as the MI355X bar at 8 GiB in-place. CVS ships no MI355X bar until this is resolved; do not use the MI350X config as an MI355X gate.

  MI4xx scale-up references still need a published, validated bar; none is shipped.

Collective meanings
-------------------

The following collectives can be specified in the ``results`` block; each name maps to a distinct RCCL operation.

- ``all_reduce_perf``: all ranks reduce then receive the reduced result.
- ``all_reduce_bias_perf``: all-reduce with a bias buffer (``ncclAllReduceWithBias``). Not run by default; add it to ``rccl_collective`` when your RCCL build exports ``ncclAllReduceWithBias``. rccl-tests reports these rows as ``AllReduce``, so set thresholds under ``all_reduce_bias_perf``.
- ``all_gather_perf``: each rank receives data from all ranks.
- ``scatter_perf``: root rank distributes shards to all ranks.
- ``gather_perf``: all ranks send data to a root rank.
- ``reduce_perf``: all ranks reduce to a root rank.
- ``reduce_scatter_perf``: reduction followed by scatter.
- ``sendrecv_perf``: point-to-point pair communication.
- ``alltoall_perf``: equal-sized all-to-all exchange.
- ``alltoallv_perf``: variable-sized all-to-all exchange.
- ``broadcast_perf``: one-to-all data broadcast.

``rccl_acceptance_config.json``
===============================

``rccl_acceptance`` reads ``rccl/rccl_acceptance_config.json``. It has the same fields as ``rccl_config.json``, without ``regression`` and ``results``, plus:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``profile``
     - ``"acceptance"``. Required by ``rccl_acceptance``; no other value is accepted.
   * - ``acceptance.duration_s``
     - Total sweep time in seconds. The profile fixes it at 36000 (10 hours).
   * - ``acceptance.monotonic_tolerance_pct``
     - How far, in percent, a message size's bus bandwidth may fall below the best smaller size before the run fails. Default ``5.0``.
   * - ``acceptance.monotonic_gate_min_size``
     - Smallest message size, in bytes, that the bus-bandwidth check gates. Default ``1073741824`` (1 GiB). RCCL changes algorithm and protocol at smaller sizes, so dips below this size are logged and listed in ``rccl_acceptance_summary.json`` without failing the run.

The profile fixes these keys. Leave them out or set them to the profile's value; any other value fails the run:

- ``mpi_params.no_of_nodes``: the number of nodes in the cluster file.
- ``rccl_test_params.rccl_collective``: ``all_reduce_perf``, ``all_gather_perf``, ``scatter_perf``, ``gather_perf``, ``reduce_scatter_perf``, ``sendrecv_perf``, ``alltoall_perf``, ``alltoallv_perf``.
- ``rccl_test_params``: ``start_msg_size`` ``8``, ``end_msg_size`` ``16g``, ``step_function`` ``2``, ``threads_per_gpu`` ``1``, ``no_of_cycles`` ``1``.
- ``cvs_params``: ``verify_bus_bw``, ``verify_bw_dip`` and ``verify_lat_dip`` ``"False"``.
- ``acceptance.duration_s``: ``36000``.

Each cycle writes its rccl-tests results next to ``cvs_params.rccl_result_file`` with a ``_cycleNNN`` suffix. The run directory also gets ``rccl_acceptance_summary.json``, which lists every collective run with its cycle, time and status.

Regression testing
==================

The ``rccl_regression`` suite performs Cartesian product sweeps using the ``regression`` object in the configuration. Each key-value pair represents an NCCL/RCCL environment variable and its possible values:

.. code:: json

  "regression": {
    "NCCL_ALGO": ["Ring", "Tree"],
    "NCCL_PROTO": ["Simple"],
    "NCCL_IB_QPS_PER_CONNECTION": ["1", "2"],
    "NCCL_PXN_DISABLE": ["0", "1"],
    "NCCL_MIN_NCHANNELS": ["8", "16"],
    "NCCL_MAX_NCHANNELS": ["8", "16"]
  }

**Key features:**

- **Cartesian product**: All combinations of the environment variables are tested
- **Paired channels**: ``NCCL_MIN_NCHANNELS`` and ``NCCL_MAX_NCHANNELS`` are paired (not Cartesian)
- **Tree filtering**: Tree algorithm only runs with ``all_reduce_perf`` collective
- **Environment variables**: Use actual NCCL/RCCL environment variable names as keys

Single-node testing
===================

Single-node RCCL testing can be achieved by configuring a single-node cluster in your cluster JSON file and running either ``rccl_perf`` or ``rccl_regression`` suites. The tests will automatically adapt to single-node execution when only one node is present in the cluster configuration.

Heatmap generation
==================

Generate performance heatmaps by comparing actual test results against a golden reference:

The following command generates an HTML heatmap that highlights per-collective bandwidth deviations from the reference.

.. code-block:: bash

  cvs generate heatmap \
      --actual /tmp/rccl_perf_results.json \
      --reference /path/to/golden_reference.json \
      --output /var/www/html/cvs/rccl_heatmap.html \
      --title "RCCL Performance Comparison" \
      --metadata

**Options:**

- ``--actual``: Path to actual test results JSON file (required)
- ``--reference``: Path to golden reference JSON file (required)  
- ``--output``: Output HTML file path (optional, defaults to /tmp)
- ``--title``: Custom heatmap title (optional)
- ``--metadata``: Include metadata table if actual JSON has 'metadata' key
- ``--no-data-table``: Exclude data table from output

Environment script setup
=========================

All cluster configurations require an environment script to be sourced before RCCL tests, regardless of NIC type (Broadcom/ConnectX/AINIC):

Follow these steps to select and configure the correct environment script for your cluster hardware.

1. **For AINIC clusters:** Ensure AMD ANP is installed and available on all target nodes, then edit ``input/config_file/rccl/ainic_env_script.sh`` and set ``ANP_HOME_DIR`` to your ANP install path.

2. **For other NIC types:** Use the appropriate environment script (``thor2_env_script.sh`` for Broadcom, ``cx7_env_script.sh`` for ConnectX-7, etc.).

3. Set ``env_source_script`` in RCCL JSON config to the correct script path for your hardware.

4. Run RCCL using ``cvs run ...`` commands; CVS sources the script automatically.

The environment script contains essential RCCL/NCCL/UCX tuning parameters and paths required for proper test execution.

Known issue: bnxt_re (Thor2) multi-node GPU Direct RDMA failure
=================================================================

**Symptom:** On bnxt_re (Broadcom Thor2) clusters, multi-node RCCL/NCCL jobs fail
symmetrically on every node during ``ncclCommInitRank`` with:

.. code-block:: text

  NET/IB: Peermem not available, falling back to GPU Direct RDMA (DMAbuf) for device 0
  Call to ibv_reg_mr_iova2 failed with error Bad address

with a matching kernel-side error in ``dmesg``:

.. code-block:: text

  infiniband bng_re0: bng_re_reg_user_mr: ib_umem_get failed! rc = -14

**Root cause:** This is not a per-node config or cabling issue -- it reproduces
identically on every node because it is a build/config gap. RCCL's
``src/transport/net.cc`` only compiles its ROCm-native GPU memory registration
path (``hsa_amd_portable_export_dmabuf``) when built against
``HIP_VERSION < 71260540``. On newer ROCm builds (``HIP_VERSION >= 71260540``),
it instead takes a CUDA-style code path that additionally requires
``ncclCuMemEnable()`` (``NCCL_CUMEM_ENABLE``) to be true. Because
``NCCL_CUMEM_ENABLE`` defaults to ``0`` on ROCm/RCCL, that condition is never
met, so RCCL silently falls through to a plain (non-DMA-BUF) ``ibv_reg_mr_iova2``
call on a raw GPU device pointer. Without a peer-memory kernel module,
``bnxt_re``'s driver cannot pin that pointer using ``get_user_pages`` and rejects
it with ``EFAULT`` ("Bad address").

**Fix:** Set ``NCCL_CUMEM_ENABLE=1`` (alongside ``NCCL_DMABUF_ENABLE=1``) in the
environment script used for bnxt_re/Thor2 clusters. ``input/env_file/rccl/thor2_env_script.sh``
sets this by default. Enabling CUMEM also lets NCCL recognize GPUs on a
UALoE/scale-up fabric as directly P2P-reachable (``P2P/CUMEMMNNVL``), bypassing
the NET/IB transport -- and its DMA-BUF gap -- entirely when a scale-up fabric
is present.

Verified on a 2-node bnxt_re/Helios cluster (4 GPUs/node, 8 ranks total): with
``NCCL_CUMEM_ENABLE=0`` every collective failed at ``ncclCommInitRank``; with
``NCCL_CUMEM_ENABLE=1`` all collectives (``all_reduce_perf``, ``all_gather_perf``,
``reduce_scatter_perf``, ``alltoall_perf``, ``broadcast_perf``; fp32 and bf16;
1 KB-1 GB) passed.

Validation and artifacts
========================

After a run, CVS produces the following outputs that can be used for pass-or-fail assessment and further analysis.

- Test-level pass or fail is based on command execution plus enabled validations (``results``, bandwidth checks, dip checks).
- Performance reports are generated under ``/tmp/rccl_perf_report_*.html``.
- Regression reports are generated under ``/tmp/rccl_perf_report_*.html`` with "RCCL Multi Node Performance Report" title.
- Heatmaps are generated using ``cvs generate heatmap`` with customizable output paths.
- All artifacts generated under ``/tmp`` can be copied to a web server path (for example ``/var/www/html/cvs``) for browser access.
