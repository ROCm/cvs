.. meta::
  :description: Release notes for Cluster Validation Suite (CVS) 0.4.0: new test suites for acceptance testing, shared inference configs, consolidated run reports, and many bug fixes since 0.3.0.
  :keywords: CVS, ROCm, release notes, changelog, AMD, cluster validation, GPU, AMD Instinct

***************************************************
Cluster Validation Suite (CVS) 0.4.0 release notes
***************************************************

These release notes describe notable changes since the previous CVS release.

.. important::

   Upgrading from CVS 0.3.0? Follow :doc:`/install/upgrade` for install steps, then review
   the :ref:`Changed <release-040-changed>` section below — ATOM configs require manual updates, and vLLM and SGLang configs
   load with deprecation warnings if old key names are present.

Release highlights
==================

CVS 0.4.0 introduces new validation suites, improved inference testing, and enhancements to reporting and usability:

* **Acceptance guide automation**: The ``rccl_acceptance`` and ``ib_perf_bw_test`` suites run the network tests from the `AMD Instinct System Acceptance Guide <https://instinct.docs.amd.com/projects/system-acceptance/en/latest/index.html>`_ with the guide's settings, so you don't run each one manually. The new ``topology_validation`` suite checks GPU-to-NIC pairing and cabling. See :doc:`/how-to/test-suites/network/rccl` and :doc:`/how-to/test-suites/network/topology`.
* **Expanded training validation**: Four new training suites validate vision workloads and Hugging Face large language model (LLM) training, on one node or across nodes. See :doc:`/how-to/test-suites/training/pytorch_training`.
* **Improved inference validation**: The new ``vllm_disagg_distributed`` suite validates disaggregated inference, with prefill and decode on separate hosts. The vLLM, SGLang, and ATOM suites now share one config structure and metric names. Check existing ATOM configs before upgrading; see :doc:`/install/upgrade`.
* **Consolidated run reports**: The new ``cvs consolidate-report`` command combines results from multiple suite runs into a single overview. Run Decks now include execution time, node information, and GPU and ROCm details. See :ref:`consolidated-report`.
* **Improved compatibility checks**: The ``cvs run`` command now detects unsupported hardware or schedulers before starting a suite and displays a clear error message instead of failing mid-run with a traceback. See :doc:`/how-to/test-suites/support-matrix-gate`.

Added
=====

- ``cvs list -l`` and ``cvs config list -l`` filter suites and sample configs by platform, scheduler, suite, or model, and show each suite's support status; beta and preview suites require ``CVS_BETA=1`` or ``CVS_PREVIEW=1``. See the :doc:`CLI reference </reference/cli/cvs-run>`.
- ``cvs config copy -l`` copies the sample configs for a suite, GPU, or model, together with their threshold files.
- Platform host readiness tests: ``host_configs_cvs`` adds the listed six new platform tests that check whether each host is ready before you run workloads. Each test reads an optional section in the platform config; a missing or disabled section skips its test, so existing configs run unchanged.

  - ``test_gpu_idle_state`` — no GPUs are in use
  - ``test_host_kernel_params`` — required kernel parameters are set (reads ``host.kernel_params``)
  - ``test_host_os_tuning`` — OS tuning values match expectations (reads ``host.os_tuning``)
  - ``test_host_persistent_env`` — persistent environment variables are present (reads ``host.env``)
  - ``test_host_inventory`` — hardware matches the declared SKU profile; writes results to JSON in the run directory (reads ``host.inventory``, uses ``host.inventory.sku_profiles``)
  - ``test_host_platform_extras`` — additional platform checks for your environment (reads ``host.platform_extras``)

  See the :ref:`platform configuration reference <platform-host-readiness-config>`.

- New training suites:

  - ``pytorch_vision_single`` and ``pytorch_vision_distributed`` run eleven vision workloads (W1 through W11), from ResNet-50 classification to Qwen2.5-VL fine-tuning, on one node or across nodes. The ``training.harness``, ``training.task``, and ``training.task_options`` fields select the workload. Configs are under ``cvs/input/config_file/training/pytorch_vision/`` and image recipes under ``build_tools/pytorch_vision/``. See the :doc:`PyTorch Vision configuration reference </reference/configuration-files/training/pytorch_vision>`.
  - ``pytorch_training_single`` and ``pytorch_training_distributed`` train HuggingFace language models (Llama, DeepSeek-V2-Lite, Mixtral, Qwen, GPT-OSS) with fully sharded data-parallel v2 (FSDP2) and optional tensor parallelism. Configs are under ``cvs/input/config_file/training/pytorch_training/`` and the image recipe under ``build_tools/pytorch_training/``. See the :doc:`PyTorch Training configuration reference </reference/configuration-files/training/pytorch_training>`.

- The GPU metric poll records ``gpu.max_used_vram``, the largest single-device used memory per poll (see ``cvs/lib/utils/docs/gpu-metrics.md``), for suites that report per-GPU peak memory.
- RCCL ``mpi_params.mpi_extra_args`` (list of strings) adds extra arguments, such as ``--mca`` settings, to the ``mpirun`` command on bare-metal and container runs. It is ignored with a warning under Slurm and SPUR managed compute.
- Container runs accept ``runtime.args.exclude_default_caps`` and ``runtime.args.exclude_default_security_opts``, which drop entries from the built-in ``cap_add`` and ``security_opt`` defaults for hosts whose container policy denies them (for example, ``SYS_ADMIN``). Entries you list in ``cap_add`` and ``security_opt`` are still honored, and behavior is unchanged when the keys are unset. A policy that rejects ``--privileged`` also needs ``privileged: false``.
- ``runtime.args.entrypoint`` sets the container entrypoint, so images whose default entrypoint is a server — such as the official vLLM images — can run CVS suites.
- Every Run Deck's run card shows the GPU model and ROCm version of the nodes the suite ran on. Nodes that differ are listed with their node counts, and a value that cannot be read shows as unknown without affecting the result.
- New ``topology_validation`` suite checks whether your cluster is correctly cabled and configured before running workloads on it:

  - Run with ``cvs run topology_validation`` (config ``topology/topology_config.json``).
  - Checks GPU-to-NIC pairing, backend-NIC cabling, cross-node RDMA (Remote Direct Memory Access) bandwidth, and switch proximity.
  - Configurable through ``coverage``, ``flag_below_pct_of_median``, and the ``CVS_TOPO_*`` environment variables.
  - See the :doc:`topology validation configuration reference </reference/configuration-files/network/topology>`.

- ``install_mori`` builds MoRI from ``git_url`` at ``git_ref`` into ``mori_dir``, using the MORI config, before ``mori_benchmark_test`` runs. In container mode it requires ``container.lifetime``, ``persistent``, or ``no_launch``. The MORI run card shows the built commit.
- Hardware support matrix gate: Training and inference suites now run a ``test_support_matrix_gate`` stage after the container launches. This catches unsupported configurations early instead of letting them fail mid-run.

  - Applies to: ``jaxmaxtext``, ``megatron``, ``torchtitan``, ``pytorch_vision``, ``pytorch_training``, vLLM, SGLang, ATOM, and xDiT.
  - Stops the run when the framework or model is unsupported on the detected GPU architecture or ROCm version — for example, the MXFP4 model on MI300X or MI325X.
  - Support is declared in ``cvs/lib/support_matrix/{training,inference}_support_matrix.json``.
  - Set ``CVS_SUPPORT_MATRIX_GATE=OFF`` to log violations and continue instead of stopping; a framework or model with no entry runs unchecked.
  - See `README.md <https://github.com/ROCm/cvs/blob/main/cvs/lib/support_matrix/README.md>`_.

- SGLang single, distributed, and disaggregated suites detect the image in the container and use its cuda-graph flags, proxy router, and benchmark module, so both the ROCm 10 ``sgl-dev`` v0.5.23 images and older images run with the same config.
- SGLang suites can run ``deepseek-ai/DeepSeek-V4-Flash-Base`` on one node or disaggregated across two, on MI300X or MI325X (``mi3xx_sglang_deepseek_v4_flash_{single,disaggregated}.json``) and MI350X or MI355X (``mi35x_sglang_deepseek_v4_flash_{single,disaggregated}.json``). The TP=8 thresholds are starting values and are not enforced.
- Wide expert parallelism for distributed inference:

  - ``sglang_distributed`` runs wide expert parallelism when ``server_params.ep`` is ``true`` and ``server_params.dp`` equals ``server_params.tp``, with a ``test_wide_ep_preflight`` stage before launch. See the :ref:`SGLang configuration reference <sglang-wide-ep-config>`.
  - ``vllm_distributed`` runs it when ``server_params.ep`` is ``true`` and ``server_params.dp`` is above 1, with a ``test_wide_ep_mori`` stage that checks every node's container can import ``mori``; the image must ship ``amd_mori``. See the :ref:`vLLM configuration reference <vllm-wide-ep>`.

- Disaggregated vLLM (``vllm_disagg_distributed``) tests serving where prefill and decode run on separate hosts — the pattern used to reduce latency for large models:

  - Splits the cluster hosts evenly between prefill and decode roles, with separate launch stages and a proxy.
  - Configure per-role ports and engine arguments in ``server_params``: ``prefill_port``, ``decode_port``, ``prefill_engine_args``, ``decode_engine_args``.
  - Set ``server_params.kv_transfer_backend`` to ``mooncake``, ``mori``, or ``nixl``. With ``mori``, the run stops before launch if any node's container cannot import ``mori``; the image must ship ``amd_mori``.
  - See ``mi3xx_vllm_deepseek-r1-0528_fp8_disaggregated.json`` and the :ref:`vLLM configuration reference <vllm-disagg-reference>`.

- vLLM and SGLang configs carry an optional top-level ``hf_id``, the Hugging Face repo ID of the model, for the hardware support matrix. Set it whenever your config names a model.
- SGLang configs take ``timeouts.server_ready_s``, the seconds to wait for the server to come up; when unset, the wait is the same as in CVS 0.3.0.
- Run Deck provenance fields: Every Run Deck now records timing and node information for the run:

  - Run start time, finish time, elapsed time, and the nodes used by the suite: ``provenance.run_started_at``, ``run_finished_at``, ``run_elapsed_s``, ``run_nodes``, ``run_node_count``.
  - ``vllm_disagg_distributed`` Run Decks also list which nodes handled prefill and decode: ``provenance.prefill_nodes``, ``decode_nodes``.

- ``cvs consolidate-report`` combines the Run Decks from one or more run directories into a single zip report:

  - Accepts run folders and ``cvs run`` zip bundles as input.
  - The zip contains an overview page, a page per suite with its results and charts, and a ``summary.json`` with the collection verdict.
  - The latest run of each suite sets that suite's verdict.
  - Run Deck JSON now includes ``suite_stem``, ``area``, and ``generated_at_utc``, which the report uses for suite identity, grouping, and rerun order.

- IB Perf acceptance guide paths: IB Perf can now run the AMD Instinct Customer Acceptance Guide's three prescribed network paths:

  - Set ``ibperf.path_type_list`` to include ``gpu_switch_gpu``, ``nic_switch_nic``, and ``loopback``; each path is reported separately.
  - ``ibperf.path_bars`` gates ``ib_write_bw`` per path and network interface card (NIC) link speed on the peak across the sweep.
  - ``ibperf.sweep_mode`` ``all`` runs one perftest ``-a`` sweep.
  - See the :ref:`IB Perf configuration reference <ib-path-types>`.

- New ``rccl_acceptance`` suite automates the AMD Instinct Customer Acceptance Guide's multi-node RCCL (ROCm Communication Collectives Library) test:

  - Runs the guide's collectives on every cluster node, in cycles, for the guide's duration.
  - Requires a config with ``"profile": "acceptance"`` (``rccl/rccl_acceptance_config.json``), which locks the guide's values and fails on a config that changes them.
  - ``ib_perf_bw_test`` also takes a matching profile (``ibperf/ibperf_acceptance_config.json``), running the guide's five OFED (OpenFabrics Enterprise Distribution) tests over its three paths with its bars, for the guide's time per test.

- Preflight ``connectivity_check.ifoe.aifm_mode`` selects how AIFM programs the scale-up fabric, for platforms where it runs out of band and no host node agent exists.
- ``anc.extra_args`` (list of strings) appends extra options to every ``anc.py`` call.
- Platform version compatibility check: ``version_compatibility_check`` compares component versions across nodes and against expected values, and reports each check in the page, the terminal summary, and the Run Deck:

  - Drift detection (version differences across nodes) always runs.
  - Set ``version.version_matrix_file`` to compare versions against a matrix; set ``version.expected_values_file`` to compare against fixed expected values.
  - Use the templates in ``input/config_file/version_matrix/`` as a starting point.

.. _release-040-changed:

Changed
=======

- ``cvs run`` stops when the suite is unsupported on the GPU or scheduler it runs on, or requires ``CVS_BETA=1`` or ``CVS_PREVIEW=1``. Set ``CVS_SUITE_GATE=OFF`` to run anyway.
- RVS:

  - ``install_rvs`` installs RVS from ``stable.repo.amd.com`` (``amdrocm10-rvs``, under ``/opt/rocm/extras-10``) on ROCm 10 or newer. ROCm 7.x keeps the previous repository.
  - The package install requires root or passwordless sudo and ``apt-get`` on every node. When a node lacks either, ``install_rvs`` logs which node and why, and installs the tarball instead. Set ``rvs.tarball_url`` to choose that tarball on ROCm 10 and newer, and ``rvs.tarball_sha256`` to have it checked before it is extracted.
  - The tarball is extracted under ``/opt/rocm/extras-<ROCm major>`` when every node has passwordless sudo, and under ``git_install_path`` on every node when one does not.
  - ``install_rvs`` and ``rvs_cvs`` stop when the nodes report different ROCm major versions. Align the nodes to one ROCm major, or set ``rocm_path``.
  - ``rvs_cvs`` finds ``rvs`` under ``rvs.path``, then ``/opt/rocm/extras-<ROCm major>/bin``, the ROCm ``bin``, and ``git_install_path/bin``, and runs it with that directory on ``PATH`` and the matching ROCm libraries on ``LD_LIBRARY_PATH``. It stops and names the libraries when ``rvs`` cannot load them. ``rocm_runtime_lib_path`` is now an optional prefix placed before those paths; leave it empty unless you load libraries from somewhere else.

- Report cells for ``kind: info`` thresholds no longer fail on a missing ``value``; they show no bar or margin.
- SGLang sample configs name the ``rocm/sgl-dev`` v0.5.23 images as the ``_image_example``, and the disaggregated samples no longer add ``--disable-custom-all-reduce`` and ``--disable-overlap-schedule``. The ``mi3xx`` disaggregated samples set ``server_params.kv_transfer_backend`` to ``mori``; set it to ``mooncake`` for SGLang's default.
- Run Decks and their interactive viewers use the AI Lab look: colors, a CVS header, and status marks. Decks and their viewers also offer a light theme from the header toggle. Deck content and JSON are unchanged.
- Platform ``test_check_be_nic_link_speed`` and preflight ``test_interface_name_consistency`` require an exact backend NIC count per node (``backend_nic_count`` in the host config, ``connectivity_check.rdma.expected_nic_count`` in preflight) instead of comparing nodes with each other. Host-config auto-detect leaves out the management NIC. Configs with ``nic_link_interfaces: []`` must set ``backend_nic_count``; a count that differs from the length of the interface list fails.
- Preflight ``test_ifoe_l2_connectivity``: full-mesh IFoE L2 ping deduplicates symmetric bidirectional accelerator pairs into a balanced tournament schedule and runs each source bus:device.function (BDF) ping queue in parallel inside the per-node ScriptLet batch, which shortens the full-mesh L2 ping run.
- RCCL:

  - Perf, regression, and pairwise enforce ``results`` bus-bandwidth thresholds by default. ``cvs_params.verify_bus_bw`` defaults to ``"True"``, an absent ``bus_bw_tolerance`` means 1.0, and the sample sweep and default ``end_msg_size`` end at ``8g``; set ``verify_bus_bw`` to ``"False"`` for runs that should not be gated, and remove ``17179869184`` thresholds from configs ending at ``8g``.
  - ``rccl_config.json`` has single-node (8-rank) ``all_reduce`` bars so a default ``rccl_pairwise`` run no longer stops at Phase 0; they are calibration values, not guide bars. Other GPU and NIC combinations must add an ``all_reduce_perf-float-8`` entry for ``rccl_perf`` and ``rccl_regression`` to pass with ``verify_bus_bw`` on. No ``results.connectx`` entries are shipped for two or more nodes: ConnectX users add their own.
  - ``rccl_perf``, ``rccl_regression``, and ``rccl_acceptance`` no longer stop the ufw firewall before a run. Set ``cvs_params.disable_firewall`` to ``"True"`` to restore the previous behavior.

- Inference (vLLM, SGLang) — these changes affect all CVS 0.3.0 vLLM and SGLang configs and threshold files. Update :ref:`vLLM <vllm-thresholds>` and :ref:`SGLang <sglang-metrics>` configs before running CVS 0.4.0:

  - Metric names changed in results, Run Decks, and threshold files. Update any threshold files, scripts, or dashboards that reference these names. Old names still load from threshold files with a deprecation warning.

    - vLLM now uses: ``p50_queue_time_ms``, ``p95_queue_time_ms``, ``p50_prefill_time_ms``, ``p95_prefill_time_ms``, and ``p50_decode_throughput``.
    - SGLang now uses shared metric names; for example, ``goodput`` is now ``success_rate``. An SGLang Run Deck from CVS 0.3.0 shows as an incompatible baseline.

  - Stricter placeholder validation: any config or cluster file checked at startup that still holds a placeholder (``<changeme>`` or a variant such as ``<changeme-models-mount>``, ``<auto-detect>``, ``<detect>``) stops and names every unfilled field, not only the first. With checkpoint testing off, an unfilled volume in Megatron or TorchTitan also stops the run instead of being silently dropped.
  - Shipped vLLM configs updated: each value to fill is now a bare ``<changeme>``, volume entries have a ``_volumes_example`` sibling showing sample values, ``gsm8k_strict`` and ``gsm8k_stderr`` are removed (they never gated), and multinode configs no longer hard-code ``NCCL_IB_HCA`` as ``rdma0`` - ``rdma7``; CVS discovers the HCAs unless you set it.
  - Empty ``threshold_json``: a config with an empty ``threshold_json`` now records every metric without gating and logs a warning. In 0.3.0, CVS auto-detected the threshold file next to the config and failed when there was none or more than one; set ``threshold_json`` explicitly to keep gating.
  - A config that sets a field the suite does not yet support fails at load with a not-implemented error naming each field. So does an SGLang threshold on a metric SGLang does not report in that mode.
  - SGLang config format changes — update CVS 0.3.0 configs as follows:

    - Use the shared inference field names; set ``server_params.nnodes`` to ``1`` for single-node configs.
    - The test module picks the mode (single, distributed, or disaggregated) automatically; remove any mode flag.
    - Threshold specs use ``min``, ``max``, or ``info``; rewrite ``within`` and ``min_ratio`` as a ``min`` or ``max`` bound.
    - lm-eval thresholds go under ``accuracy.lm_eval``; NIAH thresholds go under ``accuracy.custom_eval``.
    - Disaggregated configs set the KV-transfer backend in ``server_params.kv_transfer_backend``; a CVS 0.3.0 config uses whatever backend its flags set, or ``mooncake``.

  - vLLM threshold specs use ``min``, ``max``, or ``info``; rewrite ``within`` and ``min_ratio`` as a ``min`` or ``max`` bound. A quoted accuracy value such as ``"0.75"`` still loads as a number, with a deprecation warning.
  - A vLLM or SGLang threshold cell records each metric the shipped vLLM threshold files gate that the cell omits, as ``info``, without gating it; an SGLang cell fails when its client does not report one of those metrics.
  - SGLang accuracy checks enforce a ``min`` threshold as a strict floor: a score just below the threshold now fails. Adjust any ``min`` values that relied on the previous margin.
  - SGLang readiness detection fails as soon as the server process exits and includes the last lines of the server log in the error, instead of waiting out the timeout.

- ATOM config format is now the same as vLLM — :ref:`update CVS 0.3.0 ATOM configs <atom-old-keys>` as follows:

  - Use ``server_params``, ``benchmark_params``, ``timeouts``, ``accuracy``, and ``thresholds``; add an ``atom`` block for the ``driver`` field.
  - There is no ``gpu_arch`` field; the Run Deck takes the GPU from the ``{gpu}_atom_*`` config file name.
  - The multinode master is the first host in the cluster file.
  - Rename these result metric fields (the ``client.`` and ``gpu.`` prefixes are
    removed):

    - ``output_tput_per_gpu`` → ``output_throughput_per_gpu``
    - ``scaling.efficiency_pct`` → ``scaling_efficiency_pct``
    - ``mtp.acceptance_rate`` → ``spec_acceptance_rate``
    - ``mtp.empty_or_repeat_ratio`` → ``mtp_quality.empty_or_repeat_ratio``
    - ``accuracy.chat_template_ok`` → ``mtp_quality.chat_template_match``
    - ``accuracy.niah_pass_rate__<id>`` → ``pass_rate``

  - Scripts that read ATOM result JSON must use the new names.
  - A config that sets a field ATOM does not yet support fails at load with a not-implemented error naming each field.

- The shipped MORI config sets ``mori_dir`` to ``/home/{user-id}/INSTALL/mori`` and ``container.lifetime`` to ``persistent``, so ``install_mori`` works with it as shipped. It also mounts the host Broadcom Thor2 ``libbnxt_re-rdmav34.so`` and ``libibverbs.so.1``; delete those mounts on nodes without Thor2. Its ``QP_COUNT:1`` ``io_read`` and ``io_write`` thresholds are set for one queue pair on MI355X with AINIC (AMD AI NIC) instead of repeating the ``QP_COUNT:8`` bars, which one queue pair does not reach there; configs copied from the CVS 0.3.0 sample keep the old bars, so copy the new ones into them for AINIC nodes. On Broadcom Thor2, keep the ``QP_COUNT:8`` bars for ``QP_COUNT:1``.
- The preflight TransferBench multi-rank smoketest now refuses to launch, naming ``CVS_HOSTS_PER_SHARD``, when the parallel layer cannot start every rank at once, instead of hanging until its timeout.
- Run Deck status-matrix cells show the reason a node was skipped or excluded where they previously showed only a status chip. Cells marked not applicable keep the suite's own wording instead of a fixed message, and an item that is skipped, excluded, or warned shows the message attached to it; a passing item still shows none. This applies to every suite's deck.
- ``cvs exec`` and ``cvs scp`` expand ``{user-id}`` in the cluster file like ``cvs run``, exit naming the field when a ``<changeme>`` remains, and exit with a clear message when ``priv_key_file`` does not exist. The ``cluster.json`` and ``cluster_container.json`` samples mark node and head-node addresses with ``<changeme>`` (was ``{xx.xx.xx.xx|hostname}``), so an unedited copy stops at startup.
- The health sample config installs TransferBench ``v1.71.01`` (was ``v1.67.00``), which fixes timing and DMA measurement errors in the older release. TransferBench results might differ from earlier runs; configs that set ``transferbench.git_tag`` keep their version.
- IB Perf:

  - The sample config sets ``gid_index`` to ``"auto"`` (was ``"3"``, which is empty on AINIC NICs). Configs copied from the CVS 0.3.0 sample keep ``"3"``; set ``"auto"`` or your NICs' index.
  - The sample config sweeps up to 8 MiB (``msg_size_list`` ends at 8388608), so a run takes longer, and no longer ships ``expected_results`` placeholders; set ``expected_results`` for the per-size thresholds you want. Its ``path_bars`` gate ``ib_write_bw`` only when ``verify_bw`` is on.

- Running a suite with a config file that is missing, unreadable, not valid JSON, or lacks the suite's section (or has a non-object section) now exits with a message naming the problem, instead of a traceback or ``KeyError``.
- ``cvs config copy`` accepts a root prefix such as ``config_file/`` or ``cluster_file/``, as ``cvs config list`` does.

Removed
=======

- SGLang no longer loads configs older than CVS 0.3.0 (a top-level ``config`` or ``container_image``, or a CVS 0.2.x ``server_params`` without ``tensor_parallelism``); rewrite them from a shipped sample. A CVS 0.3.0 SGLang config that sets a disaggregated role port, ``backend``, ``data_set_name``, a NIAH timeout, or an lm-eval ``tolerance_frac`` to anything but its default, or a ``sweeps`` entry that sets ``peak_gpu_tflops``, ``model_num_params``, or ``enforce_thresholds``, fails at load naming the key; remove the key, and set those three fields once for the whole config.
- An ATOM config that sets ``benchmark_params.reuse_server_across_sweep`` to ``false``, ``platform.gpu_metrics_poll`` to ``false``, or ``functional.api_smoke`` or ``functional.health_check`` to ``false`` fails at load and names the key. The job now always reuses the server across the sweep and always runs these checks, including the kernel-log scan; delete the key or set it to the value it always ran with. ``platform.dmesg_scan`` is dropped at either value.
- ``cvs run atom`` no longer takes ``--config_profile`` and fails when ``CVS_CONFIG_PROFILE`` is set. Give each profile its own config file; a CVS 0.3.0 config with ``profiles`` runs its ``default_profile`` and warns. The shipped single-node DeepSeek-R1, Qwen 3.5, and GLM-5.2 ATOM configs are now ``_single_perf`` and ``_single_mtp3`` files, each with its own threshold file, so point ``--config_file`` at the one you ran before (``perf`` was the default).
- The ANC suites no longer write ``/etc/ld.so.conf.d/rocm.conf`` or run ``ldconfig`` on the nodes; ANC resolves its own ROCm library path. Remove a ``rocm.conf`` left by an earlier CVS run, and set ``ROCM_PATH`` or ``LD_LIBRARY_PATH`` in the cluster file ``env_vars`` if a node needed that linker entry.

Resolved issues
===============

- RCCL:

  - When an RCCL launch fails in ``rccl_perf``, ``rccl_regression``, or ``rccl_pairwise`` (including ``test_rccl_incremental``), the test failure, the per-case HTML row, and the Run Deck run card now show the exit code and the last lines of launcher output. Pairwise phase rows previously said only that the phase failed.
  - ``rccl_pairwise`` warns with the missing NIC and rank key and runs without a bus-bandwidth gate when no entry exists for a sub-run's total rank count; Phase 2 still applies ``pairwise_min_bw``. Missing-threshold failures in ``rccl_perf`` and ``rccl_regression`` now name the NIC and rank key and flat entry searched.
  - RCCL perf, regression, and pairwise write their result files with grep 3.8 or later on the head node. The rccl-tests output-flag check misread the newer grep's warning and passed the legacy ``-x`` flag, so recent rccl-tests builds wrote no results and the run failed reading them.
  - The RCCL Run Deck (``rccl_perf``, ``rccl_regression``, ``rccl_pairwise``) now shows FAIL whenever the pytest run fails, including dmesg errors and other failures that are not bandwidth checks. It shows PASS only when bus bandwidth or dip checks ran and the run passed, and RECORD when no check ran and nothing failed. It previously always showed RECORD.
  - ``rccl_perf``, ``rccl_regression``, and ``rccl_pairwise`` no longer fail on the libibverbs warning that the unused VMware ``libvmw_pvrdma`` provider could not be loaded, or on NCCL (NVIDIA Collective Communications Library) debug output when the env script sets ``NCCL_DEBUG=INFO``, so the bandwidth checks run on virtualized nodes and with debug logging on. Other RDMA provider load failures and ORTE (Open MPI Runtime Environment)/NCCL errors still fail the run.
  - RCCL with ``mpi_pml`` ``auto`` (the default) uses ``ob1`` instead of UCX when any node has AMD Pensando AINIC (``ionic_*``) RDMA devices. UCX's UD transport aborts every rank on AINIC nodes (``ud_ep.c: Fatal: UD endpoint unhandled timeout``, exit 134), and CVS 0.3.0 picked UCX whenever the OpenMPI build had it. ``mpi_pml`` ``ucx`` still forces UCX and logs a warning on AINIC nodes. When the RDMA device list cannot be read on a node, the NIC type check is skipped.
  - ``mpirun`` uses the cluster file's ``priv_key_file`` on port 22 as well as other ports. RCCL and other MPI runs on port 22 no longer fail with ``Permission denied (publickey)``.

- Containers and infrastructure:

  - Container names derived from ``{user-id}`` or the host login name are sanitized to characters Docker accepts, so logins containing ``+`` or ``@`` no longer prevent container launch.
  - Container launch no longer fails on hosts whose ``/dev/infiniband`` holds directories such as ``by-ibdev`` and ``by-path``. CVS passes through only the character devices there, so Docker no longer rejects the launch with "not a device node".
  - With ``"orchestrator": "container"``, a head-node command issued before the container is launched (or after it is torn down) now fails with ``No containers running. Call setup_containers() first.``, like other in-container commands, instead of running ``docker exec None`` on the head node.
  - rocm-smi JSON reads, including the GPU PCIe bus map used by ibperf and the host config checks, no longer fail when ROCm 10.1 or later prints its deprecation warning alongside the command output.
  - After CVS drops an unreachable node, tests that run a different command on each node now run each node's own command and report the dropped node as unreachable. Previously later nodes could run another node's command, managed-compute runs failed with a ``host_args`` ``ValueError``, and clusters larger than ``CVS_HOSTS_PER_SHARD`` left the dropped node out of the results. Results from ``exec`` and ``exec_cmd_list`` list reachable nodes in configured order, followed by unreachable nodes, so code that reads the first node's output still gets a reachable node.
  - Cluster file ``env_vars`` now reach the ANC suites, which run ANC under ``sudo`` and so never saw them. Set ``ROCM_PATH`` there when ROCm is not at ``/opt/rocm``; sudoers must permit ``env`` and ``printenv``, or CVS logs a warning and runs ANC unforwarded as before.
  - A cluster file ``env_vars`` entry whose name is not a valid environment variable name, or whose value is not a string, is skipped with a warning instead of being passed to the remote shell.
  - Config file validation errors — including preflight's cluster file check and the unresolved ``<changeme>`` error for cluster and config files — name the failing field without printing its value, which might be a credential.
  - ANC installation expands environment variables such as ``${ROCM_PATH}`` in ``exe_path`` entries before searching for the executable.

- Preflight:

  - Node Smoke Tier 2 (``tier2_perf``) and Tier 3 warn before launch and next to affected Node Smoke rows in the report when ``nccl_socket_ifname`` and cluster file ``env_vars.NCCL_SOCKET_IFNAME`` are both empty; set one of those fields on multi-homed nodes to avoid timeouts or low RCCL bandwidth. An empty Tier 1 ``gloo_socket_ifname`` follows ``nccl_socket_ifname``.
  - IFoE fabric admission accepts programmed half-station masks (for example ``000fff333000fff333``) by default: each station is checked against the ports its mask nibble enables (``f`` both ports, ``3`` the even port, ``c`` the odd port, ``0`` none), so a node no longer fails node health when every enabled port is UP. An enabled port that is DOWN or missing still fails. Set ``reject_partial_stations`` to ``true`` to restore the old strict behavior.
  - ``node_health`` admits a node whose driver publishes no UALink station mask, or names the attribute ``station_lane_en_bitmap``, checking the IFoE ports AFM reports instead of failing it. A mask that cannot be read, an inactive fabric, and a station policy stricter than the default still fail.
  - A check that stops with an error before recording a result is now reported as ``ERROR``, and Overall Status is ``FAIL``. It was previously listed as ``SKIPPED``, and the summary said the cluster was ready for performance testing. A check skipped by configuration still does not affect Overall Status.
  - Node Smoke with ``pip_install_mode`` set to ``minimal`` now installs numpy.
  - ``test_rdma_connectivity`` basic mode retries a failed pair on a new port. ``connectivity_check.rdma.port_retry_max`` sets the number of retries and ``connectivity_check.rdma.port_retry_gap`` the delay between them.

- Inference and training:

  - The shipped SGLang DeepSeek-R1 configs and the ``mi35x`` Qwen3.5 distributed config report model FLOPs utilization (MFU) from the model's active parameters (37B for DeepSeek-R1, 17B for Qwen3.5) instead of 671B, so their reported ``mfu`` is no longer 18 to 40 times too high. The DeepSeek-R1 ``mfu`` thresholds are scaled to match, so verdicts don't change.
  - Aorta ``aorta_single`` and ``aorta_distributed``:

    - Relative ``output_dir`` now resolves against the ``cvs run`` working directory, fixing artifact download failures under ``/aorta_results``.
    - In ``aorta_single`` script mode, ``multi_node.nproc_per_node`` or ``gpus_per_node`` sets ``NPROC``, and ``multi_node.master_addr`` or the head ``vpc_ip`` sets ``MASTER_ADDR``; set ``NCCL_SOCKET_IFNAME`` and ``GLOO_SOCKET_IFNAME`` in the sample to the data-plane interface.
    - Both suites fail before the benchmark starts when the visible GPU count is fewer than ranks per node, instead of crashing or hanging at launch.

  - The inference Run Deck shows RECORD, not FAIL, for a threshold spec of kind ``info``, such as ATOM's, and draws no gate, bar, or margin for it.
  - The interactive viewers of inference and training Run Decks show their tables, heatmap, and gate matrix when Chart.js cannot load, for example without internet access. They previously stopped with "Failed to load report JSON".
  - vLLM and ATOM with the vLLM or SGLang driver wait for the server log's startup line before starting the benchmark, so a server that is still starting — most often on a distributed run — no longer gets every request refused.
  - vLLM and SGLang send requests to the model named in ``server_params.engine_args.served_model_name`` when it is set, instead of always using the path from ``paths.model_path``.
  - vLLM and ATOM accuracy tasks no longer fail with ``Read-only file system`` when the models mount is read-only.
  - ATOM suites no longer require ``paths.hf_token_file`` when ``paths.model_path`` points to a local checkpoint.

- Health and TransferBench:

  - The health TransferBench ``healthcheck`` test now fails when TransferBench reports a failed sub-test or exits with an error. It previously passed, and only the Run Deck showed the failure.
  - The health TransferBench tests stop TransferBench on every node after each test, including when it times out, fails, or is interrupted, and before the first test. A timed-out or aborted run no longer leaves TransferBench holding the GPUs for later tests.
  - The health sample config's TransferBench schmoo ``32_cu_local_copy`` threshold is lowered so healthy MI300X nodes pass; configs copied from the old sample still fail and must lower ``32_cu_local_copy``.

- IB Perf, MORI, and other suites:

  - IB Perf: when a node pair is excluded, the remaining pairs no longer wait out the perftest timeouts or report extra failures for the excluded nodes. A node that runs a bandwidth test but returns no output now fails with ``Client did not complete`` instead of passing without a result.
  - MORI ``test_io_read`` and ``test_io_write`` run on two nodes, ``master_addr`` and the node after it in the cluster file, so they work with a cluster file that lists more than two nodes. They also pass MORI an IP address for each node; a cluster file that lists nodes by hostname failed the I/O tests before.
  - ``csp_qual_agfhc``: a node whose ``results.json`` cannot be read (missing file, SSH error, or empty read) now fails with a message naming the node and what the read returned, instead of reporting nonzero failed tests. The Run Deck cell shows the same reason.
  - ``test_install_agfhc`` no longer fails a node when a companion tool directory is missing (``TXB_PATH``, ``MINIHPL_PATH``, ``MEMROCKER_PATH``, ``FIREXS_PATH``, or ``AFIDSAG_PATH``). Those paths are still exported when AGFHC is launched.
  - AGFHC FireXS2 recipes no longer fail with ``libamdhip64.so.7`` not found on nodes where ROCm is not on the default linker path; set ``agfhc.env.ROCM_PATH`` to the ROCm install directory.
  - Platform ``test_check_dmesg_driver_errors`` reads kernel journal entries logged since the platform run started with ``journalctl -k``, so stale amdgpu events from before the run no longer fail healthy nodes. The user that runs CVS must be in the ``systemd-journal`` or ``adm`` group or have passwordless sudo for ``journalctl -k``; a node where neither applies fails the check as denied. A sudo rule that allows only ``dmesg`` must also allow ``journalctl -k``.
  - ``cvs list <suite>`` exits 1 with an error when ``--cluster_file`` or ``--config_file`` is not an existing file, and when the suite's test collection fails. It previously exited 0 in both cases. Plain ``cvs list`` warns on stderr that these flags are ignored.

Deprecated
==========

- The old vLLM, SGLang, and ATOM config keys are deprecated in favor of the shared inference config names in the vLLM, SGLang, and ATOM configuration references. A CVS 0.3.0 vLLM, SGLang, or ATOM config — including the ATOM ``params``, ``roles``, and ``profiles`` layout — and its threshold file still load with one warning naming each old key; wait and poll settings become the ``timeouts`` totals.
