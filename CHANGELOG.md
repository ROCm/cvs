# Changelog

All notable changes to ROCm Cluster Validation Suite (CVS) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - Unreleased

### Added

- `cvs list -l` and `cvs config list -l` filter suites and sample configs by platform, scheduler, suite or model, and show each suite's support status; beta and preview suites need `CVS_BETA=1` or `CVS_PREVIEW=1`. See the CLI reference.
- `cvs config copy -l` copies the sample configs for a suite, GPU or model, with their threshold files.
- Platform `host_configs_cvs` adds six host readiness tests: `test_gpu_idle_state`, `test_host_kernel_params`, `test_host_os_tuning`, `test_host_persistent_env`, `test_host_inventory` and `test_host_platform_extras`. They read new optional `host.idle_state`, `host.kernel_params`, `host.os_tuning`, `host.env`, `host.inventory` and `host.platform_extras` sections in the platform config, and a missing or disabled section skips its test. `host.inventory.sku_profiles` compares each node with its hardware profile and writes the inventory as JSON to the run directory. Existing configs run unchanged. See the platform configuration reference.
- PyTorch Vision training suites `pytorch_vision_single` and `pytorch_vision_distributed` run eleven vision workloads (W1 to W11), from ResNet-50 classification to Qwen2.5-VL fine-tuning, on one node or across nodes. Configs are under `cvs/input/config_file/training/pytorch_vision/` and image recipes under `build_tools/pytorch_vision/`; `training.harness`, `training.task` and `training.task_options` select the workload. See the PyTorch Vision configuration reference.
- PyTorch LLM training suites `pytorch_training_single` and `pytorch_training_distributed` train HuggingFace language models (Llama, DeepSeek-V2-Lite, Mixtral, Qwen, GPT-OSS) with FSDP2 and optional tensor parallelism. Configs are under `cvs/input/config_file/training/pytorch_training/` and the image recipe under `build_tools/pytorch_training/`. See the PyTorch Training configuration reference.
- The GPU metric poll records `gpu.max_used_vram`, the largest single-device used memory per poll (see `cvs/lib/utils/docs/gpu-metrics.md`), for suites that report per-GPU peak memory.
- RCCL `mpi_params.mpi_extra_args` (list of strings) adds arguments, such as extra `--mca` settings, to the `mpirun` command on bare-metal and container runs. It is ignored with a warning under SLURM/Spur managed compute.
- Container runs accept `runtime.args.exclude_default_caps` and `runtime.args.exclude_default_security_opts`, which drop entries from the built-in `cap_add` and `security_opt` defaults for hosts whose container policy denies them (for example `SYS_ADMIN`). Entries you list in `cap_add` and `security_opt` are still honored, and behavior is unchanged when the keys are unset. A policy that rejects `--privileged` also needs `privileged: false`.
- Every Run Deck's run card shows the GPU model and ROCm version of the nodes the suite ran on. Nodes that differ are listed with their node counts, and a value that cannot be read shows as unknown without affecting the result.
- New `topology_validation` suite (`cvs run topology_validation`, config `topology/topology_config.json`) checks GPU-to-NIC pairing, backend-NIC cabling, cross-node RDMA bandwidth and switch proximity, configurable via `coverage`, `flag_below_pct_of_median` and the `CVS_TOPO_*` environment variables. See the topology configuration reference.
- `install_mori` builds MoRI from `git_url` at `git_ref` into `mori_dir`, using the MORI config, before `mori_benchmark_test` runs. In container mode it needs `container.lifetime` `persistent` or `no_launch`. The MORI run card shows the built commit.
- Training (jaxmaxtext, megatron, torchtitan, pytorch_vision, pytorch_training) and inference (vLLM, SGLang, ATOM, xDiT) suites run a `test_support_matrix_gate` stage after the container launches that stops the run when the framework/model is unsupported on the detected GPU architecture or ROCm version (for example MXFP4 on MI300X/MI325X). Support is declared in `cvs/lib/support_matrix/{training,inference}_support_matrix.json`. Set `CVS_SUPPORT_MATRIX_GATE=OFF` to log violations and continue instead of stopping; a framework or model with no entry runs unchecked. See `cvs/lib/support_matrix/README.md`.
- SGLang single, distributed, and disaggregated suites detect the image in the container and use its cuda-graph flags, proxy router, and benchmark module, so both the ROCm 10 `sgl-dev` v0.5.23 images and older images run with the same config.
- The SGLang suites can run `deepseek-ai/DeepSeek-V4-Flash-Base` on one node or disaggregated across two, on MI300X/MI325X (`mi3xx_sglang_deepseek_v4_flash_{single,disaggregated}.json`) and MI350X/MI355X (`mi35x_sglang_deepseek_v4_flash_{single,disaggregated}.json`). The TP=8 thresholds are starting values and are not enforced.
- The `sglang_distributed` suite runs wide expert parallelism when `server_params.ep` is `true` and `server_params.dp` equals `server_params.tp`, with a `test_wide_ep_preflight` stage before launch. New `mi{3xx,35x}_sglang_deepseek_v4_flash_distributed.json` configs use it; see the SGLang configuration reference. `vllm_distributed` runs it when `server_params.ep` is `true` and `server_params.dp` is above 1, with a `test_wide_ep_mori` stage that checks every node's container can import `mori` and fails if one cannot, so the image must ship `amd_mori`. The new `mi3xx_vllm_deepseek-v4-flash_base_distributed.json` config uses it; see the vLLM configuration reference.
- The `vllm_disagg_distributed` suite serves prefill and decode on separate hosts behind a proxy, splitting the cluster hosts evenly between the roles, with separate prefill, decode and proxy launch stages, per-role ports and engine arguments in `server_params` (`prefill_port`, `decode_port`, `prefill_engine_args`, `decode_engine_args`), and a `kv_transfer_backend` of `mooncake`, `mori` or `nixl`. With `mori`, a stage fails the run before launch if a node's container cannot import `mori`, so the image must ship `amd_mori`. The new `mi3xx_vllm_deepseek-r1-0528_fp8_disaggregated.json` config uses it; see the vLLM configuration reference.
- vLLM and SGLang configs carry an optional top-level `hf_id`, the Hugging Face repo ID of the model, for the hardware support matrix. Set it whenever your config names a model.
- SGLang configs take `timeouts.server_ready_s`, the seconds to wait for the server to come up; unset, the wait is as in 0.3.0.
- Every Run Deck records when the run started and finished, its elapsed time, and the nodes used by the suite (or the cluster file's node set when the suite does not supply one), in the run card and in the Run Deck JSON (`provenance.run_started_at`, `run_finished_at`, `run_elapsed_s`, `run_nodes`, `run_node_count`). A `vllm_disagg_distributed` Run Deck also lists the prefill and decode nodes (`provenance.prefill_nodes`, `decode_nodes`).
- `cvs consolidate-report` combines the Run Decks found under one or more run directories, in run folders and in `cvs run` zip bundles, into one zip with an overview page, a page for each suite with its results and charts, a `summary.json` with the collection verdict, and every included run's files; the latest run of each suite sets that suite's verdict. Run Deck JSON now records `suite_stem`, `area`, and `generated_at_utc`, which the report uses for suite identity, grouping, and rerun order.
- ibperf runs the acceptance guide's three network paths (`gpu_switch_gpu`, `nic_switch_nic`, `loopback`) when `ibperf.path_type_list` lists them, each reported separately. `ibperf.path_bars` gates `ib_write_bw` per path and NIC link speed on the peak across the sweep, and `ibperf.sweep_mode` `all` runs one perftest `-a` sweep. See the IB Perf configuration reference.
- New `rccl_acceptance` suite runs the AMD Instinct System Acceptance guide's multi-node RCCL test: the guide's collectives on every cluster node, in cycles, for the guide's duration. It needs a config with `"profile": "acceptance"` (`rccl/rccl_acceptance_config.json`), which fixes the guide's values and fails on a config that changes them. `ib_perf_bw_test` takes the same profile in `ibperf/ibperf_acceptance_config.json`, running the guide's five OFED tests over its three paths with its bars, for the guide's time per test.
- Preflight `connectivity_check.ifoe.aifm_mode` selects how AIFM programs the scale-up fabric, for platforms where it runs out of band and no host node agent exists.
- Platform `version_compatibility_check` compares component versions across nodes (drift), against a version matrix, and against expected values, and reports each check separately in the page, the terminal summary and the Run Deck. Drift always runs; set `version.version_matrix_file` and `version.expected_values_file` to turn on the other two, using the templates in `input/config_file/version_matrix/`.
- ANC suites append the options in the new `anc.extra_args` config field to every `anc.py` call; see the ANC configuration reference.
- ANC installation expands `${AMDTOOLS_PATH}`, `${ROCM_PATH}` and other variables in content `exe_path` entries before checking them, instead of reporting directories that exist as missing.

### Changed

- `cvs run` stops when the suite is unsupported on the GPU or scheduler it runs on, or needs `CVS_BETA=1` or `CVS_PREVIEW=1`. Set `CVS_SUITE_GATE=OFF` to run anyway.
- RVS:
  - `install_rvs` installs RVS from `stable.repo.amd.com` (`amdrocm10-rvs`, under `/opt/rocm/extras-10`) on ROCm 10 or newer. ROCm 7.x keeps the previous repository.
  - The package install needs root or passwordless sudo and `apt-get` on every node. When a node lacks either, `install_rvs` logs which node and why, and installs the tarball instead. Set `rvs.tarball_url` to choose that tarball on ROCm 10 and newer, and `rvs.tarball_sha256` to have it checked before it is extracted.
  - The tarball is extracted under `/opt/rocm/extras-<ROCm major>` when every node has passwordless sudo, and under `git_install_path` on every node when one does not.
  - `install_rvs` and `rvs_cvs` stop when the nodes report different ROCm major versions. Align the nodes to one ROCm major, or set `rocm_path`.
  - `rvs_cvs` finds `rvs` under `rvs.path`, then `/opt/rocm/extras-<ROCm major>/bin`, the ROCm `bin` and `git_install_path/bin`, and runs it with that directory on `PATH` and the matching ROCm libraries on `LD_LIBRARY_PATH`. It stops and names the libraries when `rvs` cannot load them. `rocm_runtime_lib_path` is now an optional prefix placed before those paths; leave it empty unless you load libraries from somewhere else.
- Report cells for `kind: info` thresholds no longer fail on a missing `value`; they show no bar or margin.
- SGLang sample configs name the `rocm/sgl-dev` v0.5.23 images as the `_image_example`, and the disaggregated samples no longer add `--disable-custom-all-reduce` and `--disable-overlap-schedule`. The `mi3xx` disaggregated samples set `server_params.kv_transfer_backend` to `mori`; set it to `mooncake` for SGLang's default.
- Run Decks and their interactive viewers use the AI Lab look: colours, a CVS header, and status marks. Decks and their viewers also offer a light theme from the header toggle. Deck content and JSON are unchanged.
- Platform `test_check_be_nic_link_speed` and preflight `test_interface_name_consistency` require an exact backend NIC count per node (`backend_nic_count` in the host config, `connectivity_check.rdma.expected_nic_count` in preflight) instead of comparing nodes with each other. Host-config auto-detect leaves out the management NIC. Configs with `nic_link_interfaces: []` must set `backend_nic_count`; a count that differs from the length of the interface list fails.
- Preflight `test_ifoe_l2_connectivity`: full-mesh IFoE L2 ping deduplicates symmetric bidirectional accelerator pairs into a balanced tournament schedule and runs each source BDF's ping queue in parallel inside the per-node ScriptLet batch, which shortens the full-mesh L2 ping run.
- RCCL:
  - Perf, regression and pairwise enforce `results` bus-bandwidth thresholds by default. `cvs_params.verify_bus_bw` defaults to `"True"`, an absent `bus_bw_tolerance` means 1.0, and the sample sweep and default `end_msg_size` end at `8g`; set `verify_bus_bw` to `"False"` for runs that should not be gated, and remove `17179869184` thresholds from configs ending at `8g`.
  - `rccl_config.json` has single-node (8-rank) `all_reduce` bars so a default `rccl_pairwise` run no longer stops at Phase 0; they are calibration values, not guide bars. Other GPU/NIC combinations must add an `all_reduce_perf-float-8` entry for `rccl_perf` and `rccl_regression` to pass with `verify_bus_bw` on. No `results.connectx` entries are shipped for 2 or more nodes: ConnectX users add their own.
  - `rccl_perf`, `rccl_regression` and `rccl_acceptance` no longer stop the `ufw` firewall on the nodes. With the flag left off, CVS warns for each node where `ufw` is active and does not stop it. Set `cvs_params.disable_firewall` to `"True"` to stop it, as 0.3.0 did on nodes with passwordless sudo.
- Inference (vLLM, SGLang):
  - vLLM results, Run Decks and threshold files name five metrics with the statistic first: `p50_queue_time_ms`, `p95_queue_time_ms`, `p50_prefill_time_ms`, `p95_prefill_time_ms` and `p50_decode_throughput`. SGLang results, Run Decks and threshold files use the shared metric names, such as `output_throughput` and `success_rate` (was `goodput`). Old names in a threshold file still load, with the deprecation warning below, and an SGLang Run Deck JSON from 0.3.0 shows as an incompatible previous-run baseline.
  - A vLLM config, and any config or cluster file checked at startup, stop on a field that still holds a placeholder (`<changeme>` or a variant such as `<changeme-models-mount>`, `<auto-detect>`, `<detect>`) and name every such field, not only the first. With checkpoint testing off, Megatron and TorchTitan exempt only the checkpoint volume; another unfilled volume now stops the run instead of being dropped.
  - The shipped vLLM configs and threshold files use the shared inference config names. Each value to fill is a bare `<changeme>`, and the volume entries have a `_volumes_example` sibling showing sample values. They run one lm-eval task, `gsm8k_flex`; `gsm8k_strict` and `gsm8k_stderr`, which never gated, are gone. The multinode configs no longer set `NCCL_IB_HCA` to `rdma0` through `rdma7`; CVS discovers the HCAs on each node unless you set it.
  - A vLLM or SGLang config with an empty `threshold_json` records every metric without gating and logs a warning. 0.3.0 used the only `*threshold.json` next to the config, and failed when there was none or more than one; set `threshold_json` to keep gating.
  - A vLLM or SGLang config that sets something its suite does not run yet fails at load with a not-implemented error naming each field. So does an SGLang threshold on a metric SGLang doesn't report in that mode.
  - SGLang configs and threshold files use the shared inference config names, and the test module, not the config, picks single, distributed or disaggregated mode. Threshold specs take `min`, `max` or `info`, lm-eval bars sit under `accuracy.lm_eval` and NIAH bars under `accuracy.custom_eval`; `within` and `min_ratio` fail at load, so rewrite them as a `min` or `max` bound. A single-node SGLang config must set `server_params.nnodes` to 1. A disaggregated config names its KV-transfer backend in `server_params.kv_transfer_backend`; a 0.3.0 config keeps the backend its flags set, or Mooncake.
  - vLLM threshold specs take a `min`, `max` or `info` kind, and `info` records a metric without gating it. A vLLM or SGLang threshold cell records each metric the shipped vLLM threshold files gate but that cell leaves out, as `info`, without gating it; an SGLang cell fails when its client doesn't print one of those metrics. In accuracy thresholds, `within` and `min_ratio` fail at load, so rewrite them as a `min` or `max` bound. A quoted accuracy value such as `"0.75"` still loads as a number, with the deprecation warning.
- The shipped MORI config sets `mori_dir` to `/home/{user-id}/INSTALL/mori` and `container.lifetime` to `persistent`, so `install_mori` works with it as shipped. It also mounts the host Broadcom Thor2 `libbnxt_re-rdmav34.so` and `libibverbs.so.1`; delete those mounts on nodes without Thor2. Its `QP_COUNT:1` `io_read` and `io_write` thresholds are set for one queue pair on MI355X with AINIC instead of repeating the `QP_COUNT:8` bars, which one queue pair does not reach there; configs copied from the 0.3.0 sample keep the old bars, so copy the new ones into them for AINIC nodes. On Broadcom Thor2, keep the `QP_COUNT:8` bars for `QP_COUNT:1`.
- The preflight TransferBench multi-rank smoketest now refuses to launch, naming `CVS_HOSTS_PER_SHARD`, when the parallel layer cannot start every rank at once, instead of hanging until its timeout.
- Run Deck status-matrix cells show the reason a node was skipped or excluded where they previously showed only a status chip. Cells marked not applicable keep the suite's own wording instead of a fixed message, and an item that is skipped, excluded or warned shows the message attached to it; a passing item still shows none. This affects every suite's deck.
- `cvs exec` and `cvs scp` expand `{user-id}` in the cluster file like `cvs run`, exit naming the field when a `<changeme>` remains, and exit with a clear message when `priv_key_file` does not exist. The `cluster.json` and `cluster_container.json` samples mark node and head-node addresses with `<changeme>` (was `{xx.xx.xx.xx|hostname}`), so an unedited copy stops at startup.
- The health sample config installs TransferBench `v1.71.01` (was `v1.67.00`), which fixes timing and DMA measurement errors in the older release. TransferBench results can differ from earlier runs; configs that set `transferbench.git_tag` keep their version.
- ibperf:
  - The sample config sets `gid_index` to `"auto"` (was `"3"`, which is empty on AINIC NICs). Configs copied from the 0.3.0 sample keep `"3"`; set `"auto"` or your NICs' index.
  - The sample config sweeps up to 8 MiB (`msg_size_list` ends at 8388608), so a run takes longer, and no longer ships `expected_results` placeholders; set `expected_results` for the per-size thresholds you want. Its `path_bars` gate `ib_write_bw` only when `verify_bw` is on.
- `cvs run atom` reads the shared inference config names, as vLLM does: `server_params`, `benchmark_params`, `timeouts`, `accuracy` and `thresholds`, plus an `atom` block for `driver`; the multinode master is the first host in the cluster file. There is no `gpu_arch` field: the Run Deck takes the GPU from the `{gpu}_atom_*` config file name, and the results table leaves its GPU column blank. A config that sets something ATOM does not run yet fails at load with a not-implemented error naming each field. ATOM results, the results table and the Run Deck use the shared metric names, with no `client.` or `gpu.` prefix: `output_throughput_per_gpu` (was `output_tput_per_gpu`), `scaling_efficiency_pct` (was `scaling.efficiency_pct`), `spec_acceptance_rate`, `mtp_quality.empty_or_repeat_ratio` and `mtp_quality.chat_template_match` (were `mtp.acceptance_rate`, `mtp.empty_or_repeat_ratio` and `accuracy.chat_template_ok`), and `pass_rate` for a NIAH entry (was `accuracy.niah_pass_rate__<id>`). Scripts that read ATOM result JSON must use the new names. The shipped ATOM configs and threshold files use the same shape, with a bare `<changeme>` in each value to fill.
- Running a suite with a config file that is missing, unreadable, not valid JSON, or lacks the suite's section (or has a non-object section) now exits with a message naming the problem, instead of a traceback or `KeyError`.
- `cvs config copy` accepts a root prefix such as `config_file/` or `cluster_file/`, as `cvs config list` does.

### Fixed

- The shipped SGLang DeepSeek-R1 configs and the `mi35x` Qwen3.5 distributed config report MFU from the model's active parameters (37B for DeepSeek-R1, 17B for Qwen3.5) instead of 671B, so their reported `mfu` is no longer 18 to 40 times too high. The DeepSeek-R1 `mfu` thresholds are scaled to match, so verdicts don't change.
- Aorta `aorta_single` and `aorta_distributed`: relative `output_dir` now resolves against the `cvs run` working directory, fixing artifact download failures under `/aorta_results`. In `aorta_single` script mode, `multi_node.nproc_per_node` or `gpus_per_node` sets `NPROC`, and `multi_node.master_addr` or the head `vpc_ip` sets `MASTER_ADDR`; set the sample `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` fields to the data-plane interface. Both suites fail before the benchmark starts when `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` in the config, or the GPUs visible inside the container, are fewer than ranks per node, instead of crashing or hanging at launch.
- When an RCCL launch fails in `rccl_perf`, `rccl_regression` or `rccl_pairwise` (including `test_rccl_incremental`), the test failure, the per-case HTML row and the Run Deck run card now show the exit code and the last lines of launcher output. Pairwise phase rows previously said only that the phase failed.
- Preflight Node Smoke Tier 2 (`tier2_perf`) and Tier 3 warn before launch and next to affected Node Smoke rows in the preflight report when `nccl_socket_ifname` and cluster file `env_vars.NCCL_SOCKET_IFNAME` are empty; set one of those fields on multi-homed nodes to avoid timeouts or low RCCL bandwidth. An empty Tier 1 `gloo_socket_ifname` follows `nccl_socket_ifname`.
- `rccl_pairwise` warns with the missing NIC/rank key and runs without a bus-bandwidth gate when no entry exists for a sub-run's total rank count; Phase 2 still applies `pairwise_min_bw`. Missing-threshold failures in `rccl_perf` and `rccl_regression` now name the NIC/rank key and flat entry searched.
- RCCL perf, regression and pairwise write their result files with grep 3.8 or later on the head node. The rccl-tests output-flag check misread the newer grep's warning and passed the legacy `-x` flag, so recent rccl-tests builds wrote no results and the run failed reading them.
- Container launch no longer fails on hosts whose `/dev/infiniband` holds directories such as `by-ibdev` and `by-path`. CVS passes through only the character devices there, so Docker no longer rejects the launch with "not a device node".
- MORI `test_io_read` and `test_io_write` run on two nodes, `master_addr` and the node after it in the cluster file, so they work with a cluster file that lists more than two nodes. They also pass MoRI an IP address for each node; a cluster file that lists nodes by host name failed the I/O tests before.
- Cluster file `env_vars` now reach the ANC suites, which run ANC under `sudo` and so never saw them. Set `ROCM_PATH` there when ROCm is not at `/opt/rocm`; sudoers must permit `env` and `printenv`, or CVS logs a warning and runs ANC unforwarded as before.
- A cluster file `env_vars` entry whose name is not a valid environment variable name, or whose value is not a string, is skipped with a warning instead of being passed to the remote shell.
- The inference Run Deck shows RECORD, not FAIL, for a threshold spec of kind `info`, such as ATOM's, and draws no gate, bar or margin for it.
- The interactive viewers of inference and training Run Decks show their tables, heatmap, and gate matrix when Chart.js cannot load, for example without internet access. They previously stopped with "Failed to load report JSON".
- The RCCL Run Deck (`rccl_perf`, `rccl_regression`, `rccl_pairwise`) shows FAIL whenever the pytest run fails, including dmesg errors and other failures that are not bandwidth checks. It shows PASS only when bus bandwidth or dip checks ran and the run passed, and RECORD when no check ran and nothing failed. It previously always showed RECORD.
- Preflight:
  - IFoE fabric admission accepts programmed half-station masks (for example `000fff333000fff333`) by default: each station is checked against the ports its mask nibble enables (`f` both ports, `3` the even port, `c` the odd port, `0` none), so a node no longer fails node health when every enabled port is UP. An enabled port that is DOWN or missing still fails the node, and the reduced-fabric warning reports full, half and disabled stations. Set `reject_partial_stations` to `true` to restore the old strict behavior.
  - `node_health` admits a node whose driver publishes no UALink station mask, or names the attribute `station_lane_en_bitmap`, checking the IFoE ports AFM reports instead of failing it. A mask that cannot be read, an inactive fabric, and a station policy stricter than the default still fail.
- `csp_qual_agfhc`: a node whose `results.json` cannot be read (missing file, SSH error or empty read) now fails with `results.json could not be read on node <node>` and what the read returned, instead of reporting nonzero failed tests. The Run Deck cell shows the same reason.
- After CVS drops an unreachable node, tests that run a different command on each node run each node's own command and report the dropped node as unreachable. Previously later nodes could run another node's command, managed-compute runs failed with a `host_args` `ValueError`, and clusters larger than `CVS_HOSTS_PER_SHARD` left the dropped node out of the results. Results from `exec` and `exec_cmd_list` list reachable nodes in configured order, followed by unreachable nodes, so code that reads the first node's output still gets a reachable node.
- Preflight: a check that stops with an error before it records a result is reported as `ERROR`, and Overall Status is `FAIL`. It was previously listed as `SKIPPED`, and the summary said the cluster was ready for performance testing. A check skipped by configuration still does not affect Overall Status.
- `test_install_agfhc` no longer fails a node when a companion tool directory is missing (`TXB_PATH`, `MINIHPL_PATH`, `MEMROCKER_PATH`, `FIREXS_PATH`, or `AFIDSAG_PATH`). Those paths are still exported when AGFHC is launched.
- The health TransferBench `healthcheck` test fails when TransferBench reports a failed sub-test or exits with an error. It previously passed, and only the Run Deck showed the failure.
- The health TransferBench tests stop TransferBench on every node after each test, including when it times out, fails or is interrupted, and before the first test. A timed-out or aborted run no longer leaves TransferBench holding the GPUs for later tests.
- ibperf: when a node pair is excluded, the remaining pairs no longer wait out the perftest timeouts or report extra failures for the excluded nodes. A node that runs a bandwidth test but returns no output now fails with `Client did not complete` instead of passing without a result.
- The health sample config's TransferBench schmoo `32_cu_local_copy` threshold is lowered so healthy MI300X nodes pass; configs copied from the old sample still fail and must lower `32_cu_local_copy`.
- rocm-smi JSON reads, including the GPU PCIe bus map used by ibperf and the host config checks, no longer fail when ROCm 10.1 or later prints its deprecation warning with the command output.
- With `"orchestrator": "container"`, a head-node command issued before the container is launched (or after it is torn down) now fails with `No containers running. Call setup_containers() first.`, like other in-container commands, instead of running `docker exec None` on the head node.
- RCCL `rccl_perf`, `rccl_regression` and `rccl_pairwise` no longer fail on the libibverbs warning that the unused VMware `libvmw_pvrdma` provider could not be loaded, or on NCCL debug output when the env script sets `NCCL_DEBUG=INFO`, so the bandwidth checks run on virtualized nodes and with debug logging on. Other RDMA provider load failures and ORTE/NCCL errors still fail the run.
- Config file validation errors, including preflight's cluster file check, and the unresolved `<changeme>` error for cluster and config files name the failing field without printing its value, which can be a credential.
- `cvs list <suite>` exits 1 with an error when `--cluster_file` or `--config_file` is not an existing file, and when the suite's test collection fails, such as a config that cannot be loaded. It previously exited 0 in both cases. Plain `cvs list` warns on stderr that these flags are ignored.
- vLLM, and ATOM with the vLLM or SGLang driver, wait for the server log's startup line before they start the benchmark, so a server that is still starting, most often on a distributed run, no longer gets every request refused.
- Platform `test_check_dmesg_driver_errors` reads kernel journal entries logged since the platform run started with `journalctl -k`, so stale amdgpu events from before the run no longer fail healthy nodes. The user that runs CVS must be in the `systemd-journal` or `adm` group or have passwordless sudo for `journalctl -k`; a node where neither works fails the check as denied, so a sudo rule that allows only `dmesg` must add `journalctl -k`.
- `mpirun` uses the cluster file's `priv_key_file` on port 22 as well as other ports. RCCL and other MPI runs on port 22 no longer fail with `Permission denied (publickey)`.
- RCCL with `mpi_pml` `auto` (the default) uses `ob1` instead of UCX when any node running ranks for this job has AMD Pensando AINIC (`ionic_*`) RDMA devices. UCX's UD transport aborts every rank on them (`ud_ep.c: Fatal: UD endpoint unhandled timeout`, exit 134), and 0.3.0 picked UCX whenever the OpenMPI build had it. `mpi_pml` `ucx` still forces UCX and logs a warning on AINIC nodes; the NIC check is skipped when it cannot be read.
- Preflight `test_rdma_connectivity`: `basic` mode retries a pair on a new port when its server could not listen (`connectivity_check.rdma.port_retry_max`, `port_retry_gap`), as `full_mesh` already did, and `full_mesh` port retries and per-node script uploads to a shared home directory no longer fail.
- AGFHC FireXS2 recipes no longer fail with `libamdhip64.so.7: cannot open shared object file` on nodes where ROCm is not in the system linker path: the launcher exports `ROCM_PATH` (probing for the newest `/opt/rocm/core-X.Y` whose `lib` directory provides a valid `libamdhip64.so.7`, then any `libamdhip64.so*`, else `/opt/rocm`), appends `$ROCM_PATH/lib` after inherited `LD_LIBRARY_PATH` when `ldconfig` does not already resolve `libamdhip64.so.7`, and logs the chosen `ROCM_PATH`. Set `agfhc.env.ROCM_PATH` to override unconditionally.
- Preflight Node Smoke: `pip_install_mode` `minimal` installs `numpy` in a separate step (trying `torch_pip_index_url` first and falling back to the default pip index) without reinstalling an already-valid `torch`, so Tier 3 no longer fails with `Numpy is not available`. `skip` and `requirements` modes are unchanged.
- SGLang accuracy checks score a `min` threshold as a strict floor, so a model that scores above its HellaSwag or GSM8K bar passes instead of failing for exceeding the old symmetric 5% tolerance band. Because `tolerance_frac` is no longer applied to `min` floors, scores below the floor that previously passed within the 5% band (for example, 0.67 against a 0.70 floor) now fail; adjust floors that relied on that margin. `enforce_thresholds` stays a performance-only switch.
- `runtime.args.entrypoint` sets `docker run --entrypoint` for the long-running container. Unset keeps the image's own entrypoint as before; `""` clears it so `sleep infinity` is PID 1, which the official vLLM images need because their entrypoint is `vllm serve` and the keep-alive command became server arguments; any other value is a wrapper that runs first.
- Container names taken from `{user-id}` or the login name are coerced into the characters docker accepts, so users whose login contains `+` or `@` can run container suites.
- `sglang_single`, `sglang_distributed` and `sglang_disagg_pd` readiness polls fail within one poll interval when the server process has exited (bad flag, missing model, OOM), quoting the last 30 log lines; before, the poll waited up to 16 x 120 s for a ready line that could never appear. The launch command records the server PID next to its log (`<server.log>.pid`), as the vLLM suites do.
- vLLM suites address the server by `server_params.engine_args.served_model_name` when it is set (the first name when it is a list), so the smoke probe, the benchmark client and the accuracy tasks ask for the name the server exposes; the tokenizer still loads from `server_params.model`.
- Inference accuracy tasks (vLLM, ATOM) resolve any Hub-ID tokenizer to its local snapshot under `paths.models_dir` and then point `HF_HOME` (`paths.log_dir/accuracy/hf-cache`) and `HF_HUB_CACHE` (`paths.log_dir/accuracy/hf-cache/hub`) at writable paths, so `datasets >= 3.0` Hub downloads no longer fail on a read-only models mount; an `HF_HOME`, `HF_DATASETS_CACHE`, or custom writable `HF_HUB_CACHE` set in `container.env` still wins.
- ATOM suites no longer require `paths.hf_token_file` when `server_params.model` is a local checkpoint path; a Hugging Face hub id still does.

### Deprecated

- The old vLLM, SGLang and ATOM config keys are deprecated in favor of the shared inference config names in the vLLM, SGLang and ATOM configuration references. A 0.3.0 vLLM, SGLang or ATOM config, including the ATOM `params`, `roles` and `profiles` layout, and its threshold file still load with one warning naming each old key; its wait and poll settings become the `timeouts` totals.

### Removed

- SGLang no longer loads configs older than 0.3.0 (a top-level `config` or `container_image`, or a 0.2.x `server_params` without `tensor_parallelism`); rewrite them from a shipped sample. A 0.3.0 SGLang config that sets a disaggregated role port, `backend`, `data_set_name`, a NIAH timeout or an lm-eval `tolerance_frac` to anything but its default, or a `sweeps` entry that sets `peak_gpu_tflops`, `model_num_params` or `enforce_thresholds`, fails at load, naming the key; remove the key, and set those three once for the whole config.
- An ATOM config that sets `benchmark_params.reuse_server_across_sweep` to `false`, `platform.gpu_metrics_poll` to `false`, or `functional.api_smoke` or `functional.health_check` to `false` fails at load and names the key. The job now always reuses the server across the sweep and always runs these checks, including the kernel-log scan, so delete the key or set it to the value it always ran with. `platform.dmesg_scan` is dropped at either value.
- `cvs run atom` no longer takes `--config_profile` and fails when `CVS_CONFIG_PROFILE` is set. Give each profile its own config file; a 0.3.0 config with `profiles` runs its `default_profile` and warns. The shipped single-node DeepSeek-R1, Qwen 3.5 and GLM-5.2 ATOM configs are now `_single_perf` and `_single_mtp3` files, each with its own threshold file, so point `--config_file` at the one you ran before (`perf` was the default).
- The ANC suites no longer write `/etc/ld.so.conf.d/rocm.conf` or run `ldconfig` on the nodes; ANC resolves its own ROCm library path. Remove a `rocm.conf` left by an earlier CVS run, and set `ROCM_PATH` or `LD_LIBRARY_PATH` in the cluster file `env_vars` if a node needed that linker entry.

## [0.3.0] - 2026-11-02

### Added

- `cvs run atom` can run `zai-org/GLM-5.1-FP8` with the vLLM driver on one mi3xx node (`mi3xx_atom_vllm_glm-5.1_fp8_single`, TP8) or two nodes (`mi3xx_atom_vllm_glm-5.1_fp8_distributed`, TP8, PP2). Thresholds stay unenforced.
- Run Deck for most suites: health, platform, preflight, ibperf, MORI, ANC, ARC, RCCL, training and inference runs write a Run Deck beside the pytest HTML report. Install suites do not.
- `cvs run` supports Slurm and SPUR: launch it with `srun` or `spur run`, and supported suites run without passwordless SSH.
- ibperf:
  - vPOD-aware node pairing (`ibperf.pairing_mode`).
  - With `"orchestrator": "container"`, the install and test suites run inside the container. See the IB Perf page for the container settings they need.
- RCCL:
  - Scale-up bandwidth references (`cvs_params.fabric`).
  - Bus-bandwidth tolerance (`cvs_params.bus_bw_tolerance`, default `0.95`).
  - Perf and regression compare the reported topology with the launched topology (`cvs_params.topology_check`, default `warn`).
  - Perf and regression can scan each node's dmesg between that test's start and end markers (`cvs_params.dmesg_during_test`, default `"False"`).
  - The sample config gates scale-out `all_reduce_perf` at the published MI350X/MI355X acceptance bar in `results.thor`; MI300X clusters must override those entries. `verify_bus_bw` remains `"False"` by default.
  - Single-node 8-GPU guide configs `mi300x_rccl_single_node_config.json` and `mi350x_rccl_single_node_config.json`.
- Platform `test_check_be_nic_link_speed` checks backend NIC link speed against `nic_link_speed` (default `400000` Mb/s). Existing configs fail on NICs running at another speed, or on a node with fewer backend NICs unless `nic_link_interfaces` is set.
- Platform host config `fw_dict` includes `PLDM_BUNDLE`. Set it to the version reported by `amd-smi firmware` before the GPU firmware check; the check looks up every firmware ID `amd-smi` reports.
- Platform `test_check_ifoe_sw_details` reports the host IFoE/AFM device firmware (`afmctl show device`) and `ifoe` kernel module (`modinfo ifoe`) versions per node. Set the optional `ifoe_fw_version` / `ifoe_kmod_version` to require an exact match; leave them blank to record the detected version. Nodes without IFoE report NA.
- Primus Megatron configs accept `train_params.primus_cli_overrides` as either a raw CLI string or a JSON object rendered as `--key value` pairs. Primus 405B auto-splits decoder first/last pipeline layers from `train_params.pipeline_parallelism` when needed.

### Changed

- The CVS container image runs as a non-root user (`cvs`, UID/GID 1000) instead of root. Build with `--build-arg CVS_USER/CVS_UID/CVS_GID` set to your head-node user so mounted SSH keys and workspaces stay accessible, and re-own workspace directories written by an older image.
- vLLM configs that set `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` in `container.env` now fail to load; set `paths.hf_token_file` instead, on a path mounted in the container on each node.
- ATOM reads the Hugging Face token from `paths.hf_token_file` and mounts that file read-only in the container. The file must exist and be non-empty on every node. If that mount is missing inside the container, the server env script fails instead of starting the server without a token. `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, and `HUGGINGFACE_HUB_TOKEN` in the container environment are dropped.
- ibperf's install check and the cluster health monitor require `amd-smi` for GPU discovery. The GPU PCIe bus map shared by ibperf's GPU-NIC pairing and the platform host config check reads `rocm-smi` when present and only falls back to `amd-smi` when `rocm-smi` is absent; the platform check (`test_check_gpu_pcie_speed_width`) now fails, instead of passing without checking a link, when neither tool reports any GPU.
- ibperf:
  - A node with no partner in the discovered NIC set fails and is excluded, instead of running as a server with no client.
  - Each node's perftest binary must support ROCm DMA-BUF, unless `ibperf.require_dmabuf` is `"False"`.
  - The install suite no longer runs `apt` on every node. Set `ibperf.install_system_packages` to `"True"` to install the build and runtime packages. Install fails before the build when `numactl`, `lshw`, `rdma`, `libibverbs` or `librdmacm` is still missing, including after `apt`. It always fails on a node without `amd-smi`, which GPU discovery needs and `apt` never installs.
  - The tests follow `ib_bw_test_list` and `ib_lat_test_list`. With the shipped sample, `ib_read_bw` no longer runs and `ib_read_lat` does.
  - Each GPU uses an active backend NIC in its own PCI domain when GPU and NIC domains overlap. A GPU with none fails the test before perftest starts.
  - `ibperf.gid_index` and `ibperf.gid_type` are checked on every NIC before perftest starts; a mismatch fails the test.
- RCCL:
  - Perf, regression and pairwise run through the orchestrator, so they also run with the container backend.
  - Result files default to the run directory, and each run checks that the directory is shared before launching. Container runs need it mounted at the same host and container path.
  - The shipped `verify_bw_dip` and `verify_lat_dip` defaults are now `"False"`. With either set to `"True"` and no matching `results` reference, the test fails instead of warning and skipping; re-baseline thresholds first.
  - A `null` `results` entry means "no published threshold" and skips the bandwidth gate; absent or empty entries still fail.
  - Graphs and result tables chart the rows the checks evaluate, with one series per data type (`<collective> [type=<dtype>]`) when several `data_types` are configured. Heatmap reference JSONs saved from such runs must be regenerated.
- RCCL and Aorta report each check as a pytest sub-test, shown as per-case rows in the HTML report and in JUnit XML. Sub-tests add to the JUnit `tests` total, and a failed one adds its own `<failure>`.
- Custom `Orchestrator` subclasses must implement `exec_on_host`, `upload_to_head`, `download_from_head` and `download_file`.
- Node Smoke Tier 1, Tier 2 and Tier 3 now run by default. To keep them off, set `node_smoke_tier1.connectivity_mode` and `node_smoke_tier3.connectivity_mode` to `"skip"`.
- `cvs run` writes a self-contained pytest HTML report and a text log under `<workspace>/cvs_runs/<run_id>/` by default; `--no-html` and `--no-log-file` suppress them.
- Generic ANC install and log helpers moved to `cvs/lib/amdtools_lib.py`; `anc_lib` names unchanged.
- ANC `anc_release_url` is now optional. Each suite checks for an existing install (at `ANC_INSTALL_PATH` when set, else `/opt/amdtools`) and runs against the installed version; a URL is needed only to install ANC when it is absent or below `anc_version`. `anc_installation` fails if an install is required but no usable URL is given, while group/item suites proceed with the installed version. `anc_release_url`, `anc_version`, and `ANC_INSTALL_PATH` are validated only when used. A release candidate is treated as its base release (`1.7.0-rc.1` as `1.7.0`); the rc number is no longer compared.
- Logged command lines show `<redacted>` in place of the values of token, password, secret and API-key variables and flags; the commands sent to nodes are unchanged.

### Fixed

- Aorta script mode (the `aorta_single` default) now applies `training_overrides`; previously runs silently used the YAML values. The applied config is saved as `effective_config.yaml`.
- Kernel-log health checks no longer echo each node's full dmesg or journal into the run log and HTML report. Each scan logs one summary line, and detected errors are still reported.
- TorchTitan no longer writes the Hugging Face token into tokenizer-download or training commands. Each node reads `paths.hf_token_file` inside the container when that command runs. If that file is missing, empty, or not mounted, the stage fails and later stages are skipped.
- Megatron and Primus no longer write the Hugging Face token into training, tokenizer-download, or job-launch commands. Each node reads `paths.hf_token_file` inside the container when that command runs. If that file is missing, empty, or not mounted, Megatron fails the test and the remaining training stages are skipped. Primus exports an empty `HF_TOKEN` and the run continues.
- jaxmaxtext no longer writes the Hugging Face token into the per-node launcher script or tokenizer-download command. Each node reads `paths.hf_token_file` inside the container when that command runs. If that file is missing, empty, or not mounted, the stage fails and later stages are skipped.
- ibperf:
  - Runs on nodes with fewer than 8 GPUs instead of failing with `KeyError: 'card4'`.
  - `verify_bw` now enforces `expected_results`; previously tests passed regardless of measured bandwidth. Configs with `verify_bw` set to `"True"` may now fail; re-baseline thresholds for your cluster.
  - The sample config sets `duration` to `10` (was `30`), which caused failures; lower it in configs copied from the old sample.
  - Latency tests run the perftest latency binaries; previously each latency case ran a bandwidth binary.
  - `--use_rocm` selects the GPU local to each NIC, instead of the GPU with the same card number.
  - A perftest process that exits non-zero fails the test.
- RCCL:
  - Perf and regression thresholds and dip checks read the configured top-level `rccl.results` table, and regression reads its collectives from `rccl_test_params`.
  - Runs launched with mpirun create a private, randomly named MPI hostfile and attempt to remove it when the run finishes. Hostfile creation failures fail the test.
  - NIC- and rank-keyed `results` entries are validated like flat entries, and invalid values fail with their config path.
  - Bus-bandwidth verification fails when a configured message size has no result row, instead of skipping it.
  - Perf and regression result files include the collective name, so a run keeps every collective's results instead of only the last. Tools that read the old result paths must use the new names.
  - Pairwise and incremental runs no longer apply the full cluster's flat bandwidth thresholds to each sub-run; only NIC- and rank-keyed thresholds carry over.
  - Malformed JSON results are reported, and a run with no result rows fails on missing bandwidth, instead of crashing.
- Preflight:
  - Node Smoke rows pass or fail only for checks Primus reported, and a tier failure stays in the HTML report when the rows do not show it.
  - Failure messages name the hosts that failed, not config sections such as `vpod_membership`.
  - The preflight report pytest row fails when the summary overall status is FAIL. It previously passed after logging a warning.
  - A failed, blocked, or error check in the preflight summary, and the line that an overall failure was detected, are logged at error level. A warning check, such as unreachable nodes or a TransferBench skip-budget warning, is logged at warning level. Those lines were previously info, and the overall-failure line was a warning.
  - A check marked skipped, including one recorded with status SKIPPED and no skipped flag, is not scored as a pass. A check that tested no nodes is an error, and that error fails the preflight report.
- vLLM:
  - DeepSeek V4 sample configs no longer set `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE`, which broke accuracy tasks.
  - Suites accept the `spec_decode_*` statistics that `vllm bench serve` reports, instead of failing the sweep.
  - `vllm_single` accepts `pipeline_parallel_size` greater than 1, and `vllm_distributed` on one host serves with the configured pipeline width.
  - A server that exits during startup fails the cell at once, instead of waiting out the readiness timeout.
- vLLM, ATOM and SGLang no longer reset the xGMI error counters when reading GPU metrics.
- Pytest sub-test reports no longer replace the parent test's Full Log link.
- IB topology discovery recognizes AMD Pollara (Ionic) HCA names such as `ionic_0`.
- Containers with `runtime.args.privileged: false` start on hosts without `/dev/infiniband`; InfiniBand devices are passed only where the host has them.
- The platform `test_check_dmesg_driver_errors` check no longer fails on err-level `[Firmware Bug]:` lines or zero-valued `WALKER_ERROR`, `MAPPING_ERROR` and `PROTECTION_FAULT_STATUS` lines. Non-zero values still fail.

### Removed

- The legacy dmesg parser. Every dmesg and kernel-journal scan, including the platform `test_check_dmesg_driver_errors` check, now uses AMD node-scraper. `CVS_DMESG_PARSER` is no longer read; remove it from run scripts.

## [0.2.0] - 2026-09-23

### Added

- Installable Python package layout: tests, lib, and input live under `cvs/`; `cvs` CLI; Makefile install/test targets.
- Training: JAX MaxText, TorchTitan, Megatron (single & multi-node).
- Aorta / benchmark training microbenchmarks with schema, configs, and runner.
- Preflight suite: MI4XX node-health and IFoE checks, nodesmoke tiers (including Primus CLI tier 1 and tier 3), ROCm version consistency.
- AMD Node Check (ANC) suite: CPU/GPU group suites, multi-format install, HTML reports, fail-fast install/ldconfig, inactivity timeouts.
- Inference: vLLM (single & distributed), SGLang (single, distributed and disaggregated), xDiT (single & distributed and ATOM (single).
- MORI RDMA performance tests.
- Pairwise RCCL tests.
- Container backend: `container.lifetime` schema, `setup_script` provisioning, persistent mode, CVS container image.
- Rack-aware execution with switch-tray support.
- Cluster Health Monitor (`cvs/monitors/cluster-mon`): TCP probe, log search, host reconnect, UI without setup-key; control-plane monitoring (Slurm/K8s); RCCL RAS and Inspector plugins; nginx TLS overlay for public-IP monitoring VMs.
- Per-test pytest-html reports; RCCL performance reports integrated into the CVS HTML bundle.
- Configurable `cvs_exec_timeout`, rccl-tests `-T` timeout, and `-A` algoproto output on `rccl_perf` / `rccl_regression`.
- Unified logging and CLI output across CVS.
- Install, how-to, and configuration documentation on the ROCm docs site.

### Changed

- Megatron and JAX training suites moved onto the `orch` fixture.
- RCCL suites refactored (perf vs regression parametrization, standardized naming, config file names aligned to `framework_model_size_single|distributed`).
- Health configs and TransferBench/RVS install paths updated for newer ROCm (including 7.11) and alternate folder layouts (including Rock).
- JAX training library layout and commands updated.
- Automatic per-command sudo fallback (replaces manual `orch_sudo` config).
- Dmesg scanning via amd-node-scraper (`full_dmesg_scan` / `CVS_DMESG_PARSER`), with remaining journal scans migrated off the legacy path.
- RDMA device names may include underscores.

### Fixed

- RCCL: skip sudo-only checks without passwordless sudo; accept Reduce and HyperCube collectives; post-test JSON save for payloads larger than 30 KB; `--mca pml` when OpenMPI is built with UCX; oversubscription surfaced as WARN with a per-test dmesg window and per-user hostfile.
- Dmesg error-pattern matching.
- TransferBench output parsing on newer ROCm versions.
- Continue running when some cluster nodes are unreachable.
- HTML report: missing link in the ENV table.
- SSH sessions left open by temporary subset PSSH handles.

## [0.1.0] - 2025-12-14

First public CVS release (`release/cvs-0.1.0`).

### Added

- Platform tests: host OS, BIOS, firmware/driver, and network configuration checks.
- Burn-in health tests: AGFHC, TransferBench, RVS, single-node RCCL.
- Network tests: ping checks and multi-node RCCL collectives.
- IB Perf bandwidth tests.
- Distributed and single-node training: JAX and Megatron for Llama 3.1 8B / 70B / 405B (MI300 / MI350 / MI355 configs), including MI300 405B distributed configs and expected tokens/sec for 70B.
- PyTest runner launched from a head node over SSH, with parallel-SSH for cluster-wide single-node tests.
- Cluster JSON and per-suite config JSON inputs, with `<changeme>` / `{user-id}` placeholder resolution (fail fast on unresolved placeholders).
- `version.txt` and CVS version in the HTML report.
- Recommended AINIC environment settings and extra RCCL env vars sourced from an env file.
- Optional `NCCL_SOCKET_IFNAME` pass-through; OpenMPI older than 5.x uses `--mca oob_tcp_if_include`.
- `env_source_script` compatibility; Hugging Face token from `hf_token_file`; Megatron master address localhost handling.
- Custom `gst_single.conf` for MI355X / MI350X.

