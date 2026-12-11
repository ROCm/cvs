# Aorta benchmark

Aorta runs through CVS's container orchestrator. Use `aorta_single` with exactly one node or
`aorta_distributed` with two or more nodes. Both suites expose container launch, repository
verification, optional RCCL build, benchmark execution, trace collection, optional analysis,
parsing, threshold validation, report generation and teardown as separate pytest tests.
The distributed suite also verifies torchrun and the configured RDMA devices.

## Configure and run

Copy the JSON variants and their sibling threshold file:

```bash
cvs config copy benchmark/aorta/mi3xx_aorta_profile_overlap_2gpu_single.json --output ./aorta_single.json
cvs config copy benchmark/aorta/mi3xx_aorta_profile_overlap_2gpu_distributed.json --output ./aorta_distributed.json
cvs config copy benchmark/aorta/mi3xx_aorta_profile_overlap_2gpu_threshold.json --output ./mi3xx_aorta_profile_overlap_2gpu_threshold.json
```

Replace every `<changeme>` in your chosen variant. Set `paths.shared_fs` to storage available
at the same path on each node, and `gpus_per_node` to the number of ranks used per node. Local
storage is sufficient; the path does not have to be an NFS filesystem. Both samples ship
`NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` in `multi_node.extra_env` for the data-plane
interface; the distributed sample also ships `NCCL_IB_HCA`. Replace these values with your
fabric interfaces, or remove them when using transport defaults. Keep GPU counts and profiling
settings consistent with Aorta's `config/profile_overlap_2gpu.yaml`, the proof variant migrated from
the previous sample. Adjust that base YAML for your distributed workload as necessary.

Place the Aorta repository at `aorta_path` on every node, or set `aorta_auto_clone: true` and
supply `aorta_clone_url`. The matching writable container mount is explicit in
`container.runtime.args.volumes`. Aorta runs as the container's default user; use storage it
can write. Root-squashed NFS may prevent a root container from writing to the repository.

```bash
cvs run aorta_single --cluster_file cluster-single.json --config_file aorta_single.json
cvs run aorta_distributed --cluster_file cluster-distributed.json --config_file aorta_distributed.json
```

`multi_node.master_launch_mode` defaults to `auto`: one node uses `experiment_script`,
multiple nodes use per-node torchrun processes. Explicit `torchrun` is also supported on one
node through `aorta_single`; `script` requires one node. Rendezvous uses `master_addr` when
set, otherwise the first cluster node's `vpc_ip`, otherwise its node identifier. Omit
`master_port` or set it to zero to choose an available port on that node. Omit
`nproc_per_node` or set it to zero to use `gpus_per_node`. This resolution applies to both
launch modes. Script mode exports `NPROC` with that rank count for `launch_rocm.sh`.

In script mode with `training_overrides`, CVS writes the overrides into a run-local copy of
`base_config` under `.cvs-aorta/<run-id>/node_0/` and passes that path to `experiment_script`.
Keys missing from the base YAML are logged as warnings, and the `--override` group is still
appended. Aorta's `launch_rocm.sh` reads only `$1`; it would need to forward `"${@:2}"` to
`train.py` to honour `--override` itself. That change is in the Aorta repository, outside CVS.

The shared loader resolves `{user-id}`, references within `paths` such as `{shared_fs}`, and
cross-block references such as `{paths.shared_fs}`. Unknown placeholders and `<changeme>`
markers fail before container launch. The common schema includes `model`, `models_dir` and
`hf_token_file`; this suite does not download models or require a Hugging Face token. The
shipped `hf_token_file` is `/home/{user-id}/.hf_token` only because the schema requires the
key; Aorta never reads the file.

## Outputs and validation

Artifacts are downloaded through the orchestrator's transport to `output_dir/<run-id>/` on
the machine running CVS. A relative `output_dir` resolves against the `cvs run` working
directory. Shared storage between that machine and the cluster is unnecessary.
In script mode with overrides, `effective_config.yaml` records the YAML actually launched
in `output_dir/<run-id>/`.
Distributed traces retain the parser layout
`combined_traces/node_<rank>/<original-output>/torch_profiler/`. Single-node collection keeps
the newest fresh profiler tree. Files older than each node's recorded benchmark start are
excluded, as are prior `combined_traces` and CVS working directories. Setting
`multi_node.collect_traces: false` collects only the head's latest tree, retaining the legacy
opt-out; use the default `true` for complete distributed metrics.

Optional TraceLens and GEMM analysis runs in the head container against its original trace
tree. A missing analysis dependency or failed script produces a warning and leaves raw-trace
parsing available. Multi-node metrics always come from the collected raw traces. Single-node
runs try generated Excel reports first and fall back to raw traces when reports contain no
metrics. `analysis.gemm_script` and `analysis.skip_if_exists` are honored independently.

The sibling threshold JSON contains `expected_results` with `max_avg_iteration_ms`,
`min_compute_ratio`, `min_overlap_ratio`, and `max_time_variance_ratio`. The sample preserves
the previous gfx942 starting values; calibrate them for your hardware and workload. Set
`enforce_thresholds: false` for measurement without threshold assertions. A run with no usable
metrics fails parsing.

`test_validate_thresholds` reports each configured threshold as its own pytest sub-test
(`[threshold] (metric=<key>)`), and `test_collect_traces` reports each node it collected
from (`[trace collection] (host=<node>)`), plus a failed
`[trace collection] (artifact=torch_traces)` sub-test when no node produced usable
traces. In the HTML report, expand the parent row to see one row per sub-test. Threshold
rows show the measured value (Actual) next to the gate, and a failed row gives the
reason. The JUnit XML lists each sub-test as a `cvs_aorta_subtest` property of the
parent test case, for example `[threshold] (metric=max_avg_iteration_ms): failed; actual
6829.69 ms; gate max 1.00 ms; Average iteration time 6829.69ms exceeds threshold 1ms`.
A failed sub-test also fails its parent stage, so later stages are gated and
`validation_passed` is false as before. JUnit keeps one `<testcase>` per stage, but each
sub-test adds one to the `testsuite` `tests` total, and a failed sub-test adds its own
`<failure>` to the parent `<testcase>` next to the parent's failure. For example, a
single-node run with four thresholds has 10 stages and 5 sub-tests, so it reports
`tests="15"`, and one failed threshold gives `failures="2"`.

`aorta_benchmark_report.json` retains cluster, configuration, performance, and per-rank
summary fields. It also records execution status, validation status and trace-collection
errors. Benchmark and RCCL logs are downloaded alongside the report. Surviving nodes' traces
and reports remain available after a distributed failure; threshold checks are skipped once
an earlier stage fails. Each node's kernel journal is checked between its benchmark start
and end using the shared CVS error patterns. Passwordless access to `journalctl -k` through
`sudo -n` is required.

The job stops its own process groups and restores repository ownership before the fixture
handles container teardown. `container.lifetime` retains the shared `per_run`, `persistent`
and `no_launch` semantics. Remote working scripts and logs remain under
`aorta_path/.cvs-aorta/<run-id>/` for diagnostics.

The pytest report also links an Aorta Run Deck: `<suite>_html/aorta_run_deck.html`
and `aorta_run_deck.json` beside the pytest HTML. See the
[Run Deck guide](../../../../docs/how-to/test-suites/training/aorta.rst#aorta-run-deck)
for its metrics, charts, and threshold verdicts.

## Migration from the YAML runner

Replace the old Aorta YAML with a JSON variant and sibling threshold file. Move Docker
settings to `container`, environment values to `container.env`, and `expected_results` to
the threshold file. Use `container.runtime.args.ipc: host`; `shm_size` is no longer used.
`skip_rccl_build` still skips the configured build script. When enabled, that script runs on
every node; `rccl_path`, `RCCL_CLONE_URL` and `RCCL_BRANCH` are available in its environment.
The script remains responsible for applying its RCCL checkout/build options.

Execution now follows the shared runtime and transport support. This checkout's Enroot
runtime remains unimplemented; migrating Aorta does not implement that backend.
