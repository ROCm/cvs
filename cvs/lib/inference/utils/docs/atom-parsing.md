# ATOM parsing

`atom_parsing.py` owns the **W1 SLO contract** (`GATED_METRICS`) and
ATOM-specific derived metrics. It reuses `vllm_parsing.to_client_metrics` for the
stock `benchmark_serving` / `vllm bench serve` JSON scalars because ATOM and vLLM
bench artifacts share the same keys, then records every metric under its shared
inference name, with no `client.` prefix.

## Drivers and artifacts

| `atom.driver` | Result artifact | Parser entry |
| --- | --- | --- |
| `atom` | `{result_stem}.json` from `benchmark_serving` | `to_client_metrics` |
| `vllm_atom` | vLLM bench `{result_stem}` (no `.json` suffix) | `to_client_metrics` |
| `sglang` | SGLang bench log / artifact (client poll on log today) | `to_client_metrics` when JSON present |

Multinode **scaling** adds `scaling_efficiency_pct` when
`benchmark_params.scaling_baseline_output_throughput` is set (multinode PP configs).

## Why not `vllm_parsing` alone?

- `vllm_single` keeps its own `GATED_METRICS` (legacy suite).
- W1 gates (`per_gpu_throughput`, `output_throughput_per_gpu`, tail percentiles) live here.
- Driver choice affects orchestration, not the metric names once metrics are parsed.

## Derived metrics (display + gates)

| Metric | Formula |
| --- | --- |
| `per_gpu_throughput` | `total_token_throughput / tp` (from shared parser) |
| `output_throughput_per_gpu` | `output_throughput / tp` (added in this module) |
| `scaling_efficiency_pct` | `output_throughput / (baseline × nnodes) × 100` when baseline set |

The GPU poll (`platform.gpu_metrics_poll`) adds `peak_gpu_memory_mb`,
`model_load_memory_mb`, `model_load_s`, `gpu_bandwidth_util_pct` and
`gpu_compute_util_pct`.

## Consumers

- `atom_orch.AtomJob.parse_results`
- `atom_inference_config` threshold coverage (`REQUIRED_METRICS`, from `GATED_METRICS`)
- `cvs.tests.inference.atom.atom` — `test_cell_metrics` tiers (throughput, ttft, tpot, health, scaling, record)
