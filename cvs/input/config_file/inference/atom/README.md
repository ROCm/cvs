# ATOM inference configs

JSON variant and threshold files for the ``atom`` suite. Full documentation:

- **Configuration reference:**
  [`docs/reference/configuration-files/inference/atom.rst`](../../../../../docs/reference/configuration-files/inference/atom.rst)
- **How-to run:**
  [`docs/how-to/test-suites/inference/atom.rst`](../../../../../docs/how-to/test-suites/inference/atom.rst)

## SKU split

| GPU | Native ATOM gate | Notes |
|-----|------------------|--------|
| MI300X / MI325X (gfx942) | DeepSeek-R1 and Qwen 3.5 FP8 | V4-Pro is the MI355X stem |
| MI355X (gfx950) | V4-**Pro** TP8; Kimi K2.7-Code MXFP4 **TP4** | Spur/managed compute labs use these stems |

Native ATOM is **node-local TP ≤ 8**. Cross-node pipeline parallel uses ``vllm_atom`` / ``sglang`` ``_distributed`` stems, not native ATOM. Atomesh P/D is not wired in this suite yet.

## Config inventory

Configs are lab-validated unless a row is marked pending or bring-up.

| Stem | Files | Driver |
|------|-------|--------|
| `mi3xx_atom_deepseek-r1_fp8` | `_single_perf`, `_single_mtp3` | native `atom` (MI325X bench cells passed in earlier 12-hour passes; open: CONC256 hit the client poll cap in one later pass) |
| `mi355x_atom_deepseek-r1_fp8` | `_single_perf`, `_single_mtp3` | native `atom` (MI355X; bring-up thresholds) |
| `mi3xx_atom_qwen3.5-397b-a17b_fp8` | `_single_perf`, `_single_mtp3` | native `atom` |
| `mi355x_atom_kimi-k27-code_mxfp4` | `_single` | native `atom` (MI355X; bring-up thresholds) |
| `mi355x_atom_deepseek-v4-pro` | `_single` | native `atom` (MI355X; bring-up thresholds) |
| `mi355x_atom_qwen3.5-397b-a17b_fp8` | `_single_perf`, `_single_mtp3` | native `atom` (MI355X; bring-up thresholds; `mtp3` benchmark cells and GSM8K lab-run) |
| `mi3xx_atom_vllm_deepseek-r1_fp8` | `_single`, `_distributed` | `vllm_atom` (serving schema; distributed uses PP=2; MI325X bench cells passed in earlier 12-hour passes; open: one later pass failed its smoke test with HTTP 500 from the chat endpoint) |
| `mi355x_atom_vllm_deepseek-r1_fp8` | `_single`, `_distributed` | `vllm_atom` (MI355X; bring-up thresholds; single-node lab-run, PP=2 pending) |
| `mi3xx_atom_vllm_gpt-oss-120b_mxfp4` | `_single` | `vllm_atom` (serving schema) |
| `mi3xx_atom_vllm_glm-5.1_fp8` | `_single`, `_distributed` | `vllm_atom` (recipe serve is one server, TP8; distributed is PP=2; MI325X single-node and PP2 lab-run) |
| `mi3xx_atom_vllm_deepseek-v4-flash_fp8` | `_single` | `vllm_atom` (serving schema; bring-up thresholds) |
| `mi3xx_atom_glm-5.2_fp8` | `_single_perf`, `_single_mtp3` | native `atom` (TP8; MI325X perf and mtp3 lab-run) |
| `mi3xx_atom_vllm_glm-5.2_fp8` | `_single`, `_distributed` | `vllm_atom` (TP8; distributed is PP=2; MI325X single-node lab-run) |
| `mi3xx_atom_sglang_glm-5.2_fp8` | `_single`, `_distributed` | `sglang` (TP8; distributed is PP=2; MI325X single-node lab-run) |
| `mi3xx_atom_vllm_qwen3.5-397b-a17b_fp8` | `_single`, `_distributed` | `vllm_atom` (serving schema; `_single` lab-validated; `_distributed` pending) |
| `mi355x_atom_vllm_qwen3.5-397b-a17b_fp8` | `_single`, `_distributed` | `vllm_atom` (MI355X; bring-up thresholds) |
| `mi3xx_atom_sglang_deepseek-r1_fp8` | `_single`, `_distributed` | `sglang` (serving schema) |
| `mi355x_atom_sglang_deepseek-r1_fp8` | `_single`, `_distributed` | `sglang` (MI355X; bring-up thresholds) |
| `mi3xx_atom_sglang_qwen3.5-397b-a17b_fp8` | `_single`, `_distributed` | `sglang` (serving schema; `_single` lab-validated; `_distributed` pending) |
| `mi355x_atom_sglang_qwen3.5-397b-a17b_fp8` | `_single`, `_distributed` | `sglang` (MI355X; bring-up thresholds) |

Parity configs (`atom_vllm`, `atom_sglang`) use the unified serving schema:
`server_params`, `benchmark_params`, `sweeps`, `runs`. Run with ``cvs run atom``.

Config stems use ``mi3xx_*`` (gfx942) or ``mi355x_*`` (gfx950). Threshold
files use ``mi325x_*`` or ``mi355x_*``. Copy each
config + its ``threshold_json`` into a dedicated subdirectory before running.

New MI355X stems ship ``enforce_thresholds: false`` until lab calibration.

Shipped configs leave a bare ``<changeme>`` in ``container.image`` and in the models volume. Replace both before a run. The ``perf``/``mtp3`` profile files still use the 0.3.0 layout until they are split into one file per profile.
