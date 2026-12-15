# Preflight Configuration Guide

This document explains how to configure the GPU cluster preflight checks system.

## Overview

The preflight checks system validates essential cluster health before running performance tests like IB performance tests, RCCL training, and inference workloads. It performs the following validations:

1. **Node Health** - Checks GPU visibility, AMDGPU/KFD, kernel health, and ROCm consistency
2. **MI4XX Scale-up Fabric Admission** - Optionally validates AIFM/AFM/vPOD membership, station masks, and IFoE port state
3. **IFoE L2 Connectivity (AIMVT-180; opt-in)** - Optionally runs strict `afmctl test ping` coverage before TransferBench and RDMA
4. **TransferBench** - Optionally validates the IFoE data path per node or with a multi-rank cluster run
5. **Node Smoke Tier 1** - Per-node host / GPU / RDMA roll-call via `primus-cli direct -- node_smoke`
6. **Node Smoke Tier 2** - Per-node perf sanity while `node_smoke_tier1.tier2_perf` is enabled (GEMM TFLOPS, HBM bandwidth, local RCCL)
7. **Node Smoke Tier 3** - Cluster-wide Host / GPU / Network inventory via `primus-cli direct -- preflight --host --gpu --network`
8. **GID and Interface Consistency** - Ensures configured RDMA interfaces have populated GIDs of the expected type
9. **RDMA MTU** - Verifies the active MTU on configured RDMA interfaces, and the netdev MTU (jumbo frames) on RoCE ports
10. **RDMA Connectivity** - Tests node-to-node RDMA communication using `ibv_rc_pingpong`

## Configuration File Structure

The preflight configuration file follows this structure:

```json
{
  "preflight": {
    "node_check": {
      "enabled": true,
      "gpus_per_node": 4,
      "expected_rocm_version": "7.15.0"
    },
    "connectivity_check": {
      "rdma": {
        "connectivity_mode": "skip",
        "gid_index": "<changeme>",
        "interfaces": ["enp4s0np0"],
        "nodes_per_full_mesh_group": 128,
        "ibv_test_timeout": 90,
        "ibv_test_port_range": "10000-50000",
        "inter_full_mesh_group_pairs_per_wave": "auto"
      },
      "ifoe": {
        "fabric_checks": false,
        "l2ping": {
          "enabled": true,
          "pings_per_port": 3
        },
        "transferbench": {
          "enabled": true,
          "scope": "node",
          "profile": "smoketest",
          "message_sizes": ["1K", "16M"],
          "iterations": 2,
          "warmup_iterations": 0
        }
      }
    },
    "node_smoke_tier1": {
      "connectivity_mode": "run",
      "auto_setup": true,
      "primus_dir": "/home/{user-id}/INSTALL/Primus",
      "venv_activate": "/home/{user-id}/envs/preflight/.venv/bin/activate",
      "gpus_per_node": 8,
      "tier2_perf": true
    },
    "node_smoke_tier3": {
      "connectivity_mode": "run"
    },
    "reporting": {
      "generate_html_report": true,
      "artifacts_root_dir": "/home/{user-id}/preflight",
      "generate_rdma_pairs_csv": false
    },
    "debug": {
      "scriptlet": false
    }
  }
}
```

## Configuration Structure

The preflight configuration uses a **nested structure organized by subsystem** for better organization and future extensibility:

### Structure Overview

```
preflight/
├── node_check/                 # Generation-independent node validation
├── connectivity_check/        # Connectivity tests grouped by protocol
│   ├── rdma/                  # RDMA inventory, GID, and pairwise connectivity
│   └── ifoe/                  # MI4XX scale-up fabric checks
│       ├── l2ping/            # Strict IFoE L2 connectivity gate
│       └── transferbench/     # IFoE data-path validation
├── node_smoke_tier1/          # Node Smoke Tier 1/2 per-node JSON artifacts
├── node_smoke_tier3/          # Node Smoke Tier 3 cluster markdown report
├── reporting/                 # Output and report generation
└── debug/                     # Debug and troubleshooting options
```

Legacy config keys `node_smoke` and `tier3_info` are still accepted and normalized to
`node_smoke_tier1` and `node_smoke_tier3` at load time.

### Execution Flow
1. **node_check** - Validate individual nodes and, when enabled, MI4XX scale-up fabric admission
2. **connectivity_check.ifoe.l2ping** - Enforce strict L2 connectivity
3. **connectivity_check.ifoe.transferbench** - Validate the IFoE data path
4. **node_smoke_tier1** - Run Node Smoke Tier 1 (and Tier 2 when `tier2_perf` is enabled) per node
5. **node_smoke_tier3** - Run Node Smoke Tier 3 cluster inventory (independent of Tier 1)
6. **connectivity_check.rdma** - Validate RDMA inventory, GIDs, and connectivity unless skipped
7. **reporting** - Generate reports and outputs

## Node Smoke tiers and test counts

Preflight reports **Node Smoke Tier 1**, **Tier 2**, and **Tier 3** as separate checks in the
console summary and HTML report. Each tier appends a test-count suffix when enabled:

```
✅ Node Smoke Tier 1: PASS - 2/2 nodes passed Node Smoke Tier 1; 15 tests run per node
✅ Node Smoke Tier 2: PASS - 2/2 nodes passed Node Smoke Tier 2; 17 tests run per node
✅ Node Smoke Tier 3: PASS - 2/2 nodes passed Node Smoke Tier 3; 3 tests run cluster-wide
```

The suffix is the number of checks Primus actually reported (`cvs/lib/preflight/node_smoke_counts.py`).
A configured slot or a finding-map name is not counted, and is not marked Passed, unless the
payload contains that result. Tier 1 and Tier 2 counts are **per node** (not multiplied across
the cluster in the summary). Tier 3 is **cluster-wide**.

### Tier 1 — per node

Pytest collects one row per configured GPU plus these 7 node collectors: `gpu_processes`,
`nics`, `host_limits`, `gpu_low_level`, `xgmi`, `tooling`, `gpu_visibility`. On an 8-GPU node
that reports every GPU verdict and every collector, the summary says 15 tests run per node.

A GPU row passes only when that `per_gpu` entry has its own verdict. A collector row passes
only when its key is present. Inventory findings (`gpu_info`, `host_info`, `network_info`),
fingerprint, clock, and dmesg are not rows.

### Tier 2 — per node

Runs by default (`node_smoke_tier1.tier2_perf: true`). Pytest collects two rows per configured
GPU (large GEMM TFLOPS and HBM bandwidth) plus local RCCL when the node has more than one GPU.
A row passes only when that metric or an explicit verdict is in the payload. An 8-GPU node
that reports both metrics and RCCL shows 17 tests run per node.

### Tier 3 — cluster-wide

Runs `preflight --host --gpu --network` once across the cluster. Pytest collects three rows:
host, GPU, and network. A group passes only when Primus names it in `checks=` and the node
status is pass. A FAIL finding fails the group it names (for example a CPU finding fails the
host row). The other groups stay Skipped rather than Passed. The finding map in
`node_smoke_counts.py` is only used to attribute that text; it is not 27 passed checks.

## Configuration Parameters

### Complete Parameter Reference

All parameters below are optional and have sensible defaults. The sample configuration file includes all available parameters with their default values and inline comments explaining their purpose.

### Important Update: RDMA Connectivity Testing

**As of this version, preflight checks now use `ibv_rc_pingpong` instead of `rping` for RDMA connectivity testing.**

**Why this change?**
- `rping` uses RDMA Connection Manager (`rdma_cm`) which is more forgiving of network issues
- `ibv_rc_pingpong` uses direct InfiniBand verbs (same as RCCL) which is more strict
- This change allows preflight checks to detect the same connectivity issues that cause RCCL failures
- **Result**: Better correlation between preflight results and actual RCCL performance

**Updated parameter names**: Configuration parameters now use accurate names (`ibv_test_timeout`, `ibv_test_port_range`) that reflect the use of `ibv_rc_pingpong` for testing.

### RDMA Batching (`connectivity_check.rdma`)

- **`nodes_per_full_mesh_group`** (default: 128)
  - Group size for parallel RDMA connectivity testing (2-512 nodes per group)
  - Smaller groups use fewer resources per node but require more rounds
  - Adjust based on cluster size and resource constraints

### Debug Settings (`debug`)

- **`scriptlet`** (default: false)
  - Enable ScriptLet debug mode: preserve generated scripts/logs on remote nodes
  - For RDMA connectivity, wraps each ibv_rc_pingpong server in strace
  - Creates per-test traces under /tmp/preflight/strace_server_<iface>_<port>.log
  - **Warning**: Can be expensive at scale due to strace overhead

### Node Check Settings (`node_check`)

- **`enabled`** (default: `true`)
  - Enables GPU visibility, AMDGPU/KFD, kernel-health, and ROCm validation
  - Set to `false` to skip node-local health checks

- **`gpus_per_node`** (default: `4`)
  - Exact number of AMD GPUs expected on every node
  - GPU visibility is generation-independent and can run on older or newer AMD hardware

- **`expected_rocm_version`** (default: "6.2.0")
  - Expected ROCm version across all cluster nodes
  - Must match the output of `amd-smi version` on all nodes
  - Format: "major.minor.patch" (e.g., "6.2.0", "5.7.1")

### Connectivity Check Settings (`connectivity_check`)

#### RDMA Settings (`connectivity_check.rdma`)

- **`connectivity_mode`** (default: "basic")
  - **"basic"**: Test adjacent node pairs (fast, ~14% coverage for 8 nodes)
  - **"full_mesh"**: Test all possible node pairs (comprehensive, 100% coverage)
  - **"skip"**: Skip RDMA interface presence, GID and MTU validation, and pairwise connectivity

- **`gid_index`** (sample ships `"<changeme>"`; CVS checks index `3` if the key is omitted)
  - GID index to check on all configured RDMA interfaces
  - Must be an explicit non-negative integer string such as `"1"`. `"auto"` is supported by ibperf only; preflight fails the GID check on every node for any non-integer value
  - On RoCE, pick the RoCE v2 entry whose GID is the NIC's IPv4-mapped address (`::ffff:a.b.c.d`), shown by `show_gids` or `ibv_devinfo -v -d <device>`. The index differs by NIC: index `3` is common on ConnectX but empty on AINIC (ionic). On InfiniBand, `0` is usually correct

- **`gid_type`** (default: "RoCE v2")
  - Expected sysfs type at `gid_attrs/types/<gid_index>` on each interface; use `"any"` to disable type validation
  - Type validation is skipped for InfiniBand link layers

- **`interfaces`** (default: `["rocep28s0", "rocep62s0", "rocep79s0", "rocep96s0"]`)
  - List of RDMA device names that should be present on all cluster nodes
  - Examples:
    - `["rocep28s0", "rocep62s0", "rocep79s0", "rocep96s0"]` - Standard 4-interface setup
    - `["mlx5_0", "mlx5_1"]` - Mellanox 2-interface setup

- **`expected_nic_count`** (default: length of `interfaces`)
  - Backend RDMA NICs required present, active, and linked up on every node; must equal the number of names in `interfaces`. Do not list the management NIC.

- **`mtu_check`** (default: `true`)
  - Check the active MTU of each configured RDMA port, and the jumbo-frame netdev MTU on RoCE ports, when RDMA mode is enabled
  - The link layer comes from `ibv_devinfo` (falling back to sysfs). InfiniBand ports are checked on active MTU only: they have no Ethernet netdev, and an IPoIB netdev such as `ib0` (often MTU 2044) does not limit the verbs MTU
  - Port 1 of each device is checked, as in the GID and connectivity checks
  - MTU failures are reported without pruning nodes from connectivity testing

- **`min_netdev_mtu`** (default: `4200`)
  - Minimum Ethernet netdev MTU on RoCE ports; 4200 permits a 4096-byte RoCE active MTU. Not applied to InfiniBand ports
  - Switches along the path must support the same jumbo-frame MTU; use `9000` for sites that require it
  - Set to `0` to disable this threshold

- **`min_active_mtu`** (default: `4096`)
  - Minimum `active_mtu` reported by `ibv_devinfo`, on RoCE and InfiniBand ports; on RoCE, 1024 usually indicates a 1500-byte netdev MTU
  - Valid values are `0`, `256`, `512`, `1024`, `2048`, and `4096`; `0` disables this threshold

- **`ibv_test_timeout`** (default: 90)
  - Timeout in seconds for each ibv_rc_pingpong connectivity test
  - Integer value (seconds), used directly as configured
  - Uses `ibv_rc_pingpong` (direct InfiniBand verbs) for RCCL-compatible testing
  - Increase for slower networks or high-latency connections

- **`ibv_test_port_range`** (default: "10000-50000")
  - Port range for ibv_rc_pingpong tests to avoid conflicts
  - Format: "start-end" (e.g., "10000-50000", "10000-10999")
  - Ensure ports are not blocked by firewalls

- **`inter_full_mesh_group_pairs_per_wave`** (default: "auto")
  - Max ordered group-pairs (Gi→Gj keys) per wave during inter-group RDMA testing
  - "auto" calculates as max(1, num_groups - 1)
  - Can be set to a specific integer to control wave size and reduce memory/CPU load

- **`prune_failure_threshold`** (default: 0.5)
  - Prune nodes whose fraction of peers with ≥1 FAIL intra test is ≥ this value
  - Range: 0.0 to 1.0 (0.5 = 50% failure threshold)
  - Helps remove problematic nodes before inter-group testing
  - Lower values (0.2-0.3) are more aggressive at removing problematic nodes

- **`port_retry_max`** (default: 3)
  - Max retry attempts for pairs whose logs show PORT_LISTEN_FAILED
  - Range: 0-10 retries with new TCP ports after each wave
  - Helps handle port conflicts during large-scale testing

- **`port_retry_gap`** (default: 1000)
  - Port gap when remapping ports for PORT_LISTEN_FAILED retries
  - Range: 1-65535
  - Starts at (max port in batch) + this gap to reduce overlap with ephemeral ports

- **`exclude_failed_interface_nodes`** (default: "true")
  - Legacy hint for reporting: preflight now prunes interface/GID-failed nodes automatically
  - Interface failures are excluded from mesh testing regardless of this flag

##### Legacy RDMA paths — deprecated

Existing RDMA users may temporarily retain `node_check.gid_index` and
`node_check.rdma_interfaces`. CVS normalizes them to
`connectivity_check.rdma.gid_index` and `connectivity_check.rdma.interfaces`
and emits a deprecation warning. If a legacy and canonical value are both
present, they must match. New configurations should use the canonical RDMA
paths; the compatibility paths will be removed in a future release.

#### IFoE Settings (`connectivity_check.ifoe`) — MI4XX scale-up fabric

IFoE validation is organized into fabric admission, strict L2 connectivity,
and TransferBench data-path validation. CVS owns `afmctl` discovery, privilege
handling, BDF and port discovery, strict coverage, traffic selection, timeout
derivation, and result parsing.

The earlier configuration shape exposed those implementation details directly.
They now follow this fixed policy:

| Previous setting | Current CVS behavior |
|---|---|
| `connectivity_mode` | Replaced by `l2ping.enabled` |
| `afmctl_path` | Resolve `afmctl` from the node environment before privilege escalation |
| `use_sudo` | Use the cluster's detected privilege policy |
| `bdf_discovery` / `bdfs` | Discover admitted AFM devices and BDFs from live topology |
| `dst_accelerators` | Build strict destination coverage from reconciled vPOD membership |
| `ports` | Test admitted, station-mask-enabled ports that are operationally up. Where no station mask is published there is no mask-based restriction, so every operationally up port is tested |
| `traffic_types` | Enforce IFoE request, IFoE response, and non-IFoE traffic |
| `loss_threshold_pct` | Default 0.0 (any reported loss fails the node); overridable via `l2ping.loss_threshold_pct` |
| `per_ping_timeout` / `ping_timeout` | Default 600s PSSH read timeout per afmctl invocation; overridable via `l2ping.ping_timeout` |

- **`fabric_checks`** (default: `false`)
  - Enables MI4XX-only AIFM/AFM/vPOD, station-mask, and IFoE port admission checks
  - Set to `true` only on MI4XX systems; it remains disabled for MI3XX systems
  - Requires `node_check.enabled: true`
- **`min_up_ports_per_gpu`** (default: `2`)
  - Minimum enabled IFoE ports each GPU must report in its station mask; a full station carries two ports and a half station one. Where the driver publishes no station mask, the same floor is applied to the UP ports reported by `afmctl show port`
  - The default fails a node whose scale-up fabric is un-provisioned (no enabled stations)
  - Set to `0` only for a diagnostic run that should admit an un-provisioned fabric
  - Applies only when `fabric_checks: true`

**Degraded-fabric warning.** A node is admitted when every GPU meets the
configured `min_up_ports_per_gpu` floor and passes the other fabric checks. A GPU
whose enabled IFoE ports fall **below** the floor fails the node (at the default
floor of `2`, that is any fully-dark mask; raise the floor to require more). A GPU
that meets the floor but has **fewer than all** ports enabled still **passes**
(it is fit for processing), and preflight emits a prominent warning in the log and
a banner in the HTML report: local GPU compute is unaffected, yet scale-up data
transfer (multi-GPU collectives) runs below full-fabric throughput. With the
diagnostic floor of `0`, a fully-dark mask is admitted but still raises that same
degraded-fabric warning rather than passing silently.

**Station-mask format.** The mask has 18 hex digits, one per IFoE station, and
each digit is that station's 4-lane enable mask. A station carries two ports of
two lanes each:

| Nibble | Meaning | Ports required UP |
|---|---|---|
| `f` | Full station | Both |
| `3` | Half station, lanes 0-1: the even port is enabled, the odd port is powered off by design | Even port |
| `c` | Half station, lanes 2-3: the odd port is enabled, the even port is powered off by design | Odd port |
| `0` | Station programmed off | None |
| anything else | Lanes of one port split; always fails | — |

Some platforms program half stations on purpose: Helios-P reports
`000fff333000fff333` on a healthy tray. Admission fails when the port a mask
nibble enables is not UP; the state of a port the mask disables is ignored.

- **`reject_partial_stations`** (default: `false`) — Fail when a mask has a half station (nibble `3` or `c`); set `true` only on a platform whose stations must all be full
- **`allow_disabled_stations`** (default: `true`) — Allow masks that intentionally disable ports
- **`expected_station_masks`** (default: `{}`) — Map of GPU BDF to expected 18-nibble station masks
- **`require_uniform_station_mask`** (default: `false`) — Require identical masks across GPUs on a node
- **`agent_process_name`** (default: `"inb-node-agent"`) — AIFM in-band node agent process name to verify
- **`aifm_mode`** (default: `"inband"`) — How AIFM programs the scale-up fabric. `"inband"` requires
  `agent_process_name` to be running on every node. `"sideband"` skips that probe, for platforms
  where AIFM runs out of band and no host agent exists. Any other value is rejected.

`min_up_ports_per_gpu` may also be set under `node_check` when `connectivity_check.ifoe` does not
define it; IFoE values take precedence when both are present.

**Unpublished station masks.** Some drivers expose the UALink bitmap but never write
it, so CVS reads no mask on a tray whose fabric is up. CVS records this as a notice,
not a failure and not a degraded-fabric warning, and admits the node on the IFoE port
state reported by `afmctl show port` against the BDFs from `afmctl show device`: every
GPU must still meet `min_up_ports_per_gpu` UP ports.

No mask-content rule can be checked without a mask. Where the config asks for
something **stricter** than the default — `expected_station_masks`,
`require_uniform_station_mask: true`, or `allow_disabled_stations: false` — the node
**fails**, naming the settings involved, rather than passing with the requirement
quietly dropped. Relax those settings to admit a tray whose driver publishes no mask.

One default rule is exempt, deliberately. `reject_partial_stations` defaults to
`true`, so it is a promise even when the config says nothing, but failing every
unpublished-mask node on it would reject the sideband platforms this path exists to
admit. A half-enabled station is therefore not detected as such on these nodes; it
instead shows up as fewer UP ports, which raises the degraded-fabric warning below.
Set `expected_station_masks` if a tray must prove its station layout.

A bitmap that exists but **cannot be read** is a failure, not an unpublished mask: an
empty value from a denied `sudo` or a sysfs error would otherwise admit the node on
port state alone. If every GPU reports this, check passwordless `sudo` and
read access to the bitmap attributes on the node.

With no mask to say which stations are enabled, every IFoE port counts: a GPU below
`min_up_ports_per_gpu` UP ports fails the node, and one that clears the floor without
every port UP raises the same degraded-fabric warning a partial mask does.

An un-provisioned fabric is still rejected, by the AFM device check that requires every
device to report `config_phase ACTIVE`. A node where only *some* GPUs publish a mask
fails: that is inconsistent driver state. A node where no GPU exposes the attribute at
all also fails — it has no scale-up fabric.

##### L2 ping (`connectivity_check.ifoe.l2ping`)

Runs `afmctl test ping` with strict full-mesh coverage on every admitted IFoE
port and validates per-port and aggregate summary accounting.

- **`enabled`** (default: `false`)
  - Enables the mandatory L2 connectivity gate before TransferBench and RDMA
- **`pings_per_port`** (default: `3`)
  - Number of ping samples sent per selected IFoE port pair
- **`ping_timeout`** (default: `600`)
  - PSSH `read_timeout` in seconds for each `afmctl` ping invocation. Raise this when large
    port counts or half-cabled BDFs make a sweep take longer than the previous
    180s cap (measured healthy sweep ~117s, half-cabled ~260s).
- **`loss_threshold_pct`** (default: `0.0`)
  - Maximum tolerated packet loss percentage per traffic type. Keep `0.0` for a
    strict gate; raise it only when known-dead ports should not fail the node.

##### TransferBench (`connectivity_check.ifoe.transferbench`)

- **`enabled`** (default: `false`)
  - Enables the TransferBench IFoE data-path gate before RDMA
- **`scope`** (default: `"node"`)
  - `"node"` runs an independent smoketest on each node
  - `"cluster"` runs one multi-rank test across the admitted cluster
- **`profile`** (default: `"smoketest"`)
  - Selects the CVS-supported test profile; `"smoketest"` is currently supported
- **`message_sizes`** (default: `["1K", "16M"]`)
  - Message sizes exercised by the selected profile
- **`iterations`** (default: `2`)
  - Validated iterations per test and message size
- **`warmup_iterations`** (default: `0`)
  - Warmup iterations performed before validation

#### Node Smoke Tier 1 (`node_smoke_tier1`)

Runs Node Smoke Tier 1 (Primus `node_smoke`) on each reachable node via `primus-cli direct --single -- node_smoke`
over parallel SSH (no Slurm required). Reference: Primus `docs/02-user-guide/node-smoke-test-instruction.md`
on branch `dev/preflight-direct-test`.

Legacy config key `node_smoke` is accepted as an alias for `node_smoke_tier1`.

- **`connectivity_mode`** (default: `"run"`)
  - `"run"` — execute Node Smoke Tier 1 on every reachable node
  - `"skip"` — preflight records a SKIPPED result and does not invoke Primus
- **`auto_setup`** (default: `true`)
  - Clone/update Primus and create the venv with minimal deps (ROCm PyTorch) before Node Smoke Tier 1
- **`setup_timeout`** (default: `600`)
  - SSH timeout (seconds) for the per-node Primus auto_setup step
- **`force_reclone`** (default: `false`)
  - Remove `primus_dir` and clone fresh on every run (destructive)
- **`shared_install`** (default: `true`)
  - Leader node clones/installs on shared NFS home; other nodes wait (recommended for shared home)
- **`pip_install_mode`** (default: `"minimal"`)
  - `"minimal"` — ROCm PyTorch and numpy; `"requirements"` — `pip install -r requirements.txt`; `"skip"` — venv only
- **`torch_pip_index_url`** (default: `"https://download.pytorch.org/whl/rocm7.2"`)
  - PyTorch wheel index for minimal install; match your ROCm version
  - auto_setup reinstalls an importable torch whose HIP major.minor does not match `rocm<major>.<minor>` in this URL
  - An older wheel that imports, then crashes on the first kernel, is replaced. An index URL without that token reinstalls only when torch does not import.
- **`primus_git_url`** (default: `"https://github.com/AMD-AIG-AIMA/Primus.git"`)
- **`primus_git_branch`** (default: `"dev/preflight-direct-test"`)
- **`primus_git_recurse_submodules`** (default: `false`)
- **`primus_dir`** (default: `"/home/{user-id}/INSTALL/Primus"`)
  - Required when `connectivity_mode` is `"run"`; `{user-id}` is resolved at runtime
- **`venv_activate`** (default: `"/home/{user-id}/envs/preflight/.venv/bin/activate"`)
  - Required when `connectivity_mode` is `"run"`
- **`venv_python`** (default: `""`)
  - Interpreter on each node that creates the venv, such as `"python3.12"` or an absolute path. The ROCm torch wheels need Python 3.10 or newer, so set this when the node's `python3` is older; otherwise pip fails with `No matching distribution found for torch`.
  - Empty uses `python3` and keeps an existing venv. When set, a venv built by a different Python major.minor is deleted and recreated. Node Smoke Tier 3 inherits it from Tier 1.
- **`gpus_per_node`** (default: `8`)
- **`master_port`** (default: `1234`)
- **`dump_path`** (default: `""`)
  - Per-node smoke JSON output; empty uses `<reporting.artifacts_root_dir>/node_smoke`
- **`expected_rdma_nics`** (default: `null`)
  - Defaults to `connectivity_check.rdma.expected_nic_count`, then the length of `connectivity_check.rdma.interfaces`, when null
- **`ulimit_l_min_gb`** (default: `32`) — FAIL below this memlock limit; `0` disables
- **`shm_min_gb`** (default: `8`) — FAIL below this `/dev/shm` size; `0` disables
- **`skip_dmesg`** (default: `false`)
- **`allow_foreign_procs`** (default: `false`)
- **`allowed_procs`** (default: `"gpuagent,rocm-smi-daemon,amd-smi,dcgm-exporter"`)
- **`require_tools`** (default: `""`) — empty = warn only
- **`nccl_socket_ifname`** / **`gloo_socket_ifname`** (default: `""`)
  - Required on nodes with more than one IP interface: set it to the interface that carries the node's cluster-file address. When it is empty and `tier2_perf` is true, CVS warns before launch and in the preflight report unless the cluster file `env_vars` sets `NCCL_SOCKET_IFNAME`. Without either setting, RCCL chooses the interface itself and the local all-reduce can time out. An empty `gloo_socket_ifname` follows `nccl_socket_ifname`.
- **`nccl_ib_hca`** (default: `""`) — defaults to comma-joined `connectivity_check.rdma.interfaces`
- **`nccl_ib_gid_index`** (default: `null`) — defaults to `connectivity_check.rdma.gid_index`
- **`ssh_timeout`** (default: `300`)
- **`extra_args`** (default: `[]`) — additional flags forwarded to primus-cli

#### Node Smoke Tier 2 perf sanity (`node_smoke_tier1.tier2_perf`)

When `tier2_perf` is `true`, preflight forwards `--tier2-perf` to Primus `node_smoke`, enabling all three Tier 2 checks on each node (same as `launch_nodesmoke_ssh.sh -- --tier2-perf`):

1. **Large GEMM TFLOPS floor** — 8192³ bf16 `torch.matmul`; FAIL below `gemm_tflops_min` (default 600)
2. **HBM D2D bandwidth** — 512 MB device-to-device copy; FAIL below `hbm_gbs_min` (default 2000 GB/s)
3. **Local multi-GPU RCCL all-reduce** — node-local only; FAIL below `rccl_gbs_min` (default 100 GB/s)

On nodes with more than one IP interface, set `node_smoke_tier1.nccl_socket_ifname` (or `NCCL_SOCKET_IFNAME` in the cluster file `env_vars`) before enabling Node Smoke Tier 2. RCCL init uses it for bootstrap even though the all-reduce is local-only. `NCCL_IB_HCA` and `NCCL_IB_GID_INDEX` default from `connectivity_check.rdma`.

- **`tier2_perf`** (default: `true`) — master switch; maps to `--tier2-perf`
- **`gemm_tflops_min`** (default: `600`) — `--gemm-tflops-min`
- **`hbm_gbs_min`** (default: `2000`) — `--hbm-gbs-min`
- **`rccl_gbs_min`** (default: `100`) — `--rccl-gbs-min`
- **`rccl_size_mb`** (default: `64`) — `--rccl-size-mb`
- **`rccl_timeout_sec`** (default: `120`) — `--rccl-timeout-sec`

Tier 2 runs need a longer SSH budget; when `tier2_perf` is enabled the effective timeout is at least 600 seconds even if `ssh_timeout` is lower.

#### Node Smoke Tier 3 (`node_smoke_tier3`)

Runs Node Smoke Tier 3 (`primus-cli direct -- preflight --host --gpu --network`) across the cluster with a distributed rendezvous. Independent of Tier 1 — disabling `node_smoke_tier1` does not disable Tier 3.

- **`connectivity_mode`** (default: `"run"`) — `"run"` or `"skip"`
- **`auto_setup`** (default: `true`) — clone/update Primus and create venv before Tier 3 (falls back to Tier 1 paths)
- **`primus_dir`** / **`venv_activate`** — optional; empty inherits from `node_smoke_tier1`
- **`gpus_per_node`** (default: `8`) — GPUs per node for torchrun
- **`master_port`** (default: `1234`) — `MASTER_PORT` for the distributed env
- **`dump_path`** — empty uses `<reporting.artifacts_root_dir>/node_smoke_tier3`
- **`report_file_name`** (default: `"node_smoke_tier3"`) — base name for Primus markdown/PDF reports
- **`dist_timeout_sec`** (default: `120`) — timeout for `torch.distributed` init while aggregating the report
- **`save_pdf`** (default: `false`) — also emit a PDF report when true
- **`nccl_socket_ifname`** / **`gloo_socket_ifname`** / **`nccl_ib_hca`** / **`nccl_ib_gid_index`** — NCCL transport overrides (same semantics as Tier 1); set `nccl_socket_ifname` or cluster file `env_vars.NCCL_SOCKET_IFNAME` on nodes with more than one IP interface. Tier 3 does not inherit Tier 1's setting; CVS warns in the log and the preflight report when neither value is set.
- **`ssh_timeout`** (default: `600`) — SSH timeout for the parallel cluster run
- **`extra_args`** (default: `[]`) — additional flags forwarded to `primus-cli`

Legacy config key `tier3_info` is accepted as an alias for `node_smoke_tier3`.

### Reporting Settings (`reporting`)

- **`generate_html_report`** (default: `true`)
  - Whether to generate detailed HTML report
  - Set to `false` to disable HTML report generation

- **`artifacts_root_dir`** (default: `"/home/{user-id}/preflight"`)
  - Root directory where preflight artifacts are saved
  - Includes HTML reports and RDMA full_mesh workspace logs under `rdma_connectivity_workspace/`
  - Must be writable by the user running the tests

- **`generate_rdma_pairs_csv`** (default: `true`)
  - Whether to generate CSV file with failed RDMA pairs alongside HTML report
  - Set to `false` to disable CSV generation

## Usage Examples

Replace every `<changeme>` before running; see `gid_index` above for choosing the index.

### Basic 8-Node Cluster Check

```json
{
  "preflight": {
    "node_check": {
      "enabled": true,
      "gpus_per_node": 8,
      "expected_rocm_version": "6.2.0"
    },
    "connectivity_check": {
      "rdma": {
        "connectivity_mode": "basic",
        "gid_index": "<changeme>",
        "interfaces": ["rocep28s0", "rocep62s0", "rocep79s0", "rocep96s0"],
        "ibv_test_timeout": 90,
        "ibv_test_port_range": "10000-50000"
      }
    }
  }
}
```

### Comprehensive Full-Mesh Testing

```json
{
  "preflight": {
    "node_check": {
      "enabled": true,
      "gpus_per_node": 8,
      "expected_rocm_version": "6.2.0"
    },
    "connectivity_check": {
      "rdma": {
        "connectivity_mode": "full_mesh",
        "gid_index": "<changeme>",
        "interfaces": ["rocep28s0", "rocep62s0", "rocep79s0", "rocep96s0"],
        "ibv_test_timeout": 120,
        "ibv_test_port_range": "10000-50000"
      }
    }
  }
}
```

### Configuration-Only Validation (Skip Connectivity)

```json
{
  "preflight": {
    "node_check": {
      "enabled": true,
      "gpus_per_node": 8,
      "expected_rocm_version": "6.2.0"
    },
    "connectivity_check": {
      "rdma": {
        "connectivity_mode": "skip"
      }
    }
  }
}
```

### Enable Primus Node Smoke with Tier 2 perf

```json
{
  "preflight": {
    "node_check": {
      "expected_rocm_version": "6.4.2"
    },
    "connectivity_check": {
      "rdma": {
        "gid_index": "<changeme>",
        "interfaces": ["rdma0", "rdma1", "rdma2", "rdma3", "rdma4", "rdma5", "rdma6", "rdma7"]
      }
    },
    "node_smoke_tier1": {
      "connectivity_mode": "run",
      "auto_setup": true,
      "shared_install": true,
      "primus_dir": "/home/{user-id}/INSTALL/Primus",
      "venv_activate": "/home/{user-id}/envs/preflight/.venv/bin/activate",
      "gpus_per_node": 8,
      "tier2_perf": true,
      "gemm_tflops_min": 700,
      "hbm_gbs_min": 4500,
      "rccl_gbs_min": 180,
      "nccl_ib_hca": "rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7",
      "ssh_timeout": 600
    }
  }
}
```

### Enable Node Smoke Tier 1 and Tier 3

```json
{
  "preflight": {
    "node_check": {
      "expected_rocm_version": "6.4.2"
    },
    "connectivity_check": {
      "rdma": {
        "gid_index": "<changeme>",
        "interfaces": ["rdma0", "rdma1", "rdma2", "rdma3", "rdma4", "rdma5", "rdma6", "rdma7"]
      }
    },
    "node_smoke_tier1": {
      "connectivity_mode": "run",
      "auto_setup": true,
      "shared_install": true,
      "primus_dir": "/home/{user-id}/INSTALL/Primus",
      "venv_activate": "/home/{user-id}/envs/preflight/.venv/bin/activate",
      "gpus_per_node": 8
    },
    "node_smoke_tier3": {
      "connectivity_mode": "run",
      "ssh_timeout": 600
    }
  }
}
```

### Enable Primus Node Smoke

```json
{
  "preflight": {
    "node_check": {
      "expected_rocm_version": "6.4.2"
    },
    "connectivity_check": {
      "rdma": {
        "gid_index": "<changeme>",
        "interfaces": ["rdma0", "rdma1", "rdma2", "rdma3", "rdma4", "rdma5", "rdma6", "rdma7"]
      }
    },
    "node_smoke_tier1": {
      "connectivity_mode": "run",
      "auto_setup": true,
      "shared_install": true,
      "primus_dir": "/home/{user-id}/INSTALL/Primus",
      "venv_activate": "/home/{user-id}/envs/preflight/.venv/bin/activate",
      "gpus_per_node": 8
    }
  }
}
```

### Advanced Configuration with Debug and Tuning

```json
{
  "preflight": {
    "debug": {
      "scriptlet": true
    },
    "node_check": {
      "enabled": true,
      "gpus_per_node": 8,
      "expected_rocm_version": "7.2.0"
    },
    "connectivity_check": {
      "rdma": {
        "connectivity_mode": "full_mesh",
        "gid_index": "<changeme>",
        "interfaces": ["rocep28s0", "rocep62s0", "rocep79s0", "rocep96s0", "rocep158s0", "rocep190s0", "rocep206s0", "rocep222s0"],
        "nodes_per_full_mesh_group": 32,
        "ibv_test_timeout": 180,
        "ibv_test_port_range": "15000-20000",
        "inter_full_mesh_group_pairs_per_wave": 4,
        "prune_failure_threshold": 0.3,
        "port_retry_max": 5,
        "port_retry_gap": 2000
      }
    },
    "reporting": {
      "generate_html_report": true,
      "artifacts_root_dir": "/home/{user-id}/preflight",
      "generate_rdma_pairs_csv": true
    }
  }
}
```

## Running Preflight Checks

```bash
# Basic usage with default config
cvs run preflight_checks --cluster_file cluster.json --config_file preflight_config.json

# Run only Node Smoke Tier 1
cvs run preflight_checks test_node_smoke_tier1 \
  --cluster_file cluster.json \
  --config_file preflight_config.json

# Run only Node Smoke Tier 3
cvs run preflight_checks test_node_smoke_tier3 \
  --cluster_file cluster.json \
  --config_file preflight_config.json

# With custom HTML output
cvs run preflight_checks \
  --cluster_file cluster.json \
  --config_file preflight_config.json \
  --html /path/to/preflight_report.html \
  --self-contained-html
```

## Troubleshooting

### Common Issues

1. **GID Check Failures**
   - Ensure RDMA drivers are loaded: `lsmod | grep rdma`
   - Check interface status: `rdma link show`
   - List GIDs with their types and addresses: `show_gids` (or `ibv_devinfo -v -d <device>`)
   - Verify GID entries: `cat /sys/class/infiniband/*/ports/1/gids/<gid_index>`
   - Verify GID types: `cat /sys/class/infiniband/*/ports/1/gid_attrs/types/<gid_index>`

2. **RDMA Connectivity Failures**
   - Check firewall settings: `sudo ufw status`
   - Verify ibv_rc_pingpong is available: `which ibv_rc_pingpong`
   - Enable debug mode: set `"scriptlet": true` for detailed logs
   - Check port conflicts in the specified `ibv_test_port_range`
   - Test manual connectivity: `ibv_rc_pingpong -d <device> -g <gid_index>`

3. **ROCm Version Mismatches**
   - Check ROCm installation: `amd-smi version`
   - Verify consistent installation across nodes
   - Update expected_rocm_version in config

4. **Missing RDMA Interfaces**
   - List interfaces: `ls /sys/class/infiniband/`
   - Update `connectivity_check.rdma.interfaces` to match your cluster setup
   - Ensure all expected interfaces are present on each node

5. **Node-Health Failures**
   - Compare `gpus_per_node` with `amd-smi list`
   - Verify AMDGPU and KFD are loaded and inspect kernel errors in `dmesg`
   - Confirm `expected_rocm_version` matches `amd-smi version`

6. **IFoE Fabric or L2 Failures**
   - Confirm AIFM/AFM services are healthy, and the in-band node agent too unless `aifm_mode` is `sideband`, where no host agent exists
   - Inspect the HTML report for vPOD, station-mask, down-port, and coverage errors
   - Verify `afmctl` is installed and available through the cluster environment

7. **TransferBench Failures**
   - Review the captured TransferBench output and exit status in the report
   - Confirm all admitted nodes resolve to one consistent vPOD
   - Reduce to `scope: "node"` to isolate a failing host before retrying cluster scope

8. **Node Smoke Failures**
   - Node Smoke runs by default; set `node_smoke_tier1.connectivity_mode` to `"skip"` to disable it
   - Verify `primus_dir` and `venv_activate`, or enable `auto_setup: true`
   - On shared NFS home, use `shared_install: true` to avoid parallel clone races
   - Match `torch_pip_index_url` to your ROCm version. auto_setup replaces an importable torch built for a different HIP/ROCm than that index
   - Review per-node fail reasons in the preflight HTML report

9. **Node Smoke Tier 3 Failures**
   - Tier 3 runs by default; set `node_smoke_tier3.connectivity_mode` to `"skip"` to disable it (independent of Tier 1)
   - Ensure NCCL transport env vars are set when validating RDMA/RCCL inventory findings
   - Review `<artifacts_root_dir>/node_smoke_tier3/node_smoke_tier3.md` on the leader node
   - Increase `ssh_timeout` or `dist_timeout_sec` on large or slow clusters

### Performance Considerations

**RDMA Connectivity Testing Times:**
- **Basic mode**: ~30 seconds for 8 nodes
- **Full mesh mode**: ~5-10 minutes for 8 nodes
- **Skip mode**: fastest path when validating only node-local checks

**Node Smoke Testing Times:**
- **First run with auto_setup**: several minutes per node (clone + ROCm PyTorch install)
- **Tier 1 subsequent runs**: ~30–60 seconds per node
- **Tier 2 with tier2_perf**: several minutes per node (GEMM + HBM + local RCCL)
- **Tier 3 cluster run**: ~2–10 minutes depending on cluster size and `ssh_timeout`

**Parallel Processing Impact:**
- **Small nodes_per_full_mesh_group (16-32)**: More rounds, less resource usage per node, better for resource-constrained environments
- **Large nodes_per_full_mesh_group (128+)**: Fewer rounds, more resource usage per node, faster overall completion
- **Debug mode impact**: `scriptlet=true` adds 10-30% overhead due to strace logging

**Advanced Parameter Tuning:**
- **inter_full_mesh_group_pairs_per_wave**: Lower values (2-4) reduce memory/CPU load but increase test time
- **prune_failure_threshold**: Lower values (0.2-0.3) are more aggressive at removing problematic nodes
- **Port retry settings**: Higher retry counts help in congested network environments but increase test time

### Network Requirements

- **Ports**: Ensure ibv_test_port_range is not blocked by firewalls
- **RDMA**: InfiniBand or RoCE interfaces must be active
- **SSH**: Passwordless SSH access to all cluster nodes
- **Privileges**: Some checks may require sudo access for system information

## Integration with Performance Tests

The preflight checks are designed to run before:

1. **IB Performance Tests** (`ib_perf_bw_test`)
2. **RCCL Training Tests** (`rccl_multinode_*`)
3. **Inference Workloads** (PyTorch, JAX, etc.)

A typical workflow:

```bash
# 1. Run preflight checks
cvs run preflight_checks --cluster_file cluster.json --config_file preflight_config.json

# 2. If preflight passes, run performance tests
cvs run ib_perf_bw_test --cluster_file cluster.json --config_file ib_config.json

# 3. Run RCCL training tests
cvs run rccl_multinode_default_cvs --cluster_file cluster.json --config_file rccl_config.json
```

This ensures your cluster is healthy before running resource-intensive performance tests.

Within preflight, the mandatory order is node health and optional scale-up
fabric admission, then l2ping, then TransferBench, then Node Smoke Tier 1/2 and
Tier 3 (when enabled), followed by RDMA checks. Setting
`connectivity_check.rdma.connectivity_mode` to `"skip"` skips RDMA without
disabling the independent IFoE gates or Node Smoke tiers.
