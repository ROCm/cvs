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
        "gid_index": "3",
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

Every parameter -- with its type, real default, constraints and an example --
is documented by `cvs man`:

```bash
cvs man preflight_checks              # every parameter
cvs man preflight_checks gid_index    # a single parameter
cvs man preflight_checks --json       # machine-readable
```

That reference is generated from `PreflightConfigFile` in
`cvs/parsers/schemas.py`, so it cannot drift from the code the way a
hand-written table does. All parameters are optional and have sensible
defaults.

### Important Update: RDMA Connectivity Testing

**As of this version, preflight checks now use `ibv_rc_pingpong` instead of `rping` for RDMA connectivity testing.**

**Why this change?**
- `rping` uses RDMA Connection Manager (`rdma_cm`) which is more forgiving of network issues
- `ibv_rc_pingpong` uses direct InfiniBand verbs (same as RCCL) which is more strict
- This change allows preflight checks to detect the same connectivity issues that cause RCCL failures
- **Result**: Better correlation between preflight results and actual RCCL performance

**Updated parameter names**: Configuration parameters now use accurate names (`ibv_test_timeout`, `ibv_test_port_range`) that reflect the use of `ibv_rc_pingpong` for testing.

### Node Smoke Tier 3 report settings (`node_smoke_tier3`)

These parameters are not yet covered by `cvs man`:

- **`report_file_name`** (default: `"node_smoke_tier3"`) — base name for Primus markdown/PDF reports
- **`dist_timeout_sec`** (default: `120`) — timeout for `torch.distributed` init while aggregating the report
- **`save_pdf`** (default: `false`) — also emit a PDF report when true

### Legacy RDMA paths — deprecated

Existing RDMA users may temporarily retain `node_check.gid_index` and
`node_check.rdma_interfaces`. CVS normalizes them to
`connectivity_check.rdma.gid_index` and `connectivity_check.rdma.interfaces`
and emits a deprecation warning. If a legacy and canonical value are both
present, they must match. New configurations should use the canonical RDMA
paths; the compatibility paths will be removed in a future release.

### IFoE settings that are no longer configurable

IFoE validation (`connectivity_check.ifoe`) used to expose implementation
details -- fabric discovery, privilege handling, port selection, timeouts --
directly as config keys. Those keys are no longer read; CVS now derives all
of this automatically and follows a fixed policy:

| Previous setting | Current CVS behavior |
|---|---|
| `connectivity_mode` | Replaced by `l2ping.enabled` |
| `afmctl_path` | Resolve `afmctl` from the node environment before privilege escalation |
| `use_sudo` | Use the cluster's detected privilege policy |
| `bdf_discovery` / `bdfs` | Discover admitted AFM devices and BDFs from live topology |
| `dst_accelerators` | Build strict destination coverage from reconciled vPOD membership |
| `ports` | Test admitted, station-mask-enabled ports that are operationally up |
| `traffic_types` | Enforce IFoE request, IFoE response, and non-IFoE traffic |
| `loss_threshold_pct` | Default 0.0 (any reported loss fails the node); overridable via `l2ping.loss_threshold_pct` |
| `per_ping_timeout` / `ping_timeout` | Default 600s PSSH read timeout per afmctl invocation; overridable via `l2ping.ping_timeout` |

## Usage Examples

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
        "gid_index": "3",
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
        "gid_index": "3",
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
      "gid_index": "3",
      "expected_rocm_version": "6.4.2",
      "rdma_interfaces": ["rdma0", "rdma1", "rdma2", "rdma3", "rdma4", "rdma5", "rdma6", "rdma7"]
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
      "nccl_ib_gid_index": 3,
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
      "gid_index": "3",
      "expected_rocm_version": "6.4.2",
      "rdma_interfaces": ["rdma0", "rdma1", "rdma2", "rdma3", "rdma4", "rdma5", "rdma6", "rdma7"]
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
      "gid_index": "3",
      "expected_rocm_version": "6.4.2",
      "rdma_interfaces": ["rdma0", "rdma1", "rdma2", "rdma3", "rdma4", "rdma5", "rdma6", "rdma7"]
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
        "gid_index": "3",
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
   - Verify GID entries: `cat /sys/class/infiniband/*/ports/1/gids/3`
   - Verify GID types: `cat /sys/class/infiniband/*/ports/1/gid_attrs/types/3`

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
   - Confirm AIFM/AFM services and the in-band node agent are healthy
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
