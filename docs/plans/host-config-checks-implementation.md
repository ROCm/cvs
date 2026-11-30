# Implementation Plan: Preflight Checks Extension → Host Configuration Test Suite

## Overview

The checks originally scoped for the preflight extension will be implemented under the existing `host_configs_cvs` test suite (`cvs/tests/platform/`) rather than as an extension of the preflight suite. The branch (`feature/preflight_checks_extension`) will be force-pushed with the new implementation targeting host configuration.

**Ping check is removed.** NIC firmware/driver version checks are handled by a separate team member.

---

## 1. Codebase Survey: Existing `host_configs_cvs` Integration Points

### Fixtures (module-scoped)
- `cluster_file(pytestconfig)` — returns CLI `--cluster_file` path
- `config_file(pytestconfig)` — returns CLI `--config_file` path
- `cluster_dict(cluster_file)` — JSON-loads and resolves `{placeholder}` vars; contains `node_dict`, `username`, `priv_key_file`, etc.
- `config_dict(config_file, cluster_dict)` — JSON-loads, extracts `config['host']` sub-dict, removes `_`-prefixed doc keys via `omit_doc_config_keys`, resolves placeholders
- `lifecycle()` — `HealthLifecycle()` for wall-clock stage recording
- `host_res_dict()` — empty `{}` accumulated by all checks; bound by Run Deck profile at module teardown
- `orch` — provided by `cvs/tests/conftest.py`; `orch.all.exec(cmd)` → `{node: stdout}`

### Test function pattern
Every test receives `(orch, config_dict, host_res_dict, cluster_dict, lifecycle)`. Each test:
1. Resets `globals.error_list = []`
2. Runs `orch.all.exec(cmd)` inside `timed_stage(lifecycle, LABEL)`
3. Calls `host_configs_rundeck.eval_<check>(out_dict, ...)` → `(records, messages)`
4. Calls `_fail_messages(messages)` to accumulate failures
5. Calls `_capture_host_rundeck(host_res_dict, cluster_dict, LABEL, records)` for Run Deck
6. Calls `update_test_result()` to finalize pytest pass/fail

### `host_configs_rundeck.py` patterns
- Each check has a string constant (e.g., `OS_RELEASE = 'os_release'`) in `CHECK_IDS`
- `eval_<check>(out_dict, params)` returns `(records, messages)`
- `records` is `{node: build_node_record(status, items, summary)}` where status is `'pass'`, `'fail'`, or `'na'`
- Config values come from `config_dict['host'][<key>]`

---

## 2. Files to Delete

| File | Reason |
|---|---|
| `cvs/lib/preflight/node_reachability.py` | `PingReachabilityCheck` removed; `UptimeCheck` refactored to plain lib function |
| `cvs/lib/preflight/ssh_mesh_connectivity.py` | Core logic moves to `cvs/lib/ssh_mesh_lib.py` |
| `cvs/lib/preflight/etc_hosts_consistency.py` | Logic moves to `cvs/lib/etc_hosts_lib.py` |
| `cvs/lib/preflight/limits_conf_check.py` | Logic moves to `cvs/lib/limits_conf_lib.py` |
| `cvs/lib/preflight/broadcom_rdma_qos.py` | Merged into `cvs/lib/rdma_qos_lib.py` |
| `cvs/lib/preflight/ainic_pfc_qos_dcqcn.py` | Merged into `cvs/lib/rdma_qos_lib.py` |
| `cvs/lib/preflight/unittests/test_broadcom_rdma_qos.py` | Tests for deleted file |
| `cvs/lib/preflight/unittests/test_etc_hosts_consistency.py` | Tests for deleted file |
| `cvs/lib/preflight/unittests/test_limits_conf_check.py` | Tests for deleted file |
| `cvs/lib/preflight/unittests/test_node_reachability.py` | Tests for deleted file |
| `cvs/lib/preflight/unittests/test_ssh_mesh_connectivity.py` | Tests for deleted file |
| `cvs/lib/preflight/unittests/test_rdma_qos.py` | Tests for deleted file |
| `cvs/unittests/test_preflight_nic_schema_validation.py` | Validates removed preflight schema models |

**Do NOT delete** (out of scope, owned by another team member):
- `cvs/lib/preflight/nic_firmware_check.py`
- `cvs/lib/preflight/nic_driver_version.py`
- Their respective unit tests

---

## 3. Files to Refactor

### `cvs/tests/preflight/preflight_checks.py`

Remove these test functions:
- `test_node_ping_reachability`
- `test_ssh_mesh_connectivity`
- `test_node_uptime`
- `test_etc_hosts_consistency`
- `test_limits_conf`
- `test_rdma_qos`

Remove helper functions no longer needed:
- `_ping_check_config`, `_ping_check_enabled`
- `_ssh_mesh_config`, `_ssh_mesh_enabled`
- `_uptime_check_config`, `_uptime_check_enabled`
- `_etc_hosts_config`, `_etc_hosts_enabled`
- `_limits_conf_config`, `_limits_conf_enabled`
- `_scale_out_config`, `_rdma_qos_enabled`, `_rdma_qos_ainic_enabled`, `_rdma_qos_ainic_config`
- `_rdma_qos_broadcom_enabled`, `_rdma_qos_broadcom_config`

Remove imports:
- `from cvs.lib.preflight.node_reachability import PingReachabilityCheck, UptimeCheck`
- `from cvs.lib.preflight.ssh_mesh_connectivity import SshMeshConnectivityCheck`
- `from cvs.lib.preflight.etc_hosts_consistency import EtcHostsConsistencyCheck`
- `from cvs.lib.preflight.limits_conf_check import LimitsConfCheck`
- `from cvs.lib.preflight.ainic_pfc_qos_dcqcn import PfcValidationCheck, QosValidationCheck, DcqcnValidationCheck`
- `from cvs.lib.preflight.broadcom_rdma_qos import BroadcomRdmaQosCheck`

Remove from `test_generate_preflight_report`'s `required_checks`:
- `'ping_reachability'`, `'ssh_mesh_connectivity'`, `'node_uptime'`, `'etc_hosts_consistency'`, `'limits_conf'`, `'rdma_qos'`

### `cvs/parsers/schemas.py`

Remove these models:
- `PreflightScaleOutConfig`
- `PreflightRdmaQosConfig`
- `PreflightBroadcomRdmaQosDscpEntry`, `PreflightBroadcomRdmaQosQosConfig`, `PreflightBroadcomRdmaQosConfig`
- `PreflightMellanoxRdmaQosConfig`, `PreflightAinicRdmaQosConfig`
- `PreflightPingCheckConfig`, `PreflightUptimeCheckConfig`
- `PreflightEtcHostsConfig`, `PreflightEtcHostsExtraEntry`
- `PreflightLimitsConfConfig`
- `PreflightSshMeshConfig`

Remove fields from existing models:
- `ssh_mesh` and `scale_out` from `PreflightConnectivityCheckConfig`
- `ping_check`, `uptime_check`, `etc_hosts`, `limits_conf` from `PreflightNodeCheckConfig`

### `cvs/input/config_file/preflight/preflight_config.json`

Remove:
- `preflight.node_check.ping_check`
- `preflight.node_check.uptime_check`
- `preflight.node_check.etc_hosts`
- `preflight.node_check.limits_conf`
- `preflight.connectivity_check.ssh_mesh`
- `preflight.connectivity_check.scale_out` (coordinate with other team member on `nic_firmware`/`nic_driver_version` sub-blocks)

### `cvs/lib/preflight/report.py`

Remove `_summarize_*` / `_generate_*_html` method pairs for removed checks:
- ping_reachability, ssh_mesh, etc_hosts, limits_conf, pfc_qos_dcqcn/rdma_qos

Remove their registrations from `_generate_preflight_summary()` and `_generate_html_content()`.

---

## 4. Files to Create

### `cvs/lib/cluster_info.py` — Uptime/Load Collection

```python
def collect_node_uptime(phandle, uptime_warn_seconds=600, load_warn_threshold=None):
    """
    Collect uptime and load average from every reachable node.
    Logs INFO when healthy; WARNING if uptime is short or load is high.
    Returns {node: {uptime_seconds, load_avg_1m, load_avg_5m, load_avg_15m}}.
    Never raises; never returns PASS/FAIL.
    """
```

- Runs `cat /proc/uptime` and `cat /proc/loadavg` per node via `phandle.exec`
- Logs WARNING per node when uptime < `uptime_warn_seconds` or load > `load_warn_threshold`
- Returns structured dict; malformed output nodes are omitted with a WARNING

### `cvs/lib/ssh_mesh_lib.py` — Standalone SSH Mesh

```python
def run_ssh_mesh(phandle, peer_map, ssh_timeout_sec=10):
    """
    Execute all N×(N-1) directed SSH mesh connections.
    Returns {(source_node, dest_node): {'status': 'PASS'|'FAIL', 'error': str|None}}.
    All ordered pairs always present. Single-node cluster returns empty dict.
    """
```

- Builds one shell snippet per source node probing each peer
- Dispatches via `phandle.exec_cmd_list(cmd_list)` (all source nodes run simultaneously)
- Output format per line: `SSH_PAIR:<source>:<dest>:PASS` or `SSH_PAIR:<source>:<dest>:FAIL:<reason>`

### `cvs/lib/etc_hosts_lib.py` — `/etc/hosts` Consistency

```python
def check_etc_hosts(phandle, cluster_dict):
    """
    Validate /etc/hosts on every node covers every other cluster node.
    Returns {node: {'status': 'PASS'|'FAIL', 'missing_pairs': [...], 'errors': [...]}}.
    """
```

- Derives required `{ip, hostname}` pairs from `cluster_dict['node_dict']`
- Runs `cat /etc/hosts` on all nodes
- FAIL if any cluster node is missing from any node's `/etc/hosts`

### `cvs/lib/limits_conf_lib.py` — `limits.conf` Validation

```python
DEFAULT_REQUIRED_LINES = [
    "* soft memlock unlimited",
    "* hard memlock unlimited",
    "* soft nofile 1048576",
    "* hard nofile 1048576",
]

def check_limits_conf(phandle, required_lines=None):
    """
    Validate required lines are present in /etc/security/limits.conf.
    Uses * (PAM wildcard) as domain — not root/ubuntu — for portability.
    Returns {node: {'status': 'PASS'|'FAIL', 'missing_lines': [...], 'errors': [...]}}.
    """
```

- Matching is whitespace-insensitive (`' '.join(line.split())`) and order-independent
- Hard FAIL if any required line missing on any node

### `cvs/lib/rdma_qos_lib.py` — Standalone RDMA QoS (Vendor-specific blocks, auto-detected)

NIC type is determined by kernel module: `ionic_rdma` → AINIC, `bnxt_re` → Thor2, `mlx5_core` → Mellanox.
The user enables the block matching their hardware. The test suite reads the enabled block and validates.

```python
def detect_rdma_vendor(phandle):
    """Run lsmod on all nodes. Return {node: 'ainic'|'thor2'|'mellanox'|'unknown'}."""

def check_ainic_rdma_qos(phandle, ainic_config):
    """Validate AINIC PFC, QoS, and DCQCN via nicctl. Return {node: {status, vendor, errors}}."""

def check_thor2_rdma_qos(phandle, thor2_config):
    """Validate Thor2 ETS/NVM settings via niccli. Return {node: {status, vendor, errors}}."""

def check_mellanox_rdma_qos(phandle, mellanox_config):
    """Placeholder. Always returns SKIPPED for every node."""

def check_rdma_qos(phandle, rdma_qos_config):
    """Auto-detect vendor, dispatch to the appropriate check, return merged {node: result}."""
```

---

## 5. Config File Changes

### `cvs/input/config_file/platform/host_config.json`

Add these new keys under `"host"`. All new checks are disabled by default.

```json
{
  "host": {

    "_comment_uptime": "Informational uptime and load collection. No pass/fail. Logs WARNING when uptime is short or load is high.",
    "uptime_warn_seconds": 600,
    "_comment_uptime_warn_seconds": "Log WARNING if a node has been up for fewer than this many seconds (default 10 minutes).",
    "load_warn_threshold": null,
    "_comment_load_warn_threshold": "Log WARNING if 1-minute load average exceeds this value. null disables load checking.",

    "_comment_etc_hosts": "Check that every node has /etc/hosts entries for all other cluster nodes. FAIL if any entry is missing.",
    "etc_hosts": {
      "enabled": false
    },

    "_comment_limits_conf": "Check that required lines are present in /etc/security/limits.conf on every node. FAIL if any line is missing.",
    "limits_conf": {
      "enabled": false,
      "required_lines": [
        "* soft memlock unlimited",
        "* hard memlock unlimited",
        "* soft nofile 1048576",
        "* hard nofile 1048576"
      ],
      "_comment_required_lines": "Lines that must be present on every node. The * domain covers all users."
    },

    "_comment_ssh_mesh": "Check passwordless SSH connectivity between every ordered pair of cluster nodes. FAIL if any directed connection fails.",
    "ssh_mesh": {
      "enabled": false,
      "ssh_timeout_sec": 10,
      "_comment_ssh_timeout_sec": "ConnectTimeout in seconds for each SSH probe."
    },

    "_comment_rdma_qos": "RDMA QoS control-plane validation. NIC vendor is auto-detected from loaded kernel modules (ionic_rdma=AINIC, bnxt_re=Thor2, mlx5_core=Mellanox). Enable only the block that matches your hardware.",
    "rdma_qos": {
      "enabled": false,

      "_comment_ainic": "AINIC QoS settings validated via nicctl. Applies when ionic_rdma kernel module is loaded.",
      "ainic": {
        "enabled": false,

        "_comment_pfc": "Per-port PFC settings validated via: nicctl show port",
        "pfc": {
          "pause_type": "pfc",
          "rx_pause": "enable",
          "tx_pause": "enable"
        },

        "_comment_qos": "QoS DSCP/priority mapping and scheduling settings validated via: nicctl show qos",
        "qos": {
          "cts_dscp": 46,
          "cts_prio": 6,
          "data_dscp": 24,
          "data_prio": 0,
          "default_prio": 3,
          "cnp_dscp": 46,
          "cnp_prio": 6,
          "classification_type": "dscp",
          "_comment_scheduling": "Per-priority scheduling: priorities list maps to dwrr weights and rate-limit values (Gbps). 0 rate-limit means unlimited.",
          "scheduling": {
            "priorities":   [0,  3, 6],
            "dwrr":         [99, 1, 0],
            "rate_limit":    [0,  0, 10]
          }
        },

        "_comment_dcqcn": "DCQCN parameters validated via: nicctl show dcqcn -r <device> -i 1",
        "dcqcn": {
          "token_bucket_size": 800000,
          "ai_rate": 160,
          "alpha_update_interval": 1,
          "alpha_update_g": 512,
          "initial_alpha_value": 64,
          "rate_increase_byte_count": 431068,
          "hai_rate": 300,
          "rate_reduce_monitor_period": 1,
          "rate_increase_threshold": 1,
          "rate_increase_interval": 1,
          "cnp_dscp": 46
        }
      },

      "_comment_thor2": "Broadcom Thor2 NIC settings validated via niccli. Applies when bnxt_re kernel module is loaded. Loops through all GPU NICs per node.",
      "thor2": {
        "enabled": false,

        "_comment_qos": "ETS/PFC/APP settings validated via: niccli --dev <pci> qos --ets --show",
        "qos": {
          "prio_map": "0:0 1:0 2:0 3:1 4:0 5:0 6:0 7:2",
          "_comment_prio_map": "Expected PRIO_MAP from IEEE 8021QAZ ETS Configuration TLV.",
          "tc_bandwidth": "50% 50% 0%",
          "_comment_tc_bandwidth": "Expected TC Bandwidth from ETS TLV.",
          "tsa_map": "0:ets 1:ets 2:strict",
          "_comment_tsa_map": "Expected TSA_MAP from ETS TLV.",
          "pfc_enabled": "3",
          "_comment_pfc_enabled": "Expected PFC enabled value from IEEE 8021QAZ PFC TLV.",
          "_comment_app_tlv": "Expected APP TLV entries. Use dscp for Selector 5 entries, udp_or_dccp for Selector 3 entries.",
          "app_tlv": [
            {"priority": 7, "sel": 5, "dscp": 48},
            {"priority": 3, "sel": 5, "dscp": 26},
            {"priority": 3, "sel": 3, "udp_or_dccp": 4791}
          ],
          "tc_rate_limit": "100% 100% 100% 0% 0% 0% 0% 0%",
          "_comment_tc_rate_limit": "Expected TC Rate Limit line from qos --ets --show output."
        },

        "_comment_nvm": "NVM option settings validated via: niccli --dev <pci> nvm --getoption <option>",
        "nvm": {
          "support_rdma": "True",
          "performance_profile": "RoCE",
          "pcie_relaxed_ordering": "Enabled",
          "enable_sriov": null,
          "_comment_enable_sriov": "Set to Enabled or Disabled to validate SR-IOV setting. null skips this check."
        }
      },

      "_comment_mellanox": "Placeholder for future Mellanox RDMA QoS support. No parameters defined yet.",
      "mellanox": {
        "enabled": false
      }
    }
  }
}
```

---

## 6. Schema Changes (`cvs/parsers/schemas.py`)

### Add (new `HostConfig*` models)

```python
class HostConfigEtcHostsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = Field(default=False)

class HostConfigLimitsConfConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = Field(default=False)
    required_lines: list = Field(default_factory=lambda: [
        "* soft memlock unlimited", "* hard memlock unlimited",
        "* soft nofile 1048576", "* hard nofile 1048576",
    ])

class HostConfigSshMeshConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = Field(default=False)
    ssh_timeout_sec: int = Field(default=10, ge=1)

class HostConfigAinicPfcConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    pause_type: str = Field(default="pfc")
    rx_pause: str = Field(default="enable")
    tx_pause: str = Field(default="enable")

class HostConfigAinicQosSchedulingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    priorities: list = Field(default_factory=lambda: [0, 3, 6])
    dwrr: list = Field(default_factory=lambda: [99, 1, 0])
    rate_limit: list = Field(default_factory=lambda: [0, 0, 10])

class HostConfigAinicQosConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    cts_dscp: int = Field(default=46)
    cts_prio: int = Field(default=6)
    data_dscp: int = Field(default=24)
    data_prio: int = Field(default=0)
    default_prio: int = Field(default=3)
    cnp_dscp: int = Field(default=46)
    cnp_prio: int = Field(default=6)
    classification_type: str = Field(default="dscp")
    scheduling: HostConfigAinicQosSchedulingConfig = Field(default_factory=HostConfigAinicQosSchedulingConfig)

class HostConfigAinicDcqcnConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    token_bucket_size: int = Field(default=800000)
    ai_rate: int = Field(default=160)
    alpha_update_interval: int = Field(default=1)
    alpha_update_g: int = Field(default=512)
    initial_alpha_value: int = Field(default=64)
    rate_increase_byte_count: int = Field(default=431068)
    hai_rate: int = Field(default=300)
    rate_reduce_monitor_period: int = Field(default=1)
    rate_increase_threshold: int = Field(default=1)
    rate_increase_interval: int = Field(default=1)
    cnp_dscp: int = Field(default=46)

class HostConfigAinicConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = Field(default=False)
    pfc: HostConfigAinicPfcConfig = Field(default_factory=HostConfigAinicPfcConfig)
    qos: HostConfigAinicQosConfig = Field(default_factory=HostConfigAinicQosConfig)
    dcqcn: HostConfigAinicDcqcnConfig = Field(default_factory=HostConfigAinicDcqcnConfig)

class HostConfigThor2AppTlvEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    priority: int
    sel: int
    dscp: Optional[int] = None
    udp_or_dccp: Optional[int] = None

class HostConfigThor2QosConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    prio_map: str = Field(default="0:0 1:0 2:0 3:1 4:0 5:0 6:0 7:2")
    tc_bandwidth: str = Field(default="50% 50% 0%")
    tsa_map: str = Field(default="0:ets 1:ets 2:strict")
    pfc_enabled: str = Field(default="3")
    app_tlv: list = Field(default_factory=list)
    tc_rate_limit: str = Field(default="100% 100% 100% 0% 0% 0% 0% 0%")

class HostConfigThor2NvmConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    support_rdma: str = Field(default="True")
    performance_profile: str = Field(default="RoCE")
    pcie_relaxed_ordering: str = Field(default="Enabled")
    enable_sriov: Optional[str] = Field(default=None)

class HostConfigThor2Config(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = Field(default=False)
    qos: HostConfigThor2QosConfig = Field(default_factory=HostConfigThor2QosConfig)
    nvm: HostConfigThor2NvmConfig = Field(default_factory=HostConfigThor2NvmConfig)

class HostConfigMellanoxConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = Field(default=False)

class HostConfigRdmaQosConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = Field(default=False)
    ainic: HostConfigAinicConfig = Field(default_factory=HostConfigAinicConfig)
    thor2: HostConfigThor2Config = Field(default_factory=HostConfigThor2Config)
    mellanox: HostConfigMellanoxConfig = Field(default_factory=HostConfigMellanoxConfig)
```

---

## 7. Test Wiring in `host_configs_cvs.py`

New constants in `host_configs_rundeck.py`:
```python
NODE_UPTIME = 'node_uptime'
ETC_HOSTS   = 'etc_hosts'
LIMITS_CONF = 'limits_conf'
SSH_MESH    = 'ssh_mesh'
RDMA_QOS    = 'rdma_qos'
```

New test functions (insert after last existing test, in this order):

### `test_check_node_uptime`
Informational only — no PASS/FAIL gate, no `enabled` check needed. Calls `collect_node_uptime(orch.all, ...)`, logs at WARNING for short uptime or high load.

### `test_check_etc_hosts`
Gate: `config_dict.get('etc_hosts', {}).get('enabled', False)`. Calls `check_etc_hosts(orch.all, cluster_dict)`. Hard FAIL if any missing pair.

### `test_check_limits_conf`
Gate: `config_dict.get('limits_conf', {}).get('enabled', False)`. Calls `check_limits_conf(orch.all, required_lines=...)`. Hard FAIL if any line missing.

### `test_check_ssh_mesh`
Gate: `config_dict.get('ssh_mesh', {}).get('enabled', False)`. Calls `run_ssh_mesh(orch.all, peer_map, ssh_timeout_sec=...)`. Reports per ordered pair independently.

### `test_check_rdma_qos`
Gate: `config_dict.get('rdma_qos', {}).get('enabled', False)`. Calls `check_rdma_qos(orch.all, rdma_qos_config)`. Vendor auto-detected. SKIPPED if no recognised RDMA module.

New `eval_*` functions in `host_configs_rundeck.py` (follow existing `_pass_record`/`_fail_record` pattern):
- `eval_node_uptime(uptime_data)` — always pass records
- `eval_etc_hosts(result)` — PASS/FAIL per node; fail message lists missing pairs
- `eval_limits_conf(result)` — PASS/FAIL per node; fail message lists missing lines
- `eval_ssh_mesh(pair_results)` — groups by source node; fail message lists unreachable peers
- `eval_rdma_qos(result)` — PASS/FAIL/SKIPPED per node; fail message lists mismatched params

---

## 8. Implementation Order

| Phase | Steps |
|---|---|
| **1 — Cleanup** | Remove 8 test functions from `preflight_checks.py`; remove helper functions, imports; remove check names from `required_checks`; remove schema models; remove config sections from `preflight_config.json`; run `make lint && make test` |
| **2 — New lib modules** | Create `cluster_info.py`, `etc_hosts_lib.py`, `limits_conf_lib.py`, `ssh_mesh_lib.py`, `rdma_qos_lib.py` (parallelizable) |
| **3 — Unit tests** | Unit tests for each new lib module |
| **4 — Rundeck extensions** | Add constants, `eval_*` functions, and their unit tests to `host_configs_rundeck.py` |
| **5 — Config & schema** | Update `host_config.json`; add `HostConfig*` schema models |
| **6 — Wire into host_configs** | Add 5 new test functions to `host_configs_cvs.py`; update Run Deck profile JSON |
| **7 — Delete old files** | Delete the 13 preflight lib files from section 2 |

---

## 9. Unit Tests Needed

### `test_cluster_info.py`
- Uptime > threshold, normal load → returns dict, logs INFO
- Uptime < threshold → WARNING logged
- Load > threshold → WARNING logged
- Malformed `/proc/uptime` output → node omitted with WARNING

### `test_etc_hosts_lib.py`
- All cluster nodes present → PASS
- One node missing from one node's `/etc/hosts` → FAIL with correct `missing_pairs`
- Single-node cluster → trivially PASS

### `test_limits_conf_lib.py`
- All default lines present (various whitespace variants) → PASS
- One line missing → FAIL with correct `missing_lines`
- Empty file → all lines missing
- Custom `required_lines` override

### `test_ssh_mesh_lib.py`
- All pairs pass → all `{(A,B): {status:'PASS'}}` entries
- A→B fails but B→A passes → reported independently
- Single-node cluster → empty dict
- Parallelism: `exec_cmd_list` called once with N commands

### `test_rdma_qos_lib.py`
- `detect_rdma_vendor`: `bnxt_re` → broadcom; `ionic_rdma` → ainic; none → unknown
- AINIC: PASS on match, FAIL on field mismatch, SKIPPED when no `ionic_rdma`
- Broadcom: PASS on match, FAIL on `prio_map` mismatch, FAIL on missing `niccli`, SKIPPED when no `bnxt_re`
- Mellanox: always SKIPPED
- Dispatcher: mixed vendor nodes route to correct vendor check per node
