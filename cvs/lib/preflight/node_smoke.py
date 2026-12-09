"""
Primus node_smoke preflight check.

Launches ``primus-cli direct -- node_smoke`` on each reachable cluster node in
parallel (no Slurm required) for host / GPU / RDMA roll-call screening.

Reference: Primus ``docs/node-smoke-test-instruction.md`` on branch
``dev/preflight-direct-test``.
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Any, Dict, List, Optional

from cvs.lib.preflight.base import PreflightCheck
from cvs.lib.preflight.node_smoke_counts import aggregate_node_smoke_test_counts
from cvs.lib.preflight.remote_run import (
    bounded_run,
    exit_reason,
    cleanup_run,
    launcher_exit_code,
    new_run_id,
    run_tag_export,
    timed_out,
    timeout_reason,
)

NODE_SMOKE_TIER1_SECTION = "node_smoke_tier1"
LEGACY_NODE_SMOKE_SECTION = "node_smoke"

NODE_SMOKE_TIER1_LABEL = "Node Smoke Tier 1"
NODE_SMOKE_TIER2_LABEL = "Node Smoke Tier 2"
NODE_SMOKE_TIER3_LABEL = "Node Smoke Tier 3"

# Writable fallback when reporting.artifacts_root_dir is omitted from config.
# Do not use ``{user-id}`` here — in-code defaults bypass resolve_test_config_placeholders.
DEFAULT_ARTIFACTS_ROOT_DIR = "/tmp/preflight"

_JSON_BEGIN = "---CVS_NODE_SMOKE_JSON_BEGIN---"
_JSON_END = "---CVS_NODE_SMOKE_JSON_END---"
_STATUS_RE = re.compile(r"\bstatus=(PASS|FAIL)\b", re.IGNORECASE)


def get_nested_config(config_dict, section, key, default):
    """Read a nested preflight config value (``section.key`` or dotted section)."""
    if not config_dict:
        return default

    sections = section.split(".")
    current = config_dict
    for sec in sections:
        if isinstance(current, dict) and sec in current:
            current = current[sec]
        else:
            return default

    if isinstance(current, dict) and key in current:
        return current[key]
    return default


def resolve_expected_rdma_nic_count(cfg):
    """Return the configured positive backend RDMA NIC count, when supplied."""
    value = get_nested_config(cfg, "connectivity_check.rdma", "expected_nic_count", None)
    if value is None or value == "":
        return None
    try:
        count = int(str(value).strip())
    except ValueError as exc:
        raise ValueError(
            f"connectivity_check.rdma.expected_nic_count must be a positive integer (for example 8), got {value!r}"
        ) from exc
    if count <= 0:
        raise ValueError(
            f"connectivity_check.rdma.expected_nic_count must be a positive integer (for example 8), got {value!r}"
        )
    return count


def get_preflight_nested(cfg: dict, section: str, legacy_section: str, key: str, default):
    """Read ``section.key``, falling back to ``legacy_section.key`` when unset."""
    value = get_nested_config(cfg, section, key, None)
    if value is None and legacy_section:
        value = get_nested_config(cfg, legacy_section, key, None)
    return default if value is None else value


def resolve_rdma_interfaces(cfg: dict) -> List[str]:
    """Return RDMA interface names from ``connectivity_check.rdma.interfaces``.

    Legacy ``node_check.rdma_interfaces`` is supported for older configs only.
    """
    ifaces = get_nested_config(cfg, "connectivity_check.rdma", "interfaces", None)
    if not ifaces:
        node_check = cfg.get("node_check") or {}
        ifaces = node_check.get("rdma_interfaces")
    if isinstance(ifaces, str):
        return [ifaces.strip()] if ifaces.strip() else []
    if isinstance(ifaces, list):
        return [str(item).strip() for item in ifaces if str(item).strip()]
    return []


def resolve_rdma_gid_index(cfg: dict, default=None):
    """Return RoCE GID index from ``connectivity_check.rdma.gid_index``.

    Legacy ``node_check.gid_index`` is supported for older configs only.
    """
    gid_index = get_nested_config(cfg, "connectivity_check.rdma", "gid_index", None)
    if gid_index in (None, ""):
        node_check = cfg.get("node_check") or {}
        gid_index = node_check.get("gid_index")
    if gid_index in (None, ""):
        return default
    return gid_index


def _config_flag_enabled(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _normalize_mode(mode) -> str:
    if isinstance(mode, str):
        return mode.strip().lower()
    return "skip" if not mode else "run"


def _resolve_dump_path(cfg: dict) -> str:
    """Return node_smoke dump directory; empty config uses reporting artifacts root."""
    artifacts_root = get_nested_config(cfg, "reporting", "artifacts_root_dir", DEFAULT_ARTIFACTS_ROOT_DIR)
    default_dump = f"{str(artifacts_root).rstrip('/')}/node_smoke"
    configured = get_preflight_nested(
        cfg, NODE_SMOKE_TIER1_SECTION, LEGACY_NODE_SMOKE_SECTION, "dump_path", default_dump
    )
    configured_s = str(configured or "").strip()
    return configured_s if configured_s else default_dump


def missing_socket_ifname_warning(section, tier_label):
    """Return the pre-launch warning for an empty ``<section>.nccl_socket_ifname``.

    RCCL and Gloo pick the bootstrap interface themselves when it is unset. On
    multi-homed nodes an unsuitable choice can cause a timeout or low bandwidth.
    """
    return (
        f"{section}.nccl_socket_ifname is empty, so {tier_label} lets RCCL and Gloo choose the "
        "socket interface. On nodes with more than one IP interface they can choose an "
        "unsuitable one, causing a timeout or low RCCL bandwidth. Set "
        f"{section}.nccl_socket_ifname to the interface that carries the node's cluster-file address."
    )


def build_node_smoke_flags(
    *,
    dump_path: str = "output/preflight",
    expected_gpus: Optional[int] = None,
    expected_rdma_nics: Optional[int] = None,
    rdma_nic_allowlist: Optional[str] = None,
    ulimit_l_min_gb: Optional[float] = None,
    shm_min_gb: Optional[float] = None,
    skip_dmesg: bool = False,
    allow_foreign_procs: bool = False,
    allowed_procs: Optional[str] = None,
    require_tools: Optional[str] = None,
    tier2_perf: bool = False,
    gemm_tflops_min: Optional[float] = None,
    hbm_gbs_min: Optional[float] = None,
    rccl_gbs_min: Optional[float] = None,
    rccl_size_mb: Optional[int] = None,
    rccl_timeout_sec: Optional[int] = None,
    extra_args: Optional[List[str]] = None,
) -> str:
    """Build primus-cli ``node_smoke`` CLI flags."""
    effective_dump = str(dump_path or "").strip() or "output/preflight"
    flags: List[str] = [f"--dump-path {shlex.quote(effective_dump)}"]

    if expected_gpus is not None and int(expected_gpus) > 0:
        flags.append(f"--expected-gpus {int(expected_gpus)}")

    if expected_rdma_nics is not None and int(expected_rdma_nics) > 0:
        flags.append(f"--expected-rdma-nics {int(expected_rdma_nics)}")

    if rdma_nic_allowlist:
        flags.append(f"--rdma-nic-allowlist {shlex.quote(str(rdma_nic_allowlist))}")

    if ulimit_l_min_gb is not None:
        flags.append(f"--ulimit-l-min-gb {float(ulimit_l_min_gb)}")

    if shm_min_gb is not None:
        flags.append(f"--shm-min-gb {float(shm_min_gb)}")

    if skip_dmesg:
        flags.append("--skip-dmesg")

    if allow_foreign_procs:
        flags.append("--allow-foreign-procs")

    if allowed_procs is not None:
        flags.append(f"--allowed-procs {shlex.quote(str(allowed_procs))}")

    if require_tools:
        flags.append(f"--require-tools {shlex.quote(str(require_tools))}")

    if tier2_perf:
        flags.append("--tier2-perf")
        if gemm_tflops_min is not None:
            flags.append(f"--gemm-tflops-min {float(gemm_tflops_min)}")
        if hbm_gbs_min is not None:
            flags.append(f"--hbm-gbs-min {float(hbm_gbs_min)}")
        if rccl_gbs_min is not None:
            flags.append(f"--rccl-gbs-min {float(rccl_gbs_min)}")
        if rccl_size_mb is not None and int(rccl_size_mb) > 0:
            flags.append(f"--rccl-size-mb {int(rccl_size_mb)}")
        if rccl_timeout_sec is not None and int(rccl_timeout_sec) > 0:
            flags.append(f"--rccl-timeout-sec {int(rccl_timeout_sec)}")

    if extra_args:
        for arg in extra_args:
            if arg:
                flags.append(str(arg))

    return " ".join(flags)


def build_remote_node_smoke_command(
    *,
    primus_dir: str,
    venv_activate: str,
    node_rank: int,
    nnodes: int,
    master_addr: str,
    master_port: int,
    gpus_per_node: int,
    dump_path: str,
    smoke_flags: str,
    run_id: str,
    ssh_timeout: int,
    nccl_socket_ifname: Optional[str] = None,
    gloo_socket_ifname: Optional[str] = None,
    nccl_ib_hca: Optional[str] = None,
    nccl_ib_gid_index: Optional[int] = None,
) -> str:
    """Build the remote shell command for one node's node_smoke run.

    ``run_id`` tags every process the launch spawns (see ``remote_run``), and Primus is stopped on
    the node before ``ssh_timeout`` expires so a slow run fails with its output.
    """
    primus_q = shlex.quote(primus_dir)
    venv_q = shlex.quote(venv_activate)
    effective_dump = str(dump_path or "").strip() or "output/preflight"
    dump_q = shlex.quote(effective_dump)

    env_lines = [
        run_tag_export(run_id),
        f"export VENV_ACTIVATE={venv_q}",
        f"export NNODES={nnodes}",
        f"export NODE_RANK={node_rank}",
        f"export MASTER_ADDR={shlex.quote(master_addr)}",
        f"export MASTER_PORT={master_port}",
        f"export GPUS_PER_NODE={gpus_per_node}",
    ]
    if nccl_socket_ifname:
        env_lines.append(f"export NCCL_SOCKET_IFNAME={shlex.quote(nccl_socket_ifname)}")
    if gloo_socket_ifname:
        env_lines.append(f"export GLOO_SOCKET_IFNAME={shlex.quote(gloo_socket_ifname)}")
    if nccl_ib_hca:
        env_lines.append(f"export NCCL_IB_HCA={shlex.quote(nccl_ib_hca)}")
    if nccl_ib_gid_index is not None:
        env_lines.append(f"export NCCL_IB_GID_INDEX={int(nccl_ib_gid_index)}")

    primus_cli = f"{primus_q}/runner/primus-cli"
    # Primus writes <dump>/smoke/<short hostname>.json for every node into the same
    # (usually shared) dump path, so read this node's own file. Taking the first
    # *.json would hand every node the payload of whichever host sorts first.
    json_cat = (
        f"echo '{_JSON_BEGIN}'; "
        f"h=$(hostname); json={dump_q}/smoke/\"${{h%%.*}}\".json; "
        f'if [ -f "$json" ]; then cat "$json"; fi; '
        f"echo '{_JSON_END}'"
    )

    bounded = bounded_run(f"{primus_cli} direct --single -- node_smoke {smoke_flags}", ssh_timeout)
    return f"cd {primus_q} && {' && '.join(env_lines)} && {bounded}; {json_cat}; exit $rc"


def parse_node_smoke_output(output: str) -> Dict[str, Any]:
    """Parse node_smoke stdout for status and optional embedded JSON payload."""
    result: Dict[str, Any] = {
        "status": "UNKNOWN",
        "fail_reasons": [],
        "node_payload": None,
        "raw_status_line": None,
    }

    if not output or not str(output).strip():
        result["fail_reasons"].append("empty output from node_smoke")
        result["status"] = "FAIL"
        return result

    text = str(output)

    begin = text.find(_JSON_BEGIN)
    end = text.find(_JSON_END)
    if begin != -1 and end != -1 and end > begin:
        json_blob = text[begin + len(_JSON_BEGIN) : end].strip()
        if json_blob:
            try:
                payload = json.loads(json_blob)
                result["node_payload"] = payload
                result["status"] = str(payload.get("status", "UNKNOWN")).upper()
                result["fail_reasons"] = list(payload.get("fail_reasons") or [])
            except json.JSONDecodeError as exc:
                result["fail_reasons"].append(f"failed to parse node_smoke JSON: {exc}")

    if timed_out(text):
        result["status"] = "FAIL"
        result["fail_reasons"].append(timeout_reason(NODE_SMOKE_TIER1_SECTION))
        return result

    exit_code = launcher_exit_code(text)
    if exit_code is not None:
        result["status"] = "FAIL"
        result["fail_reasons"].append(exit_reason(exit_code))
        return result

    if result["status"] == "UNKNOWN":
        matches = _STATUS_RE.findall(text)
        if matches:
            result["raw_status_line"] = matches[-1]
            result["status"] = matches[-1].upper()
        elif "ABORT: Host Unreachable Error" in text:
            result["status"] = "FAIL"
            result["fail_reasons"].append("SSH unreachable")
        elif "argument --dump-path: expected one argument" in text:
            result["status"] = "FAIL"
            result["fail_reasons"].append(
                "invalid --dump-path (set node_smoke.dump_path or leave it empty to use artifacts_root_dir/node_smoke)"
            )
        else:
            result["status"] = "FAIL"
            result["fail_reasons"].append("could not determine node_smoke status from output")

    return result


class NodeSmokeCheck(PreflightCheck):
    """Run Primus node_smoke checks across cluster nodes via parallel SSH."""

    def __init__(self, phdl, node_list: List[str], config_dict=None):
        super().__init__(phdl, config_dict)
        self.node_list = list(node_list)
        self._load_settings()

    def _load_settings(self):
        cfg = self.config_dict or {}

        tier1 = NODE_SMOKE_TIER1_SECTION
        legacy = LEGACY_NODE_SMOKE_SECTION
        self.mode = _normalize_mode(get_preflight_nested(cfg, tier1, legacy, "connectivity_mode", "run"))
        self.primus_dir = get_preflight_nested(cfg, tier1, legacy, "primus_dir", "")
        self.venv_activate = get_preflight_nested(cfg, tier1, legacy, "venv_activate", "")
        self.gpus_per_node = int(get_preflight_nested(cfg, tier1, legacy, "gpus_per_node", 8))
        self.master_port = int(get_preflight_nested(cfg, tier1, legacy, "master_port", 1234))
        self.ssh_timeout = int(get_preflight_nested(cfg, tier1, legacy, "ssh_timeout", 300))

        self.dump_path = _resolve_dump_path(cfg)

        rdma_ifaces = resolve_rdma_interfaces(cfg)
        default_rdma_nics = resolve_expected_rdma_nic_count(cfg) or (len(rdma_ifaces) if rdma_ifaces else None)
        expected_rdma = get_preflight_nested(cfg, tier1, legacy, "expected_rdma_nics", default_rdma_nics)
        self.expected_rdma_nics = int(expected_rdma) if expected_rdma not in (None, "", 0) else None

        self.ulimit_l_min_gb = float(get_preflight_nested(cfg, tier1, legacy, "ulimit_l_min_gb", 32.0))
        self.shm_min_gb = float(get_preflight_nested(cfg, tier1, legacy, "shm_min_gb", 8.0))
        self.skip_dmesg = _config_flag_enabled(get_preflight_nested(cfg, tier1, legacy, "skip_dmesg", False))
        self.allow_foreign_procs = _config_flag_enabled(
            get_preflight_nested(cfg, tier1, legacy, "allow_foreign_procs", False)
        )
        self.allowed_procs = get_preflight_nested(
            cfg,
            tier1,
            legacy,
            "allowed_procs",
            "gpuagent,rocm-smi-daemon,amd-smi,dcgm-exporter",
        )
        self.require_tools = get_preflight_nested(cfg, tier1, legacy, "require_tools", "")

        self.nccl_socket_ifname = get_preflight_nested(cfg, tier1, legacy, "nccl_socket_ifname", "") or None
        self.gloo_socket_ifname = (
            get_preflight_nested(cfg, tier1, legacy, "gloo_socket_ifname", "") or self.nccl_socket_ifname
        )

        rdma_allowlist = get_preflight_nested(cfg, tier1, legacy, "rdma_nic_allowlist", None)
        if not rdma_allowlist and rdma_ifaces:
            rdma_allowlist = ",".join(rdma_ifaces)
        self.rdma_nic_allowlist = rdma_allowlist or None

        nccl_ib_hca = get_preflight_nested(cfg, tier1, legacy, "nccl_ib_hca", None)
        if not nccl_ib_hca and rdma_ifaces:
            nccl_ib_hca = ",".join(rdma_ifaces)
        self.nccl_ib_hca = nccl_ib_hca or None

        gid_index = get_preflight_nested(cfg, tier1, legacy, "nccl_ib_gid_index", None)
        if gid_index is None:
            gid_index = resolve_rdma_gid_index(cfg)
        self.nccl_ib_gid_index = int(gid_index) if gid_index not in (None, "") else None

        extra = get_preflight_nested(cfg, tier1, legacy, "extra_args", [])
        self.extra_args = [str(arg) for arg in extra if arg] if isinstance(extra, (list, tuple)) else []
        self.auto_setup = _config_flag_enabled(
            get_preflight_nested(cfg, tier1, legacy, "auto_setup", True), default=True
        )

        self.tier2_perf = _config_flag_enabled(
            get_preflight_nested(cfg, tier1, legacy, "tier2_perf", True), default=True
        )
        self.gemm_tflops_min = float(get_preflight_nested(cfg, tier1, legacy, "gemm_tflops_min", 600.0))
        self.hbm_gbs_min = float(get_preflight_nested(cfg, tier1, legacy, "hbm_gbs_min", 2000.0))
        self.rccl_gbs_min = float(get_preflight_nested(cfg, tier1, legacy, "rccl_gbs_min", 100.0))
        self.rccl_size_mb = int(get_preflight_nested(cfg, tier1, legacy, "rccl_size_mb", 64))
        self.rccl_timeout_sec = int(get_preflight_nested(cfg, tier1, legacy, "rccl_timeout_sec", 120))

    def _validate_prerequisites(self) -> Optional[str]:
        if not self.primus_dir:
            return f"{NODE_SMOKE_TIER1_SECTION}.primus_dir is required when connectivity_mode is 'run'"
        if not self.venv_activate:
            return f"{NODE_SMOKE_TIER1_SECTION}.venv_activate is required when connectivity_mode is 'run'"
        if not self.node_list:
            return f"no reachable nodes available for {NODE_SMOKE_TIER1_LABEL}"
        return None

    def _smoke_flags(self) -> str:
        return build_node_smoke_flags(
            dump_path=self.dump_path,
            expected_gpus=self.gpus_per_node,
            expected_rdma_nics=self.expected_rdma_nics,
            rdma_nic_allowlist=self.rdma_nic_allowlist,
            ulimit_l_min_gb=self.ulimit_l_min_gb,
            shm_min_gb=self.shm_min_gb,
            skip_dmesg=self.skip_dmesg,
            allow_foreign_procs=self.allow_foreign_procs,
            allowed_procs=self.allowed_procs,
            require_tools=self.require_tools,
            tier2_perf=self.tier2_perf,
            gemm_tflops_min=self.gemm_tflops_min if self.tier2_perf else None,
            hbm_gbs_min=self.hbm_gbs_min if self.tier2_perf else None,
            rccl_gbs_min=self.rccl_gbs_min if self.tier2_perf else None,
            rccl_size_mb=self.rccl_size_mb if self.tier2_perf else None,
            rccl_timeout_sec=self.rccl_timeout_sec if self.tier2_perf else None,
            extra_args=self.extra_args,
        )

    def _log_cleanup_failure(self, detail):
        self.log_warning(f"{NODE_SMOKE_TIER1_LABEL} {detail}")

    def _effective_ssh_timeout(self) -> int:
        """Tier 2 perf (GEMM + HBM + local RCCL) needs a longer per-node budget."""
        if self.tier2_perf:
            return max(self.ssh_timeout, 600)
        return self.ssh_timeout

    def run(self) -> Dict[str, Any]:
        if self.mode in ("skip", "off", "disabled", "false", "0"):
            return {
                "mode": self.mode,
                "skipped": True,
                "message": f"{NODE_SMOKE_TIER1_LABEL} check skipped by configuration",
                "node_results": {},
            }

        err = self._validate_prerequisites()
        if err:
            return {
                "mode": self.mode,
                "skipped": True,
                "message": err,
                "node_results": {},
            }

        hosts = [h for h in self.node_list if h in self.orch.all.reachable_hosts]
        if not hosts:
            return {
                "mode": self.mode,
                "skipped": True,
                "message": "no reachable hosts remain for node_smoke",
                "node_results": {},
            }

        setup_results = None
        if self.auto_setup:
            from cvs.lib.preflight.primus_setup import PrimusSetup

            setup = PrimusSetup(
                self.orch,
                hosts,
                self.config_dict,
                config_section=NODE_SMOKE_TIER1_SECTION,
                fallback_sections=(LEGACY_NODE_SMOKE_SECTION,),
            )
            setup_results = setup.run()
            if setup_results.get("status") == "FAIL":
                return {
                    "mode": self.mode,
                    "skipped": True,
                    "status": "FAIL",
                    "message": f"Primus auto_setup failed — fix setup errors before {NODE_SMOKE_TIER1_LABEL}",
                    "setup_results": setup_results,
                    "node_results": {},
                }

        nnodes = len(hosts)
        master_addr = hosts[0]
        smoke_flags = self._smoke_flags()
        hosts_set = set(hosts)
        host_ranks = {host: rank for rank, host in enumerate(hosts)}

        warnings = []
        cluster_env = self.orch.config.get("env_vars") or {}
        if self.tier2_perf and not self.nccl_socket_ifname and not cluster_env.get("NCCL_SOCKET_IFNAME"):
            warnings.append(missing_socket_ifname_warning(NODE_SMOKE_TIER1_SECTION, NODE_SMOKE_TIER2_LABEL))
        for warning in warnings:
            self.log_warning(warning)

        tier2_note = (
            f", tier2_perf=ON (gemm>={self.gemm_tflops_min} TFLOPS, "
            f"hbm>={self.hbm_gbs_min} GB/s, rccl>={self.rccl_gbs_min} GB/s)"
            if self.tier2_perf
            else ""
        )
        self.log_info(
            f"Launching {NODE_SMOKE_TIER1_LABEL} on {nnodes} node(s) "
            f"(primus_dir={self.primus_dir}, dump_path={self.dump_path}{tier2_note})"
        )

        ssh_timeout = self._effective_ssh_timeout()
        run_id = new_run_id()
        commands: List[str] = []
        for h in self.orch.all.reachable_hosts:
            if h not in hosts_set:
                commands.append("true")
            else:
                commands.append(
                    build_remote_node_smoke_command(
                        primus_dir=self.primus_dir,
                        venv_activate=self.venv_activate,
                        node_rank=host_ranks[h],
                        nnodes=nnodes,
                        master_addr=master_addr,
                        master_port=self.master_port,
                        gpus_per_node=self.gpus_per_node,
                        dump_path=self.dump_path,
                        smoke_flags=smoke_flags,
                        run_id=run_id,
                        ssh_timeout=ssh_timeout,
                        nccl_socket_ifname=self.nccl_socket_ifname,
                        gloo_socket_ifname=self.gloo_socket_ifname,
                        nccl_ib_hca=self.nccl_ib_hca,
                        nccl_ib_gid_index=self.nccl_ib_gid_index,
                    )
                )

        try:
            out_dict = self.orch.all.exec_cmd_list(commands, timeout=ssh_timeout)
        finally:
            cleanup_run(self.orch, hosts, run_id, self._log_cleanup_failure)

        node_results: Dict[str, Any] = {}
        for host, output in out_dict.items():
            if host not in hosts_set:
                continue
            parsed = parse_node_smoke_output(output)
            node_results[host] = {
                "status": parsed["status"],
                "fail_reasons": parsed["fail_reasons"],
                "node_rank": host_ranks[host],
                "node_payload": parsed.get("node_payload"),
            }
            if parsed["status"] == "FAIL":
                for reason in parsed["fail_reasons"]:
                    self.log_error(f"Node {host} {NODE_SMOKE_TIER1_LABEL}: {reason}")

        failed_nodes = [n for n, r in node_results.items() if r.get("status") == "FAIL"]
        passing_nodes = [n for n, r in node_results.items() if r.get("status") == "PASS"]
        unknown_nodes = [n for n, r in node_results.items() if r.get("status") not in ("PASS", "FAIL")]

        summary_status = "FAIL" if failed_nodes or unknown_nodes else "PASS"
        self.results = {
            "mode": self.mode,
            "skipped": False,
            "status": summary_status,
            "total_nodes": len(node_results),
            "passing_nodes": passing_nodes,
            "failed_nodes": failed_nodes,
            "unknown_nodes": unknown_nodes,
            "warnings": warnings,
            "node_results": node_results,
            "dump_path": self.dump_path,
            "primus_dir": self.primus_dir,
            "gpus_per_node": self.gpus_per_node,
            "tier2_perf": self.tier2_perf,
            "tier2_thresholds": {
                "gemm_tflops_min": self.gemm_tflops_min,
                "hbm_gbs_min": self.hbm_gbs_min,
                "rccl_gbs_min": self.rccl_gbs_min,
                "rccl_size_mb": self.rccl_size_mb,
                "rccl_timeout_sec": self.rccl_timeout_sec,
            }
            if self.tier2_perf
            else None,
        }
        if setup_results is not None:
            self.results["setup_results"] = setup_results
        self.results.update(aggregate_node_smoke_test_counts(self.results, gpus_per_node=self.gpus_per_node))
        return self.results
