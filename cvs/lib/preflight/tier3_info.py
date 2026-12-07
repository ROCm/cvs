"""
Primus preflight Tier 3 info checks.

Launches ``primus-cli direct -- preflight --host --gpu --network`` across
reachable cluster nodes in parallel via SSH (no Slurm).  Uses torchrun on each
node with a shared ``MASTER_ADDR`` / ``NODE_RANK`` rendezvous so Primus can
aggregate the Host / GPU / Network info report on rank 0.

Reference: Primus ``docs/02-user-guide/preflight.md`` on branch
``dev/preflight-direct-test``.
"""

from __future__ import annotations

import re
import shlex
from typing import Any, Dict, List, Optional

from cvs.lib.preflight.base import PreflightCheck
from cvs.lib.preflight.node_smoke import (
    DEFAULT_ARTIFACTS_ROOT_DIR,
    LEGACY_NODE_SMOKE_SECTION,
    NODE_SMOKE_TIER1_SECTION,
    NODE_SMOKE_TIER3_LABEL,
    _config_flag_enabled,
    _normalize_mode,
    get_nested_config,
    get_preflight_nested,
    missing_socket_ifname_warning,
    resolve_rdma_gid_index,
    resolve_rdma_interfaces,
)
from cvs.lib.preflight.node_smoke_counts import aggregate_tier3_test_counts

NODE_SMOKE_TIER3_SECTION = "node_smoke_tier3"
LEGACY_TIER3_INFO_SECTION = "tier3_info"

_REPORT_BEGIN = "---CVS_TIER3_REPORT_BEGIN---"
_REPORT_END = "---CVS_TIER3_REPORT_END---"
_TIMEOUT_MARKER = "ABORT: Timeout Error in Host"
_CLEANUP_PATTERN = r"[t]orchrun .*preflight|[t]orch\.distributed\.run .*preflight|[p]rimus.*preflight"
_CLEANUP_GRACE_SEC = 3
_CLEANUP_TIMEOUT_SEC = 60

# torchrun workers can outlive a dropped SSH channel (timeout), so the remote shell
# signals its process group on exit. TERM gets a no-op handler rather than being
# ignored: a handler is reset to default across exec, so the workers still die on
# TERM, while the shell survives its own kill and keeps the preflight exit status.
_REMOTE_EXIT_TRAP = "trap ':' TERM; trap 'trap : TERM; kill 0' EXIT"

_STATUS_RE = re.compile(
    r"\[Primus:Preflight\]\s+checks=(?P<checks>[^\s]+)\s+host=(?P<host>\S+)\s+status=(?P<status>OK|PASS|FAIL|WARN)",
    re.IGNORECASE,
)
_FINDINGS_RE = re.compile(
    r"\[Primus:Preflight\]\s+(?P<level>FAIL|WARN):\s+(?P<message>.+)$",
    re.IGNORECASE,
)

# Shared Primus checkout and venv install settings inherit from Node Smoke Tier 1.
# torch_pip_index_url must inherit: otherwise Tier 3 uses the rocm7.2 default and
# replaces the wheel Tier 1 already installed. Operational knobs (connectivity_mode,
# timeouts, dump_path, NCCL overrides, etc.) stay node_smoke_tier3-local.
_TIER3_TIER1_FALLBACK_KEYS = frozenset({"primus_dir", "venv_activate", "pip_install_mode", "torch_pip_index_url"})


def resolve_tier3_setting(cfg: dict, key: str, default=None):
    """Read ``node_smoke_tier3.<key>``, with narrow Tier 1 / legacy fallbacks."""
    value = get_preflight_nested(cfg, NODE_SMOKE_TIER3_SECTION, LEGACY_TIER3_INFO_SECTION, key, None)
    if value not in (None, ""):
        return value
    if key in _TIER3_TIER1_FALLBACK_KEYS:
        fallback = get_preflight_nested(cfg, NODE_SMOKE_TIER1_SECTION, LEGACY_NODE_SMOKE_SECTION, key, None)
        if fallback not in (None, ""):
            return fallback
    return default


def _resolve_dump_path(cfg: dict) -> str:
    """Return Tier 3 dump directory; empty config uses reporting artifacts root."""
    artifacts_root = get_nested_config(cfg, "reporting", "artifacts_root_dir", DEFAULT_ARTIFACTS_ROOT_DIR)
    default_dump = f"{str(artifacts_root).rstrip('/')}/node_smoke_tier3"
    configured = resolve_tier3_setting(cfg, "dump_path", default_dump)
    configured_s = str(configured or "").strip()
    return configured_s if configured_s else default_dump


def build_preflight_info_flags(
    *,
    dump_path: str = "output/preflight",
    report_file_name: str = "tier3_info",
    dist_timeout_sec: Optional[int] = None,
    save_pdf: bool = False,
    extra_args: Optional[List[str]] = None,
) -> str:
    """Build ``primus-cli preflight --host --gpu --network`` CLI flags."""
    effective_dump = str(dump_path or "").strip() or "output/preflight"
    flags: List[str] = [
        "--host",
        "--gpu",
        "--network",
        f"--dump-path {shlex.quote(effective_dump)}",
        f"--report-file-name {shlex.quote(str(report_file_name or 'tier3_info'))}",
    ]

    if dist_timeout_sec is not None and int(dist_timeout_sec) > 0:
        flags.append(f"--dist-timeout-sec {int(dist_timeout_sec)}")

    if not save_pdf:
        flags.append("--disable-pdf")

    if extra_args:
        for arg in extra_args:
            if arg:
                flags.append(str(arg))

    return " ".join(flags)


def build_remote_preflight_info_command(
    *,
    primus_dir: str,
    venv_activate: str,
    node_rank: int,
    nnodes: int,
    master_addr: str,
    master_port: int,
    gpus_per_node: int,
    dump_path: str,
    preflight_flags: str,
    report_file_name: str,
    nccl_socket_ifname: Optional[str] = None,
    gloo_socket_ifname: Optional[str] = None,
    nccl_ib_hca: Optional[str] = None,
    nccl_ib_gid_index: Optional[int] = None,
) -> str:
    """Build the remote shell command for one node's Tier 3 preflight run."""
    primus_q = shlex.quote(primus_dir)
    venv_q = shlex.quote(venv_activate)
    effective_dump = str(dump_path or "").strip() or "output/preflight"
    report_md_q = shlex.quote(f"{effective_dump.rstrip('/')}/{report_file_name}.md")

    env_lines = [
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
    run_cmd = f"{primus_cli} direct -- preflight {preflight_flags}"

    report_cat = f"echo '{_REPORT_BEGIN}'; if [ -f {report_md_q} ]; then cat {report_md_q}; fi; echo '{_REPORT_END}'"

    if node_rank == 0:
        body = f"cd {primus_q} && {' && '.join(env_lines)} && {run_cmd}; rc=$?; {report_cat}; exit $rc"
    else:
        body = f"cd {primus_q} && {' && '.join(env_lines)} && {run_cmd}"

    return f"{_REMOTE_EXIT_TRAP}; {body}"


def build_tier3_cleanup_command():
    """Build the shell command that kills Tier 3 torchrun/Primus processes left on a node.

    Patterns require ``preflight`` on the command line so unrelated torchrun jobs of the
    same user survive, and start with a bracketed character so pkill never matches the
    shell running this command.
    """
    pattern = shlex.quote(_CLEANUP_PATTERN)
    term = f'pkill -TERM -u "$(id -u)" -f {pattern}'
    kill = f'pkill -KILL -u "$(id -u)" -f {pattern}'
    return f"{term}; sleep {_CLEANUP_GRACE_SEC}; {kill}; true"


def _worst_status(current: str, new: str) -> str:
    order = {"FAIL": 3, "WARN": 2, "PASS": 1, "UNKNOWN": 0}
    cur = str(current or "UNKNOWN").upper()
    nxt = str(new or "UNKNOWN").upper()
    return nxt if order.get(nxt, 0) > order.get(cur, 0) else cur


def parse_preflight_info_output(output: str) -> Dict[str, Any]:
    """Parse Tier 3 preflight stdout/stderr for per-host status and report text."""
    result: Dict[str, Any] = {
        "status": "UNKNOWN",
        "checks": [],
        "fail_reasons": [],
        "host_statuses": {},
        "report_markdown": None,
    }

    if not output or not str(output).strip():
        result["fail_reasons"].append("empty output from preflight --host --gpu --network")
        result["status"] = "FAIL"
        return result

    text = str(output)

    begin = text.find(_REPORT_BEGIN)
    end = text.find(_REPORT_END)
    if begin != -1 and end != -1 and end > begin:
        report_blob = text[begin + len(_REPORT_BEGIN) : end].strip()
        if report_blob:
            result["report_markdown"] = report_blob

    host_statuses: Dict[str, str] = {}
    checks_seen: List[str] = []
    for match in _STATUS_RE.finditer(text):
        host = match.group("host")
        status = match.group("status").upper()
        if status == "OK":
            status = "PASS"
        checks = match.group("checks")
        if checks and checks not in checks_seen:
            checks_seen.append(checks)
        host_statuses[host] = _worst_status(host_statuses.get(host, "UNKNOWN"), status)

    for match in _FINDINGS_RE.finditer(text):
        level = match.group("level").upper()
        message = match.group("message").strip()
        if level == "FAIL":
            result["fail_reasons"].append(message)

    if "ABORT: Host Unreachable Error" in text:
        result["status"] = "FAIL"
        result["fail_reasons"].append("SSH unreachable")
        return result

    if _TIMEOUT_MARKER in text:
        result["status"] = "FAIL"
        result["fail_reasons"].append(
            f"timed out before Tier 3 preflight exited; raise {NODE_SMOKE_TIER3_SECTION}.ssh_timeout "
            "if the run was still progressing"
        )
        return result

    if "[Primus:Preflight] ERROR: distributed init failed" in text:
        result["status"] = "FAIL"
        result["fail_reasons"].append("distributed init failed during Tier 3 preflight")
        return result

    result["host_statuses"] = host_statuses
    result["checks"] = checks_seen

    if host_statuses:
        statuses = list(host_statuses.values())
        if any(status == "FAIL" for status in statuses):
            result["status"] = "FAIL"
        elif any(status == "WARN" for status in statuses):
            result["status"] = "WARN"
        else:
            result["status"] = "PASS"
    elif result["fail_reasons"]:
        result["status"] = "FAIL"
    else:
        result["status"] = "FAIL"
        result["fail_reasons"].append("could not determine Tier 3 preflight status from output")

    return result


class Tier3InfoCheck(PreflightCheck):
    """Run Primus preflight Host/GPU/Network info checks across cluster nodes via SSH."""

    CONFIG_SECTION = NODE_SMOKE_TIER3_SECTION

    def __init__(self, phdl, node_list: List[str], config_dict=None):
        super().__init__(phdl, config_dict)
        self.node_list = list(node_list)
        self._load_settings()

    def _load_settings(self):
        cfg = self.config_dict or {}

        self.mode = _normalize_mode(
            get_preflight_nested(cfg, NODE_SMOKE_TIER3_SECTION, LEGACY_TIER3_INFO_SECTION, "connectivity_mode", "run")
        )
        self.primus_dir = str(resolve_tier3_setting(cfg, "primus_dir", "") or "")
        self.venv_activate = str(resolve_tier3_setting(cfg, "venv_activate", "") or "")
        self.gpus_per_node = int(resolve_tier3_setting(cfg, "gpus_per_node", 8))
        self.master_port = int(resolve_tier3_setting(cfg, "master_port", 1234))
        self.ssh_timeout = int(resolve_tier3_setting(cfg, "ssh_timeout", 600))
        self.dist_timeout_sec = int(resolve_tier3_setting(cfg, "dist_timeout_sec", 120))
        self.report_file_name = str(
            resolve_tier3_setting(cfg, "report_file_name", "node_smoke_tier3") or "node_smoke_tier3"
        )
        self.save_pdf = _config_flag_enabled(resolve_tier3_setting(cfg, "save_pdf", False))
        self.dump_path = _resolve_dump_path(cfg)

        rdma_ifaces = resolve_rdma_interfaces(cfg)
        self.nccl_socket_ifname = resolve_tier3_setting(cfg, "nccl_socket_ifname", "") or None
        self.gloo_socket_ifname = resolve_tier3_setting(cfg, "gloo_socket_ifname", self.nccl_socket_ifname) or None

        nccl_ib_hca = resolve_tier3_setting(cfg, "nccl_ib_hca", None)
        if not nccl_ib_hca and rdma_ifaces:
            nccl_ib_hca = ",".join(rdma_ifaces)
        self.nccl_ib_hca = nccl_ib_hca or None

        gid_index = resolve_tier3_setting(cfg, "nccl_ib_gid_index", None)
        if gid_index is None:
            gid_index = resolve_rdma_gid_index(cfg)
        self.nccl_ib_gid_index = int(gid_index) if gid_index not in (None, "") else None

        extra = resolve_tier3_setting(cfg, "extra_args", [])
        self.extra_args = [str(arg) for arg in extra if arg] if isinstance(extra, (list, tuple)) else []
        self.auto_setup = _config_flag_enabled(resolve_tier3_setting(cfg, "auto_setup", True), default=True)

    def _validate_prerequisites(self) -> Optional[str]:
        if not self.primus_dir:
            return (
                f"{NODE_SMOKE_TIER3_SECTION}.primus_dir (or {NODE_SMOKE_TIER1_SECTION}/"
                f"{LEGACY_NODE_SMOKE_SECTION}.primus_dir) is required when connectivity_mode is 'run'"
            )
        if not self.venv_activate:
            return (
                f"{NODE_SMOKE_TIER3_SECTION}.venv_activate (or {NODE_SMOKE_TIER1_SECTION}/"
                f"{LEGACY_NODE_SMOKE_SECTION}.venv_activate) is required when connectivity_mode is 'run'"
            )
        if not self.node_list:
            return f"no reachable nodes available for {NODE_SMOKE_TIER3_LABEL}"
        return None

    def _preflight_flags(self) -> str:
        return build_preflight_info_flags(
            dump_path=self.dump_path,
            report_file_name=self.report_file_name,
            dist_timeout_sec=self.dist_timeout_sec,
            save_pdf=self.save_pdf,
            extra_args=self.extra_args,
        )

    def _cleanup_processes(self, hosts):
        """Kill torchrun/Primus processes that survived the Tier 3 launch on ``hosts``."""
        try:
            self.orch.exec(
                f"bash -c {shlex.quote(build_tier3_cleanup_command())}",
                hosts=hosts,
                timeout=_CLEANUP_TIMEOUT_SEC,
                print_console=False,
            )
        except Exception as exc:
            self.log_warning(f"{NODE_SMOKE_TIER3_LABEL} process cleanup failed: {exc!r}")

    def run(self) -> Dict[str, Any]:
        if self.mode in ("skip", "off", "disabled", "false", "0"):
            return {
                "mode": self.mode,
                "skipped": True,
                "message": f"{NODE_SMOKE_TIER3_LABEL} check skipped by configuration",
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
                "message": "no reachable hosts remain for Tier 3 preflight info",
                "node_results": {},
            }

        setup_results = None
        if self.auto_setup:
            from cvs.lib.preflight.primus_setup import PrimusSetup

            setup = PrimusSetup(
                self.orch,
                hosts,
                self.config_dict,
                config_section=self.CONFIG_SECTION,
                setting_resolver=resolve_tier3_setting,
            )
            setup_results = setup.run()
            if setup_results.get("status") == "FAIL":
                return {
                    "mode": self.mode,
                    "skipped": True,
                    "status": "FAIL",
                    "message": f"Primus auto_setup failed — fix setup errors before {NODE_SMOKE_TIER3_LABEL}",
                    "setup_results": setup_results,
                    "node_results": {},
                }

        nnodes = len(hosts)
        master_addr = hosts[0]
        preflight_flags = self._preflight_flags()
        hosts_set = set(hosts)
        host_ranks = {host: rank for rank, host in enumerate(hosts)}

        cluster_env = self.orch.config.get("env_vars") or {}
        if not self.nccl_socket_ifname and not cluster_env.get("NCCL_SOCKET_IFNAME"):
            self.log_warning(missing_socket_ifname_warning(NODE_SMOKE_TIER3_SECTION, NODE_SMOKE_TIER3_LABEL))

        self.log_info(
            f"Launching {NODE_SMOKE_TIER3_LABEL} on {nnodes} node(s) "
            f"(primus_dir={self.primus_dir}, dump_path={self.dump_path}, "
            f"dist_timeout_sec={self.dist_timeout_sec})"
        )

        commands: List[str] = []
        for h in self.orch.all.reachable_hosts:
            if h not in hosts_set:
                commands.append("true")
            else:
                commands.append(
                    build_remote_preflight_info_command(
                        primus_dir=self.primus_dir,
                        venv_activate=self.venv_activate,
                        node_rank=host_ranks[h],
                        nnodes=nnodes,
                        master_addr=master_addr,
                        master_port=self.master_port,
                        gpus_per_node=self.gpus_per_node,
                        dump_path=self.dump_path,
                        preflight_flags=preflight_flags,
                        report_file_name=self.report_file_name,
                        nccl_socket_ifname=self.nccl_socket_ifname,
                        gloo_socket_ifname=self.gloo_socket_ifname,
                        nccl_ib_hca=self.nccl_ib_hca,
                        nccl_ib_gid_index=self.nccl_ib_gid_index,
                    )
                )

        try:
            out_dict = self.orch.all.exec_cmd_list(commands, timeout=self.ssh_timeout)
        finally:
            self._cleanup_processes(hosts)

        node_results: Dict[str, Any] = {}
        cluster_report = None
        for host, output in out_dict.items():
            if host not in hosts_set:
                continue
            parsed = parse_preflight_info_output(output)
            node_results[host] = {
                "status": parsed["status"],
                "fail_reasons": parsed["fail_reasons"],
                "node_rank": host_ranks[host],
                "host_statuses": parsed.get("host_statuses") or {},
                "checks": parsed.get("checks") or [],
            }
            if parsed.get("report_markdown"):
                cluster_report = parsed["report_markdown"]
            if parsed["status"] == "FAIL":
                for reason in parsed["fail_reasons"]:
                    self.log_error(f"Node {host} {NODE_SMOKE_TIER3_LABEL}: {reason}")

        failed_nodes = [n for n, r in node_results.items() if r.get("status") == "FAIL"]
        passing_nodes = [n for n, r in node_results.items() if r.get("status") == "PASS"]
        unknown_nodes = [n for n, r in node_results.items() if r.get("status") not in ("PASS", "FAIL", "WARN")]

        summary_status = "FAIL" if failed_nodes or unknown_nodes else "PASS"
        self.results = {
            "mode": self.mode,
            "skipped": False,
            "status": summary_status,
            "total_nodes": len(node_results),
            "passing_nodes": passing_nodes,
            "failed_nodes": failed_nodes,
            "unknown_nodes": unknown_nodes,
            "node_results": node_results,
            "dump_path": self.dump_path,
            "report_file_name": self.report_file_name,
            "report_markdown": cluster_report,
            "primus_dir": self.primus_dir,
            "dist_timeout_sec": self.dist_timeout_sec,
        }
        if setup_results is not None:
            self.results["setup_results"] = setup_results
        self.results.update(aggregate_tier3_test_counts(self.results))
        return self.results


NodeSmokeTier3Check = Tier3InfoCheck
