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

NODE_SMOKE_TIER3_SECTION = "node_smoke_tier3"
LEGACY_TIER3_INFO_SECTION = "tier3_info"

_REPORT_BEGIN = "---CVS_TIER3_REPORT_BEGIN---"
_REPORT_END = "---CVS_TIER3_REPORT_END---"

# The dump is parsed back out of the SSH output by these line-start sentinels. A rank log that has
# one of them alone at the start of a line ends its own body there; the node still fails on its exit
# status, so a log cut short loses text, not the verdict.
_RANK_LOG_BEGIN = "---CVS_TIER3_RANK_LOG_BEGIN"
_RANK_LOG_END = "---CVS_TIER3_RANK_LOG_END---"
_RANK_LOG_RE = re.compile(
    rf"^{_RANK_LOG_BEGIN} (?P<path>[^\n]*?)---\n(?P<body>.*?)\n?^{_RANK_LOG_END}\n?",
    re.MULTILINE | re.DOTALL,
)
_RANK_LOG_TAIL_LINES = 200
_RANK_LOG_SUBDIR = "torchrun_logs"
_RANK_LOG_RETENTION_DAYS = 7
_STATUS_RE = re.compile(
    r"\[Primus:Preflight\]\s+checks=(?P<checks>[^\s]+)\s+host=(?P<host>\S+)\s+status=(?P<status>OK|PASS|FAIL|WARN)",
    re.IGNORECASE,
)
_FINDINGS_RE = re.compile(
    r"\[Primus:Preflight\]\s+(?P<level>FAIL|WARN):\s+(?P<message>.+)$",
    re.IGNORECASE | re.MULTILINE,
)

# Shared Primus checkout and venv install settings inherit from Node Smoke Tier 1.
# torch_pip_index_url must inherit: otherwise Tier 3 uses the rocm7.2 default and
# replaces the wheel Tier 1 already installed. Operational knobs (connectivity_mode,
# timeouts, dump_path, NCCL overrides, etc.) stay node_smoke_tier3-local.
_TIER3_TIER1_FALLBACK_KEYS = frozenset(
    {"primus_dir", "venv_activate", "venv_python", "pip_install_mode", "torch_pip_index_url"}
)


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
    run_id: str,
    ssh_timeout: int,
    nccl_socket_ifname: Optional[str] = None,
    gloo_socket_ifname: Optional[str] = None,
    nccl_ib_hca: Optional[str] = None,
    nccl_ib_gid_index: Optional[int] = None,
) -> str:
    """Build the remote shell command for one node's Tier 3 preflight run.

    ``run_id`` tags every process the launch spawns (see ``remote_run``), and Primus is stopped on
    the node before ``ssh_timeout`` expires so a slow run fails with its output.
    """
    primus_q = shlex.quote(primus_dir)
    venv_q = shlex.quote(venv_activate)
    effective_dump = str(dump_path or "").strip() or "output/preflight"
    report_md_q = shlex.quote(f"{effective_dump.rstrip('/')}/{report_file_name}.md")

    env_lines = [
        run_tag_export(run_id),
        _prune_old_rank_logs(effective_dump),
        f"export VENV_ACTIVATE={venv_q}",
        f"export NNODES={nnodes}",
        f"export NODE_RANK={node_rank}",
        f"export MASTER_ADDR={shlex.quote(master_addr)}",
        f"export MASTER_PORT={master_port}",
        f"export GPUS_PER_NODE={gpus_per_node}",
        # torchrun reads PET_<FLAG> as the default of its own flag, so this reaches the torchrun
        # that primus-cli starts. Redirects keep every rank in its own file. --tee 3 echoes only the
        # ranks that --local-ranks-filter selects; the other ranks reach the SSH session only through
        # their files, which the failure dump reads.
        f"export PET_LOG_DIR={shlex.quote(rank_log_dir(effective_dump, run_id, node_rank))}",
        "export PET_REDIRECTS=3",
        "export PET_TEE=3",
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

    bounded = bounded_run(run_cmd, ssh_timeout)
    head = f"cd {primus_q} && {' && '.join(env_lines)} && {bounded}"
    rank_logs = _rank_log_dump(rank_log_dir(effective_dump, run_id, node_rank))
    if node_rank == 0:
        body = f"{head}; {rank_logs}; {report_cat}; exit $rc"
    else:
        body = f"{head}; {rank_logs}; exit $rc"

    return body


def rank_log_dir(dump_path, run_id, node_rank):
    """Directory torchrun on one node writes this launch's per-rank stdout/stderr files into.

    The dump path is often shared and every node gets the same ``run_id``, so the node rank keeps a
    node's failure dump to its own files and keeps local rank numbers from colliding across nodes.
    """
    return f"{str(dump_path).rstrip('/')}/{_RANK_LOG_SUBDIR}/{run_id}/node{int(node_rank)}"


def _prune_old_rank_logs(dump_path):
    """Shell snippet that removes launch log directories older than the retention window.

    Every launch adds a directory under the dump path and nothing else removes it. The dump path
    is often shared between nodes, so concurrent prunes are expected and their errors ignored.

    A run directory's mtime is fixed when the launch creates its node directories; writes to the
    logs inside do not change it. A live run is therefore no older than ``ssh_timeout`` by that
    clock, and only a run directory past the retention window is removed.
    """
    root_q = shlex.quote(f"{str(dump_path).rstrip('/')}/{_RANK_LOG_SUBDIR}")
    return (
        f"{{ find {root_q} -mindepth 1 -maxdepth 1 -type d -mtime +{_RANK_LOG_RETENTION_DAYS} "
        "-exec rm -rf {} + 2>/dev/null; true; }"
    )


def _rank_log_dump(log_dir):
    """Shell snippet that prints each rank's log tail after a failed launch; leaves ``$rc`` alone.

    torchrun forwards only part of a crashed worker's output to the SSH session, so the per-rank
    files it keeps are the only complete record of a rank that died after the checks finished.
    """
    log_dir_q = shlex.quote(log_dir)
    return (
        f"if [ $rc -ne 0 ] && [ -d {log_dir_q} ]; then "
        f"find {log_dir_q} -type f -size +0 \\( -name stdout.log -o -name stderr.log -o -name error.json \\) | sort | "
        "while IFS= read -r _cvs_f; do "
        f'echo "{_RANK_LOG_BEGIN} $_cvs_f---"; tail -n {_RANK_LOG_TAIL_LINES} "$_cvs_f"; echo; echo "{_RANK_LOG_END}"; '
        "done; fi"
    )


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
        "warn_reasons": [],
        "host_statuses": {},
        "report_markdown": None,
        "rank_logs": {},
    }

    if not output or not str(output).strip():
        result["fail_reasons"].append("empty output from preflight --host --gpu --network")
        result["status"] = "FAIL"
        return result

    text = str(output)

    # The dumped logs repeat Primus status and finding lines already on the console, so they are
    # taken out before the status parse.
    for match in _RANK_LOG_RE.finditer(text):
        result["rank_logs"][match.group("path").strip()] = match.group("body").strip()
    text = _RANK_LOG_RE.sub("", text)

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
        if status == "OK":  # Primus prints OK for a clean host; CVS reports it as PASS
            status = "PASS"
        checks = match.group("checks")
        if checks and checks not in checks_seen:
            checks_seen.append(checks)
        host_statuses[host] = _worst_status(host_statuses.get(host, "UNKNOWN"), status)

    for match in _FINDINGS_RE.finditer(text):
        level = match.group("level").upper()
        message = match.group("message").strip()
        bucket = result["fail_reasons"] if level == "FAIL" else result["warn_reasons"]
        if message not in bucket:
            bucket.append(message)

    if "ABORT: Host Unreachable Error" in text:
        result["status"] = "FAIL"
        result["fail_reasons"].append("SSH unreachable")
        return result

    if timed_out(text):
        result["status"] = "FAIL"
        result["fail_reasons"].append(timeout_reason(NODE_SMOKE_TIER3_SECTION))
        return result

    if "[Primus:Preflight] ERROR: distributed init failed" in text:
        result["status"] = "FAIL"
        result["fail_reasons"].append("distributed init failed during Tier 3 preflight")
        return result

    exit_code = launcher_exit_code(text)
    if exit_code is not None:
        result["status"] = "FAIL"
        result["fail_reasons"].append(exit_reason(exit_code))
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
        result["fail_reasons"].append(
            "no [Primus:Preflight] status line in the output, so Primus may have hung or crashed before "
            "reporting; check that NCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME name the interface that "
            "routes to the first node"
        )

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

    def _log_cleanup_failure(self, detail):
        self.log_warning(f"{NODE_SMOKE_TIER3_LABEL} {detail}")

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

        warnings = []
        cluster_env = self.orch.config.get("env_vars") or {}
        if not self.nccl_socket_ifname and not cluster_env.get("NCCL_SOCKET_IFNAME"):
            warnings.append(missing_socket_ifname_warning(NODE_SMOKE_TIER3_SECTION, NODE_SMOKE_TIER3_LABEL))
        for warning in warnings:
            self.log_warning(warning)

        self.log_info(
            f"Launching {NODE_SMOKE_TIER3_LABEL} on {nnodes} node(s) "
            f"(primus_dir={self.primus_dir}, dump_path={self.dump_path}, "
            f"dist_timeout_sec={self.dist_timeout_sec})"
        )

        run_id = new_run_id()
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
                        run_id=run_id,
                        ssh_timeout=self.ssh_timeout,
                        nccl_socket_ifname=self.nccl_socket_ifname,
                        gloo_socket_ifname=self.gloo_socket_ifname,
                        nccl_ib_hca=self.nccl_ib_hca,
                        nccl_ib_gid_index=self.nccl_ib_gid_index,
                    )
                )

        try:
            out_dict = self.orch.all.exec_cmd_list(commands, timeout=self.ssh_timeout)
        finally:
            cleanup_run(self.orch, hosts, run_id, self._log_cleanup_failure)

        node_results: Dict[str, Any] = {}
        cluster_report = None
        for host, output in out_dict.items():
            if host not in hosts_set:
                continue
            parsed = parse_preflight_info_output(output)
            node_results[host] = {
                "status": parsed["status"],
                "fail_reasons": parsed["fail_reasons"],
                "warn_reasons": parsed["warn_reasons"],
                "node_rank": host_ranks[host],
                "host_statuses": parsed.get("host_statuses") or {},
                "checks": parsed.get("checks") or [],
                "rank_log_dir": rank_log_dir(self.dump_path, run_id, host_ranks[host]),
                "rank_logs": parsed.get("rank_logs") or {},
            }
            if parsed.get("report_markdown"):
                cluster_report = parsed["report_markdown"]
            if parsed["status"] == "FAIL":
                for reason in parsed["fail_reasons"]:
                    self.log_error(f"Node {host} {NODE_SMOKE_TIER3_LABEL}: {reason}")
                for path, body in node_results[host]["rank_logs"].items():
                    self.log_error(f"Node {host} {NODE_SMOKE_TIER3_LABEL} rank log {path}:\n{body}")
            elif parsed["status"] == "WARN":
                for reason in parsed["warn_reasons"] or ["status=WARN"]:
                    self.log_warning(f"Node {host} {NODE_SMOKE_TIER3_LABEL} WARN: {reason}")

        failed_nodes = [n for n, r in node_results.items() if r.get("status") == "FAIL"]
        passing_nodes = [n for n, r in node_results.items() if r.get("status") in ("PASS", "WARN")]
        warn_nodes = [n for n, r in node_results.items() if r.get("status") == "WARN"]
        unknown_nodes = [n for n, r in node_results.items() if r.get("status") not in ("PASS", "FAIL", "WARN")]

        summary_status = "FAIL" if failed_nodes or unknown_nodes else "PASS"
        self.results = {
            "mode": self.mode,
            "skipped": False,
            "status": summary_status,
            "total_nodes": len(node_results),
            "passing_nodes": passing_nodes,
            "warn_nodes": warn_nodes,
            "failed_nodes": failed_nodes,
            "unknown_nodes": unknown_nodes,
            "warnings": warnings,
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
