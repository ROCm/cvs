"""
Automatic Primus repository and virtualenv setup for node_smoke preflight.

When ``node_smoke.auto_setup`` is enabled (default), clones or updates Primus
on each reachable node and ensures the configured venv has the minimal deps
for ``node_smoke`` (ROCm PyTorch and numpy).  Primus on ``dev/preflight-direct-test``
is run from the git checkout via ``runner/primus-cli`` — there is no
``setup.py`` / ``pyproject.toml`` to ``pip install -e .``.
"""

from __future__ import annotations

import os
import re
import shlex
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cvs.lib.preflight.base import PreflightCheck
from cvs.lib.preflight.node_smoke import (
    LEGACY_NODE_SMOKE_SECTION,
    NODE_SMOKE_TIER1_SECTION,
    get_nested_config,
    _config_flag_enabled,
)

_GIT_ERROR_RE = re.compile(r"(?:^|\n)(?:fatal:|error:\s+pathspec)", re.IGNORECASE)
_PIP_ERROR_RE = re.compile(r"(?:^|\n)ERROR:\s(?!.*pathspec)", re.IGNORECASE)
_SHELL_ERROR_RE = re.compile(
    r"(?:^|\n)(?:bash:\s|/bin/bash:\s|syntax error:|fatal: timed out waiting)",
    re.IGNORECASE,
)
_NO_MATCHING_WHEEL_RE = re.compile(r"No matching distribution found for torch", re.IGNORECASE)
_ROCM_INDEX_RE = re.compile(r"rocm(\d+)\.(\d+)", re.IGNORECASE)

# Primus preflight-direct docs: node_smoke needs torch (ROCm build); preflight also needs numpy.
_DEFAULT_TORCH_INDEX = "https://download.pytorch.org/whl/rocm7.2"
_SETUP_OK_MARKER = "CVS_PRIMUS_SETUP_OK"
_VENV_PYTHON_UNUSABLE_MARKER = "CVS_PRIMUS_VENV_PYTHON_UNUSABLE"
_NUMPY_READY_MARKER = "CVS_PRIMUS_NUMPY_READY"


def _venv_root_from_activate(venv_activate: str) -> str:
    """Return venv root directory from ``.../.venv/bin/activate`` path."""
    parts = venv_activate.rstrip("/").split("/")
    if len(parts) >= 3 and parts[-1] == "activate" and parts[-2] == "bin":
        return "/".join(parts[:-2])
    if len(parts) >= 2 and parts[-2] == "bin":
        return "/".join(parts[:-2])
    return venv_activate.rstrip("/")


def _remove_broken_primus_dir(primus_q: str) -> str:
    """Remove a partial clone (directory exists but .git is missing or incomplete)."""
    return f"if [ -e {primus_q} ] && [ ! -d {primus_q}/.git ]; then rm -rf {primus_q}; fi"


def _setup_lock_path(primus_dir: str) -> str:
    """Lock file beside primus_dir (parent must exist before clone creates primus_dir)."""
    parent = os.path.dirname(primus_dir.rstrip("/")) or "."
    return os.path.join(parent, ".cvs_primus_setup.lock")


def _setup_fail_marker_path(primus_dir: str) -> str:
    """Failure marker written by the leader when setup exits non-zero."""
    parent = os.path.dirname(primus_dir.rstrip("/")) or "."
    return os.path.join(parent, ".cvs_primus_setup.failed")


def _with_setup_lock(primus_dir: str, body: str) -> str:
    """Serialize clone/venv on shared storage (NFS home) via flock.

    Writes a failure marker when the body exits non-zero so follower nodes
    can stop polling immediately instead of waiting for the full timeout.
    """
    parent_q = shlex.quote(os.path.dirname(primus_dir.rstrip("/")) or ".")
    lock_q = shlex.quote(_setup_lock_path(primus_dir))
    fail_q = shlex.quote(_setup_fail_marker_path(primus_dir))
    return (
        f"mkdir -p {parent_q} && rm -f {fail_q} && "
        f"( flock -w 900 9 || exit 1; ( {body} ); rc=$?; [ $rc -ne 0 ] && touch {fail_q}; exit $rc ) 9>{lock_q}"
    )


def _git_sync_existing_repo(primus_q: str, branch_q: str, recurse_submodules: bool) -> str:
    """Fetch, checkout, and optionally update submodules on an existing clone."""
    submodule_cmd = "git submodule update --init --recursive" if recurse_submodules else "true"
    return (
        f"git fetch origin {branch_q} && "
        f"(git checkout {branch_q} || git checkout -B {branch_q} origin/{branch_q}) && "
        f"git pull --ff-only origin {branch_q} 2>/dev/null || true && "
        f"{submodule_cmd}"
    )


def build_primus_clone_or_update_command(
    *,
    primus_dir: str,
    git_url: str,
    git_branch: str,
    recurse_submodules: bool = False,
    force_reclone: bool = False,
) -> str:
    """Shell snippet: clone Primus or update an existing checkout."""
    primus_q = shlex.quote(primus_dir)
    url_q = shlex.quote(git_url)
    branch_q = shlex.quote(git_branch)
    parent_q = shlex.quote(os.path.dirname(primus_dir.rstrip("/")) or ".")
    recurse_flag = "--recurse-submodules" if recurse_submodules else ""
    clone_flags = f"--branch {branch_q} --single-branch {recurse_flag}".strip()
    sync_existing = _git_sync_existing_repo(primus_q, branch_q, recurse_submodules)

    cleanup = _remove_broken_primus_dir(primus_q)

    if force_reclone:
        return f"rm -rf {primus_q} && mkdir -p {parent_q} && git clone {clone_flags} {url_q} {primus_q}"

    return (
        f"if [ -d {primus_q}/.git ]; then "
        f"bash -c 'cd {primus_q} && {sync_existing}'; "
        f"else "
        f"{cleanup} && mkdir -p {parent_q} && "
        f"git clone {clone_flags} {url_q} {primus_q}; "
        f"fi"
    )


def rocm_major_minor_from_index_url(index_url):
    """Return ``major.minor`` from a ``.../whl/rocm<major>.<minor>`` index, or ``""``."""
    match = _ROCM_INDEX_RE.search(index_url or "")
    if not match:
        return ""
    return f"{int(match.group(1))}.{int(match.group(2))}"


def _venv_python_quoted(venv_activate):
    root = _venv_root_from_activate(venv_activate)
    return shlex.quote(os.path.join(root, "bin", "python"))


def _torch_hip_check_script(expected_mm):
    """Python snippet: exit 0 only when installed torch HIP major.minor matches.

    Import success is not enough. A ROCm 6.4 wheel imports on a newer host and
    crashes on the first kernel launch, so the check has to read ``torch.version.hip``.
    """
    if not re.fullmatch(r"\d+\.\d+", expected_mm or ""):
        raise ValueError("expected ROCm major.minor is required")
    return (
        "import sys\n"
        "try:\n"
        "    import torch\n"
        "except Exception:\n"
        "    sys.exit(1)\n"
        "hip = getattr(getattr(torch, 'version', None), 'hip', None)\n"
        "parts = str(hip or '').split('.')\n"
        "raw_minor = parts[1] if len(parts) > 1 else ''\n"
        "minor = ''\n"
        "for ch in raw_minor:\n"
        "    if not ch.isdigit():\n"
        "        break\n"
        "    minor += ch\n"
        "matched = len(parts) > 1 and str(parts[0]).isdigit() and bool(minor)\n"
        "got = ('%d.%d' % (int(parts[0]), int(minor))) if matched else ''\n"
        f"sys.exit(0 if got == '{expected_mm}' else 1)\n"
    )


def _torch_hip_match_shell(python_q, expected_mm):
    if not expected_mm:
        return "false"
    return f"{python_q} -c {shlex.quote(_torch_hip_check_script(expected_mm))}"


def _torch_reinstall_shell(python_q, index_q):
    # Uninstall first so a higher version number from another ROCm index cannot
    # satisfy ``pip install`` and leave the incompatible wheel in place.
    # The brace group keeps ``|| true`` from swallowing a failed earlier step
    # when this snippet is spliced into ``create_venv && ... && verify``.
    return (
        f"{{ {python_q} -m pip uninstall -y torch || true; "
        f"{python_q} -m pip install torch --index-url {index_q} --no-cache-dir; }}"
    )


def _numpy_import_shell(python_q):
    return f"{python_q} -c {shlex.quote('import numpy')}"


def _numpy_install_shell(python_q):
    # torch wheels do not depend on numpy, but Primus preflight needs it for
    # distributed init. It comes from the default index: the torch index is
    # passed with --index-url, which would replace it.
    return f"{{ {_numpy_import_shell(python_q)} 2>/dev/null || {python_q} -m pip install numpy --no-cache-dir; }}"


def build_primus_verify_command(
    *, primus_dir: str, venv_activate: str, torch_pip_index_url: str = "", require_numpy: bool = False
) -> str:
    """Shell snippet: verify Primus checkout, a ROCm-matching torch and, if required, numpy."""
    primus_q = shlex.quote(primus_dir)
    activate_q = shlex.quote(venv_activate)
    python_q = _venv_python_quoted(venv_activate)
    prefix = f"test -f {primus_q}/runner/primus-cli && test -f {activate_q}"
    numpy_check = ""
    if require_numpy:
        missing = "echo 'numpy is not importable in the venv' >&2"
        numpy_check = f" && {{ {_numpy_import_shell(python_q)} || {{ {missing}; exit 1; }}; }}"
    expected_mm = rocm_major_minor_from_index_url(torch_pip_index_url)
    if not expected_mm:
        return f"{prefix} && bash -c 'source {activate_q} && cd {primus_q} && python -c \"import torch\"'{numpy_check}"
    check = _torch_hip_match_shell(python_q, expected_mm)
    mismatch = f"echo 'torch HIP build does not match rocm{expected_mm}' >&2"
    return f"{prefix} && {{ {check} || {{ {mismatch}; exit 1; }}; }}{numpy_check}"


def _finish_setup_command(cmd: str) -> str:
    """Append a stdout marker so silent successful exits (e.g. follower wait) parse as PASS."""
    return f"{cmd} && echo {_SETUP_OK_MARKER}"


def build_wait_for_shared_primus_command(
    *,
    primus_dir: str,
    venv_activate: str,
    poll_interval: int = 5,
    max_wait: int = 900,
    torch_pip_index_url: str = "",
    require_numpy: bool = False,
) -> str:
    """Wait until another node finishes clone/venv on shared NFS home."""
    primus_q = shlex.quote(primus_dir)
    activate_q = shlex.quote(venv_activate)
    python_q = _venv_python_quoted(venv_activate)
    attempts = max(1, max_wait // max(1, poll_interval))
    expected_mm = rocm_major_minor_from_index_url(torch_pip_index_url)
    if expected_mm:
        # Followers must not treat an older importable ROCm wheel as ready while
        # the leader is replacing it from the configured index.
        torch_ready = f"{_torch_hip_match_shell(python_q, expected_mm)} 2>/dev/null"
    else:
        torch_ready = f". {activate_q} && python -c \"import torch\" 2>/dev/null"
    numpy_detected = ""
    if require_numpy:
        # numpy is installed after torch, so torch alone does not mean the leader is done.
        torch_ready = f"{torch_ready} && {_numpy_import_shell(python_q)} 2>/dev/null"
        numpy_detected = f"echo {_NUMPY_READY_MARKER} && "
    fail_q = shlex.quote(_setup_fail_marker_path(primus_dir))
    # Flat shell (no nested bash -c) so SSH quoting stays intact across nodes.
    return (
        f"i=0; while [ $i -lt {attempts} ]; do "
        f"test -f {fail_q} && echo 'fatal: leader setup failed' && exit 1; "
        f"test -f {primus_q}/runner/primus-cli && test -f {activate_q} && "
        f"{torch_ready} && "
        f"{numpy_detected}echo {_SETUP_OK_MARKER} && exit 0; "
        f"i=$((i+1)); sleep {poll_interval}; done; "
        f"echo \"fatal: timed out waiting for shared Primus install\"; exit 1"
    )


def _create_venv_shell(*, venv_activate, venv_python, python_interpreter="python3"):
    """Shell snippet: create the venv, rebuilding one made by a different Python.

    Without ``venv_python``, ``python_interpreter`` (default ``python3``) creates
    a missing venv and an existing venv is always kept, because it may have been
    built by hand with a newer interpreter. With ``venv_python`` set, it takes
    precedence and a venv whose major.minor differs from it is removed and
    recreated, so an old-Python venv cannot keep failing ROCm torch installs.
    """
    activate_q = shlex.quote(venv_activate)
    venv_root = _venv_root_from_activate(venv_activate)
    venv_root_q = shlex.quote(venv_root)
    venv_parent_q = shlex.quote(os.path.dirname(venv_root) or ".")
    base_q = shlex.quote(venv_python or python_interpreter or "python3")
    create = f"if [ ! -f {activate_q} ]; then mkdir -p {venv_parent_q} && {base_q} -m venv {venv_root_q}; fi"
    if not venv_python:
        return create

    version_q = shlex.quote("import sys; print('%d.%d' % sys.version_info[:2])")
    venv_py_q = _venv_python_quoted(venv_activate)
    # An unusable venv_python leaves the venv untouched. The create step only fails
    # when the venv is missing, so the marker is what lets PrimusSetup.run() warn
    # when an existing venv is kept.
    rebuild = (
        f"base_ver=$({base_q} -c {version_q} 2>/dev/null); "
        f"venv_ver=$({venv_py_q} -c {version_q} 2>/dev/null); "
        f"if [ -z \"$base_ver\" ]; then echo {_VENV_PYTHON_UNUSABLE_MARKER}; fi; "
        f"if [ -f {activate_q} ] && [ -n \"$base_ver\" ] && [ \"$base_ver\" != \"$venv_ver\" ]; then "
        f"rm -rf {venv_root_q}; fi"
    )
    return f"{{ {rebuild}; {create}; }}"


def build_primus_venv_install_command(
    *,
    primus_dir: str,
    venv_activate: str,
    pip_install_mode: str = "minimal",
    torch_pip_index_url: str = _DEFAULT_TORCH_INDEX,
    python_interpreter: str = "python3",
    venv_python: str = "",
) -> str:
    """Shell snippet: create venv and install deps for node_smoke."""
    primus_q = shlex.quote(primus_dir)
    activate_q = shlex.quote(venv_activate)
    index_q = shlex.quote(torch_pip_index_url)

    create_venv = _create_venv_shell(
        venv_activate=venv_activate, venv_python=venv_python, python_interpreter=python_interpreter
    )

    mode = (pip_install_mode or "minimal").strip().lower()
    require_numpy = False
    if mode == "skip":
        install = "true"
        verify_index = ""
    elif mode == "requirements":
        install = f"bash -c 'source {activate_q} && cd {primus_q} && pip install -r requirements.txt --no-cache-dir'"
        verify_index = ""
    else:
        require_numpy = True
        # minimal: ROCm torch and numpy (Primus node_smoke). No pip install -e .
        # Reinstall when the wheel is missing or importable but built for another
        # ROCm/HIP. An index with no rocm<major>.<minor> cannot check HIP, so leave
        # an importable torch in place. Uninstalling first would empty the shared
        # venv if the mirror then fails.
        python_q = _venv_python_quoted(venv_activate)
        reinstall = _torch_reinstall_shell(python_q, index_q)
        expected_mm = rocm_major_minor_from_index_url(torch_pip_index_url)
        if expected_mm:
            ready = _torch_hip_match_shell(python_q, expected_mm)
        else:
            ready = f"{python_q} -c {shlex.quote('import torch')}"
        install = f"if ! {ready} 2>/dev/null; then {reinstall}; fi && {_numpy_install_shell(python_q)}"
        verify_index = torch_pip_index_url

    verify = build_primus_verify_command(
        primus_dir=primus_dir,
        venv_activate=venv_activate,
        torch_pip_index_url=verify_index,
        require_numpy=require_numpy,
    )

    return f"{create_venv} && {install} && {verify}"


def parse_setup_output(output: str) -> Dict[str, Any]:
    """Classify setup command output as PASS/FAIL."""
    text = (output or "").strip()
    if "ABORT: Host Unreachable Error" in text:
        return {"status": "FAIL", "errors": ["SSH unreachable during setup"]}
    if _SHELL_ERROR_RE.search(text):
        return {"status": "FAIL", "errors": ["shell error during Primus setup"]}
    if "fatal: timed out waiting for shared Primus install" in text:
        return {"status": "FAIL", "errors": ["timed out waiting for shared Primus install"]}
    if "fatal: leader setup failed" in text:
        return {"status": "FAIL", "errors": ["leader node setup failed; follower aborted"]}
    # The marker is printed only after the setup command succeeds. Pip can still
    # emit "ERROR:" for a non-fatal dependency-conflict warning on stdout.
    if _SETUP_OK_MARKER in text:
        return {"status": "PASS", "errors": []}
    if _GIT_ERROR_RE.search(text):
        if "could not lock config file" in text.lower():
            return {
                "status": "FAIL",
                "errors": [
                    "git clone conflict on shared storage — enable shared_install "
                    "(default) so only one node clones Primus"
                ],
            }
        return {"status": "FAIL", "errors": ["git error during Primus setup"]}
    if _PIP_ERROR_RE.search(text) or re.search(r"\bpip\b.*\berror\b", text, re.IGNORECASE):
        if _NO_MATCHING_WHEEL_RE.search(text):
            return {
                "status": "FAIL",
                "errors": [
                    "pip install failed during Primus setup: no torch wheel matches this venv; "
                    "check torch_pip_index_url, and if the venv Python is old set venv_python to a newer interpreter"
                ],
            }
        return {"status": "FAIL", "errors": ["pip install failed during Primus setup"]}
    if "No module named 'torch'" in text or "ModuleNotFoundError" in text:
        return {"status": "FAIL", "errors": ["torch not available in venv after setup"]}
    if not text:
        return {"status": "FAIL", "errors": ["empty setup output"]}
    return {"status": "FAIL", "errors": ["setup did not report success"]}


def _dedupe_sections(sections: Sequence[str]) -> Tuple[str, ...]:
    seen: set[str] = set()
    ordered: List[str] = []
    for section in sections:
        if section and section not in seen:
            seen.add(section)
            ordered.append(section)
    return tuple(ordered)


def _resolve_setting_from_sections(cfg: dict, sections: Sequence[str], key: str, default=None):
    for section in sections:
        value = get_nested_config(cfg, section, key, None)
        if value not in (None, ""):
            return value
    return default


class PrimusSetup(PreflightCheck):
    """Clone/update Primus and prepare the preflight venv on cluster nodes."""

    def __init__(
        self,
        phdl,
        node_list: List[str],
        config_dict=None,
        config_section: str = NODE_SMOKE_TIER1_SECTION,
        fallback_section: Optional[str] = None,
        fallback_sections: Optional[Sequence[str]] = None,
        setting_resolver: Optional[Callable[[dict, str, Any], Any]] = None,
    ):
        super().__init__(phdl, config_dict)
        self.node_list = list(node_list)
        self.config_section = config_section
        self._setting_resolver = setting_resolver
        if setting_resolver is None:
            if fallback_sections is not None:
                section_chain = (config_section, *fallback_sections)
            elif fallback_section:
                section_chain = (config_section, fallback_section)
            else:
                section_chain = (config_section, LEGACY_NODE_SMOKE_SECTION)
            self._setting_sections = _dedupe_sections(section_chain)
        else:
            self._setting_sections = ()
        self._load_settings()

    def _resolve_setting(self, key: str, default=None):
        if self._setting_resolver is not None:
            return self._setting_resolver(self.config_dict or {}, key, default)
        return _resolve_setting_from_sections(self.config_dict or {}, self._setting_sections, key, default)

    def _load_settings(self):
        self.primus_dir = self._resolve_setting("primus_dir", "")
        self.venv_activate = self._resolve_setting("venv_activate", "")
        self.venv_python = str(self._resolve_setting("venv_python", "") or "").strip()
        self.git_url = self._resolve_setting("primus_git_url", "https://github.com/AMD-AIG-AIMA/Primus.git")
        self.git_branch = self._resolve_setting("primus_git_branch", "dev/preflight-direct-test")
        self.recurse_submodules = _config_flag_enabled(
            self._resolve_setting("primus_git_recurse_submodules", False), default=False
        )
        self.force_reclone = _config_flag_enabled(self._resolve_setting("force_reclone", False))
        self.pip_install_mode = self._resolve_setting("pip_install_mode", "minimal")
        self.torch_pip_index_url = self._resolve_setting("torch_pip_index_url", _DEFAULT_TORCH_INDEX)
        self.setup_timeout = int(self._resolve_setting("setup_timeout", 600))
        self.shared_install = _config_flag_enabled(self._resolve_setting("shared_install", True), default=True)
        self.python_interpreter = self._resolve_setting("python", "python3")

    def _validate(self) -> Optional[str]:
        section = self.config_section
        if not self.primus_dir:
            return f"{section}.primus_dir is required for auto_setup"
        if not self.venv_activate:
            return f"{section}.venv_activate is required for auto_setup"
        if not self.git_url:
            return f"{section}.primus_git_url is required for auto_setup"
        if not self.git_branch:
            return f"{section}.primus_git_branch is required for auto_setup"
        if not self.node_list:
            return "no reachable nodes for Primus auto_setup"
        return None

    def _log_setup_notes(self, host, output):
        text = output or ""
        if _VENV_PYTHON_UNUSABLE_MARKER in text:
            self.log_warning(
                f"Node {host}: venv_python '{self.venv_python}' could not be run, so the venv was not "
                f"rebuilt to match it; set venv_python to a working interpreter"
            )
        if _NUMPY_READY_MARKER in text:
            self.log_info(f"Node {host}: numpy detected in the shared venv; follower wait complete")

    def run(self) -> Dict[str, Any]:
        err = self._validate()
        if err:
            return {"status": "FAIL", "skipped": True, "message": err, "node_results": {}}

        hosts = [h for h in self.orch.all.reachable_hosts if h in self.node_list]
        if not hosts:
            return {
                "status": "FAIL",
                "skipped": True,
                "message": "no reachable hosts for Primus auto_setup",
                "node_results": {},
            }

        clone_cmd = build_primus_clone_or_update_command(
            primus_dir=self.primus_dir,
            git_url=self.git_url,
            git_branch=self.git_branch,
            recurse_submodules=self.recurse_submodules,
            force_reclone=self.force_reclone,
        )
        venv_cmd = build_primus_venv_install_command(
            primus_dir=self.primus_dir,
            venv_activate=self.venv_activate,
            pip_install_mode=self.pip_install_mode,
            torch_pip_index_url=self.torch_pip_index_url,
            python_interpreter=self.python_interpreter,
            venv_python=self.venv_python,
        )
        setup_body = _finish_setup_command(f"{clone_cmd} && {venv_cmd}")
        per_node_setup = _with_setup_lock(self.primus_dir, setup_body)
        pip_mode = (self.pip_install_mode or "minimal").strip().lower()
        minimal_install = pip_mode not in ("skip", "requirements")
        follower_setup = build_wait_for_shared_primus_command(
            primus_dir=self.primus_dir,
            venv_activate=self.venv_activate,
            max_wait=self.setup_timeout,
            torch_pip_index_url=self.torch_pip_index_url if minimal_install else "",
            require_numpy=minimal_install,
        )

        use_shared = self.shared_install and len(hosts) > 1
        leader = hosts[0]
        if use_shared:
            setup_mode = f"shared (leader={leader})"
        else:
            setup_mode = "per-node"

        commands: List[str] = []
        for h in self.orch.all.reachable_hosts:
            if h not in hosts:
                commands.append("true")
            elif use_shared and h != leader:
                commands.append(follower_setup)
            else:
                commands.append(per_node_setup)

        self.log_info(
            f"Primus auto_setup on {len(hosts)} node(s) [{setup_mode}]: "
            f"dir={self.primus_dir}, branch={self.git_branch}, "
            f"venv={self.venv_activate}, venv_python={self.venv_python or 'python3'}, "
            f"pip_mode={self.pip_install_mode}"
        )

        out_dict = self.orch.all.exec_cmd_list(commands, timeout=self.setup_timeout)

        hosts_set = set(hosts)
        node_results: Dict[str, Any] = {}
        failed_nodes: List[str] = []
        for host, output in out_dict.items():
            if host not in hosts_set:
                continue
            parsed = parse_setup_output(output)
            self._log_setup_notes(host, output)
            node_results[host] = {
                "status": parsed["status"],
                "errors": parsed["errors"],
            }
            if parsed["status"] == "FAIL":
                failed_nodes.append(host)
                for e in parsed["errors"]:
                    self.log_error(f"Node {host} Primus setup: {e}")
                snippet = (output or "").strip()[-800:]
                if snippet:
                    self.log_error(f"Node {host} setup output (tail): {snippet}")

        status = "FAIL" if failed_nodes else "PASS"
        self.results = {
            "status": status,
            "skipped": False,
            "primus_dir": self.primus_dir,
            "git_branch": self.git_branch,
            "venv_activate": self.venv_activate,
            "pip_install_mode": self.pip_install_mode,
            "shared_install": self.shared_install,
            "setup_leader": leader if use_shared else None,
            "total_nodes": len(node_results),
            "failed_nodes": failed_nodes,
            "node_results": node_results,
        }
        return self.results
