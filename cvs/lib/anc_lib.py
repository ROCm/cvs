'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent
publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Shared ANC (AMD Node Check) machinery for the ANC CVS suites.
Generic install and log helpers live in cvs.lib.amdtools_lib.

This module holds the logic reused across the ANC suites so each suite file
stays thin:

  - Package install (``install_anc``) dispatched by release-archive flavour
    (deb / rpm / tar) AND packaging generation: LEGACY (<=1.4.x) outer tarballs
    whose name carries a ``-deb-`` / ``-rpm-`` / ``-tar-`` token, and DIRECT
    (1.5.0+) URLs that point straight at a ``.deb`` / ``.rpm`` / ``.tar.gz``.
    An optional version precheck / post-verify is driven by
    ``config["anc"]["anc_version"]``.
  - Group/item execution (``run_anc_groups`` / ``run_anc_items``): run one or
    more ANC groups (``anc.py -g``) or individual items (``anc.py -i``) in a
    single invocation on all nodes, collect the per-run artifacts, and judge
    pass/fail from the final ANC return code. Both are thin wrappers over the
    shared ``run_anc_selection`` core.
  - Setup guard (``ensure_anc_ready``): session-cached install + ldconfig that
    each group/item test calls first, so a single run self-installs and a
    full-suite run pays the setup cost once.

The CPU/GPU group sets consumed by the ``anc_test_cpu`` / ``anc_test_gpu``
suites live here (``CPU_GROUPS`` / ``GPU_GROUPS``; the DIMM/UMC groups are part
of ``CPU_GROUPS`` because ANC reports them under the CPU device), as do the
per-family individual-item lists (``COMPUTEROCKER_ITEMS``, ``MEMROCKER_ITEMS``,
``OBLEX_ITEMS``, ``GEMM_ITEMS``, ``XGMI_ITEMS``, ``UALINK_ITEMS``,
``PCIE_ITEMS``, ``BABEL_ITEMS``, ``BASIC_ITEMS``) consumed by the
``anc_test_<family>`` suites. The per-group/per-item test functions in those
suite files are GENERATED from these lists by build_tools/gen_anc_suites.py
(``make gen-anc-suites``); do not hand-edit them.
'''

import os
import re
import shlex
from collections import namedtuple

from cvs.lib.utils_lib import (
    fail_test,
    update_test_result,
    print_test_output,
)
from cvs.lib import globals, amdtools_lib, env_lib
from cvs.lib.run_config_paths import resolve_runner_results_base

log = globals.log

# --- Install locations ---------------------------------------------------
# Default install prefix laid down by the deb/rpm packages and by a legacy tar
# install. TAR installs may relocate elsewhere via config anc.ANC_INSTALL_PATH
# (see resolve_anc_install_prefix); deb/rpm always use this fixed prefix because
# their archives bake in absolute locations.
ANC_TOOLS_PREFIX = amdtools_lib.AMDTOOLS_PREFIX
# ANC directory and entrypoint at the DEFAULT prefix. Per-install paths (which
# honour a relocated tar prefix) come from resolve_anc_paths, not these; these
# remain the deb/rpm layout and the fallback when no relocation is configured.
ANC_DIR = f"{ANC_TOOLS_PREFIX}/anc"
ANC_BIN = f"{ANC_DIR}/anc.py"

# config anc.ANC_INSTALL_PATH: TAR-ONLY relocatable install prefix. Blank/absent
# -> ANC_TOOLS_PREFIX. deb/rpm ignore it entirely (fixed archive locations).
ANC_INSTALL_PATH_KEY = "ANC_INSTALL_PATH"

# validate_exe_paths.py ships beside the anc test suites.
RESOURCES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests",
    "anc",
    "resources",
)

# --- Group sets ----------------------------------------------------------
# CPU validation groups run in a single anc.py -g invocation. The DIMM/UMC
# groups are reported by ANC under the CPU device, so they live here too.
CPU_GROUPS = [
    "cpu_content_check",
    "cpu_mfg_l10",
    "weighted_sanity",
    "dimm_content_check",
    "dimm_mfg_l10",
    "dimm_weighted_sanity",
]

# GPU validation groups run in a single anc.py -g invocation.
GPU_GROUPS = [
    "gpu_content_check",
    "gpu_mfg_l10",
    "hbm_lvl1",
    "hbm_lvl2",
    "hbm_lvl3",
    "hbm_lvl4",
    "hbm_lvl5",
]

# Individual ANC items, each run on its own with a single anc.py -i invocation.
# Unlike the group sets above -- which bundle many items under one named group --
# these are the leaf items ANC exposes via ``anc.py --item-list``, each wired as
# its own CVS test. They are split into per-family suites (anc_test_computerocker,
# anc_test_memrocker, ...) so a user can run a whole tool/subsystem family at
# once, with a single one still runnable by its ``test_<item>`` function name.
# BASIC_ITEMS is the catch-all for one-off items that do not belong to a family.
COMPUTEROCKER_ITEMS = [
    "computerocker_dist001_000",
    "computerocker_dist001_001",
    "computerocker_dist001_002",
    "computerocker_dist001_003",
    "computerocker_dist001_004",
    "computerocker_dist001_005",
    "computerocker_dist001_006",
    "computerocker_dist001_007",
    "computerocker_dist001_008",
    "computerocker_dist001_009",
    "computerocker_dist001_010",
    "computerocker_dist002_000",
    "computerocker_dist002_001",
    "computerocker_dist002_002",
    "computerocker_dist002_003",
    "computerocker_dist002_004",
    "computerocker_dist002_005",
    "computerocker_dist002_006",
    "computerocker_dist002_007",
    "computerocker_dist002_008",
    "computerocker_dist002_009",
    "computerocker_msa001_001",
    "computerocker_msa001_002",
    "computerocker_msa001_003",
]

MEMROCKER_ITEMS = [
    "memrocker_1002_6",
    "memrocker_2_2",
    "memrocker_3_1",
    "memrocker_405_16",
    "memrocker_405_17",
    "memrocker_405_18",
    "memrocker_405_20",
    "memrocker_407_2",
    "memrocker_700_1",
    "memrocker_700_2",
]

OBLEX_ITEMS = [
    "oblex_ds",
    "oblex_ds_ntd",
    "oblex_metronome",
    "oblex_opt",
    "oblex_remix2",
    "oblex_s16",
    "oblex_s16_ds",
    "oblex_trad",
]

GEMM_ITEMS = [
    "gemm_bf16_trig",
    "gemm_fp16_trig",
    "gemm_fp8_trig",
]

XGMI_ITEMS = [
    "xgmi_cpu_rx_margin",
    "xgmi_gpu_rx_margin",
    "xgmi_link_status",
]

UALINK_ITEMS = [
    "ualink_gpu_rx_margin",
    "ualink_nic_rx_margin",
    "ualink_status",
]

PCIE_ITEMS = [
    "pcie_gpu_rx_margin",
    "pcie_link_status",
    "pcie_nic_rx_margin",
]

BABEL_ITEMS = [
    "babel_modinit_read",
    "babel_modinit_triad",
]

# Catch-all for one-off items that do not belong to a dedicated family above
# (includes sdma_bidi_peak alongside the other standalone transfer/stress items).
BASIC_ITEMS = [
    "ampttk",
    "cachewalker",
    "cpu_bidi_peak",
    "difect",
    "fpdeluge",
    "gfx_bidi_peak",
    "hdrt",
    "maxcorestim",
    "maxiostim",
    "memblock",
    "memripper",
    "memtest",
    "miidct",
    "mithac",
    "no_op",
    "sdma_bidi_peak",
    "sprites",
    "umcinfo",
]

# --- Artifact / return-code parsing --------------------------------------
# ANC prints "Log directory: <path>" (case varies) near the end of its run;
# every artifact (journal.log, console.log, summary.json, ...) lives under it.
LOG_DIRECTORY_RE = re.compile(r"Log directory:\s*(\S+)", re.IGNORECASE)

# ANC records its final program return code, e.g.
#   "Program exiting with return code ANC_SUCCESS [0]".
# The FINAL such line is authoritative: [0] (ANC_SUCCESS) is the only PASS.
ANC_RETURN_CODE_RE = re.compile(r"return code\s+(\S+)\s*\[(-?\d+)\]")

# The "Items: N Total | ... PASSED, ... FAILED, ..." summary line in the ANC
# run summary; surfaced verbatim so the CVS result shows the pass/fail counts.
ANC_ITEMS_SUMMARY_RE = re.compile(r"^\s*Items:\s*\d+\s*Total\b.*$", re.MULTILINE)

# ANC reports an unknown group/item as a FATAL line naming the SELECTION KIND:
#   "FATAL: Group 'foo' not found"   (a -g run)
#   "FATAL: Item 'foo' not found"    (a -i run)
# and exits ANC_PROG_NOT_FOUND [13]. The not-available verdict is keyed off the
# kind-scoped FATAL line (see anc_not_found_re) rather than that return code,
# because ANC ALSO exits ANC_PROG_NOT_FOUND when a leaf item inside an
# otherwise-present group is missing -- keying off the code would mislabel that
# genuine group failure as "not available". The FATAL line is written to
# console.log, which is always collected, so the scoped matcher is reliable even
# when print_all_to_console is off.


def anc_not_found_re(unit):
    '''
    Compiled "FATAL: <Kind> '<name>' not found" matcher scoped to ``unit``.

    ``unit`` is "group" or "item"; the returned regex matches only that kind's
    FATAL line (``Group`` / ``Item``), so a group run is not misclassified as
    "not available" by an item's not-found line and vice versa.
    '''
    kind = "Group" if unit == "group" else "Item"
    return re.compile(rf"FATAL:\s*{kind}\s+'([^']*)'\s+not found", re.IGNORECASE)


# console.log is the only artifact we must have (holds the verdict). Everything
# else is pulled best-effort as part of the whole-directory copy.
CONSOLE_LOG = "console.log"

# errors.json sits at the root of each node's ANC log directory (always written,
# empty/no-error content on a clean run). It is copied out next to the HTML
# report and linked per node ("errors_occured" on failure, "no error" on pass).
ERRORS_JSON = "errors.json"

# --- Config-driven console + log-path behaviour --------------------------
# When config anc.print_all_to_console is falsey, the (potentially huge) ANC
# group-run output is suppressed from the console; install/ldconfig/version
# diagnostics always print. Default: print everything.
PRINT_ALL_TO_CONSOLE_KEY = "print_all_to_console"

# The collected ANC log tree lands under this run's run_dir (resolved by
# RunLayout, the same directory pytest writes its --html/--log-file into). The
# fixed layout appended under run_dir is owned by the code: CVS lays down the
# "anc_logs/<node>/<test_name>/<timestamp>" structure so every run gets an
# identical, predictable tree users cannot accidentally break.
#
# Tokens filled in at resolve time:
#   "<node>"      -> the per-node "<ip>_<hostname>" label ("<node>" first so a
#                    multi-node run groups every test/timestamp under each node).
#   "<test_name>" -> the suite's test name (e.g. test_cpu).
#   "<timestamp>" -> a per-run stamp so repeated runs never overwrite each other.
ANC_LOG_SUBPATH = "anc_logs/<node>/<test_name>/<timestamp>"

# config anc.ADD_ANC_LOGS_TO_HTML_REPORTS controls whether the collected ANC
# log tree is bundled into the pytest-html report zip. When True, always attach.
# When False (default), attach ONLY when the test failed (so passing runs stay
# lean but failures always carry their evidence).
ADD_ANC_LOGS_TO_HTML_KEY = "ADD_ANC_LOGS_TO_HTML_REPORTS"
ANC_HTML_EXTRAS_ATTR = "_anc_html_extras"


_node_label_from_file = amdtools_lib.node_label_from_file


_as_bool = amdtools_lib.as_bool


new_run_timestamp = amdtools_lib.new_run_timestamp


def resolve_anc_log_folder(test_name, timestamp, node=None):
    '''Bind ANC's ``anc_logs`` sub-path to amdtools_lib.resolve_run_log_folder.'''
    return amdtools_lib.resolve_run_log_folder(ANC_LOG_SUBPATH, test_name, timestamp, node)


# ANC group runs use an INACTIVITY timeout, not a total wall-clock cap: the run
# is aborted only after this many seconds with NO new ANC output. A group that
# keeps printing progress runs as long as it needs (long groups like cpu_mfg_l10 can
# legitimately exceed any fixed total budget). The old total-budget key
# (test_timeout) capped healthy, actively-running groups and is no longer used.
# Override via config["anc"]["inactivity_timeout"].
DEFAULT_ANC_INACTIVITY_TIMEOUT = 900
INACTIVITY_TIMEOUT_KEY = "inactivity_timeout"

# --- Package-install timeout + download progress -------------------------
# The install exec's timeout is parallel-ssh's read_timeout: an INACTIVITY
# (per-read) timeout, not a total wall-clock budget. It fires only when the SSH
# channel produces no output for this many seconds. ANC release archives are
# large (the 1.4.x content deb is ~550 MB) and download speed is unpredictable,
# so the download is the slowest, most variable step. Two things keep it from
# tripping this timeout spuriously:
#   1. The download runs with a periodic progress heartbeat (see
#      _download_with_progress_snippet) so the channel is never silent while
#      bytes are flowing, no matter how slow the link is. A genuine stall is
#      caught by wget's own --timeout/--tries (NOT by this exec's inactivity
#      timeout, which the heartbeat deliberately keeps from firing): a hung
#      read aborts wget non-zero and fails the install.
#   2. This default is generous (30 min) so the silent phases that follow
#      (dpkg/dnf install, tar extract of the large content payload) also fit.
# Override via config["anc"]["install_timeout"]. This is SCOPED TO INSTALL ONLY;
# the ANC group-run inactivity timeout (inactivity_timeout) is unaffected.
DEFAULT_ANC_INSTALL_TIMEOUT = 1800
INSTALL_TIMEOUT_KEY = "install_timeout"

# How often (seconds) the download heartbeat prints partial-file size. Must be
# comfortably smaller than DEFAULT_ANC_INSTALL_TIMEOUT so the heartbeat keeps
# the channel active well within the inactivity window.
ANC_DOWNLOAD_PROGRESS_INTERVAL = amdtools_lib.DOWNLOAD_PROGRESS_INTERVAL


def _install_timeout(anc_cfg):
    '''Return the install exec inactivity timeout (config-overridable).'''
    return anc_cfg.get(INSTALL_TIMEOUT_KEY, DEFAULT_ANC_INSTALL_TIMEOUT)


def _download_with_progress_snippet(url, dest, interval=ANC_DOWNLOAD_PROGRESS_INTERVAL):
    '''Bind the tool label ``ANC`` to amdtools_lib.download_with_progress_snippet.'''
    return amdtools_lib.download_with_progress_snippet(url, dest, "ANC", interval)


# --- ROCm shared-library resolution --------------------------------------
# ANC tools (e.g. computerocker) link against ROCm libs. On some nodes the .so
# files are present under these dirs but not in the dynamic-linker cache, so
# tools fail with "librocblas.so.5: cannot open shared object file". The
# ldconfig pre-task registers whichever of these dirs exist and refreshes the
# cache (the conf file is truncated once, then each existing dir is appended).
ROCM_LIB_DIRS = ["/opt/rocm/lib", "/opt/rocm/lib64"]

# Library used to decide whether the ROCm dirs still need to be registered.
LDCONFIG_TARGET_LIB = "librocblas"


# =========================================================================
# Package installation
# =========================================================================
# Characters that make a config value unsafe to interpolate into the remote
# shell strings the installers build. A single quote breaks single-quoted
# interpolations; a double quote, backtick, ``$`` or backslash can be expanded
# or command-substituted inside a DOUBLE-quoted interpolation (e.g. the
# ``"<prefix>/$name"`` rm target); a newline splits the command. Config is
# trusted, so rather than shell-escape everywhere we reject these at the
# boundary and fail fast with a clear message.
SHELL_UNSAFE_CHARS = amdtools_lib.SHELL_UNSAFE_CHARS


def _assert_shell_safe(anc_cfg, keys):
    '''Bind the tool label ``ANC`` to amdtools_lib.assert_shell_safe (see there for the unsafe-character rationale).'''
    return amdtools_lib.assert_shell_safe(anc_cfg, keys, "ANC")


def validate_cluster_username(cluster_dict):
    '''Bind the tool label ``ANC`` to amdtools_lib.validate_cluster_username.'''
    return amdtools_lib.validate_cluster_username(cluster_dict, "ANC")


# Colon-separated SEARCH PATHS: replacing one of these across the sudo boundary
# discards the value root would otherwise have used. PATH is the damaging case --
# sudoers ``secure_path`` is what puts /sbin and /bin on root's PATH, and ANC
# shells out to root-only helpers (dmidecode, lspci, ipmitool, ethtool) that live
# there -- so a cluster file setting PATH (the very example in build_env_prefix's
# docstring) would otherwise break groups that worked before. These keep root's
# value first and append only what the cluster file adds; every other name is a
# single value where replacement is the only sensible meaning.
# Deliberately only the three that affect how ANC and the tools it spawns
# resolve things. MANPATH is excluded because a leading/trailing colon there is
# MEANINGFUL (splice in the system default manpath), so normalising it would
# change its semantics; the rest (PKG_CONFIG_PATH, LIBRARY_PATH, CPATH) are
# build-time paths ANC never consults, and each would cost a sudo round-trip.
_SUDO_MERGE_PATH_VARS = frozenset({"PATH", "LD_LIBRARY_PATH", "PYTHONPATH"})

# Only root's PATH is guaranteed non-empty (sudoers secure_path sets it), so an
# empty capture there is a real signal. Root legitimately has no
# LD_LIBRARY_PATH (sudo strips LD_* unconditionally) or PYTHONPATH, so checking
# those would warn on every run of a healthy cluster.
_SUDO_CAPTURE_CHECKED_VARS = frozenset({"PATH"})

# Shell variables the root-side value of a merged search path is captured into,
# and (for a checked one) the whole ``NAME=value`` argument built from it -- held
# separately so it can expand to NOTHING when the capture failed.
_SUDO_CAPTURE_PREFIX = "__cvs_sudo_"
_SUDO_ARG_PREFIX = "__cvs_arg_"

# Emitted on the node when a root-side capture came back empty. Root's PATH is
# never legitimately empty, so this means sudo refused ``printenv`` (a sudoers
# policy that permits anc.py but not env/printenv). The name is then not
# forwarded at all -- root keeps its own value and only the configured entries
# are dropped -- which is invisible from the outside, so it is surfaced as a
# warning by _warn_on_sudo_capture_failure rather than left to be inferred.
SUDO_ENV_CAPTURE_FAILED = "CVS_SUDO_ENV_CAPTURE_FAILED"


def _resolved_env_vars(orch, cluster_dict):
    '''
    Return the env_vars the orchestrator actually exports on the nodes.

    OrchestratorConfig.from_configs merges the testsuite config and any
    overrides OVER the cluster file, and dict.update REPLACES rather than
    deep-merges, so a test config can substitute env_vars entirely. That merged
    value is what reaches the parallel handle and becomes the export prefix, so
    reading the raw cluster-file mapping here would diverge from it three ways:
    a test-config-only name would never be forwarded, a name the test config
    replaced would be forwarded although no export ran for it -- where "$NAME"
    expands to nothing and ``env NAME=`` sets the EMPTY STRING, which is not the
    same as unset -- and a search path would contribute the superseded entries.

    Falls back to the cluster file when the handle exposes no config: direct
    callers, and the orchestrator fakes in the unit tests.
    '''
    config = getattr(orch, "config", None)
    if config is not None and hasattr(config, "get"):
        return config.get("env_vars")
    return (cluster_dict or {}).get("env_vars")


def _env_vars_problem(env_vars):
    '''
    Return a problem string if ``env_vars`` cannot be forwarded into ANC, else None.

    Takes the RESOLVED mapping (see _resolved_env_vars), not the cluster dict,
    so it judges exactly what the orchestrator exports.

    Composes env_lib's per-entry check, which is the same rule build_env_prefix
    applies, so ANC never rejects a cluster file the rest of CVS would run. The
    POLICY differs though, and deliberately: build_env_prefix skips a bad entry
    with a warning because it runs while the orchestrator is being constructed,
    whereas ANC interpolates these into a sudo'd command and has a test-failure
    channel to report on, so it fails the test instead of proceeding without it.
    '''
    if env_vars is None:
        return None
    if not isinstance(env_vars, dict):
        return f"cluster file env_vars must be a mapping of name to value, got {type(env_vars).__name__}"
    for key, value in env_vars.items():
        problem = env_lib.env_var_problem(key, value)
        if problem:
            return f"cluster file {problem}"
    return None


def _cluster_path_addition(name, value):
    '''
    Return just the search-path entries the cluster file ADDS, as a ``:``-joined
    string, or "" when it adds none.

    Recognises the same two self-referential forms build_env_prefix supports
    (``<entries>:$NAME`` and ``$NAME:<entries>``) and keeps ONLY the entries,
    never the expanded ``$NAME``.

    It does NOT mirror build_env_prefix for anything else. A ``$NAME`` component
    anywhere other than those two positions (``/a:$NAME:/b``) is an unsupported
    form that build_env_prefix passes through as a LITERAL, so the host shell
    would get a path entry spelled ``$NAME``; here it is dropped instead, along
    with empty components, because a literal ``$NAME`` entry resolves to nothing
    and an empty one means "the current directory" -- neither belongs on a root
    process's search path.
    '''
    marker = f"${name}"
    text = str(value)
    if text.endswith(":" + marker):
        text = text[: -(len(marker) + 1)]
    elif text.startswith(marker + ":"):
        text = text[len(marker) + 1 :]
    return ":".join(part for part in text.split(":") if part and part != marker)


def _merge_path_assignment(name, value):
    '''
    Build the capture lines and the ``env`` argument for one merged search path.

    Separate from _sudo_env_forward because this is where the shell text gets
    dense -- a Python f-string emitting shell parameter expansion -- and reading
    it next to the plain forward-by-name case made neither clear.

    Returns:
      tuple[list[str], str]: the prelude lines that read root's own value, and
      the single ``env`` argument built from it. Both are empty when the entry
      adds nothing of its own (``"PATH": "$PATH"``), so the caller emits nothing.
    '''
    addition = _cluster_path_addition(name, value)
    if not addition:
        return [], ""

    captured = f"{_SUDO_CAPTURE_PREFIX}{name}"
    # "|| true" so a sudo/printenv refusal degrades to an empty capture rather
    # than leaving a stray non-zero status mid-command.
    capture = [f"{captured}=$(sudo -n printenv {name} 2>/dev/null || true)"]
    quoted = shlex.quote(addition)

    if name not in _SUDO_CAPTURE_CHECKED_VARS:
        # Root legitimately has no LD_LIBRARY_PATH (sudo strips LD_*) or
        # PYTHONPATH, so an empty capture here is normal and the configured
        # entries simply become the whole value.
        return capture, f'{name}="${{{captured}}}${{{captured}:+:}}"{quoted}'

    # Root ALWAYS has this one (sudoers secure_path), so an empty capture means
    # the read was refused, not that root had nothing. Assigning anyway would
    # hand root a PATH of just these few entries -- strictly worse than the
    # replace this exists to prevent, and severe enough that even /bin/sh stops
    # resolving. Emit no assignment at all instead, so root keeps secure_path
    # and only the configured addition is lost (with a warning).
    token = f"{_SUDO_ARG_PREFIX}{name}"
    capture.append(
        f'if [ -n "${captured}" ]; then {token}="{name}=${{{captured}}}:"{quoted}; '
        f'else {token}=""; echo "{SUDO_ENV_CAPTURE_FAILED}={name}"; fi'
    )
    # Renders as ${__cvs_arg_PATH:+"$__cvs_arg_PATH"}: the whole argument
    # disappears when the capture failed, rather than expanding to an empty one,
    # which `env` would read as setting PATH to "".
    return capture, f'${{{token}:+"${token}"}}'


def _sudo_env_forward(env_vars):
    '''
    Build the shell fragments that carry cluster env_vars through ``sudo`` into ANC.

    The orchestrator already prepends cluster ``env_vars`` to every remote
    command as ``export`` statements, but ANC runs under ``sudo``, whose
    ``env_reset`` drops anything not in the sudoers ``env_keep`` list -- so those
    exports never reach ANC (and ANC resolves ROCM_PATH, among others, from its
    own environment). Forwarding by NAME rather than value is deliberate: the
    export prefix has already run in this shell, so ``"$NAME"`` expands to the
    final value and the ``<prefix>:$VAR`` / ``$VAR:<suffix>`` forms that
    build_env_prefix supports resolve correctly without being re-parsed here.

    Search paths in _SUDO_MERGE_PATH_VARS get different treatment, for two
    reasons that both come down to not handing root the login user's search
    path. Root's own value is captured (``sudo -n printenv NAME``) and kept
    FIRST, so sudoers ``secure_path`` keeps precedence and the root-only helpers
    ANC shells out to stay reachable -- a plain replace loses /sbin and /bin. And
    only the entries the CLUSTER FILE adds are appended, taken from the
    configured string in Python rather than from ``"$NAME"`` in the shell:
    the supported ``<entries>:$NAME`` form expands to the user's ENTIRE PATH, so
    forwarding it would put every user-writable directory on it (``~/.local/bin``
    and friends) onto a root process's search path. Appending only the configured
    entries also means no ``$NAME`` expansion, hence no empty element -- which
    would otherwise mean "the current directory" on root's search path.

    Note this makes the cluster value root-APPENDED even when it was written in
    the prepend form (``<entries>:$PATH``): under sudo an entry that outranks
    ``secure_path`` is precisely what must not happen, so the form's ordering is
    deliberately not honoured here. The ANC docs say so.

    A name whose configured value is blank, or which adds no entries of its own
    (``"PATH": "$PATH"``), is skipped rather than forwarded: ``env NAME=`` sets
    it to the empty string, which is not the same as unset, and unset is what
    sudo's env_reset produced before this forwarding existed.

    ``sudo env`` is used rather than ``sudo NAME=value``: the latter needs the
    sudoers SETENV tag (implied by a bare ``ALL`` command spec, but absent under
    a stricter policy), while ``env`` is just a program sudo runs as root. Note
    this makes ``env`` itself part of the sudo'd command, so a sudoers policy
    that permits only ``anc.py`` denies the run once env_vars is set.

    Returns:
      tuple[str, str]: ``(prelude, env_segment)``.
        ``prelude`` captures root's own value for each merged search path and
        ends in ``'; '`` (empty when no merged name is forwarded, so the command
        shape is unchanged for the common case).
        ``env_segment`` is ``'env A="$A" ... '`` with a trailing space, ready to
        follow ``sudo``; empty when env_vars is absent, empty, not a mapping, or
        nothing is left to forward.
      A non-mapping is passed over rather than rejected here because the key
      belongs to the orchestrator: build_env_prefix likewise yields no exports
      for a falsy one, and for a truthy non-mapping it raises while building the
      command prefix, long before this runs. Rejecting it here would fail runs
      the rest of CVS accepts, and duplicate an error that already has an owner.

    Raises:
      ValueError: a key is not a legal environment-variable name, as judged by
        env_lib (the same check build_env_prefix enforces, so ANC never rejects
        a cluster file the rest of CVS would run). install_anc and
        run_anc_selection both report it through fail_test.
    '''
    if not isinstance(env_vars, dict) or not env_vars:
        return "", ""

    problem = _env_vars_problem(env_vars)
    if problem:
        raise ValueError(problem)

    prelude_parts = []
    assignments = []
    for name, value in env_vars.items():
        # _env_vars_problem has already rejected every non-string value, None
        # included, so only a blank one is left to skip here.
        if not value.strip():
            continue

        if name in _SUDO_MERGE_PATH_VARS:
            capture, assignment = _merge_path_assignment(name, value)
            if assignment:
                prelude_parts.extend(capture)
                assignments.append(assignment)
        else:
            assignments.append(f'{name}="${name}"')

    if not assignments:
        return "", ""

    prelude = "; ".join(prelude_parts) + "; " if prelude_parts else ""
    return prelude, "env " + " ".join(assignments) + " "


def _sudo_env_usable(orch, cluster_dict):
    '''
    True when ``sudo env`` and ``sudo printenv`` are permitted on every node.

    Forwarding changes the command from ``sudo ./anc.py`` to
    ``sudo env ... ./anc.py``, and reads root's search path with
    ``sudo printenv``. A sudoers policy that whitelists only anc.py therefore
    DENIES a run that worked before env_vars was set -- a regression introduced
    by a feature the cluster file opted into, on a site that changed nothing.

    Probe once instead, and let the caller fall back to the unforwarded command:
    ANC then resolves ROCm the way it did before this existed, which is no worse
    than the previous behaviour, and the warning says why. Judged across all
    nodes so every node runs the same command.
    '''
    probe = "sudo -n env true >/dev/null 2>&1 && sudo -n printenv PATH >/dev/null 2>&1 && echo SUDO_ENV_OK || true"
    try:
        out_dict = orch.exec(probe, timeout=60)
    except Exception as exc:
        log.warning("Could not probe sudo env support (%s); forwarding cluster env_vars anyway", exc)
        return True

    denied = [host for host in _expected_nodes(cluster_dict) if "SUDO_ENV_OK" not in (out_dict.get(host) or "")]
    if denied:
        log.warning(
            "Not forwarding cluster env_vars into ANC: sudo does not permit 'env'/'printenv' on %s. "
            "ANC runs as before and resolves ROCm itself; permit those commands in sudoers to use env_vars.",
            ", ".join(denied),
        )
        return False
    return True


def _warn_on_sudo_capture_failure(out_dict):
    '''
    Log a warning for every node whose root-side PATH capture came back empty.

    Only names in _SUDO_CAPTURE_CHECKED_VARS emit the marker, and that is just
    PATH: sudoers ``secure_path`` guarantees root has one, so an empty capture
    there means sudo refused ``printenv`` (typically a policy permitting anc.py
    but not env/printenv). Root legitimately has no LD_LIBRARY_PATH (sudo strips
    LD_* unconditionally) or PYTHONPATH, so checking those would warn on every
    run of a healthy cluster.

    What the warning must say is what _sudo_env_forward then DOES: with nothing
    to merge into, it forwards no assignment for that name, so root keeps the
    value it already had and only the cluster file's own entries are dropped.
    Reporting a lost secure_path instead would send the user to debug a missing
    system path that is still there.
    '''
    for host, output in (out_dict or {}).items():
        for line in (output or "").splitlines():
            marker, _, name = line.strip().partition("=")
            if marker == SUDO_ENV_CAPTURE_FAILED and name:
                log.warning(
                    "Node %s: could not read root's %s (sudo refused printenv?); "
                    "the entries cluster env_vars adds to it are NOT forwarded to ANC, "
                    "which runs with root's own %s. Permit printenv in sudoers to use them.",
                    host,
                    name,
                    name,
                )


_remote_user_tmp = amdtools_lib.remote_user_tmp


def _sed_replacement_safe(value):
    '''
    Escape a string for safe use as the REPLACEMENT half of ``sed 's#...#REPL#g'``.

    ``#`` is our sed delimiter and ``&`` means "the whole match" in a sed
    replacement, so an unescaped one in the install prefix would break the
    expression or silently corrupt the rewritten exe_path. Backslash is escaped
    first so we do not double-escape the escapes we add. (Shell-unsafe
    characters are rejected earlier by _assert_shell_safe; this guards the
    sed-specific metacharacters that are legal in a filesystem path.)
    '''
    return value.replace("\\", "\\\\").replace("&", "\\&").replace("#", "\\#")


def _expected_nodes(cluster_dict):
    '''Return the full list of expected hosts from the cluster file.'''
    return list(cluster_dict.get("node_dict", {}).keys())


def _fail_unreachable_nodes(cluster_dict, out_dict, action):
    '''Bind the tool label ``ANC`` and the cluster file's expected hosts to amdtools_lib.fail_unreachable_nodes.'''
    return amdtools_lib.fail_unreachable_nodes(_expected_nodes(cluster_dict), out_dict, action, "ANC")


# ANC changed its release packaging in the 1.5.0 series:
#   - LEGACY (<= 1.4.x): every flavour ships as an OUTER ``.tar.gz`` whose name
#     carries a ``-deb-`` / ``-rpm-`` / ``-tar-`` token, e.g.
#     ``<packagename>-<version>-deb-linux-x64.tar.gz``. Inside are the real
#     deb/rpm packages (deb/rpm flavours) or two inner tarballs (tar flavour).
#   - DIRECT (1.5.0+): the URL points straight at the artifact -- a ``.deb``, a
#     ``.rpm``, or a ``.tar.gz`` that IS the tree (no inner archives) -- with NO
#     ``-<flavour>-`` token, e.g. ``<packagename>-<version>_amd64.deb`` /
#     ``<packagename>-<version>-x86_64.tar.gz``.
# The two are told apart by the presence of the legacy ``-<flavour>-`` token
# (see detect_package_flavour); a legacy tar's name also ends in ``.tar.gz``, so
# the token MUST be checked before the extension.
PackageFlavour = amdtools_lib.PackageFlavour

# The ANC version grammar, defined once and reused by every extractor so the
# "what counts as a version" rule cannot drift between them.
#   _VERSION_BODY: a dotted-numeric base (>=2 components, so a lone integer is
#     not a version) with an OPTIONAL lowercase ``-rc.<n>`` suffix. Lowercase is
#     deliberate -- an IGNORECASE match would accept ``1.7.0-RC.2`` that the
#     case-sensitive extractors then read as plain ``1.7.0``, letting a lower RC
#     silently satisfy the guard.
#   _VERSION_END: a boundary that forbids the match from stopping in the middle
#     of a longer token. Without it an ATTACHED malformed rc silently truncates
#     (``1.7.0-rc.bad`` -> ``1.7.0``; ``1.7.0-rc.1foo`` -> ``1.7.0-rc.1``;
#     ``1.7.0rc1`` -> ``1.7.0``). It rejects a trailing ``.<digit>`` (mid-base),
#     any alnum (mid-token junk), and a trailing ``-rc`` in ANY case (``-RC`` /
#     ``-Rc`` too, so an uppercase rc suffix is rejected rather than truncated to
#     its base). A package revision like the ``-1`` in
#     ``...-1.7.0-rc.1-1.x86_64.rpm`` is still fine: ``-1`` begins with ``-``
#     then a digit, which the boundary allows.
VERSION_BODY = amdtools_lib.VERSION_BODY
VERSION_END = amdtools_lib.VERSION_END
_VERSION_BODY = VERSION_BODY
_VERSION_BODY_GROUPED = amdtools_lib.VERSION_BODY_GROUPED
_VERSION_END = VERSION_END
_URL_VERSION_RE = amdtools_lib._URL_VERSION_RE
_URL_VERSION_CANDIDATE_RE = amdtools_lib._URL_VERSION_CANDIDATE_RE
_VERSION_RE = amdtools_lib._VERSION_RE


is_strict_anc_version = amdtools_lib.is_strict_version


parse_anc_version = amdtools_lib.parse_version


compare_anc_versions = amdtools_lib.compare_versions


anc_version_satisfies = amdtools_lib.version_satisfies


def detect_package_flavour(anc_release_url):
    '''Bind the tool label ``ANC`` to amdtools_lib.detect_package_flavour; see there for the release-naming rules.'''
    return amdtools_lib.detect_package_flavour(anc_release_url, "ANC")


def detect_package_type(anc_release_url):
    '''
    Infer just the ANC package flavour (deb/rpm/tar) from the release name.

    Thin wrapper over detect_package_flavour for callers that only need the
    flavour (path resolution, pkg-type dispatch) and not the generation.

    Raises:
      ValueError: if the flavour cannot be determined.
    '''
    return detect_package_flavour(anc_release_url).pkg_type


parse_version_from_url = amdtools_lib.parse_version_from_url


def _configured_anc_version(anc_cfg):
    '''
    Return the configured ``anc.anc_version``, or None when it is unset.

    "Unset" is ONLY None or a blank/whitespace string -- a present but falsy
    value such as ``0`` / ``False`` / ``"0"`` is returned as-is (set), so it
    reaches the strict-token check rather than silently disabling version
    comparison.
    '''
    version = anc_cfg.get("anc_version")
    if version is None or (isinstance(version, str) and not version.strip()):
        return None
    return version


def _url_too_old(anc_cfg, anc_version):
    '''
    Decide whether ``anc.anc_release_url`` is too old to satisfy ``anc_version``.

    Returns (too_old, url_version): ``too_old`` is True ONLY when the URL carries
    a parseable version strictly LESS than ``anc_version`` (under
    compare_anc_versions, where a release candidate equals its base). When the
    URL has no parseable version, (False, None) is returned -- no opinion, let the
    install proceed. ``anc_version`` must already be a strict valid token.
    '''
    url_version = parse_version_from_url(anc_cfg.get("anc_release_url"))
    if not url_version:
        return False, None
    return compare_anc_versions(url_version, str(anc_version).strip()) < 0, url_version


# Install paths for one run: the prefix ANC is extracted under, plus the derived
# anc/ dir and anc.py entrypoint. For deb/rpm these are always the fixed default
# layout; for tar they honour a relocated config anc.ANC_INSTALL_PATH.
AncPaths = namedtuple("AncPaths", ["prefix", "anc_dir", "anc_bin"])


def resolve_anc_install_prefix(config_dict, pkg_type):
    '''
    Resolve the install PREFIX ANC is laid down under for this run.

    Only tar installs are relocatable: when pkg_type == "tar" and config
    anc.ANC_INSTALL_PATH is set to a non-blank value, that value (leading "~"
    expanded; "{home}"/other tokens are already substituted by the config
    placeholder pass in the ANC conftest) is the prefix. A blank/absent value,
    or ANY deb/rpm install, resolves to the fixed ANC_TOOLS_PREFIX because those
    packages carry predefined absolute locations baked into their archive.

    The returned prefix is normalised to an absolute path with no trailing slash
    so it composes cleanly into "<prefix>/anc/anc.py".

    The user-supplied value is validated here (the single chokepoint every
    consumer -- install, group run, version check -- reaches): shell-unsafe
    characters are rejected (expanduser/abspath normalise but do NOT sanitise),
    and a resolved prefix of "/" is rejected because the installer's cleanup
    loop would then ``rm -rf`` top-level system directories. Raises ValueError
    on either.
    '''
    prefix = ANC_TOOLS_PREFIX
    if pkg_type == "tar":
        raw = config_dict.get("anc", {}).get(ANC_INSTALL_PATH_KEY)
        if raw and str(raw).strip():
            _assert_shell_safe(config_dict.get("anc", {}), (ANC_INSTALL_PATH_KEY,))
            prefix = os.path.expanduser(str(raw).strip())
    resolved = os.path.abspath(prefix)
    # abspath preserves a leading "//" (POSIX-special), so an exact "== '/'"
    # check misses "//" / "//x/.." which are ALSO filesystem root. Test the
    # slash-stripped form so every all-slash resolution (/, //, ///) is rejected;
    # otherwise the installer's cleanup loop would rm -rf top-level system dirs.
    if not resolved.strip("/"):
        raise ValueError(
            f"config anc.{ANC_INSTALL_PATH_KEY} resolves to filesystem root ({resolved!r}), which is not a "
            f"valid ANC install prefix (the installer would rm -rf top-level system directories)"
        )
    return resolved


def resolve_anc_paths(config_dict, pkg_type):
    '''
    Build the AncPaths (prefix, anc_dir, anc_bin) for this install flavour.

    anc_dir is "<prefix>/anc" and anc_bin is "<prefix>/anc/anc.py", mirroring the
    layout the release archives lay down under any prefix.
    '''
    prefix = resolve_anc_install_prefix(config_dict, pkg_type)
    anc_dir = f"{prefix}/anc"
    return AncPaths(prefix=prefix, anc_dir=anc_dir, anc_bin=f"{anc_dir}/anc.py")


def resolve_anc_paths_from_config(config_dict):
    '''
    Resolve AncPaths from config alone, detecting the package flavour from
    anc.anc_release_url. Used by run-time consumers (version probe, group run,
    ldconfig-independent path lookups) that need the live install location
    without re-passing pkg_type.

    When the URL yields a concrete flavour, that flavour decides the prefix
    (deb/rpm -> default; tar -> honour anc.ANC_INSTALL_PATH). When the URL is
    blank or its flavour cannot be determined, a configured ANC_INSTALL_PATH is
    treated as a tar relocation so the probe and group-run paths hit where ANC
    actually lives; absent that, the default prefix is used. (A deb/rpm URL still
    yields a concrete pkg_type above, so ANC_INSTALL_PATH stays ignored there.)
    '''
    # Coerce to string up front and use that coerced value everywhere below: a
    # non-string config value (e.g. JSON anc_release_url: 123) must not reach
    # detect_package_type, whose rsplit() would raise AttributeError and abort
    # readiness even when ANC is installed and no URL is needed. Its real
    # validation happens on the install path; here it only picks the pkg flavour.
    url = str(config_dict.get("anc", {}).get("anc_release_url") or "").strip()
    try:
        pkg_type = detect_package_type(url) if url else ""
    except ValueError:
        pkg_type = ""
    if not pkg_type:
        raw = config_dict.get("anc", {}).get(ANC_INSTALL_PATH_KEY)
        if raw and str(raw).strip():
            pkg_type = "tar"
    return resolve_anc_paths(config_dict, pkg_type)


# The release-content plugin line in ``anc.py --content-list`` output (DIRECT
# 1.5.0+ packaging only), e.g.
#   "  anc-release-<product>    <version>   <product> Release"
# The plugin name starts with ``anc-release-`` and its MIDDLE column is the
# release version, which tracks the archive version. Legacy (<=1.4.x)
# --content-list has no version column and no anc-release-* plugin at all, so
# this pattern deliberately never matches there (legacy uses --version instead).
ANC_RELEASE_PLUGIN_RE = re.compile(
    r"^\s*anc-release-\S+\s+(" + _VERSION_BODY + r")" + _VERSION_END,
    re.MULTILINE,
)


def parse_release_version_from_content_list(output):
    '''
    Extract the release version from ``anc.py --content-list`` output (DIRECT
    1.5.0+ packaging), or None.

    The 1.5.0+ content list is a three-column "Name Version Description" table
    with a dedicated ``anc-release-<product>`` plugin whose MIDDLE column is the
    release version (it tracks the installed archive version). This reads that
    version because ``anc.py --version`` is unreliable on 1.5.0+ (reports the
    tool version, not the release). Returns None when no ``anc-release-*`` line
    is present (e.g. legacy <=1.4.x output, which has neither the column nor the
    plugin).
    '''
    match = ANC_RELEASE_PLUGIN_RE.search(output or "")
    return match.group(1) if match else None


def node_release_versions(orch, anc_bin=ANC_BIN):
    '''
    Query ``<anc_bin> --content-list`` on every node and return the parsed
    release version per host (DIRECT 1.5.0+ packaging).

    Returns:
      dict[str, str | None]: host -> release version parsed from the
      ``anc-release-*`` plugin line, or None when ANC is absent, the node is
      unreachable to the parse, or the output carries no such line.
    '''
    out_dict = orch.exec(f"'{anc_bin}' --content-list 2>&1 || true", timeout=120)
    print_test_output(log, out_dict)
    return {host: parse_release_version_from_content_list(output) for host, output in out_dict.items()}


def _parse_version_from_version_output(output):
    '''
    Extract the ANC release version (with any ``-rc.<n>``) from ``--version``
    output, or None. ANC's ``--version`` prints the release on a labelled line
    ``Release Version: <version>`` (see anclib ``_display_versions``); the
    version is read ONLY from that record.

    Anchoring to the label is deliberate: a bare "first dotted number" scan over
    combined stdout/stderr would mis-read an unrelated number -- e.g. a warning
    printed before the version, or the ``1.6.0`` inside a relocatable path in a
    shell ``/opt/anc-1.6.0/anc/anc.py: No such file`` error when ANC is absent --
    and let the precheck/verify pass on a value that is not the installed
    release. No ``Release Version:`` line -> None (absent / command failure).

    The LABEL is matched case-insensitively (ANC prints it as ``Release
    Version:`` / ``ANC Release Version:``, and CVS already treats ANC's labels as
    case-varying -- see LOG_DIRECTORY_RE), but the version TOKEN stays
    case-sensitive so an uppercase ``-RC.n`` is not silently read as its base.
    '''
    match = re.search(
        r"(?i:Release\s+Version:)\s*(" + _VERSION_BODY + r")" + _VERSION_END,
        output or "",
    )
    return match.group(1) if match else None


def node_installed_versions(orch, anc_bin=ANC_BIN):
    '''
    Return the installed ANC release version per host, detecting the packaging
    GENERATION from what each node actually reports -- never from the requested
    URL (a node may already run a different generation than this run installs).

    Per host:
      - DIRECT (1.5.0+): ``<anc_bin> --content-list`` carries an
        ``anc-release-*`` plugin line whose version column is the release
        version. When that line is present it is authoritative (direct
        ``--version`` reports the tool version, not the release, so it must not
        be used here).
      - LEGACY (<=1.4.x): ``--content-list`` has no ``anc-release-*`` line, so
        the node falls back to ``<anc_bin> --version`` (whose version IS the
        release version on legacy). This fallback also covers the absent case,
        where both probes yield None.

    Returns:
      dict[str, str | None]: host -> installed release version, or None when ANC
      is absent / unreachable / reports no parseable version.
    '''
    direct = node_release_versions(orch, anc_bin=anc_bin)
    legacy_hosts = [host for host, version in direct.items() if version is None]
    if not legacy_hosts:
        return direct

    # Only the hosts with no anc-release-* line need the legacy --version probe.
    out_dict = orch.exec(f"'{anc_bin}' --version 2>&1 || true", timeout=60)
    print_test_output(log, out_dict)
    resolved = dict(direct)
    for host in legacy_hosts:
        resolved[host] = _parse_version_from_version_output(out_dict.get(host))
    return resolved


def node_version_matches(orch, expected_version, anc_bin=ANC_BIN):
    '''
    Query ANC on every node and report which nodes SATISFY ``expected_version``.

    A node satisfies the expected version when its installed version is
    ``>= expected_version`` under compare_anc_versions (ANC ordering: a release
    candidate is treated as exactly its base release and the rc number is never
    compared). This lets a newer install satisfy an older request and lets an
    installed ``1.7.0-rc.1`` satisfy a requested ``1.7.0``.

    The installed version is read via node_installed_versions, which detects
    each node's packaging generation from its own output (``--content-list``
    first, legacy ``--version`` only when no ``anc-release-*`` line is present),
    so a node already running a different generation than the requested URL is
    still compared against its true release version.

    ``anc_bin`` is the anc.py entrypoint path; it defaults to the fixed-prefix
    ANC_BIN but callers pass the per-install path (which may be a relocated tar
    prefix) so the check hits the location ANC was actually installed to.

    Returns:
      dict[str, bool]: host -> True when the node's installed version satisfies
      ``expected_version`` (False if ANC is absent or reports a lower version).
    '''
    parsed = node_installed_versions(orch, anc_bin=anc_bin)
    return {
        host: bool(version) and anc_version_satisfies(version, expected_version) for host, version in parsed.items()
    }


def install_anc(orch, cluster_dict, config_dict, strict=False):
    '''
    Drive the ANC install / readiness decision across all expected nodes, and
    report the outcome exactly once via update_test_result.

    All ANC config is validated at the point it is used here, never eagerly: the
    release URL is parsed only when ANC must actually be downloaded, anc_version
    is token-checked only when it is compared, and ANC_INSTALL_PATH is validated
    when the install prefix is resolved. The run proceeds against whatever ANC is
    already installed whenever an install is neither required nor possible.

    ``strict`` selects the install suite's stricter policy (True, from
    ``test_download_install_anc_on_nodes``) vs. the normal group/item policy
    (False, from ``ensure_anc_ready``):

      - Some expected node has NO ANC installed:
          * anc_release_url set    -> install from it on all nodes. In strict
            mode, if anc_version is set and the URL's version is older than it,
            FAIL before installing (the archive cannot satisfy the request).
          * anc_release_url blank   -> FAIL (both modes): nothing to install from.
      - All nodes have ANC installed:
          * anc_version unset       -> proceed with the installed version.
          * anc_version satisfied   -> proceed.
          * some node below it:
              - URL version >= anc_version -> install/upgrade on all nodes.
              - URL too old to satisfy     -> strict FAILs; normal proceeds with
                the installed version.
              - URL blank                  -> strict FAILs; normal proceeds with
                the installed version.
      - Whenever an install is actually attempted and it (download / install /
        post-verify) fails, FAIL in both modes.

    Node coverage: ``orch.exec`` returns only reachable hosts, so an unreachable
    expected node reports no version and is treated as not-installed (the absent
    branch), never a silent pass.
    '''
    globals.error_list = []

    anc_cfg = config_dict["anc"]
    expected = _expected_nodes(cluster_dict)
    # An empty node set must never report success: with no expected hosts the
    # absent/below lists below are both empty and the decision would fall through
    # to a silent pass without checking anything.
    if not expected:
        fail_test("ANC install/readiness check has no expected nodes; cluster node_dict is empty")
        update_test_result()
        return

    # The cluster username is interpolated into remote shell commands later this
    # session (the sudo chown in the log pull, per-user scratch dirs), so reject an
    # unsafe value here -- the single readiness chokepoint every ANC test reaches.
    username_problem = validate_cluster_username(cluster_dict)
    if username_problem:
        fail_test(username_problem)
        update_test_result()
        return

    # Cluster env_vars reach the sudo'd ANC command at group run time, and the
    # orchestrator's own export prefix before that. Check the shape here, at the
    # same chokepoint, so a bad one is a reported CVS failure BEFORE an install
    # runs -- rather than a traceback out of every group test after one already has.
    env_problem = _env_vars_problem(_resolved_env_vars(orch, cluster_dict))
    if env_problem:
        fail_test(env_problem)
        update_test_result()
        return

    # Resolve the on-node anc.py location (validates ANC_INSTALL_PATH shell-safe /
    # non-root at its resolve chokepoint); a bad path fails here rather than deep
    # in the install.
    try:
        paths = resolve_anc_paths_from_config(config_dict)
    except ValueError as exc:
        fail_test(str(exc))
        update_test_result()
        return
    log.info("ANC install location for this run: anc.py -> %s", paths.anc_bin)

    # Read + print the installed version on every expected node up front so the
    # discovered version is visible regardless of the decision taken below.
    installed = node_installed_versions(orch, anc_bin=paths.anc_bin)
    for host in expected:
        version = installed.get(host)
        if version:
            log.info("Node %s: ANC version %s installed at %s", host, version, paths.anc_bin)
        else:
            log.info("Node %s: ANC not installed at %s", host, paths.anc_bin)

    # anc_version is validated ONLY here, where it is compared; an invalid token
    # fails the test with a clear message instead of silently reading as its base.
    anc_version = _configured_anc_version(anc_cfg)
    if anc_version is not None and not is_strict_anc_version(anc_version):
        fail_test(
            f"config anc.anc_version ({anc_version}) is not a valid ANC version; "
            f"expected a dotted release like 1.7.0 or 1.7.0-rc.1"
        )
        update_test_result()
        return

    url = anc_cfg.get("anc_release_url")
    has_url = bool(url and str(url).strip())
    absent = [host for host in expected if not installed.get(host)]

    if absent:
        if not has_url:
            fail_test(f"ANC not installed on {', '.join(absent)} and no anc_release_url provided to install from")
            update_test_result()
            return
        if strict and anc_version is not None:
            too_old, url_version = _url_too_old(anc_cfg, anc_version)
            if too_old:
                fail_test(
                    f"anc.anc_release_url version ({url_version}) is too old to satisfy requested "
                    f"anc_version ({anc_version}); point the URL at a newer archive or lower anc_version"
                )
                update_test_result()
                return
        _run_anc_install(orch, cluster_dict, config_dict, paths, anc_version, expected)
        update_test_result()
        return

    # Every expected node has ANC installed.
    if anc_version is None:
        log.info("ANC installed on all nodes and no anc_version configured; proceeding with the installed version")
        update_test_result()
        return

    below = [host for host in expected if not anc_version_satisfies(installed.get(host) or "", anc_version)]
    if not below:
        log.info("All nodes already satisfy ANC %s (installed >= requested); skipping install", anc_version)
        update_test_result()
        return

    if has_url:
        too_old, url_version = _url_too_old(anc_cfg, anc_version)
        if not too_old:
            log.info("ANC upgrade required on %s (installed < %s); installing from URL", ", ".join(below), anc_version)
            _run_anc_install(orch, cluster_dict, config_dict, paths, anc_version, expected)
            update_test_result()
            return
        if strict:
            fail_test(
                f"installed ANC version on {', '.join(below)} is below requested anc_version ({anc_version}) "
                f"and anc.anc_release_url ({url_version}) is too old to upgrade"
            )
            update_test_result()
            return
        _proceed_with_installed(below, installed, anc_version)
        update_test_result()
        return

    if strict:
        fail_test(
            f"installed ANC version on {', '.join(below)} is below requested anc_version ({anc_version}) "
            f"and no anc_release_url to upgrade"
        )
        update_test_result()
        return
    _proceed_with_installed(below, installed, anc_version)
    update_test_result()


def _proceed_with_installed(below, installed, anc_version):
    '''
    Log that a NON-strict test proceeds with the installed ANC version on nodes
    whose version is below ``anc_version`` when no usable URL exists to upgrade.

    Normal group/item tests must not fail merely because the installed version is
    below the requested one when it cannot be upgraded; they run against whatever
    is present. ``below`` lists those hosts; ``installed`` maps host -> version.
    '''
    for host in below:
        log.warning(
            "Node %s: installed ANC version %s is below requested anc_version %s and there is no usable "
            "anc_release_url to upgrade; proceeding with the installed version",
            host,
            installed.get(host) or "unknown",
            anc_version,
        )


def _run_anc_install(orch, cluster_dict, config_dict, paths, anc_version, expected):
    '''
    Download + install ANC from anc.anc_release_url on all nodes, then (when
    ``anc_version`` is set) post-verify every node now satisfies it.

    The release URL is parsed here (the install point of use): its shell-safety
    is asserted, its flavour / generation detected, and the matching sub-installer
    invoked. The sub-installers record their own failures via fail_test; this
    function and the caller own no duplicate reporting -- the caller issues the
    single update_test_result. ``paths`` is the resolved on-node install location
    the post-verify queries.
    '''
    anc_cfg = config_dict["anc"]
    # The release URL and the relocatable install prefix both reach the remote
    # shell; reject unsafe characters at the boundary (config is trusted). Only
    # runs on the install path, where a URL is actually used.
    _assert_shell_safe(anc_cfg, ("anc_release_url", ANC_INSTALL_PATH_KEY))
    anc_release_url = anc_cfg["anc_release_url"]
    try:
        flavour = detect_package_flavour(anc_release_url)
    except ValueError as exc:
        fail_test(f"cannot install ANC: {exc}")
        return
    pkg_type = flavour.pkg_type
    log.info(
        "ANC package detected from archive: type=%s, layout=%s",
        pkg_type,
        "direct (1.5.0+)" if flavour.is_direct else "legacy (<=1.4.x)",
    )
    log.info("ANC install prefix for this run: %s (anc.py -> %s)", paths.prefix, paths.anc_bin)

    # The sub-installers only record failures via fail_test (they do NOT report
    # the result themselves); the caller is the single owner of
    # update_test_result so the whole install is reported exactly once. Each
    # sub-installer also flags any expected node missing from its output.
    if pkg_type == "deb":
        if flavour.is_direct:
            _install_anc_deb_direct(orch, cluster_dict, config_dict)
        else:
            _install_anc_deb(orch, cluster_dict, config_dict)
    elif pkg_type == "rpm":
        if flavour.is_direct:
            _install_anc_rpm_direct(orch, cluster_dict, config_dict)
        else:
            _install_anc_rpm(orch, cluster_dict, config_dict)
    elif pkg_type == "tar":
        if flavour.is_direct:
            _install_anc_tar_direct(orch, cluster_dict, config_dict)
        else:
            _install_anc_tar(orch, cluster_dict, config_dict)
    else:
        fail_test(f"ANC '{pkg_type}' package installation is not yet supported")
        return

    # Final verification: confirm the target version is now on all expected
    # nodes. Skip it if the install phase already recorded failures (a bad
    # install can't pass version verification, and this keeps the failure
    # detail focused).
    if anc_version is not None and not globals.error_list:
        log.info("ANC final verification: expecting version >= %s", anc_version)
        matches = node_version_matches(orch, anc_version, anc_bin=paths.anc_bin)
        for host in expected:
            if host not in matches:
                fail_test(
                    f"ANC version verification failed on {host}: node produced no output (unreachable / did not run)"
                )
            elif matches[host]:
                log.info("Node %s: ANC version %s confirmed", host, anc_version)
            else:
                fail_test(f"ANC version verification failed on {host}: expected {anc_version} at '{paths.anc_bin}'")


def _install_anc_rpm(orch, cluster_dict, config_dict):
    '''
    Install ANC from .rpm package(s) on remote nodes (fresh install each run).

    Downloads and extracts the release tarball, installs the resulting
    ``anc*.rpm`` files with ``dnf install`` (deps resolved from configured
    repos), then smoke-tests with ``ANC_BIN --help``.

    Records failures via fail_test; the caller (install_anc) owns the single
    update_test_result reporting call.
    '''
    anc_cfg = config_dict["anc"]
    anc_release_url = anc_cfg["anc_release_url"]

    log.info("ANC: install .rpm package(s) on remote nodes (staging=mktemp temp dir)")

    install_cmd = (
        f"set -e; "
        # Private staging dir; trap removes it on success AND failure so the
        # large download/unpack never leaks onto the node.
        f"STAGE=$(mktemp -d); "
        f"trap 'rm -rf \"$STAGE\"' EXIT; "
        f"cd \"$STAGE\"; "
        f"echo 'Downloading ANC release...'; "
        f"{_download_with_progress_snippet(anc_release_url, 'outer.tar.gz')}; "
        f"echo 'Extracting outer archive...'; "
        f"tar -xzf 'outer.tar.gz'; "
        # Install via dnf so declared deps are resolved from the repos.
        f"echo 'Installing ANC .rpm package(s)...'; "
        # `|| true` so an empty glob doesn't abort the whole script under
        # `set -e` (failed command substitution); the -z check below reports it.
        f"rpms=$(ls anc*.rpm 2>/dev/null || true); "
        f"if [ -z \"$rpms\" ]; then echo 'NO_RPM_FOUND'; exit 1; fi; "
        f"sudo dnf install -y $rpms; "
        f"echo '--- Verification ---'; "
        f"{ANC_BIN} --help && echo 'ANC_INSTALL_SUCCESS'"
    )

    out_dict = orch.exec(install_cmd, timeout=_install_timeout(anc_cfg))
    print_test_output(log, out_dict)

    for host, output in out_dict.items():
        if "NO_RPM_FOUND" in output:
            fail_test(f"ANC .rpm installation failed on {host}: no anc*.rpm found after extracting the release archive")
        elif "ANC_INSTALL_SUCCESS" not in output:
            fail_test(f"ANC .rpm installation failed on {host}: '{ANC_BIN} --help' did not succeed")
        else:
            log.info("Node %s: ANC .rpm installed and verified", host)

    _fail_unreachable_nodes(cluster_dict, out_dict, ".rpm install")


def _install_anc_deb(orch, cluster_dict, config_dict):
    '''
    Install ANC from .deb package(s) on remote nodes (fresh install each run).

    Downloads and extracts the release tarball, installs the resulting
    ``anc*.deb`` files with ``dpkg -i``, then smoke-tests with
    ``ANC_BIN --help``.

    Records failures via fail_test; the caller (install_anc) owns the single
    update_test_result reporting call.
    '''
    anc_cfg = config_dict["anc"]
    anc_release_url = anc_cfg["anc_release_url"]

    log.info("ANC: install .deb package(s) on remote nodes (staging=mktemp temp dir)")

    install_cmd = (
        f"set -e; "
        # Private staging dir; trap removes it on success AND failure so the
        # large download/unpack never leaks onto the node.
        f"STAGE=$(mktemp -d); "
        f"trap 'rm -rf \"$STAGE\"' EXIT; "
        f"cd \"$STAGE\"; "
        f"echo 'Downloading ANC release...'; "
        f"{_download_with_progress_snippet(anc_release_url, 'outer.tar.gz')}; "
        f"echo 'Extracting outer archive...'; "
        f"tar -xzf 'outer.tar.gz'; "
        # python3 is present on these nodes but not tracked in dpkg's database
        # (installed outside apt/dpkg), so a plain `dpkg -i` aborts on the
        # unsatisfiable "depends on python3" check. Force past dependency
        # problems and then configure so the tool is set up regardless.
        f"echo 'Installing ANC .deb package(s)...'; "
        # `|| true` so an empty glob doesn't abort the whole script under
        # `set -e` (failed command substitution); the -z check below reports it.
        f"debs=$(ls anc*.deb 2>/dev/null || true); "
        f"if [ -z \"$debs\" ]; then echo 'NO_DEB_FOUND'; exit 1; fi; "
        f"sudo dpkg -i --force-depends $debs; "
        # Configure ONLY the ANC packages (by name), not `-a` (which would
        # configure every pending package on the node). Names come from the
        # .deb control field so we never touch unrelated half-installed pkgs.
        # `dpkg -i --force-depends` above already configures the packages in the
        # same step (force-depends lets its configure pass), so this is only a
        # fallback for the (rare) case where that configure was skipped and a
        # package is left half-configured. Guard on each package's dpkg status so
        # we DON'T re-configure already-configured packages: doing so prints
        # "already installed and configured" to stderr and exits non-zero (noisy
        # even when swallowed). Only packages not in "install ok installed" get a
        # configure pass; the `anc.py --help` check below is the real gate.
        f"pkgs=$(for d in $debs; do dpkg-deb -f \"$d\" Package; done); "
        f"for p in $pkgs; do "
        f"if ! dpkg-query -W -f='${{Status}}' \"$p\" 2>/dev/null | grep -q 'install ok installed'; then "
        f"sudo dpkg --configure --force-depends \"$p\"; fi; done; "
        f"echo '--- Verification ---'; "
        f"{ANC_BIN} --help && echo 'ANC_INSTALL_SUCCESS'"
    )

    out_dict = orch.exec(install_cmd, timeout=_install_timeout(anc_cfg))
    print_test_output(log, out_dict)

    for host, output in out_dict.items():
        if "NO_DEB_FOUND" in output:
            fail_test(f"ANC .deb installation failed on {host}: no anc*.deb found after extracting the release archive")
        elif "ANC_INSTALL_SUCCESS" not in output:
            fail_test(f"ANC .deb installation failed on {host}: '{ANC_BIN} --help' did not succeed")
        else:
            log.info("Node %s: ANC .deb installed and verified", host)

    _fail_unreachable_nodes(cluster_dict, out_dict, ".deb install")


def _install_anc_rpm_direct(orch, cluster_dict, config_dict):
    '''
    Install ANC from a DIRECT .rpm URL (1.5.0+ packaging) on remote nodes.

    Unlike the legacy layout, the URL points straight at a single ``.rpm`` (no
    outer tarball to extract). Download it into a private staging dir, install
    with ``dnf install`` (deps resolved from configured repos), then smoke-test
    with ``ANC_BIN --help``.

    Records failures via fail_test; the caller (install_anc) owns the single
    update_test_result reporting call.
    '''
    anc_cfg = config_dict["anc"]
    anc_release_url = anc_cfg["anc_release_url"]

    log.info("ANC: install direct .rpm package on remote nodes (staging=mktemp temp dir)")

    install_cmd = (
        f"set -e; "
        f"STAGE=$(mktemp -d); "
        f"trap 'rm -rf \"$STAGE\"' EXIT; "
        f"cd \"$STAGE\"; "
        f"echo 'Downloading ANC .rpm package...'; "
        f"{_download_with_progress_snippet(anc_release_url, 'anc.rpm')}; "
        f"echo 'Installing ANC .rpm package...'; "
        f"sudo dnf install -y ./anc.rpm; "
        f"echo '--- Verification ---'; "
        f"{ANC_BIN} --help && echo 'ANC_INSTALL_SUCCESS'"
    )

    out_dict = orch.exec(install_cmd, timeout=_install_timeout(anc_cfg))
    print_test_output(log, out_dict)

    for host, output in out_dict.items():
        if "ANC_INSTALL_SUCCESS" not in output:
            fail_test(f"ANC .rpm installation failed on {host}: '{ANC_BIN} --help' did not succeed")
        else:
            log.info("Node %s: ANC .rpm installed and verified", host)

    _fail_unreachable_nodes(cluster_dict, out_dict, ".rpm install")


def _install_anc_deb_direct(orch, cluster_dict, config_dict):
    '''
    Install ANC from a DIRECT .deb URL (1.5.0+ packaging) on remote nodes.

    Unlike the legacy layout, the URL points straight at a single ``.deb`` (no
    outer tarball to extract). Download it into a private staging dir, install
    with ``dpkg -i --force-depends`` (python3 is present but not tracked in
    dpkg's DB on these nodes, so a plain install aborts on the depends check),
    configure any package left half-configured, then smoke-test with
    ``ANC_BIN --help``.

    Records failures via fail_test; the caller (install_anc) owns the single
    update_test_result reporting call.
    '''
    anc_cfg = config_dict["anc"]
    anc_release_url = anc_cfg["anc_release_url"]

    log.info("ANC: install direct .deb package on remote nodes (staging=mktemp temp dir)")

    install_cmd = (
        f"set -e; "
        f"STAGE=$(mktemp -d); "
        f"trap 'rm -rf \"$STAGE\"' EXIT; "
        f"cd \"$STAGE\"; "
        f"echo 'Downloading ANC .deb package...'; "
        f"{_download_with_progress_snippet(anc_release_url, 'anc.deb')}; "
        f"echo 'Installing ANC .deb package...'; "
        f"sudo dpkg -i --force-depends ./anc.deb; "
        # Configure ONLY the ANC package (by name), not `-a`. dpkg -i above
        # already configures it (force-depends lets its configure pass); this is
        # a fallback for the rare case it was left half-configured. Skip the
        # configure when already "install ok installed" (re-configuring prints a
        # noisy stderr + non-zero exit); the --help check below is the real gate.
        f"pkg=$(dpkg-deb -f ./anc.deb Package); "
        f"if ! dpkg-query -W -f='${{Status}}' \"$pkg\" 2>/dev/null | grep -q 'install ok installed'; then "
        f"sudo dpkg --configure --force-depends \"$pkg\"; fi; "
        f"echo '--- Verification ---'; "
        f"{ANC_BIN} --help && echo 'ANC_INSTALL_SUCCESS'"
    )

    out_dict = orch.exec(install_cmd, timeout=_install_timeout(anc_cfg))
    print_test_output(log, out_dict)

    for host, output in out_dict.items():
        if "ANC_INSTALL_SUCCESS" not in output:
            fail_test(f"ANC .deb installation failed on {host}: '{ANC_BIN} --help' did not succeed")
        else:
            log.info("Node %s: ANC .deb installed and verified", host)

    _fail_unreachable_nodes(cluster_dict, out_dict, ".deb install")


def _sudo_prefix_snippet(prefix):
    '''Bind the tool label ``ANC`` to amdtools_lib.sudo_prefix_snippet.'''
    return amdtools_lib.sudo_prefix_snippet(prefix, "ANC")


def _install_anc_tar(orch, cluster_dict, config_dict):
    '''
    Install ANC from the tar release on remote nodes (fresh install each run).

    The outer release archive holds two relocatable inner tarballs:
      - ``anc-tool*.tar.gz``    -> top-level ``anc/`` (anc.py, pylib, content/base)
      - ``anc-content*.tar.gz`` -> the tool folders (amdxio, ampttk, anc/content,
        ccx_tests, computerocker, difect, firexs2, maxcorestim, maxiostim,
        memrocker, miidct, mithac, rvs, transferbench)

    Install PREFIX is relocatable (config anc.ANC_INSTALL_PATH): tar releases are
    the ONLY relocatable flavour, because deb/rpm packages bake absolute paths
    into their archive. A blank/absent ANC_INSTALL_PATH keeps the legacy default
    (/opt/amdtools). Extracting BOTH inner tarballs into ``<prefix>`` reproduces
    the deb/rpm layout under that prefix, so ANC ends up at ``<prefix>/anc/anc.py``.

    The content YAMLs ship absolute ``exe_path: /opt/amdtools/<tool>`` entries.
    When the prefix is relocated, those entries would point at the old location,
    so after extraction every ``exe_path`` under ``<prefix>/anc/content`` is
    rewritten from ``/opt/amdtools`` to ``<prefix>`` (relative entries like
    ``./exe`` and system entries like ``/usr/bin`` are untouched because the
    substitution only rewrites strings containing ``/opt/amdtools``).

    sudo policy (auto): extraction and the exe_path rewrite use sudo ONLY when
    the prefix's deepest existing ancestor is not user-writable (e.g. /opt). A
    user-writable prefix (a home-dir install) is extracted WITHOUT sudo so the
    tree is user-owned. Running ANC itself always uses sudo regardless (hardware
    access), so passwordless sudo is still required to run the groups.

    Algorithm (per node):
      1. Download the outer archive into a private ``mktemp -d`` staging dir. A
         ``trap ... EXIT`` removes that dir on ANY exit (success OR failure), so
         the ~1.3 GB of archives never linger.
      2. Extract the outer archive to expose the two inner tarballs, derive the
         set of TOP-LEVEL folders they provide, and ``rm -rf`` each of those
         under ``<prefix>`` so the install is clean (a stale file removed in a
         new release does not survive as an overlaid leftover). Only the folders
         the release actually ships are touched; unrelated content is left alone.
      3. Extract both inner tarballs into ``<prefix>``, then rewrite exe_path
         entries if relocated.

    Records failures via fail_test; the caller (install_anc) owns the single
    update_test_result reporting call.
    '''
    anc_cfg = config_dict["anc"]
    anc_release_url = anc_cfg["anc_release_url"]
    paths = resolve_anc_paths(config_dict, "tar")
    prefix = paths.prefix
    anc_bin = paths.anc_bin
    content_dir = f"{paths.anc_dir}/content"
    relocated = prefix != ANC_TOOLS_PREFIX

    log.info("ANC: install tar release on remote nodes (staging=mktemp temp dir, install prefix=%s)", prefix)

    # Rewrite exe_path entries only when relocated (a default-prefix install
    # keeps the archive's own /opt/amdtools entries). The substitution targets
    # content YAMLs and only rewrites the /opt/amdtools token, leaving relative
    # (./exe) and system (/usr/bin) exe_path values intact.
    rewrite_snippet = ""
    if relocated:
        rewrite_snippet = (
            f"echo 'Rewriting exe_path entries {ANC_TOOLS_PREFIX} -> {prefix}...'; "
            f"$SUDO find '{content_dir}' -type f \\( -name '*.yml' -o -name '*.yaml' \\) "
            f"-exec sed -i 's#{ANC_TOOLS_PREFIX}#{_sed_replacement_safe(prefix)}#g' {{}} +; "
        )

    install_cmd = (
        f"set -e; "
        f"{_sudo_prefix_snippet(prefix)}; "
        # Private staging dir; trap removes it on success AND failure so the
        # large download/unpack never leaks onto the node.
        f"STAGE=$(mktemp -d); "
        f"trap 'rm -rf \"$STAGE\"' EXIT; "
        f"cd \"$STAGE\"; "
        f"echo 'Downloading ANC release...'; "
        f"{_download_with_progress_snippet(anc_release_url, 'outer.tar.gz')}; "
        f"echo 'Extracting outer archive...'; "
        f"tar -xzf 'outer.tar.gz'; "
        # Top-level folders shipped by either payload; strip the content
        # tarball's './' prefix and drop the '.'/'..' entries so a malicious or
        # corrupt archive name cannot make the cleanup rm -rf outside the prefix.
        f"echo 'Determining top-level tool folders...'; "
        f"tops=$( {{ tar -tzf anc-tool*.tar.gz; tar -tzf anc-content*.tar.gz; }} "
        f"| sed 's#^\\./##' | awk -F/ '{{print $1}}' | grep -vE '^([.]{{1,2}})?$' | sort -u ); "
        f"$SUDO mkdir -p '{prefix}'; "
        f"echo 'Replacing top-level folders under {prefix}...'; "
        # Defensive: skip any name that is not a single plain path component
        # (belt-and-braces alongside the tops filter above).
        f"for name in $tops; do case \"$name\" in */*|.|..) continue;; esac; "
        f"echo \"  {prefix}/$name\"; $SUDO rm -rf '{prefix}'/\"$name\"; done; "
        f"echo 'Extracting anc-tool archive to {prefix}...'; "
        f"$SUDO tar -xzf anc-tool*.tar.gz -C '{prefix}'; "
        f"echo 'Extracting anc-content archive to {prefix}...'; "
        f"$SUDO tar -xzf anc-content*.tar.gz -C '{prefix}'; "
        f"{rewrite_snippet}"
        f"echo '--- Installed top-level tools ---'; "
        f"ls '{prefix}' | sort; "
        f"echo '--- Verification ---'; "
        f"test -f '{anc_bin}' && echo 'ANC_INSTALL_SUCCESS'"
    )

    out_dict = orch.exec(install_cmd, timeout=_install_timeout(anc_cfg))
    print_test_output(log, out_dict)

    for host, output in out_dict.items():
        if "ANC_INSTALL_SUCCESS" not in output:
            fail_test(f"ANC installation failed on {host}: '{anc_bin}' not found after extracting into {prefix}")
        else:
            log.info("Node %s: ANC directory installed successfully", host)

    _fail_unreachable_nodes(cluster_dict, out_dict, "tar install")

    _validate_exe_paths(orch, cluster_dict, content_dir)


def _validate_exe_paths(orch, cluster_dict, content_dir):
    '''
    Validate the exe_path entries under a tar install's content dir with the
    bundled validate_exe_paths.py script (shared by legacy and direct tar).

    Skips silently when a prior install/reachability step already recorded a
    failure (nothing to validate). Uploads the script, runs it against
    content_dir on every node, records per-node pass/fail via fail_test, and
    flags any unreachable node.
    '''
    # Skip exe_path validation if the extraction/reachability already failed
    # (nothing to validate); the caller reports the recorded failure.
    if globals.error_list:
        return

    local_script = os.path.join(RESOURCES_DIR, "validate_exe_paths.py")
    # Per-user remote path so concurrent users on the same node do not collide on
    # a shared /tmp/validate_exe_paths.py they cannot overwrite.
    user_tmp = _remote_user_tmp(cluster_dict.get("username", ""))
    remote_script = f"{user_tmp}/validate_exe_paths.py"

    log.info("Uploading validation script to remote nodes...")
    orch.exec(f"mkdir -p '{user_tmp}'", timeout=30)
    orch.all.upload_file(local_script, remote_script)

    log.info("Validating exe_path entries from %s", content_dir)
    validate_dict = orch.exec(f"python3 '{remote_script}' '{content_dir}'", timeout=60)
    print_test_output(log, validate_dict)

    log.info("Removing validation script from remote nodes...")
    orch.exec(f"rm -f '{remote_script}'", timeout=10)

    for host, output in validate_dict.items():
        if "VALIDATION_FAILED" in output:
            fail_test(f"exe_path validation failed on {host}: one or more tool paths are missing")
        elif "VALIDATION_SUCCESS" in output:
            log.info("Node %s: All exe_path entries validated", host)
        elif "ERROR:" in output:
            fail_test(f"Validation error on {host}: {output.strip()}")
        else:
            fail_test(f"Unexpected validation output on {host}: {output.strip()}")

    _fail_unreachable_nodes(cluster_dict, validate_dict, "exe_path validation")


def _install_anc_tar_direct(orch, cluster_dict, config_dict):
    '''
    Install ANC from a DIRECT tar release (1.5.0+ packaging) on remote nodes.

    Unlike the legacy tar (an outer archive holding two inner ``anc-tool*`` /
    ``anc-content*`` tarballs), the 1.5.0+ ``.tar.gz`` IS the tree: extracting it
    lays down the top-level folders (``anc/`` plus the tool dirs) directly, so
    the install is a single-stage untar into ``<prefix>``.

    Everything else mirrors the legacy tar install:
      - Install PREFIX is relocatable via config anc.ANC_INSTALL_PATH; blank/
        absent keeps the legacy default (/opt/amdtools). tar is the ONLY
        relocatable flavour (deb/rpm bake absolute paths into their package).
      - The shipped content YAMLs carry absolute ``exe_path: /opt/amdtools/...``
        entries; when relocated, every exe_path under ``<prefix>/anc/content`` is
        rewritten from /opt/amdtools to <prefix> (relative/system paths intact).
      - sudo policy (auto): extract + rewrite use sudo ONLY when the prefix's
        deepest existing ancestor is not user-writable.

    Algorithm (per node):
      1. Download the archive into a private ``mktemp -d`` staging dir; a
         ``trap ... EXIT`` removes it on ANY exit so the large archive never
         lingers.
      2. Derive the set of TOP-LEVEL folders the archive ships and ``rm -rf``
         each under ``<prefix>`` so a stale file removed in a new release does
         not survive as an overlaid leftover; unrelated content is left alone.
      3. Extract the archive into ``<prefix>``, then rewrite exe_path if
         relocated.

    Records failures via fail_test; the caller (install_anc) owns the single
    update_test_result reporting call.
    '''
    anc_cfg = config_dict["anc"]
    anc_release_url = anc_cfg["anc_release_url"]
    paths = resolve_anc_paths(config_dict, "tar")
    prefix = paths.prefix
    anc_bin = paths.anc_bin
    content_dir = f"{paths.anc_dir}/content"
    relocated = prefix != ANC_TOOLS_PREFIX

    log.info(
        "ANC: install direct tar release on remote nodes (staging=mktemp temp dir, install prefix=%s)",
        prefix,
    )

    rewrite_snippet = ""
    if relocated:
        rewrite_snippet = (
            f"echo 'Rewriting exe_path entries {ANC_TOOLS_PREFIX} -> {prefix}...'; "
            f"$SUDO find '{content_dir}' -type f \\( -name '*.yml' -o -name '*.yaml' \\) "
            f"-exec sed -i 's#{ANC_TOOLS_PREFIX}#{_sed_replacement_safe(prefix)}#g' {{}} +; "
        )

    install_cmd = (
        f"set -e; "
        f"{_sudo_prefix_snippet(prefix)}; "
        f"STAGE=$(mktemp -d); "
        f"trap 'rm -rf \"$STAGE\"' EXIT; "
        f"cd \"$STAGE\"; "
        f"echo 'Downloading ANC release...'; "
        f"{_download_with_progress_snippet(anc_release_url, 'anc.tar.gz')}; "
        f"{amdtools_lib.replace_tops_and_extract_snippet('anc.tar.gz', prefix)}"
        f"{rewrite_snippet}"
        f"echo '--- Installed top-level tools ---'; "
        f"ls '{prefix}' | sort; "
        f"echo '--- Verification ---'; "
        f"test -f '{anc_bin}' && echo 'ANC_INSTALL_SUCCESS'"
    )

    out_dict = orch.exec(install_cmd, timeout=_install_timeout(anc_cfg))
    print_test_output(log, out_dict)

    for host, output in out_dict.items():
        if "ANC_INSTALL_SUCCESS" not in output:
            fail_test(f"ANC installation failed on {host}: '{anc_bin}' not found after extracting into {prefix}")
        else:
            log.info("Node %s: ANC directory installed successfully", host)

    _fail_unreachable_nodes(cluster_dict, out_dict, "tar install")

    _validate_exe_paths(orch, cluster_dict, content_dir)


# =========================================================================
# ROCm shared-library resolution (ldconfig)
# =========================================================================
def ensure_rocm_ldconfig(orch, cluster_dict):
    '''
    Make ROCm shared libraries resolvable on every node before ANC runs.

    ANC tools link against ROCm libs (e.g. librocblas). On some nodes the .so
    files exist under ROCM_LIB_DIRS but are not in the dynamic-linker cache, so
    tools fail with "librocblas.so.5: cannot open shared object file". This
    pre-task, per node:

      1. If the target lib (librocblas) already resolves via ``ldconfig -p``,
         nothing to do -> OK.
      2. Otherwise locate the lib under ROCM_LIB_DIRS. If it is NOT present on
         disk, this is a real missing-library error (not a cache issue) -> FAIL.
      3. If present, register the existing ROCM_LIB_DIRS in
         /etc/ld.so.conf.d/rocm.conf, run ``sudo ldconfig``, and re-check that
         the lib now resolves -> OK, else FAIL.

    Node coverage: any expected node (from ``cluster_dict["node_dict"]``) that
    is unreachable (absent from the exec output) is failed rather than silently
    passing.

    Reports pass/fail via fail_test / update_test_result (call from a test).
    '''
    globals.error_list = []
    log.info("ANC Pre-Task: ensure ROCm libs resolvable (%s)", LDCONFIG_TARGET_LIB)

    # Build the conf file from whichever ROCM_LIB_DIRS exist. Truncate ONCE up
    # front, then append every existing dir; this keeps the decision independent
    # of which dirs happen to exist (a plain index-based first-write-truncates
    # scheme skips the truncate when the first dir is absent, so lines would
    # accumulate on repeated runs). At least one dir exists when this runs
    # ("found" is set below), so an empty conf file is never left behind.
    conf_file = "/etc/ld.so.conf.d/rocm.conf"
    conf_lines = " && ".join(
        [f"echo -n '' | sudo tee {conf_file} >/dev/null"]
        + [f"if [ -d '{d}' ]; then echo '{d}' | sudo tee -a {conf_file} >/dev/null; fi" for d in ROCM_LIB_DIRS]
    )

    check = (
        f"if ldconfig -p 2>/dev/null | grep -q '{LDCONFIG_TARGET_LIB}'; then "
        f"echo 'LDCONFIG_OK_ALREADY'; "
        f"else "
        # Not cached: is it on disk anywhere under the ROCm lib dirs?
        f"found=''; "
        f"for d in {' '.join(ROCM_LIB_DIRS)}; do "
        f"if ls \"$d\"/{LDCONFIG_TARGET_LIB}* >/dev/null 2>&1; then found=$d; fi; "
        f"done; "
        f"if [ -z \"$found\" ]; then echo 'LDCONFIG_LIB_MISSING'; else "
        f"{conf_lines} && sudo ldconfig && "
        f"if ldconfig -p 2>/dev/null | grep -q '{LDCONFIG_TARGET_LIB}'; then "
        f"echo 'LDCONFIG_FIXED'; else echo 'LDCONFIG_STILL_MISSING'; fi; "
        f"fi; "
        f"fi"
    )

    out_dict = orch.exec(check, timeout=120)
    print_test_output(log, out_dict)

    for host, output in out_dict.items():
        text = output or ""
        if "LDCONFIG_OK_ALREADY" in text:
            log.info("Node %s: %s already resolvable", host, LDCONFIG_TARGET_LIB)
        elif "LDCONFIG_FIXED" in text:
            log.info("Node %s: registered ROCm lib dirs and ran ldconfig; %s now resolvable", host, LDCONFIG_TARGET_LIB)
        elif "LDCONFIG_LIB_MISSING" in text:
            fail_test(
                f"ROCm library {LDCONFIG_TARGET_LIB} not found under "
                f"{ROCM_LIB_DIRS} on {host}: library is genuinely missing "
                f"(not an ldconfig cache issue)"
            )
        elif "LDCONFIG_STILL_MISSING" in text:
            fail_test(f"ROCm library {LDCONFIG_TARGET_LIB} still unresolved on {host} after ldconfig")
        else:
            fail_test(f"Unexpected ldconfig check output on {host}: {text.strip()}")

    _fail_unreachable_nodes(cluster_dict, out_dict, "ldconfig")

    update_test_result()


# Session-scoped guard so a whole-suite run (many group functions) installs and
# fixes ldconfig ONCE, while a single-group run still gets ANC installed. The
# flag lives for the pytest process lifetime; it is only set after install +
# ldconfig succeed (both raise via update_test_result on failure), so a failed
# attempt is retried by the next group rather than silently skipped.
_ANC_READY = False

# Session-scoped cache of the AncPaths (prefix, anc_dir, anc_bin) that group runs
# construct their ``anc.py -g`` command from. Populated by
# resolve_anc_install_location once ANC is confirmed on the nodes, so every group
# in the session reuses the SAME node-verified install path instead of each
# re-deriving it from config. Reset to None whenever the derivation fails so a
# later group re-probes rather than reusing a stale/None value.
_ANC_INSTALL_PATHS = None


def resolve_anc_install_location(orch, cluster_dict, config_dict):
    '''
    Resolve the on-node ANC install location group commands run from, verifying
    it actually exists on every node, and cache it for the session.

    Algorithm (driven by the release-URL flavour):
      - deb / rpm: the packages bake in absolute locations, so the install is
        always at the fixed default prefix -> check ``/opt/amdtools/anc/anc.py``.
      - tar: the install honours config anc.ANC_INSTALL_PATH (a relocated prefix,
        or the default when blank) -> check ``<prefix>/anc/anc.py``.
    In every case the resolved anc.py is probed on all expected nodes. When it is
    present everywhere, log "Using ANC installation at <path>" and cache the
    AncPaths; when it is missing on any node, log "ANC installation not found in
    the path <path>" for that node and fail_test (the caller's
    update_test_result turns the recorded failure into a pytest failure).

    Returns:
      AncPaths on success; None when the location could not be verified (a
      failure has been recorded via fail_test).
    '''
    global _ANC_INSTALL_PATHS

    paths = resolve_anc_paths_from_config(config_dict)
    expected = _expected_nodes(cluster_dict)

    out_dict = orch.exec(f"test -f '{paths.anc_bin}' && echo ANC_PRESENT || true", timeout=60)
    print_test_output(log, out_dict)

    all_present = True
    for host in expected:
        if "ANC_PRESENT" in (out_dict.get(host) or ""):
            log.info("Node %s: Using ANC installation at %s", host, paths.anc_bin)
        else:
            all_present = False
            log.error("Node %s: ANC installation not found in the path %s", host, paths.anc_bin)
            fail_test(f"ANC installation not found in the path {paths.anc_bin} on {host}")

    if not all_present:
        _ANC_INSTALL_PATHS = None
        return None

    _ANC_INSTALL_PATHS = paths
    return paths


def ensure_anc_ready(orch, cluster_dict, config_dict):
    '''
    Ensure ANC is installed and ROCm libs are resolvable before a group runs.

    Idempotent and session-cached: the first call drives the non-strict install /
    readiness flow (install_anc with strict=False) and runs
    ``ensure_rocm_ldconfig``; later calls in the same pytest session return
    immediately. Each ANC group test calls this first so a single-group run
    self-installs while a full-suite run pays the setup cost once.

    install_anc owns the whole decision: it installs only when a node is missing
    ANC or is below a configured anc_version with a usable anc_release_url, and
    otherwise proceeds against the already-installed version. Its single
    ``update_test_result`` raises a pytest failure (aborting this group test)
    when ANC is absent and uninstallable or an attempted install fails, so a
    failed install never reaches ldconfig.

    After install + ldconfig succeed, the on-node install location is resolved
    and cached (resolve_anc_install_location) so every group in the session runs
    ``anc.py -g`` from the SAME node-verified path.
    '''
    global _ANC_READY
    if _ANC_READY:
        log.info("ANC already ensured this session; skipping install/ldconfig")
        return

    install_anc(orch, cluster_dict, config_dict, strict=False)

    ensure_rocm_ldconfig(orch, cluster_dict)

    # Resolve + verify the on-node install location now that ANC is present, and
    # cache it for the session's group runs. A missing location records a failure
    # here; surface it as a pytest failure so we never proceed to run groups
    # against a path that does not exist.
    globals.error_list = []
    if resolve_anc_install_location(orch, cluster_dict, config_dict) is None:
        update_test_result()
        return

    _ANC_READY = True


# =========================================================================
# Group execution + artifact collection
# =========================================================================
_sanitize_path_component = amdtools_lib.sanitize_path_component


def _node_label(host, cluster_dict):
    '''Build the "<ip>_<hostkey>" artifact folder label for a node.

    Delegates to _node_label_from_file so the ANC-log folder for a node matches
    the session HTML-report folder exactly (both are file-derived, no SSH). ANC
    logs previously used an SSH-resolved short hostname, which diverged from the
    file-based HTML label; using one file-based label keeps the two trees aligned.
    '''
    return _node_label_from_file(cluster_dict, host)


_chown_tree_to_runner = amdtools_lib.chown_tree_to_runner


_is_within_directory = amdtools_lib.is_within_directory


_safe_tar_extract = amdtools_lib.safe_tar_extract


def _pull_log_dir(orch, host, user, log_dir, dest_dir):
    '''Pull the ANC log dir with amdtools_lib.pull_remote_dir, then require ``console.log`` in it.

    Returns (console_log_path, failure_reason), as before the helper moved.
    '''
    extracted_dir, reason = amdtools_lib.pull_remote_dir(orch, host, user, log_dir, dest_dir, "ANC")
    if reason:
        return None, reason
    console_path = os.path.join(extracted_dir, CONSOLE_LOG)
    if not os.path.isfile(console_path):
        return None, f"{CONSOLE_LOG} not found under {log_dir}"
    return console_path, None


def _summarize_failure(console_text):
    '''
    Build a concise failure detail string from ANC's console.log summary.

    Pulls only the "Items: N Total | ..." counts line so the CVS failure
    message stays a one-liner. The per-item FAILED rows are intentionally
    omitted here (they can number in the dozens and bloat the verdict); the
    full per-item detail remains in the collected ANC logs / errors.json.
    '''
    items = ANC_ITEMS_SUMMARY_RE.search(console_text)
    return items.group(0).strip() if items else ""


# Per-node outcome from _evaluate_node. ``reason`` is None on pass, else a short
# failure string. ``dest_dir`` is the collected log tree (None if never created),
# ``label`` the "<ip>_<hostname>" node label, and ``errors_json`` the local path
# to that node's copied-out errors.json (None if it was not present).
NodeResult = namedtuple("NodeResult", ["reason", "dest_dir", "label", "errors_json"])


def _find_errors_json(console_path):
    '''
    Locate errors.json at the root of a node's extracted ANC log dir.

    console_path is the collected console.log; errors.json is its sibling. Returns
    the path if it exists, else None (never fails the caller).
    '''
    if not console_path:
        return None
    candidate = os.path.join(os.path.dirname(console_path), ERRORS_JSON)
    return candidate if os.path.isfile(candidate) else None


def _evaluate_node(orch, cluster_dict, host, output, test_name, timestamp, unit="group"):
    '''
    Collect the ANC log directory for one node and decide whether it passed.

    ``output`` is the captured ANC console text (full when
    print_all_to_console, else just the "Log directory:" line) used only to
    locate the log-directory path. The per-node destination is resolved under
    this run's run_dir with the "<node>" token set to this node's
    "<ip>_<hostname>" label (layout
    ``<run_dir>/anc_logs/<node>/<test_name>/<timestamp>/``); the whole log directory is
    copied there and the verdict is taken from console.log's final "Program
    exiting with return code ANC_SUCCESS [0]" line. On failure, the item summary
    and FAILED rows are surfaced.

    All artifact collection is scoped to this single ``host`` via the shared
    ``orch`` handle (``hosts=[host]``), so each node's log tree is pulled
    independently into its own per-node destination.

    ``unit`` ("group" / "item") scopes the not-found detection and log messages
    to the selection kind actually run, so a group run is not misclassified by an
    item's FATAL line (and vice versa).

    Returns:
      NodeResult(reason, dest_dir, label, errors_json): reason is None when the
      node passed; dest_dir/label/errors_json are filled in as far as collection
      got (errors_json is the copied-out errors.json path, or None if absent).
    '''
    not_found_re = anc_not_found_re(unit)
    label = _node_label(host, cluster_dict)

    # ANC prints "FATAL: <Group|Item> '<x>' not found" (and exits
    # ANC_PROG_NOT_FOUND) when the requested group/item is not installed on this
    # node. There are no useful logs to collect in that case, so report it plainly
    # and skip collection.
    if not_found_re.search(output or ""):
        log.error("Node %s: ANC %s '%s' not found on remote system", host, unit, test_name)
        return NodeResult(f"This test is not available on the remote system [{label}]", None, label, None)

    ld_match = LOG_DIRECTORY_RE.search(output or "")
    if not ld_match:
        log.error("Node %s: could not determine Log directory from output", host)
        return NodeResult("could not determine Log directory from ANC output", None, label, None)
    log_dir = ld_match.group(1)
    log.info("Node %s: ANC %s log directory: %s", host, test_name, log_dir)

    dest_dir = resolve_anc_log_folder(test_name, timestamp, node=label)
    os.makedirs(dest_dir, exist_ok=True)

    console_path, infra_reason = _pull_log_dir(orch, host, cluster_dict["username"], log_dir, dest_dir)
    if infra_reason:
        return NodeResult(infra_reason, dest_dir, label, None)

    errors_json = _find_errors_json(console_path)

    try:
        with open(console_path, encoding="utf-8", errors="replace") as fh:
            console_text = fh.read()
    except Exception as exc:
        return NodeResult(f"could not read collected console.log: {exc}", dest_dir, label, errors_json)

    rc_matches = ANC_RETURN_CODE_RE.findall(console_text)
    if not rc_matches:
        log.error("Node %s: ANC return code not found in console.log", host)
        return NodeResult("ANC return code not found in console.log", dest_dir, label, errors_json)

    rc_name, rc_value = rc_matches[-1][0], int(rc_matches[-1][1])
    log.info("Node %s: ANC %s program return code is %s [%s]", host, test_name, rc_name, rc_value)
    if rc_value != 0:
        # "Not available" is decided ONLY by the unit-scoped FATAL matcher in the
        # collected console.log, never by the ANC_PROG_NOT_FOUND return code
        # alone. ANC exits ANC_PROG_NOT_FOUND both when the requested selection is
        # absent AND when a leaf item inside an otherwise-present group is missing
        # (it prints "FATAL: Item ..." and exits the same code); keying off the
        # return code would mislabel that genuine group failure as "not
        # available". The scoped matcher distinguishes them by the FATAL line's
        # kind (Group vs Item), so a missing leaf item in a group falls through to
        # the real-failure path below.
        if not_found_re.search(console_text):
            log.error("Node %s: ANC %s '%s' not found on remote system", host, unit, test_name)
            return NodeResult(
                f"This test is not available on the remote system [{label}]", dest_dir, label, errors_json
            )
        detail = _summarize_failure(console_text)
        reason = f"ANC returned {rc_name} [{rc_value}]"
        if detail:
            reason = f"{reason}; {detail}"
        return NodeResult(reason, dest_dir, label, errors_json)

    return NodeResult(None, dest_dir, label, errors_json)


def _stash_report_link(request, rel_path, link_name):
    '''Bind ANC's HTML-extras attribute to amdtools_lib.stash_report_link.'''
    return amdtools_lib.stash_report_link(request, rel_path, link_name, ANC_HTML_EXTRAS_ATTR)


def _attach_node_errors_json(request, mgr, test_name, timestamp, results):
    '''
    Copy each node's errors.json out next to the HTML report and link it per node.

    For every node we emit ONE link in the test row: "errors_occured: <label>"
    when that node failed, "no error: <label>" when it passed. The file is COPIED
    (not moved) so the original stays inside the collected ANC log tree, and it is
    renamed to "<label>_<test>_<timestamp>_errors.json" so multiple nodes never
    collide in the shared report dir. These links always appear (pass or fail).

    Returns {label: rel_path} for each node whose errors.json was attached, so the
    Run Deck can link the SAME copied file (the deck HTML is a sibling of it in
    the report dir) rather than recomputing a name that could drift.
    '''
    hrefs = {}
    for r in results:
        if not r.errors_json or not os.path.isfile(r.errors_json):
            log.warning("ANC '%s': no %s to link for node %s", test_name, ERRORS_JSON, r.label)
            continue
        dest_name = f"{r.label}_{test_name}_{timestamp}_{ERRORS_JSON}"
        link_name = ("errors_occured: " if r.reason else "no error: ") + str(r.label)
        try:
            rel_path = mgr.add_html_to_report(
                r.errors_json, request=request, dest_name=dest_name, track_in_reports=False
            )
            _stash_report_link(request, rel_path, link_name)
            if rel_path:
                hrefs[r.label] = os.path.basename(rel_path)
        except Exception as exc:  # best-effort
            log.warning("ANC '%s': could not attach %s for node %s: %s", test_name, ERRORS_JSON, r.label, exc)
    return hrefs


def _attach_node_anc_tarballs(request, mgr, config_dict, test_name, timestamp, results, failed):
    '''
    Archive each node's collected ANC log tree into its OWN tarball and link it
    per node as "ANC logs: <label>".

    Gating (per config anc.ADD_ANC_LOGS_TO_HTML_REPORTS):
      - flag True  -> always attach.
      - flag False -> attach only when the test failed.

    Returns {label: rel_path} for each node whose tarball was attached, so the
    Run Deck can link the SAME copied file rather than recomputing a name.
    '''
    always = _as_bool(config_dict.get("anc", {}).get(ADD_ANC_LOGS_TO_HTML_KEY), default=False)
    if not always and not failed:
        log.info("ANC '%s': skipping ANC-log attach (test passed and %s is False)", test_name, ADD_ANC_LOGS_TO_HTML_KEY)
        return {}

    runner_base = resolve_runner_results_base(config_dict.get("run_config", {}))
    return amdtools_lib.attach_node_log_tarballs(
        request, mgr, results, test_name, timestamp, runner_base, "ANC", ANC_HTML_EXTRAS_ATTR
    )


def _record_anc_verdict(request, test_name, results, passed_labels, failed_nodes):
    '''
    Record the one-line PASS/FAIL verdict for this test in the Reports section.

    On pass: "PASS on all nodes [label1, label2, ...]".
    On fail: "FAILED on <label> (reason); ..." for each failed node.
    Best-effort: never turn a reporting problem into a test failure.
    '''
    if request is None:
        return
    mgr = getattr(request.config, "_html_report_manager", None)
    if mgr is None or not getattr(mgr, "is_enabled", False):
        return

    passed = not failed_nodes
    if passed:
        detail = "PASS on all nodes [" + ", ".join(passed_labels) + "]"
    else:
        # Build the failure detail straight from results so each failed node's
        # own label+reason is shown (robust when nodes share the same reason).
        parts = [f"FAILED on {r.label} ({r.reason})" for r in results if r.reason]
        detail = "; ".join(parts)

    try:
        mgr.record_anc_verdict(test_name, passed, detail)
    except Exception as exc:  # best-effort
        log.warning("ANC '%s': could not record verdict for Reports section: %s", test_name, exc)


def _attach_anc_logs_to_html(request, config_dict, test_name, results, timestamp, failed):
    '''
    Populate the per-test Links column in the pytest-html report:

      - one "errors_occured: <label>" / "no error: <label>" link per node,
        pointing at that node's copied-out errors.json (always emitted);
      - one "ANC logs: <label>" tarball link per node, gated by
        anc.ADD_ANC_LOGS_TO_HTML_REPORTS (fail-only unless True).

    ``results`` is a list of NodeResult. Best-effort throughout: a reporting
    problem is logged but never turned into a test failure.

    Returns ({label: errors_json_href}, {label: log_tarball_href}) — the actual
    relative names of the files placed next to the report, so the Run Deck links
    the same copies instead of guessing a name.
    '''
    if request is None:
        return {}, {}
    mgr = getattr(request.config, "_html_report_manager", None)
    if mgr is None or not getattr(mgr, "is_enabled", False):
        return {}, {}

    errors_hrefs = _attach_node_errors_json(request, mgr, test_name, timestamp, results)
    tarball_hrefs = _attach_node_anc_tarballs(request, mgr, config_dict, test_name, timestamp, results, failed)
    return errors_hrefs or {}, tarball_hrefs or {}


def run_anc_groups(orch, cluster_dict, config_dict, groups, test_name, request=None):
    '''
    Run one or more ANC groups in a single invocation on all nodes.

    Thin wrapper over run_anc_selection with the group selector (``-g``). See
    run_anc_selection for the full behaviour.
    '''
    run_anc_selection(orch, cluster_dict, config_dict, groups, test_name, selector="-g", unit="group", request=request)


def run_anc_items(orch, cluster_dict, config_dict, items, test_name, request=None):
    '''
    Run one or more individual ANC items in a single invocation on all nodes.

    Thin wrapper over run_anc_selection with the item selector (``-i``). See
    run_anc_selection for the full behaviour.
    '''
    run_anc_selection(orch, cluster_dict, config_dict, items, test_name, selector="-i", unit="item", request=request)


def run_anc_selection(orch, cluster_dict, config_dict, selection, test_name, selector="-g", unit="group", request=None):
    '''
    Run one or more ANC groups OR items in a single invocation on all nodes.

    Executes ``cd <ANC_DIR> && sudo ./anc.py <selector> <selection...>`` on every
    node (``selector`` is ``-g`` for groups or ``-i`` for items), copies the
    ENTIRE ANC log directory under this run's run_dir (laid down as
    ``<run_dir>/anc_logs/<node>/<test_name>/<timestamp>``, where ``<node>`` is
    that node's ``<ip>_<hostname>`` label), and PASSES only when every node's
    console.log ends with ANC_SUCCESS [0]. On failure the item summary and FAILED
    rows are surfaced. Failures across parallel nodes are aggregated into a
    SINGLE test failure.

    Console behaviour is config-driven: when anc.print_all_to_console is truthy
    (default), the full ANC output is echoed to the console; when falsey, ANC
    output is suppressed and only the "Log directory:" line is captured (the
    verdict always comes from the collected console.log either way).

    Parameters:
      selection: list of ANC group/item names passed after ``selector``.
      test_name: name used for the log path and messages (e.g. "test_cpu").
      selector:  ``-g`` (groups) or ``-i`` (items).
      unit:      human label for log messages ("group" / "item").
    '''
    globals.error_list = []

    anc_cfg = config_dict["anc"]
    # anc.py lives under the per-install prefix (a relocated tar prefix when
    # configured, else the default), so the run cd's to where ANC actually
    # installed rather than the fixed default dir. Prefer the session-cached
    # location resolved + node-verified by resolve_anc_install_location (via
    # ensure_anc_ready); fall back to a fresh config resolve for direct callers
    # that ran without going through the readiness guard.
    anc_dir = (_ANC_INSTALL_PATHS or resolve_anc_paths_from_config(config_dict)).anc_dir
    inactivity_timeout = anc_cfg.get(INACTIVITY_TIMEOUT_KEY, DEFAULT_ANC_INACTIVITY_TIMEOUT)
    print_all = _as_bool(anc_cfg.get(PRINT_ALL_TO_CONSOLE_KEY), default=True)
    timestamp = new_run_timestamp()
    # Per-node destinations are resolved individually in _evaluate_node (each
    # substitutes its own "<node>" label). Here we only compute the pattern with
    # "<node>" left intact, purely to announce where logs will land.
    log_pattern = resolve_anc_log_folder(test_name, timestamp)
    expected_nodes = list(cluster_dict["node_dict"].keys())
    selection_arg = " ".join(selection)

    # Announce the resolved (substituted) log directory up front so the user
    # knows exactly where this run's ANC logs will land.
    log.info("=" * 72)
    log.info("ANC '%s': logs for this run -> %s", test_name, log_pattern)
    log.info("=" * 72)

    # Cluster env_vars are exported into this shell by the orchestrator, but sudo
    # resets the environment, so forward them explicitly into the ANC process.
    # env_prelude captures root's own search paths first; it is empty unless the
    # cluster file sets one of them. install_anc validates the keys at the
    # readiness chokepoint, but a direct caller can reach here without it, so
    # report rather than traceback.
    try:
        env_prelude, sudo_env = _sudo_env_forward(_resolved_env_vars(orch, cluster_dict))
    except ValueError as exc:
        fail_test(f"ANC {test_name}: {exc}")
        update_test_result()
        return

    # Only pay the probe when there is something to forward, and drop the
    # forwarding entirely rather than letting a restrictive sudoers deny the run.
    if sudo_env and not _sudo_env_usable(orch, cluster_dict):
        env_prelude, sudo_env = "", ""

    if print_all:
        # Run ANC normally so its full output streams back, and print it. ANC's
        # own progress lines keep the SSH channel active, which continually
        # resets the inactivity timer (only a genuine stall trips it).
        cmd = f"{env_prelude}cd '{anc_dir}' && sudo {sudo_env}./anc.py {selector} {selection_arg}"
    else:
        # Suppress the (potentially huge) ANC output: redirect stdout/stderr to
        # a per-run file on the node and echo ONLY the "Log directory:" line.
        # The verdict is sourced from the collected console.log regardless.
        # Because the channel would otherwise be silent for the whole run (which
        # a pure inactivity timeout would treat as a stall), emit a heartbeat that
        # mirrors ANC's own activity: echo ONLY when the output file has GROWN
        # since the last tick. While ANC keeps writing, the heartbeat keeps the
        # SSH channel active so the inactivity timer never fires; if ANC hangs
        # (alive but no new output), the file stops growing, the channel goes
        # silent, and the inactivity timer fires exactly as it would in
        # print_all_to_console=true mode. ``last=-1`` seeds the loop so the first
        # tick always emits once (arming the timer through ANC's startup / time to
        # first output, which would otherwise look like silence).
        # Per-user remote scratch ($$ keeps it per-run) so concurrent users on
        # the same node never collide on ownership of a shared /tmp path.
        user_tmp = _remote_user_tmp(cluster_dict.get("username", ""))
        remote_stdout = f"{user_tmp}/anc_run_$$.out"
        cmd = (
            f"{env_prelude}"
            f"mkdir -p '{user_tmp}' && cd '{anc_dir}' && "
            f"( sudo {sudo_env}./anc.py {selector} {selection_arg} > '{remote_stdout}' 2>&1 ) & "
            f"anc_pid=$! && "
            f"last=-1; "
            f"while kill -0 $anc_pid 2>/dev/null; do "
            f"sz=$(wc -c < '{remote_stdout}' 2>/dev/null || echo 0); "
            f"if [ \"$sz\" -gt \"$last\" ]; then "
            f"echo \"ANC {test_name} running: ${{sz}} bytes of output\"; last=$sz; fi; "
            f"sleep {ANC_DOWNLOAD_PROGRESS_INTERVAL}; done; "
            f"wait $anc_pid; "
            # Echo the "Log directory:" line (used to locate artifacts) and any
            # "FATAL: Group/Item ... not found" line so a missing group/item is
            # detectable even when full ANC output is suppressed.
            f"grep -iE 'Log directory:|FATAL: (Group|Item)' '{remote_stdout}'; "
            f"rm -f '{remote_stdout}'"
        )

    log.info(
        "ANC '%s': running %d %s(s) (print_all_to_console=%s, inactivity_timeout=%ss, logs under %s)",
        test_name,
        len(selection),
        unit,
        print_all,
        inactivity_timeout,
        log_pattern,
    )
    log.info("ANC '%s': %ss=%s", test_name, unit, selection_arg)

    try:
        out_dict = orch.exec(cmd, inactivity_timeout=inactivity_timeout)
    except Exception as exc:  # infra failure must fail the test
        fail_test(f"ANC {test_name}: execution failed (SSH/exec error): {exc}")
        update_test_result()
        return

    _warn_on_sudo_capture_failure(out_dict)

    # Echo full ANC output only when print_all_to_console is enabled.
    if print_all:
        print_test_output(log, out_dict)

    if not out_dict:
        fail_test(f"ANC {test_name}: no output / no reachable nodes")
        update_test_result()
        return

    failed_nodes = {}
    results = []
    passed_labels = []
    for host in expected_nodes:
        if host not in out_dict:
            reason = "node produced no output (did not run / unreachable)"
            log.error("Node %s: ANC %s FAILED - %s", host, test_name, reason)
            failed_nodes[host] = reason
            # Synthesize a result so the label still appears in the verdict line.
            results.append(NodeResult(reason, None, _node_label(host, cluster_dict), None))
            continue
        result = _evaluate_node(
            orch,
            cluster_dict,
            host,
            out_dict[host] or "",
            test_name,
            timestamp,
            unit=unit,
        )
        # Fall back to the host key for the label if SSH-based labelling failed,
        # so every collected dir / link stays distinct.
        if not result.label:
            result = result._replace(label=_sanitize_path_component(host))
        results.append(result)
        if result.reason:
            log.error("Node %s: ANC %s FAILED - %s", host, test_name, result.reason)
            failed_nodes[host] = result.reason
        else:
            passed_labels.append(result.label)

    if failed_nodes:
        details = "; ".join(f"{h}: {r}" for h, r in failed_nodes.items())
        fail_test(f"ANC {test_name} failed on {len(failed_nodes)}/{len(expected_nodes)} node(s): {details}")

    # Record the one-line PASS/FAIL verdict for the report's Reports section.
    _record_anc_verdict(request, test_name, results, passed_labels, failed_nodes)

    # Populate the per-test Links column before update_test_result() may raise.
    errors_hrefs, tarball_hrefs = _attach_anc_logs_to_html(
        request, config_dict, test_name, results, timestamp, bool(failed_nodes)
    )

    # Capture structured per-node/per-group results into the Run Deck session
    # store (best-effort; a reporting problem never fails the test).
    _capture_rundeck_results(
        request, cluster_dict, config_dict, selection, test_name, timestamp, results, errors_hrefs, tarball_hrefs
    )

    update_test_result()


def _console_log_under(dest_dir):
    '''Locate the collected console.log under a node's dest_dir, or None.'''
    if not dest_dir or not os.path.isdir(dest_dir):
        return None
    for root, _dirs, files in os.walk(dest_dir):
        if CONSOLE_LOG in files:
            return os.path.join(root, CONSOLE_LOG)
    return None


def _node_status(result):
    '''Map a NodeResult to a deck status: pass | na | fail.'''
    return amdtools_lib.deck_status(result.reason)


def _capture_rundeck_results(
    request, cluster_dict, config_dict, selection, test_name, timestamp, results, errors_hrefs, tarball_hrefs
):
    '''
    Build the structured per-node records for this group/item selection and merge
    them into the module-scoped ``anc_res_dict`` fixture, which the Run Deck
    session binding picks up at module teardown. No-op when the fixture is absent
    (e.g. the install-only suite) or on any error.

    ``errors_hrefs`` / ``tarball_hrefs`` map node label -> the relative name of
    the errors.json / log tarball actually copied next to the report by
    _attach_anc_logs_to_html, so the deck links the real files (not a recomputed
    name that would 404).
    '''
    if request is None:
        return
    import pytest

    try:
        anc_res_dict = request.getfixturevalue("anc_res_dict")
    except pytest.FixtureLookupError:  # fixture not defined for this suite; nothing to capture
        return

    try:
        from cvs.lib import anc_rundeck

        group_label = " ".join(selection) if isinstance(selection, (list, tuple)) else str(selection)
        suite_name = getattr(request.config, "_suite_name", "") or "anc"
        node_records = {}
        for r in results:
            console_path = _console_log_under(r.dest_dir)
            node_records[r.label] = anc_rundeck.build_node_record(
                status=_node_status(r),
                console_path=console_path,
                errors_json_path=r.errors_json,
                errors_json_href=errors_hrefs.get(r.label, ""),
                log_tarball_href=tarball_hrefs.get(r.label, ""),
            )
        meta = anc_rundeck.make_meta(cluster_dict, config_dict, suite_name, timestamp)
        anc_rundeck.record_group(anc_res_dict, group_label, node_records, meta=meta)
    except Exception as exc:  # best-effort; never fail the test on a reporting issue
        log.warning("ANC '%s': could not capture Run Deck results: %s", test_name, exc)
