'''Shared helpers for SGLang single-node and disaggregated inference libs.'''

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import time
from typing import Any, Callable, Mapping

import pytest

from cvs.lib import globals
from cvs.lib.utils.model_query_lib import LmEvalBenchmark, OpenAIProbe
from cvs.lib.utils_lib import fail_test, get_passwordless_sudo_status
from cvs.lib.utils.verdict import ThresholdViolation, _check_one, evaluate_all
from cvs.parsers.schemas import poll_schedule

log = globals.log

DEFAULT_GPU_MEM_THRESHOLD_MB = 5000
DEFAULT_SGLANG_SERVE_PORT = "8000"
DEFAULT_SGLANG_DIST_INIT_PORT = "40001"
DEFAULT_SGLANG_PREFILL_SERV_PORT = "30001"
DEFAULT_SGLANG_DECODE_SERV_PORT = "30002"
DEFAULT_SGLANG_PREFILL_COORD_PORT = "40001"
DEFAULT_SGLANG_DECODE_COORD_PORT = "40002"
SERVER_READY_FIRST_WAIT_S = 120
SERVER_READY_POLL_INTERVAL_S = 120
SERVER_READY_ITERATIONS = 16
# A bare `amd-smi metric` reads every section, including --xgmi-err, and on MI200
# and older GPUs that read resets the xGMI error counters.
AMD_SMI_METRIC_CMD = "amd-smi metric --mem-usage --json"

_DISAGG_PINNED_ROLE_KEYS = (
    "prefill_node_list",
    "decode_node_list",
    "proxy_router_node",
    "benchmark_serv_node",
    "prefill_coordinator_addr",
    "decode_coordinator_addr",
)

_SERVER_READY_RE = re.compile(
    r"server is fired up and ready to roll",
    re.I,
)

SGLANG_ERROR_PATTERNS = {
    'NCCL ERROR': r'NCCL ERROR|NCCL timeout|local work queue catastrophic error',
    'GPU HW ERROR': r'HW Exception by GPU|GPU Hang|Uncorrectable error|GPU Reset',
    'application exception': (
        r'AssertionError|During handling of the above exception|'
        r'triggered the following exception|RuntimeError|Python error: Aborted'
    ),
    'ROCm error': (
        r'FAILED_PRECONDITION: No visible GPU devices|'
        r'failed call to hipInit: HIP_ERROR_NoDevice|'
        r'librocm reported version is: NOT_FOUND'
    ),
    'Python error': r'ModuleNotFoundError: No module named|Fatal Python error:',
    'resource error': (
        r'RESOURCE_EXHAUSTED: Out of memory|failed: RESOURCE_EXHAUSTED|'
        r'urllib.error.URLError|ConnectionRefusedError|HSA_STATUS_ERROR_OUT_OF_RESOURCES'
    ),
    'serving error': (
        r'Service Unavailable|No decode workers available|No prefill workers available|'
        r'Please check if decode servers are configured and healthy|'
        r'Please check if prefill servers are configured and healthy|'
        r'Cannot access gated repo|You must have access to it and be authenticated'
    ),
}

SGLANG_KV_TRANSFER_PATTERNS = {
    'kv transfer': r'KVTransfer|kv_transfer|kv cache|TransferEngine|mooncake',
    'disaggregation': r'disaggregat',
    'rdma': r'\bRDMA\b|ibv_|NCCL timeout',
    'pd workers': (
        r'No decode workers available|No prefill workers available|'
        r'decode servers are configured|prefill servers are configured'
    ),
}


def _sglang_exec_text(result, host):
    if isinstance(result, str):
        return result
    value = (result or {}).get(host, '')
    return value if isinstance(value, str) else (value or {}).get('output', '') or ''


_LOG_SCANNED_MARKER = '__CVS_LOG_SCANNED__'
_LOG_MISSING_PREFIX = '__CVS_MISSING_LOG__:'


def grep_sglang_log(host, path, patterns, exec_log_command):
    """Return ``grep -niE -C 2`` output for ``path`` on ``host``.

    A completed read ends with ``__CVS_LOG_SCANNED__``. grep exits 1 when the
    file has no hits; only that and exit 0 count as a read. A missing file
    prints ``__CVS_MISSING_LOG__`` instead.
    """
    combined = '|'.join(f'({pattern})' for pattern in patterns.values() if pattern)
    quoted_path = shlex.quote(path)
    scanned = shlex.quote(_LOG_SCANNED_MARKER)
    missing = shlex.quote(f'{_LOG_MISSING_PREFIX}{path}')
    command = (
        f"if test -f {quoted_path}; then "
        f"grep -niE -C 2 -- {shlex.quote(combined)} {quoted_path} || rc=$?; "
        f"if [ \"${{rc:-0}}\" -le 1 ]; then echo {scanned}; fi; "
        f"else echo {missing}; fi"
    )
    return _sglang_exec_text(exec_log_command(host, command), host)


def _log_scan_result(text):
    lines = (text or '').splitlines()
    missing = next((line for line in lines if line.startswith(_LOG_MISSING_PREFIX)), '')
    scanned = any(line.strip() == _LOG_SCANNED_MARKER for line in lines)
    body = '\n'.join(line for line in lines if line.strip() != _LOG_SCANNED_MARKER)
    return missing, scanned, body


def _unread_log_excerpt(text):
    excerpt = (text or '').strip().replace('\n', ' ')
    if len(excerpt) > 300:
        excerpt = excerpt[:300] + '...'
    return excerpt or 'empty output'


def log_sglang_log_matches(targets, exec_log_command, patterns, heading="SGLang log matches"):
    """Grep ``targets`` and write hits into the current test log (no fail_test)."""
    for host, path, role in targets:
        missing, scanned, body = _log_scan_result(grep_sglang_log(host, path, patterns, exec_log_command))
        if missing:
            log.warning("SGLang %s log is missing on %s: %s", role, host, path)
            continue
        if not scanned:
            log.warning("SGLang %s log on %s was not read: %s", role, host, path)
            continue
        stripped = body.strip()
        if stripped:
            log.info("%s (%s / %s / %s):\n%s", heading, role, host, path, stripped)
        else:
            log.info("%s (%s / %s): no matching lines", heading, role, host)


def scan_sglang_error_logs(
    targets,
    exec_log_command,
    error_patterns=None,
    ignore_error_patterns=None,
):
    """Scan explicit ``(host, path, role)`` targets once after inference."""
    patterns = error_patterns or SGLANG_ERROR_PATTERNS
    ignore_res = [re.compile(pattern, re.I) for pattern in (ignore_error_patterns or {}).values() if pattern]
    all_clean = True

    for host, path, role in targets:
        text = grep_sglang_log(host, path, patterns, exec_log_command)
        missing, scanned, body = _log_scan_result(text)

        if missing:
            fail_test(f"SGLang {role} log is missing on {host}: {path}")
            all_clean = False
            continue
        if not scanned:
            fail_test(f"SGLang {role} log on {host} was not read ({path}): {_unread_log_excerpt(text)}")
            all_clean = False
            continue

        hits = []
        for line in body.splitlines():
            if ignore_res and any(ignore_re.search(line) for ignore_re in ignore_res):
                continue
            for name, pattern in patterns.items():
                if pattern and re.search(pattern, line, re.I):
                    if name not in hits:
                        hits.append(name)
                    break

        if hits:
            log.error(
                "SGLang error matches in %s log on %s (%s):\n%s",
                role,
                host,
                path,
                body.rstrip(),
            )
            fail_test(f"SGLang {role} log on {host} contains error signatures: {', '.join(hits)} ({path})")
            all_clean = False

    return all_clean


def launch_script_start_cmd(script_path, script_body, env_script, log_path):
    """Quoted ``bash -c`` that writes, chmods, sources env, and nohups a launch script."""
    log_dir = os.path.dirname(log_path) or '.'
    body = script_body if script_body.endswith('\n') else script_body + '\n'
    return "bash -c " + shlex.quote(
        f"cat > {shlex.quote(script_path)} <<'EOF'\n{body}EOF\n"
        f"chmod 755 {shlex.quote(script_path)}\n"
        f"mkdir -p {shlex.quote(log_dir)}\n"
        f"source {shlex.quote(env_script)}\n"
        f"nohup bash {shlex.quote(script_path)} > {shlex.quote(log_path)} 2>&1 &"
    )


def stage_and_start_launch_script(exec_in_container, hosts, script_path, script_body, env_script, log_path):
    """Stage ``script_body`` on ``hosts`` and start it in the background."""
    return exec_in_container(
        launch_script_start_cmd(script_path, script_body, env_script, log_path),
        hosts=as_node_list(hosts),
    )


_SGLANG_CLI_PROBE_MARKER = "CVS_SGLANG_CLI"

# Reads the image itself rather than running ``--help`` so the probe does not
# initialise torch or a GPU. The cuda-graph check is a text search of
# ``server_args.py`` rather than parsing its argparse setup: the flag names are
# literal strings in that file, importing it would pull in torch, and a missing
# file or a rename makes the search miss, which selects the older flag form.
_SGLANG_CLI_PROBE_SCRIPT = f'''export PYTHONPATH=/sgl-workspace/sglang/python:${{PYTHONPATH:-}}
python3 - <<'PY'
import importlib.util
import json
import shutil


def find(name):
    try:
        return importlib.util.find_spec(name)
    except ImportError:
        return None


server_args = find("sglang.srt.server_args")
split_cuda_graph = False
if server_args is not None and server_args.origin:
    with open(server_args.origin, encoding="utf-8") as handle:
        split_cuda_graph = "--disable-decode-cuda-graph" in handle.read()
print("{_SGLANG_CLI_PROBE_MARKER} " + json.dumps({{
    "split_cuda_graph_flags": split_cuda_graph,
    "sgl_router": shutil.which("sgl-router") is not None,
    "benchmark_serving_module": find("sglang.benchmark.serving") is not None,
}}))
PY
'''

# Used when the probe cannot read the image: the newest image generation, which
# is the one the shipped sample configs name.
SGLANG_CLI_LATEST = {
    "split_cuda_graph_flags": True,
    "sgl_router": True,
    "benchmark_serving_module": True,
}

# The probe script prints its result as one line of flat JSON, which keeps this
# non-greedy match valid; a nested or multi-line payload would need a new pattern.
_SGLANG_CLI_PROBE_RE = re.compile(rf"{_SGLANG_CLI_PROBE_MARKER} (\{{.*?\}})")


def parse_sglang_cli_probe(out_dict):
    """Return the CLI feature dict from the first host whose probe output parses, else ``None``."""
    for text in (out_dict or {}).values():
        match = _SGLANG_CLI_PROBE_RE.search(str(text or ''))
        if not match:
            continue
        try:
            reported = json.loads(match.group(1))
        except ValueError:
            continue
        return {key: bool(reported.get(key, default)) for key, default in SGLANG_CLI_LATEST.items()}
    return None


def probe_sglang_cli(exec_in_container, hosts):
    """Detect which command-line generation the SGLang image in the container supports.

    Older images use ``--disable-cuda-graph``, ``sglang_router.launch_router`` and
    ``sglang.bench_serving``; newer ones split the cuda-graph flag, ship ``sgl-router``
    and move the benchmark to ``sglang.benchmark.serving``.
    """
    cmd = "bash -c " + shlex.quote(_SGLANG_CLI_PROBE_SCRIPT)
    # The transports raise their own exception types (SSH, HTTP, container
    # runtime), so any failure here is treated as "could not detect".
    try:
        cli = parse_sglang_cli_probe(exec_in_container(cmd, hosts=as_node_list(hosts), timeout=120))
    except Exception as exc:
        log.warning('SGLang CLI probe failed on %s: %s', hosts, exc)
        cli = None
    if cli is None:
        log.warning('Could not detect the SGLang CLI in the container; assuming the newest image layout')
        return dict(SGLANG_CLI_LATEST)
    log.info('Detected SGLang CLI features: %s', cli)
    return cli


# Each accepted config value maps to the boolean the command builders branch on.
# A value outside these sets is rejected rather than passed through, because the
# launch and benchmark flag forms are tied to exactly these two generations.
_SGLANG_ROUTER_BINARIES = {"sgl-router": True, "sglang_router.launch_router": False}
_SGLANG_BENCHMARK_MODULES = {"sglang.benchmark.serving": True, "sglang.bench_serving": False}
_SGLANG_CLI_CONFIG_KEYS = ("split_cuda_graph_flags", "router_binary", "benchmark_module")


def parse_sglang_cli_config(section):
    """Validate a config ``sglang_cli`` object and return the CLI feature dict.

    All of ``split_cuda_graph_flags``, ``router_binary`` and ``benchmark_module``
    are required, so a config either names every CLI form or none of them.
    """
    if not isinstance(section, Mapping):
        raise ValueError(f"sglang_cli must be an object, got {type(section).__name__}")
    missing = [key for key in _SGLANG_CLI_CONFIG_KEYS if key not in section]
    unknown = sorted(set(section) - set(_SGLANG_CLI_CONFIG_KEYS))
    if missing or unknown:
        raise ValueError(f"sglang_cli requires {list(_SGLANG_CLI_CONFIG_KEYS)}; missing {missing}, unknown {unknown}")
    if not isinstance(section["split_cuda_graph_flags"], bool):
        raise ValueError(
            f"sglang_cli.split_cuda_graph_flags must be true or false, got {section['split_cuda_graph_flags']!r}"
        )
    router = section["router_binary"]
    if router not in _SGLANG_ROUTER_BINARIES:
        raise ValueError(f"sglang_cli.router_binary must be one of {list(_SGLANG_ROUTER_BINARIES)}, got {router!r}")
    benchmark = section["benchmark_module"]
    if benchmark not in _SGLANG_BENCHMARK_MODULES:
        raise ValueError(
            f"sglang_cli.benchmark_module must be one of {list(_SGLANG_BENCHMARK_MODULES)}, got {benchmark!r}"
        )
    return {
        "split_cuda_graph_flags": section["split_cuda_graph_flags"],
        "sgl_router": _SGLANG_ROUTER_BINARIES[router],
        "benchmark_serving_module": _SGLANG_BENCHMARK_MODULES[benchmark],
    }


_NOT_PROBED = object()


def resolve_sglang_cli(owner, hosts):
    """Return the CLI features for ``owner``, from config when set, else by probing once.

    ``inf_dict['sglang_cli']`` takes precedence and skips the container probe.
    """
    # Only the first call's ``hosts`` are probed. That is correct because the
    # orchestrator starts every node's container from the single ``container.image``,
    # so prefill, decode, proxy and benchmark nodes always share one image. If roles
    # ever get separate images, cache per role instead of per owner.
    cli = getattr(owner, '_sglang_cli', _NOT_PROBED)
    if cli is _NOT_PROBED:
        configured = (getattr(owner, 'inf_dict', None) or {}).get('sglang_cli')
        if configured is None:
            cli = probe_sglang_cli(owner._container_exec, hosts)
        else:
            cli = parse_sglang_cli_config(configured)
            log.info('Using SGLang CLI features from config: %s', cli)
        owner._sglang_cli = cli
    return cli


def cuda_graph_flags(cli):
    if cli["split_cuda_graph_flags"]:
        return "--disable-decode-cuda-graph --disable-prefill-cuda-graph"
    return "--disable-cuda-graph"


def benchmark_serving_module(cli):
    return "sglang.benchmark.serving" if cli["benchmark_serving_module"] else "sglang.bench_serving"


def random_length_flags(cli):
    """Return the ``(input, output)`` length flags for the benchmark module in use."""
    if cli["benchmark_serving_module"]:
        return "--random-input-len", "--random-output-len"
    return "--random-input", "--random-output"


def server_ready_schedule(inf_dict):
    """The wait before the first readiness poll and the iteration count for ``poll_for_server_ready``.

    ``server_ready_s`` unset keeps 120 s and 16 iterations. The poll loop runs one
    fewer poll than its iteration count, every 120 s.
    """
    total = inf_dict.get("server_ready_s")
    if total in (None, ""):
        return SERVER_READY_FIRST_WAIT_S, SERVER_READY_ITERATIONS
    first, polls = poll_schedule(int(total), SERVER_READY_FIRST_WAIT_S, SERVER_READY_POLL_INTERVAL_S)
    return first, polls + 1


def textwrap_for_yml(msg_string: str) -> str:
    return '\n'.join([m.lstrip() for m in msg_string.split('\n')])


def as_node_list(value) -> list:
    """Normalize cluster JSON node field to a list of host strings."""
    if isinstance(value, str):
        return [value]
    return list(value)


def resolve_single_execution_hosts(cluster_dict):
    """First ``cluster.json`` node only; extra hosts are ignored."""
    hosts = [host for host in (cluster_dict.get("node_dict") or {}) if host]
    if not hosts:
        raise ValueError("sglang_single requires at least one host in cluster node_dict")
    return hosts[:1]


def resolve_distributed_execution_hosts(cluster_dict, inference):
    """First ``nnodes`` hosts from ``cluster.json``; rank-0 is master and benchmark.

    Ignores ``server_node_list`` and ``benchmark_serv_node``. Fails if ``nnodes``
    is larger than the cluster.
    """
    hosts = [host for host in (cluster_dict.get("node_dict") or {}) if host]
    nnodes = int(inference.get("nnodes") or 0)
    if nnodes < 2:
        raise ValueError(f"sglang_distributed requires nnodes >= 2, got {nnodes}")
    if len(hosts) < nnodes:
        raise ValueError(f"sglang_distributed requests {nnodes} nodes but cluster.json only has {len(hosts)}")
    return hosts[:nnodes]


WIDE_EP_FLAG = "enable_wideEP"
WIDE_EP_REQUIRED_KEYS = (
    "tensor_parallelism",
    "pipeline_parallelism",
    "expert_parallelism",
    "attn_data_parallelism",
)
WIDE_EP_ONLY_KEYS = ("expert_parallelism", "attn_data_parallelism", "deepep_mode")
WIDE_EP_DEEPEP_MODES = ("normal", "low_latency", "auto")
WIDE_EP_A2A_FLAG = "--moe-a2a-backend"
WIDE_EP_MORI_BACKEND = "mori"
# The launcher derives these from the layout fields; an add_flags copy would override the validated layout.
# --model-path is listed because it sets the same server argument as the launcher's --model.
WIDE_EP_LAUNCHER_FLAGS = (
    "--model",
    "--model-path",
    "--tp-size",
    "--pp-size",
    "--ep-size",
    "--dp-size",
    "--attn-dp-size",
    "--enable-dp-attention",
    "--deepep-mode",
    "--nnodes",
    "--node-rank",
    "--dist-init-addr",
    "--mem-fraction-static",
)
WIDE_EP_PREFLIGHT_MARKER = "WIDE_EP_PREFLIGHT="

_WIDE_EP_PROBE_PY = (
    "import json, os, sys\n"
    "model, check_mori = sys.argv[1], sys.argv[2] == '1'\n"
    "out = {}\n"
    "try:\n"
    "    import torch\n"
    "    out['gpus'] = torch.cuda.device_count()\n"
    "except (ImportError, OSError, RuntimeError) as exc:\n"
    "    out['gpus_error'] = '%s: %s' % (type(exc).__name__, exc)\n"
    "if check_mori:\n"
    "    try:\n"
    "        import mori\n"
    "        out['mori'] = str(getattr(mori, '__version__', 'unknown'))\n"
    "    except (ImportError, OSError) as exc:\n"
    "        out['mori_error'] = '%s: %s' % (type(exc).__name__, exc)\n"
    "if model.startswith('/'):\n"
    "    out['model_found'] = os.path.isfile(os.path.join(model, 'config.json'))\n"
    f"print('{WIDE_EP_PREFLIGHT_MARKER}' + json.dumps(out))\n"
)


def wide_ep_enabled(params):
    """True when ``enable_wideEP`` is set to true; a missing or empty flag means false.

    Accepts JSON booleans and the strings ``"true"`` / ``"false"`` (any case). Any other
    value raises ValueError so a typo cannot silently run plain distributed.
    """
    value = params.get(WIDE_EP_FLAG)
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "false"):
        return text == "true"
    raise ValueError(f"{WIDE_EP_FLAG} must be true or false, got {value!r}")


def _cli_flag_name_and_value(entry):
    """Split one ``add_flags`` entry (``--flag value`` or ``--flag=value``) into name and value."""
    parts = entry.replace("=", " ", 1).split(None, 1)
    if not parts:
        return "", None
    return parts[0], (parts[1].strip() if len(parts) > 1 else None)


def wide_ep_add_flag_value(params, flag):
    """Last value ``add_flags`` gives ``flag``, or None when the flag is absent or has no value."""
    value = None
    for entry in _normalize_cli_flags(params.get("add_flags")):
        name, flag_value = _cli_flag_name_and_value(entry)
        if name == flag:
            value = flag_value
    return value


def wide_ep_uses_mori(params):
    """True when ``add_flags`` selects MoRI as the all-to-all backend."""
    return (wide_ep_add_flag_value(params, WIDE_EP_A2A_FLAG) or "").lower() == WIDE_EP_MORI_BACKEND


def validate_wide_ep_layout(params, nnodes=None):
    """Reject layouts and flags a wide-EP launch cannot run.

    The expert group must equal the TP world. Attention stays data-parallel
    across those same ranks, and pipeline parallel is not used. Tensor-parallel
    ranks must split evenly across ``nnodes`` (read from ``params`` when not
    passed). ``add_flags`` may not repeat a flag the launcher derives from the
    layout, because it would override the validated sizes. The all-to-all
    backend is an ``add_flags`` entry, not a layout field.
    """
    prefix = f"sglang_distributed with {WIDE_EP_FLAG}"
    missing = [key for key in WIDE_EP_REQUIRED_KEYS if params.get(key) in (None, "")]
    if missing:
        raise ValueError(f"{prefix} requires {', '.join(missing)}")
    tp = int(params["tensor_parallelism"])
    pp = int(params["pipeline_parallelism"])
    ep = int(params["expert_parallelism"])
    attn_dp = int(params["attn_data_parallelism"])
    if pp != 1:
        raise ValueError(f"{prefix} requires pipeline_parallelism 1, got {pp}")
    if ep != tp:
        raise ValueError(
            f"{prefix} requires expert_parallelism == tensor_parallelism, "
            f"got expert_parallelism={ep} tensor_parallelism={tp}"
        )
    if attn_dp != ep:
        raise ValueError(
            f"{prefix} requires attn_data_parallelism == expert_parallelism "
            f"so attention stays data-parallel, got attn_data_parallelism={attn_dp} expert_parallelism={ep}"
        )
    nnodes = params.get("nnodes") if nnodes is None else nnodes
    if nnodes not in (None, ""):
        nnodes = int(nnodes)
        if nnodes < 2:
            raise ValueError(f"{prefix} requires nnodes >= 2, got {nnodes}")
        if tp % nnodes:
            raise ValueError(
                f"{prefix} requires tensor_parallelism to split evenly across nnodes, "
                f"got tensor_parallelism={tp} nnodes={nnodes}"
            )
    deepep_mode = params.get("deepep_mode")
    if deepep_mode not in (None, "") and str(deepep_mode) not in WIDE_EP_DEEPEP_MODES:
        raise ValueError(f"{prefix} needs deepep_mode in {', '.join(WIDE_EP_DEEPEP_MODES)}, got {deepep_mode!r}")
    owned = sorted(
        {
            name
            for name, _ in map(_cli_flag_name_and_value, _normalize_cli_flags(params.get("add_flags")))
            if name in WIDE_EP_LAUNCHER_FLAGS
        }
    )
    if owned:
        raise ValueError(
            f"{prefix} add_flags may not set {', '.join(owned)}; "
            "the launcher derives them from the layout fields in server_params"
        )


def wide_ep_preflight_cmd(model, check_mori):
    """Container command that prints one ``WIDE_EP_PREFLIGHT=<json>`` line: GPUs torch sees,
    whether ``mori`` imports, and whether an absolute ``model`` path holds ``config.json``."""
    probe = shlex.quote(_WIDE_EP_PROBE_PY)
    return f"cd / && python3 -c {probe} {shlex.quote(str(model))} {'1' if check_mori else '0'} 2>&1"


def parse_wide_ep_preflight(output):
    """The JSON object ``wide_ep_preflight_cmd`` printed, or None when the line is missing or unreadable."""
    for line in reversed(str(output or "").splitlines()):
        if line.startswith(WIDE_EP_PREFLIGHT_MARKER):
            try:
                parsed = json.loads(line[len(WIDE_EP_PREFLIGHT_MARKER) :])
            except ValueError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


WIDE_EP_DP_ATTENTION_MARKER = "WIDE_EP_DP_ATTENTION="
WIDE_EP_DP_ATTENTION_FORMS = ("attn-dp-size", "enable-dp-attention")
# Newer SGLang removed --enable-dp-attention in favor of --attn-dp-size, and older images
# reject the newer flag. The image's own --help lists what its parser accepts, so the
# launch asks it rather than assuming either generation.
WIDE_EP_DP_ATTENTION_CMD = "bash -c " + shlex.quote(
    "help=$(python3 -m sglang.launch_server --help 2>&1); "
    'case "$help" in '
    f"*--attn-dp-size*) echo {WIDE_EP_DP_ATTENTION_MARKER}attn-dp-size ;; "
    f"*--enable-dp-attention*) echo {WIDE_EP_DP_ATTENTION_MARKER}enable-dp-attention ;; "
    f"*) echo {WIDE_EP_DP_ATTENTION_MARKER}unknown ;; "
    "esac"
)


def parse_wide_ep_dp_attention(out_dict):
    """The attention data-parallel flag form from ``WIDE_EP_DP_ATTENTION_CMD`` output, or None when unreadable."""
    for text in (out_dict or {}).values():
        for line in str(text or "").splitlines():
            if line.startswith(WIDE_EP_DP_ATTENTION_MARKER):
                form = line[len(WIDE_EP_DP_ATTENTION_MARKER) :].strip()
                if form in WIDE_EP_DP_ATTENTION_FORMS:
                    return form
    return None


def wide_ep_dp_attention_lines(form, attn_dp):
    """Launch-flag lines that set attention data parallelism to ``attn_dp`` in the ``form`` the image takes."""
    if form == "attn-dp-size":
        return f"    --attn-dp-size {attn_dp} \\\n"
    return f"    --dp-size {attn_dp} \\\n    --enable-dp-attention \\\n"


def wide_ep_preflight_failures(out_dict, *, tp, nnodes, model, check_mori):
    """Failure messages from per-node ``wide_ep_preflight_cmd`` output; empty when every node passes.

    Each node must expose ``tp // nnodes`` GPUs, import ``mori`` when ``check_mori`` is set, and
    hold the model directory when ``model`` is an absolute path.
    """
    gpus_per_node = int(tp) // int(nnodes)
    failures = []
    for node, output in out_dict.items():
        probe = parse_wide_ep_preflight(output)
        if probe is None:
            failures.append(f"{node}: preflight probe printed no result: {str(output or '').strip()[-300:]!r}")
            continue
        if "gpus_error" in probe:
            failures.append(f"{node}: could not count GPUs ({probe['gpus_error']})")
        elif int(probe.get("gpus", 0)) < gpus_per_node:
            failures.append(
                f"{node}: sees {probe.get('gpus', 0)} GPUs, wide-EP tensor_parallelism={tp} over "
                f"nnodes={nnodes} needs {gpus_per_node} per node"
            )
        if check_mori:
            if "mori_error" in probe:
                failures.append(
                    f"{node}: MoRI is not importable in the container ({probe['mori_error']}); "
                    f"the image must ship the mori package for {WIDE_EP_A2A_FLAG} {WIDE_EP_MORI_BACKEND}"
                )
            elif "mori" not in probe:
                failures.append(f"{node}: MoRI check did not run")
        if probe.get("model_found") is False:
            failures.append(f"{node}: model directory {model} has no config.json inside the container")
    return failures


def assign_disagg_pd_roles(hosts, nnodes):
    """Split hosts into equal prefill/decode groups.

    Rank-0 is prefill coordinator, proxy router, and benchmark. Rank-1 is decode
    coordinator. Remaining hosts are split in half (prefill first, then decode).
    """
    nnodes = int(nnodes or 0)
    if nnodes < 2:
        raise ValueError(f"sglang_disagg requires nnodes >= 2, got {nnodes}")
    if nnodes % 2:
        raise ValueError(f"sglang_disagg requires an even nnodes so prefill and decode counts match, got {nnodes}")
    selected = [host for host in hosts if host]
    if len(selected) < 2:
        raise ValueError(f"sglang_disagg requires at least 2 cluster.json hosts, got {len(selected)}")
    if len(selected) < nnodes:
        raise ValueError(f"sglang_disagg requests {nnodes} nodes but the cluster only has {len(selected)}")
    selected = selected[:nnodes]
    remaining = selected[2:]
    extra = len(remaining) // 2
    prefill = [selected[0]] + remaining[:extra]
    decode = [selected[1]] + remaining[extra:]
    return {
        "hosts": selected,
        "prefill_node_list": prefill,
        "decode_node_list": decode,
        "proxy_router_node": selected[0],
        "benchmark_serv_node": selected[0],
        "prefill_coordinator_addr": selected[0],
        "decode_coordinator_addr": selected[1],
    }


def resolve_disagg_execution_roles(cluster_dict, inference):
    """PD roles from the first ``nnodes`` hosts in ``cluster.json``."""
    hosts = [host for host in (cluster_dict.get("node_dict") or {}) if host]
    if len(hosts) < 2:
        raise ValueError(f"sglang_disagg requires at least 2 cluster.json hosts, got {len(hosts)}")
    return assign_disagg_pd_roles(hosts, inference.get("nnodes"))


def stamp_disagg_roles(inference, roles):
    inference["_execution_hosts"] = list(roles["hosts"])
    for key in _DISAGG_PINNED_ROLE_KEYS:
        inference[key] = roles[key]


def resolve_server_node_list(inf_dict: Mapping[str, Any]) -> list[str]:
    """Hosts for unified multi-node SGLang (not PD disagg).

    Resolution order:
    1. ``server_node_list`` when set.
    2. Union of ``prefill_node_list`` and ``decode_node_list`` (stable order).
    """
    explicit = inf_dict.get('server_node_list')
    if explicit:
        return as_node_list(explicit)
    seen: list[str] = []
    for key in ('prefill_node_list', 'decode_node_list'):
        for host in as_node_list(inf_dict.get(key) or []):
            if host not in seen:
                seen.append(host)
    if not seen:
        raise ValueError(
            'sglang_distributed requires server_node_list or at least one of '
            'prefill_node_list / decode_node_list in the inference config'
        )
    return seen


def resolve_distributed_client_host(
    inf_dict: Mapping[str, Any],
    *,
    rank0_node: str,
    benchmark_serv_node: str,
) -> str:
    """HTTP target for bench/smoke/lm-eval when the unified server spans multiple nodes."""
    explicit = inf_dict.get('client_host')
    if explicit:
        return str(explicit)
    if benchmark_serv_node == rank0_node:
        return '127.0.0.1'
    return rank0_node


def resolve_client_host(inf_dict: Mapping[str, Any], *, unified_server: bool = False) -> str:
    """HTTP target for smoke/bench/lm-eval clients running inside a container."""
    explicit = inf_dict.get('client_host')
    if explicit:
        return str(explicit)
    if unified_server:
        return '127.0.0.1'
    proxy = as_node_list(inf_dict['proxy_router_node'])[0]
    bench = as_node_list(inf_dict['benchmark_serv_node'])[0]
    if proxy == bench:
        return '127.0.0.1'
    return proxy


def _normalize_key_value_list(raw: Any, field_name: str) -> list[str]:
    """Normalize ``add_export_env`` entries to ``KEY=VALUE`` strings."""
    if raw is None:
        return []
    if isinstance(raw, dict):
        return [f'{k}={v}' for k, v in raw.items()]
    if isinstance(raw, list):
        out: list[str] = []
        for item in raw:
            line = str(item).strip()
            if not line:
                continue
            if line.startswith('export '):
                line = line[7:].strip()
            out.append(line)
        return out
    raise ValueError(f'{field_name} must be a list or dict, got {type(raw).__name__}')


def _normalize_cli_flags(raw: Any) -> list[str]:
    """Normalize ``add_flags`` entries to extra ``launch_server`` CLI tokens."""
    if raw is None:
        return []
    if isinstance(raw, str):
        line = raw.strip()
        return [line] if line else []
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    raise ValueError(f'add_flags must be a list or str, got {type(raw).__name__}')


def long_context_requested(value):
    """True for JSON true and for the string forms users paste into configs."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes', 'on')
    if isinstance(value, int):
        return value == 1
    return False


def _long_context_cli_flags(bp_dict, *, include_chunked_prefill=True):
    """Build server flags required by an activated long-context workload.

    Chunked-prefill caps apply only to prefill (or unified) servers. Decode still
    needs ``--context-length`` so it can hold the transferred KV cache.
    """
    if not long_context_requested(bp_dict.get('lng_ctx_activate')):
        return []

    context_length = bp_dict.get('context_length')
    if context_length in (None, ''):
        raise ValueError('context_length is required when lng_ctx_activate is true')
    flags = [f'--context-length {context_length}']
    if not include_chunked_prefill:
        return flags

    chunked_prefill_size = bp_dict.get('chunked_prefill_size')
    if chunked_prefill_size in (None, ''):
        raise ValueError('chunked_prefill_size is required when lng_ctx_activate is true')
    flags.append(f'--chunked-prefill-size {chunked_prefill_size}')

    max_prefill_tokens = bp_dict.get('max_prefill_tokens')
    if max_prefill_tokens not in (None, ''):
        flags.append(f'--max-prefill-tokens {max_prefill_tokens}')
    return flags


def hsa_force_fine_grain_pcie(inf_dict):
    """``HSA_FORCE_FINE_GRAIN_PCIE`` from config, otherwise ``1``.

    Container ``runtime.args.env`` is copied onto ``hsa_force_fine_grain_pcie``
    and ``container_config.env_dict``. A blank value is treated as unset so the
    in-container export still has a concrete flag.
    """
    raw = None
    if inf_dict:
        raw = inf_dict.get('hsa_force_fine_grain_pcie')
        if raw is None or str(raw).strip() == '':
            env = (inf_dict.get('container_config') or {}).get('env_dict') or {}
            raw = env.get('HSA_FORCE_FINE_GRAIN_PCIE')
    if raw is None or str(raw).strip() == '':
        return '1'
    return str(raw).strip()


def model_requires_hf_download(model):
    """Hub ids are fetched inside the container; an absolute path is already local."""
    text = str(model or '').strip()
    return bool(text) and not text.startswith('/')


def hf_token_export_line(token_file, model=''):
    """Export ``HF_TOKEN`` by reading ``token_file`` inside the container.

    The secret stays in that file. Embedding it in the shell command would
    print it, because the orchestrator logs the full command.

    A downloaded model exits when the file is missing or empty, so a gated
    download does not continue with a blank token.
    """
    path = str(token_file or '').strip()
    if not model_requires_hf_download(model):
        if not path:
            return 'export HF_TOKEN=\n'
        quoted = shlex.quote(path)
        return (
            f"if [ -f {quoted} ]; then export HF_TOKEN=\"$(tr -d '[:space:]' < {quoted})\"; else export HF_TOKEN=; fi\n"
        )
    if not path:
        return (
            'echo "HF token file is not configured. Set paths.hf_token_file. '
            'This model is downloaded from Hugging Face inside the container, '
            'and the token is read on this node." >&2\n'
            'exit 1\n'
        )
    quoted = shlex.quote(path)
    return (
        f"if [ ! -s {quoted} ]; then "
        f"echo \"HF token file missing or empty inside the container: {quoted}. "
        f"The token is read on this node, not on the machine running CVS.\" >&2; "
        f"exit 1; "
        f"fi\n"
        f"export HF_TOKEN=\"$(tr -d '[:space:]' < {quoted})\"\n"
    )


def require_hf_token_on_nodes(orch, token_file, model, hosts=None):
    """Fail when a downloaded model has no token file inside the container.

    The launch script reads the file on the server nodes, so the check runs there.
    """
    if not model_requires_hf_download(model):
        return
    path = str(token_file or '').strip()
    model_text = str(model or '').strip()
    if not path:
        fail_test(
            "HF token file is not configured. Set paths.hf_token_file. "
            f"Model {model_text} is downloaded from Hugging Face inside the container, "
            "and the token is read on each server node."
        )
        return
    quoted = shlex.quote(path)
    node_hosts = as_node_list(hosts) if hosts is not None else None
    kwargs = {"detailed": True, "timeout": 30}
    if node_hosts is not None:
        kwargs["hosts"] = node_hosts
    result = orch.exec(f"test -s {quoted}", **kwargs) or {}
    missing = []
    seen = set()
    for host, info in result.items():
        seen.add(str(host))
        code = info.get("exit_code") if isinstance(info, dict) else None
        if code != 0:
            missing.append(str(host))
    if node_hosts is not None:
        for host in node_hosts:
            if str(host) not in seen:
                missing.append(str(host))
    if not result or missing:
        where = ", ".join(missing) if missing else "no node returned a result"
        fail_test(
            f"HF token file {path} is missing or empty inside the container on {where}. "
            f"Model {model_text} is downloaded from Hugging Face, and the token is read "
            "on each server node, not on the machine running CVS."
        )


def _without_hf_token_assignments(entries):
    kept = []
    for entry in entries:
        key = str(entry).split('=', 1)[0].strip()
        if key == 'HF_TOKEN':
            continue
        kept.append(entry)
    return kept


def add_export_env_block(bp_dict: Mapping[str, Any], indent: str = '                      ') -> str:
    """Shell ``export`` lines from ``bp_dict['add_export_env']``."""
    env = _without_hf_token_assignments(_normalize_key_value_list(bp_dict.get('add_export_env'), 'add_export_env'))
    return '\n'.join(f'{indent}export {entry}' for entry in env)


def add_cli_flags_block(bp_dict, indent='                              ', *, include_chunked_prefill=True):
    """Extra ``launch_server`` CLI flag lines from ``bp_dict['add_flags']``."""
    flags = _normalize_cli_flags(bp_dict.get('add_flags')) + _long_context_cli_flags(
        bp_dict, include_chunked_prefill=include_chunked_prefill
    )
    if not flags:
        return ''
    return '\n'.join(f'{indent}{flag} \\' for flag in flags)


def first_float(pattern: str, text: str):
    m = re.search(pattern, text, re.I)
    return m.group(1) if m else None


def _is_sglang_latency_metric(metric_name: str) -> bool:
    name = metric_name.lower()
    return 'ms' in name or 'latency' in name


def _is_sglang_higher_is_better_metric(metric_name: str) -> bool:
    if _is_sglang_latency_metric(metric_name):
        return False
    name = metric_name.lower()
    return any(
        token in name
        for token in (
            'throughput',
            'goodput',
            'mfu',
            'request_throughput',
        )
    )


def normalize_sglang_threshold_spec(metric_name: str, spec: Any) -> dict[str, Any]:
    """Map threshold JSON specs (or legacy flat floats) to evaluate_all kinds."""
    if isinstance(spec, dict) and spec.get('kind'):
        return spec
    value = float(spec['value'] if isinstance(spec, dict) and 'value' in spec else spec)
    if _is_sglang_latency_metric(metric_name):
        return {'kind': 'max_ms', 'value': value}
    if _is_sglang_higher_is_better_metric(metric_name):
        kind = 'min_tok_s' if 'throughput' in metric_name.lower() else 'min'
        return {'kind': kind, 'value': value}
    return {'kind': 'min', 'value': value}


def coerce_sglang_actual(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def first_output(out_dict: dict) -> str:
    if not out_dict:
        return ""
    return next(iter(out_dict.values())) or ""


def normalize_hosts(hosts) -> list[str]:
    """Normalize cluster JSON node field to a list of host strings."""
    if hosts is None:
        return []
    return as_node_list(hosts)


def thresholds_from_expected(expected_result_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {metric: normalize_sglang_threshold_spec(metric, spec) for metric, spec in expected_result_dict.items()}


def perf_enforce_thresholds(bp_dict: Mapping[str, Any] | None) -> bool:
    """Read performance gating flag from ``inference_tests.bench_serv_random``."""
    if not bp_dict:
        return True
    bench = (bp_dict.get("inference_tests") or {}).get("bench_serv_random") or {}
    raw = bench.get("enforce_thresholds", True)
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "no")
    return bool(raw)


def node_threshold_actuals(
    inference_results_dict: dict[str, dict[str, Any]],
    node: str,
    thresholds: dict[str, dict[str, Any]],
) -> dict[str, float | None]:
    return {
        metric: coerce_sglang_actual(value)
        for metric, value in inference_results_dict[node].items()
        if metric in thresholds
    }


def metric_threshold_violation(
    metric: str,
    actuals: dict[str, float | None],
    spec: dict[str, Any],
) -> str | None:
    if metric not in actuals:
        return f"{metric}: missing from actuals"
    if actuals[metric] is None:
        return f"{metric}: value is None (metric unavailable for this run)"
    spec_with_actuals = dict(spec)
    if spec.get("kind") == "min_ratio":
        spec_with_actuals["_actuals"] = actuals
    return _check_one(metric, actuals[metric], spec_with_actuals)


def finalize_inference_verification(host_exec: Callable[..., dict]) -> dict:
    end_time = host_exec('date +"%a %b %e %H:%M"')
    time.sleep(2)
    return end_time


def verify_inference_results(
    inference_results_dict: dict[str, dict[str, Any]],
    expected_result_dict: dict[str, Any],
    host_exec: Callable[..., dict],
    *,
    test_name: str = "",
    enforce_thresholds: bool = True,
) -> dict:
    thresholds = thresholds_from_expected(expected_result_dict)
    if enforce_thresholds:
        for node in inference_results_dict:
            actuals = node_threshold_actuals(inference_results_dict, node, thresholds)
            try:
                evaluate_all(actuals, thresholds)
            except ThresholdViolation as exc:
                for msg in exc.violations:
                    fail_test(f"FAIL - {msg}")
    return finalize_inference_verification(host_exec)


def verify_inference_results_subtests(
    inference_results_dict: dict[str, dict[str, Any]],
    expected_result_dict: dict[str, Any],
    host_exec: Callable[..., dict],
    subtests,
    test_name: str,
    *,
    lifecycle=None,
    report_nodeid=None,
    enforce_thresholds: bool = True,
) -> tuple[bool, dict]:
    """Verify each metric on each node as its own pytest subtest."""
    thresholds = thresholds_from_expected(expected_result_dict)
    all_passed = bool(inference_results_dict)
    if lifecycle is not None and report_nodeid:
        metric_rows: list[dict[str, Any]] = []
        lifecycle.perf_metric_rows[report_nodeid] = metric_rows
    else:
        metric_rows = None

    for node in inference_results_dict:
        actuals = node_threshold_actuals(inference_results_dict, node, thresholds)
        if enforce_thresholds and not actuals:
            all_passed = False
        for metric, spec in thresholds.items():
            if enforce_thresholds:
                violation = metric_threshold_violation(metric, actuals, spec)
                status = 'pass' if violation is None else 'fail'
            else:
                violation = None
                status = 'pass' if metric in actuals else 'fail'
                if metric not in actuals:
                    all_passed = False
            if metric_rows is not None:
                metric_rows.append(
                    {
                        'node': node,
                        'metric': metric,
                        'status': status,
                    }
                )
            if violation is not None:
                all_passed = False
            with subtests.test(test_name=test_name, node=node, metric=metric):
                if enforce_thresholds and violation is not None:
                    pytest.fail(violation)

    return all_passed, finalize_inference_verification(host_exec)


_BENCH_METRIC_PATTERNS: tuple[tuple[str, str], ...] = (
    (r'Successful requests:\s+([0-9]+)', 'successful_requests'),
    (r'Benchmark duration\s+\(s\):\s+([0-9\.]+)', 'benchmark_duration'),
    (r'Total input tokens:\s+([0-9\.]+)', 'total_input_tokens'),
    (r'Total generated tokens:\s+([0-9\.]+)', 'total_generated_tokens'),
    (r'Request throughput \(req/s\):\s+([0-9\.]+)', 'request_throughput_per_sec'),
    (r'Output token throughput \(tok/s\):\s+([0-9\.]+)', 'output_throughput_per_sec'),
    (r'Mean TTFT \(ms\):\s+([0-9\.]+)', 'mean_ttft_ms'),
    (r'Median TTFT \(ms\):\s+([0-9\.]+)', 'median_ttft_ms'),
    (r'P99 TTFT \(ms\):\s+([0-9\.]+)', 'p99_ttft_ms'),
    (r'Mean TPOT \(ms\):\s+([0-9\.]+)', 'mean_tpot_ms'),
    (r'Median TPOT \(ms\):\s+([0-9\.]+)', 'median_tpot_ms'),
    (r'P99 TPOT \(ms\):\s+([0-9\.]+)', 'p99_tpot_ms'),
)

_ITL_METRIC_PATTERNS: tuple[tuple[str, str], ...] = (
    (r'Mean ITL \(ms\):\s+([0-9\.]+)', 'mean_itl_ms'),
    (r'Median ITL \(ms\):\s+([0-9\.]+)', 'median_itl_ms'),
    (r'P99 ITL \(ms\):\s+([0-9\.]+)', 'p99_itl_ms'),
)

_E2E_METRIC_PATTERNS: tuple[tuple[str, str], ...] = (
    (r'Mean E2E Latency \(ms\):\s+([0-9\.]+)', 'mean_e2e_latency_ms'),
    (r'Median E2E Latency \(ms\):\s+([0-9\.]+)', 'median_e2e_latency_ms'),
    (r'P99 E2E Latency \(ms\):\s+([0-9\.]+)', 'p99_e2e_latency_ms'),
)


def parse_inference_bench_results(
    out_dict: Mapping[str, str],
    *,
    bench_num_prompts: int | None = None,
    num_gpus_for_per_gpu_throughput: int | None = None,
    include_itl: bool = False,
    include_extended_e2e_percentiles: bool = False,
) -> dict[str, dict[str, Any]]:
    """Parse SGLang benchmark-serving log tail output (``sglang.benchmark.serving`` or the older ``sglang.bench_serving``) into per-node metric dicts."""
    inference_results_dict: dict[str, dict[str, Any]] = {}
    for node, text in out_dict.items():
        inference_results_dict[node] = {}
        for pattern, key in _BENCH_METRIC_PATTERNS:
            match = re.search(pattern, text, re.I)
            if match:
                inference_results_dict[node][key] = match.group(1)
        if include_itl:
            for pattern, key in _ITL_METRIC_PATTERNS:
                match = re.search(pattern, text, re.I)
                if match:
                    inference_results_dict[node][key] = match.group(1)
        for pattern, key in _E2E_METRIC_PATTERNS:
            val = first_float(pattern, text)
            if val:
                inference_results_dict[node][key] = val
        if include_extended_e2e_percentiles:
            for percentile in (90, 95, 99):
                val = first_float(
                    rf'P{percentile} E2E Latency \(ms\):\s+([0-9\.]+)',
                    text,
                )
                if val:
                    inference_results_dict[node][f'p{percentile}_e2e_latency_ms'] = val

        total_req = first_float(r'Total requests:\s+([0-9]+)', text)
        failed_req = first_float(r'Failed requests:\s+([0-9]+)', text)
        succ = inference_results_dict[node].get('successful_requests')
        if total_req:
            inference_results_dict[node]['total_requests'] = total_req
        elif succ is not None and failed_req is not None:
            inference_results_dict[node]['total_requests'] = str(int(succ) + int(failed_req))
        elif succ is not None and bench_num_prompts is not None:
            inference_results_dict[node]['total_requests'] = str(int(bench_num_prompts))
        if succ and inference_results_dict[node].get('total_requests'):
            s, t = int(succ), int(inference_results_dict[node]['total_requests'])
            inference_results_dict[node]['goodput'] = f'{(s / t):.6f}' if t else None

        out_tps = inference_results_dict[node].get('output_throughput_per_sec')
        if out_tps and num_gpus_for_per_gpu_throughput and num_gpus_for_per_gpu_throughput > 0:
            inference_results_dict[node]['output_throughput_per_gpu_per_sec'] = (
                f'{float(out_tps) / num_gpus_for_per_gpu_throughput:.6f}'
            )

    return inference_results_dict


def poll_for_inference_completion(
    fetch_log_tail: Callable[[], dict[str, str]],
    parse_results: Callable[[dict[str, str]], dict[str, dict[str, Any]]],
    *,
    iterations: int = 10,
    waittime_between_iters: int = 60,
    total_timeout: int | None = 3600,
    require_all_nodes: bool = True,
    inference_poll_iterations: int | None = None,
    log_progress: bool = False,
) -> dict[str, Any]:
    """Poll benchmark logs until completion or timeout."""
    time.sleep(60)
    start_time = time.time()
    poll_cap = int(inference_poll_iterations if inference_poll_iterations is not None else iterations)

    def timed_out() -> bool:
        return total_timeout is not None and (time.time() - start_time) >= float(total_timeout)

    completed_pattern = re.compile('Serving Benchmark Result', re.I)

    for itr in range(1, poll_cap + 1):
        if log_progress:
            log.info('Starting iteration %d', itr)

        out_dict = fetch_log_tail()
        node_completion = {node: bool(completed_pattern.search(output or '')) for node, output in out_dict.items()}
        if require_all_nodes:
            all_complete = all(node_completion.values()) if node_completion else False
        else:
            all_complete = any(node_completion.values()) if node_completion else False

        if not all_complete:
            if timed_out():
                msg = f"Timeout while waiting for inference completion after ~{int(time.time() - start_time)}s"
                log.warning("%s", msg)
                return {"status": "timeout", "reason": msg}
            if log_progress:
                log.info('Inference still in progress')
            time.sleep(30 + int(waittime_between_iters))
            continue

        results = parse_results(out_dict)
        if log_progress:
            log.info('Completed Inference, returning !!!')
        return {"status": "success", "results": results}

    if timed_out():
        msg = f"Timeout after maximum iterations ({poll_cap}) and ~{int(time.time() - start_time)}s"
        log.warning("%s", msg)
        return {"status": "timeout", "reason": msg}
    msg = f"Reached iteration cap ({poll_cap}) without completion; still in progress"
    log.warning("%s", msg)
    return {"status": "stuck_in_progress", "reason": msg}


_OPENAI_COMPLETIONS_STEP = "completion_endpoint"


def openai_completions_5xx_or_hang(results, probe_err=None):
    """True when POST /v1/completions hung or returned HTTP 5xx.

    GET /v1/models and POST /v1/chat/completions are ignored: a chat 5xx with a
    200 completions response must not skip later stages.
    """
    if probe_err:
        return True
    if not results or _OPENAI_COMPLETIONS_STEP not in results:
        fail_test(f"OpenAI probe did not report {_OPENAI_COMPLETIONS_STEP!r}: {results!r}")
        return True
    code, _body = results[_OPENAI_COMPLETIONS_STEP]
    try:
        status = int(code)
    except (TypeError, ValueError):
        return True
    return status >= 500


def verify_openai_compatible_endpoints(
    *,
    port: int,
    model_name: str,
    client_host: str,
    log_dir: str,
    exec_probe: Callable[[str, int | None], dict[str, str]],
    probe_host_key: str,
    log_label: str | None = None,
) -> list[str]:
    """Smoke-test OpenAI-compatible HTTP API via an in-container probe script."""
    probe_src = OpenAIProbe.probe_script(port, model_name, host=client_host)
    b64 = base64.b64encode(probe_src.encode('utf-8')).decode('ascii')
    inner = (
        f"mkdir -p {log_dir}/benchmark_node && "
        f"echo {shlex.quote(b64)} | base64 -d > /tmp/openai_mq_probe.py && "
        f"python3 /tmp/openai_mq_probe.py && rm -f /tmp/openai_mq_probe.py"
    )
    if log_label:
        log.info('%s (%s:%r)', log_label, client_host, port)
    else:
        log.info('OpenAI endpoint probe inside container (%s:%r)', client_host, port)
    out_dict = exec_probe("bash -c " + shlex.quote(inner), min(900, 480 + 180))
    raw_out = out_dict.get(probe_host_key) or first_output(out_dict)

    probe_err = None
    results = {}
    if not raw_out or not str(raw_out).strip():
        probe_err = f"OpenAI-compatible probe produced no output on {probe_host_key!r}: {out_dict!r}"
    else:
        lines_out = str(raw_out).strip().splitlines()
        if not lines_out:
            probe_err = f"OpenAI-compatible probe empty lines after strip on node {probe_host_key!r}: {raw_out!r}"
        else:
            last_line = lines_out[-1]
            try:
                parsed = json.loads(last_line)
            except json.JSONDecodeError as exc:
                probe_err = f"OpenAI-compatible probe invalid JSON: {exc!r} raw={raw_out!r}"
            else:
                if not isinstance(parsed, dict):
                    probe_err = f"OpenAI-compatible probe expected JSON object, got {type(parsed).__name__!r}"
                else:
                    for step, val in parsed.items():
                        if isinstance(val, (list, tuple)) and len(val) == 2:
                            results[step] = (int(val[0]), val[1])
                        else:
                            probe_err = f"OpenAI-compatible probe bad shape at {step!r}: {val!r}"
                            break

    completions_5xx_or_hang = openai_completions_5xx_or_hang(results, probe_err)
    if probe_err is not None:
        fail_test(probe_err)
        return [], completions_5xx_or_hang

    OpenAIProbe.log_results(results, log)
    ok, err = OpenAIProbe.check_results(results, port=port, logger=log)
    if not ok:
        fail_test(f"{err}")
        return OpenAIProbe.summarize_results(results, ok, err), completions_5xx_or_hang
    return OpenAIProbe.summarize_results(results, ok, err), completions_5xx_or_hang


def run_lm_eval_benchmark_test(
    bench_key: str,
    *,
    bp_dict: Mapping[str, Any],
    router_serv_port: str,
    client_host: str,
    log_dir: str,
    env_script: str,
    exec_bench: Callable[[str, int | None], dict[str, str]],
) -> Any:
    spec = LM_EVAL_SPECS[bench_key]
    log.info("#================ * * * =========================#")
    log.info("lm-eval %s benchmark", spec["display"])
    log.info("#================ * * * =========================#")
    task_name = bench_key.removeprefix("lm_eval_")
    i_dict = bp_dict["inference_tests"][bench_key]
    inner_cmd, scoring = LmEvalBenchmark.prepare(
        i_dict,
        port=int(router_serv_port),
        host=client_host,
        model_id=bp_dict["model"],
        task_name=task_name,
        default_tasks=task_name,
        default_metric=spec["default_metric"],
        default_metric_key=spec["default_metric_key"],
        log_dir=log_dir,
        log_basename=f"{bench_key}.log",
        default_num_concurrent=spec["default_num_concurrent"],
    )
    inner = f"mkdir -p {log_dir}/benchmark_node && source {env_script} && {inner_cmd}"
    out_dict = exec_bench("bash -c " + shlex.quote(inner), scoring["exec_timeout_sec"])
    time.sleep(5)

    check_kwargs = LmEvalBenchmark.check_kwargs_from_scoring(scoring)
    summary = None
    errors: list[str] = []

    for node, text in out_dict.items():
        ok, node_summary, err = LmEvalBenchmark.check_results(text, **check_kwargs)
        if node_summary is not None:
            summary = node_summary
        if not ok:
            errors.append(f"lm-eval {spec['display']} on node {node!r}: {err}")

    if summary is None:
        summary = LmEvalBenchmark.fallback_summary(
            scoring,
            error=errors[-1] if errors else "no benchmark nodes produced output to score",
        )
        errors.append(f"lm-eval {spec['display']}: no benchmark nodes produced output to score")

    for msg in errors:
        fail_test(msg)

    return summary


def build_log_dir_cleanup_cmd(log_dir: str, use_sudo=False) -> str:
    """Build the host-side log directory reset command.

    Root-owned logs left by the container are removed with passwordless sudo
    only when ``use_sudo`` is set. Otherwise the command stays unprivileged so
    a sudo that needs a password is never attempted.
    """
    if not log_dir or not str(log_dir).strip():
        raise ValueError("log_dir must be a non-empty path")
    qdir = shlex.quote(str(log_dir).strip())
    remove = f"sudo -n rm -rf {qdir}" if use_sudo else f"rm -rf {qdir}"
    return f"{remove} && mkdir -p {qdir}"


def cleanup_sglang_log_dir(
    orch: Any,
    log_dir: str,
    *,
    all_nodes: bool | None = None,
    timeout: int = 60,
) -> None:
    """Reset log root on cluster hosts via baremetal SSH (``orch.head`` / ``orch.all``)."""
    if all_nodes is None:
        all_nodes = len(orch.hosts) > 1
    handle = orch.all if all_nodes else orch.head
    sudo_status = get_passwordless_sudo_status(handle)
    host_list = getattr(handle, "host_list", None)
    if isinstance(host_list, (list, tuple)) and host_list:
        hosts = list(host_list)
    else:
        hosts = list(sudo_status.keys())
    without_sudo = [host for host in hosts if not sudo_status.get(host, False)]
    if without_sudo:
        log.info(
            "Passwordless sudo unavailable on %d host(s); log cleanup will not use sudo",
            len(without_sudo),
        )
    if len({sudo_status.get(host, False) for host in hosts}) <= 1:
        use_sudo = bool(hosts) and sudo_status.get(hosts[0], False)
        handle.exec(build_log_dir_cleanup_cmd(log_dir, use_sudo=use_sudo), timeout=timeout)
        return
    cmd_list = [build_log_dir_cleanup_cmd(log_dir, use_sudo=sudo_status.get(host, False)) for host in hosts]
    handle.exec_cmd_list(cmd_list, timeout=timeout)


LM_EVAL_SPECS = {
    'lm_eval_hellaswag': {
        'display': 'HellaSwag',
        'default_metric': 'acc_norm',
        'default_metric_key': 'acc_norm,none',
        'default_num_concurrent': '1',
    },
    'lm_eval_gsm8k': {
        'display': 'GSM8K',
        'default_metric': 'exact_match',
        'default_metric_key': 'exact_match,flexible-extract',
        'default_num_concurrent': '4',
    },
}


def _parse_amd_smi_gpu_entries(payload: str | None) -> list[dict]:
    """Unwrap amd-smi --json (list or {"gpu_data": [...]}) -> GPU entry list."""
    try:
        entries = json.loads((payload or "").strip())
    except (json.JSONDecodeError, AttributeError, TypeError):
        return []
    if isinstance(entries, dict):
        entries = entries.get("gpu_data", [])
    return entries if isinstance(entries, list) else []


def count_occupied_gpus_on_node(
    payload: str | None,
    *,
    mem_threshold_mb: int = DEFAULT_GPU_MEM_THRESHOLD_MB,
) -> int:
    count = 0
    for g in _parse_amd_smi_gpu_entries(payload):
        used_mb = g.get("mem_usage", {}).get("used_vram", {}).get("value", 0)
        if used_mb > mem_threshold_mb:
            count += 1
    return count


def count_occupied_gpus_per_node(
    out_dict: Mapping[str, str | None],
    *,
    mem_threshold_mb: int = DEFAULT_GPU_MEM_THRESHOLD_MB,
) -> dict[str, int]:
    per_node: dict[str, int] = {}
    for node, payload in out_dict.items():
        if payload is None:
            log.warning("No amd-smi output on node %s", node)
            per_node[node] = 0
            continue
        try:
            per_node[node] = count_occupied_gpus_on_node(payload, mem_threshold_mb=mem_threshold_mb)
        except (TypeError, ValueError, AttributeError):
            log.warning("Failed to parse amd-smi JSON on node %s", node)
            per_node[node] = 0
    return per_node


def collect_sglang_gpu_topology(
    host_exec: Callable[..., dict[str, str | None]],
    groups: Mapping[str, list[str]],
    *,
    mem_threshold_mb: int = DEFAULT_GPU_MEM_THRESHOLD_MB,
    amd_smi_cmd: str = AMD_SMI_METRIC_CMD,
    timeout: int | None = None,
) -> dict[str, Any]:
    """
    groups: e.g. {"server": [...]} or {"prefill": [...], "decode": [...]}
    host_exec: suite _host_exec(cmd, hosts=..., timeout=...)
    """
    group_stats: dict[str, dict[str, Any]] = {}
    total = 0

    for name, hosts in groups.items():
        if not hosts:
            group_stats[name] = {"per_node": {}, "total": 0}
            continue
        per_node = count_occupied_gpus_per_node(
            host_exec(amd_smi_cmd, hosts=hosts, timeout=timeout, print_console=False),
            mem_threshold_mb=mem_threshold_mb,
        )
        group_total = sum(per_node.values())
        group_stats[name] = {"per_node": per_node, "total": group_total}
        total += group_total

    return {"groups": group_stats, "total_occupied_gpus": total}


def format_sglang_gpu_topology_lines(
    *,
    configured_tp: int,
    configured_pp: int,
    groups: Mapping[str, dict[str, Any]],
    configured_nnodes: int | None = None,
) -> list[str]:
    lines = ["", f"Configured TP: {configured_tp}", f"Configured PP: {configured_pp}"]
    if configured_nnodes is not None:
        lines.append(f"Configured nnodes: {configured_nnodes}")
    for label, stats in groups.items():
        lines.extend(["", f"{label.title()}:"])
        for node, count in stats["per_node"].items():
            lines.append(f"  {node}: {count} occupied GPUs")
        lines.append(f"  Total: {stats['total']} occupied GPUs")
    lines.extend(["", "Total hardware GPUs consumed:", f"  {sum(s['total'] for s in groups.values())}"])
    return lines
