'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import re
import shlex

import pytest

from cvs.lib import globals, transferbench_rundeck
from cvs.lib.report.health_lifecycle import HealthLifecycle, timed_stage
from cvs.lib.utils_lib import *
from cvs.lib.transferbench.tool import (
    build_transferbench_command,
    detect_num_cpu_devices,
    detect_rocm_path,
    parse_cpu_device_count,
    payload_sudo_prefix,
)

log = globals.log

_ENV_VAR_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_TB_NUMA_ABORT_HINT = (
    "If the run aborted enumerating sparse NUMA CPU endpoints, set "
    "transferbench.num_cpu_devices or transferbench.env.NUM_CPU_DEVICES to the "
    "populated CPU NUMA count (Helios-R / Venice: 2)."
)
_TB_PROCESS_NAME = 'TransferBench'
_TB_STOP_GRACE_SECONDS = 10
_TB_STOP_EXEC_BUFFER = 30
_TB_STRAY_MARKER = 'CVS_TB_STRAY:'
_TB_KILLED_MARKER = 'CVS_TB_KILLED'

# Default a2asweep orch budget: 24 combos × ~50s + 300s buffer (AIMVT-450 / F-12).
_A2ASWEEP_DEFAULT_COMBOS = 24
_A2ASWEEP_DEFAULT_SEC_PER_COMBO = 50
_A2ASWEEP_DEFAULT_TIMEOUT_BUFFER = 300
_A2ASWEEP_MIN_TIMEOUT = 600


def resolve_a2asweep_timeout(config_dict):
    """Return orch.exec timeout seconds for the default a2asweep preset.

    Explicit ``a2asweep_timeout`` wins. Otherwise derive from
    ``a2asweep_combos`` × ``a2asweep_sec_per_combo`` + ``a2asweep_timeout_buffer``.
    Never returns below ``_A2ASWEEP_MIN_TIMEOUT`` (the former hard-coded 10 min).
    """
    explicit = config_dict.get('a2asweep_timeout')
    if explicit is not None and str(explicit).strip() != '':
        timeout = int(explicit)
    else:
        combos = int(config_dict.get('a2asweep_combos', _A2ASWEEP_DEFAULT_COMBOS))
        sec_per = int(config_dict.get('a2asweep_sec_per_combo', _A2ASWEEP_DEFAULT_SEC_PER_COMBO))
        buffer = int(config_dict.get('a2asweep_timeout_buffer', _A2ASWEEP_DEFAULT_TIMEOUT_BUFFER))
        timeout = combos * sec_per + buffer
    return max(timeout, _A2ASWEEP_MIN_TIMEOUT)


def _validate_tb_env(env_vars):
    if env_vars is None:
        return {}
    if not isinstance(env_vars, dict):
        raise ValueError('transferbench.env must be a mapping of environment variable names to values')
    normalized = {}
    for key, value in env_vars.items():
        if not isinstance(key, str) or not _ENV_VAR_NAME_RE.fullmatch(key):
            raise ValueError(f'Invalid environment variable name in transferbench.env: {key!r}')
        if value is None:
            raise ValueError(f'transferbench.env[{key!r}] must not be null')
        normalized[key] = str(value)
    return normalized


def resolve_configured_tb_env(config_dict):
    """Return TransferBench env from health config (no node probing)."""
    extra = _validate_tb_env(config_dict.get('env') or config_dict.get('env_vars'))
    raw_count = config_dict.get('num_cpu_devices')
    if raw_count not in (None, '', '<changeme>'):
        extra['NUM_CPU_DEVICES'] = str(parse_cpu_device_count(raw_count))
    return extra


def resolve_runtime_tb_env(orch, config_dict):
    """Merge config env with auto-detected NUM_CPU_DEVICES when unset."""
    extra = resolve_configured_tb_env(config_dict)
    auto = config_dict.get('auto_num_cpu_devices', True)
    if isinstance(auto, str):
        auto = auto.strip().lower() in ('1', 'true', 'yes', 'on')
    if 'NUM_CPU_DEVICES' not in extra and auto:
        detected = detect_num_cpu_devices(orch)
        if detected:
            log.info('Auto-scoped TransferBench NUM_CPU_DEVICES=%s from populated CPU NUMA nodes', detected)
            extra['NUM_CPU_DEVICES'] = str(detected)
    return extra


def build_transferbench_stop_command(sudo_prefix='', grace_seconds=_TB_STOP_GRACE_SECONDS):
    """Give TransferBench time to release GPUs before forcing it to stop.

    Exact-name matching avoids the sudo/bash wrappers and pkill itself. The
    script always exits successfully so cleanup cannot change a test verdict.
    """
    if isinstance(grace_seconds, bool) or not isinstance(grace_seconds, int) or grace_seconds < 0:
        raise ValueError('grace_seconds must be a non-negative integer')
    inner = (
        f'pids=$(pgrep -x {_TB_PROCESS_NAME} | tr "\\n" " "); '
        '[ -z "${pids// /}" ] && exit 0; '
        f'echo "{_TB_STRAY_MARKER} $pids"; '
        f'pkill -TERM -x {_TB_PROCESS_NAME}; '
        f'for _ in $(seq {grace_seconds}); do '
        f'pgrep -x {_TB_PROCESS_NAME} >/dev/null || exit 0; sleep 1; done; '
        f'pgrep -x {_TB_PROCESS_NAME} >/dev/null || exit 0; '
        f'pkill -KILL -x {_TB_PROCESS_NAME}; echo "{_TB_KILLED_MARKER}"; exit 0'
    )
    return f'{sudo_prefix}bash -c {shlex.quote(inner)}'


def stop_transferbench(orch, grace_seconds=_TB_STOP_GRACE_SECONDS):
    """Stop TransferBench on orch hosts, returning nodes terminated or killed.

    Cleanup is best effort: an exec failure is logged and returns an empty dict.
    """
    try:
        cmd = build_transferbench_stop_command(payload_sudo_prefix(orch), grace_seconds)
        out_dict = orch.exec(cmd, timeout=grace_seconds + _TB_STOP_EXEC_BUFFER, print_console=False)
        stopped = {}
        for node, output in (out_dict or {}).items():
            text = output if isinstance(output, str) else (output or {}).get('output', '')
            if _TB_KILLED_MARKER in text:
                stopped[node] = 'killed'
            elif _TB_STRAY_MARKER in text:
                stopped[node] = 'terminated'
    except Exception as exc:
        log.warning('TransferBench: could not stop leftover processes: %s', exc)
        return {}
    if stopped:
        log.warning('TransferBench was still running and has been stopped on: %s', stopped)
    return stopped


def run_transferbench(orch, config_dict, preset, timeout, extra_env=None, lifecycle=None, stage=None, detailed=False):
    """Resolve ROCm/env and execute one TransferBench preset on all orch hosts."""
    path = config_dict['path']
    rocm_path = detect_rocm_path(orch, config_dict.get('rocm_path', ''))
    env = resolve_runtime_tb_env(orch, config_dict)
    if extra_env:
        env.update(extra_env)
    cmd = build_transferbench_command(path, rocm_path, preset, env, sudo_prefix=payload_sudo_prefix(orch))
    log.info('TransferBench command: %s', cmd)
    try:
        with timed_stage(lifecycle, stage or preset):
            # The sharded SSH handle can only print string results, so detailed callers log the output themselves.
            return orch.exec(cmd, timeout=timeout, detailed=detailed, print_console=not detailed)
    finally:
        # orch.exec's timeout only stops reading; remote TransferBench keeps the GPUs until killed.
        stop_transferbench(orch)


def _tb_output_excerpt(out, tail=6000):
    if len(out) <= tail:
        return out
    return f"...[truncated {len(out) - tail} chars]...\n{out[-tail:]}"


# Importing additional cmd line args to script ..
@pytest.fixture(scope="module")
def cluster_file(pytestconfig):
    return pytestconfig.getoption("cluster_file")


@pytest.fixture(scope="module")
def config_file(pytestconfig):
    return pytestconfig.getoption("config_file")


# Importing the cluster and cofig files to script to access node, switch, test config params
@pytest.fixture(scope="module")
def cluster_dict(cluster_file):
    with open(cluster_file) as json_file:
        cluster_dict = json.load(json_file)

    # Resolve path placeholders like {user-id} in cluster config
    cluster_dict = resolve_cluster_config_placeholders(cluster_dict)

    log.info("%s", cluster_dict)
    return cluster_dict


@pytest.fixture(scope="module")
def config_dict(config_file, cluster_dict):
    with open(config_file) as json_file:
        config_dict_t = json.load(json_file)
    config_dict = config_dict_t['transferbench']

    # Resolve path placeholders like {user-id}, {home-mount-dir}, etc.
    config_dict = resolve_test_config_placeholders(config_dict, cluster_dict)

    log.info("%s", config_dict)
    return config_dict


@pytest.fixture(scope="module")
def lifecycle():
    """Wall-clock of each TransferBench preset, bound as the deck lifecycle source."""
    return HealthLifecycle()


@pytest.fixture(scope="module")
def transferbench_res_dict():
    """
    Module-scoped structured TransferBench results for the Run Deck status matrix.

    Each preset merges its per-node verdict into this dict. The transferbench_cvs
    profile names this fixture in sources.results, so session binding captures it
    at module teardown.
    """
    return {}


@pytest.fixture(scope="module", autouse=True)
def stopped_stray_transferbench(orch):
    """Stop TransferBench left running by an earlier aborted run before the first preset starts."""
    stop_transferbench(orch)


def a2a_per_link_values(rtotal_values):
    """Per-GPU per-link GB/s from RTotal values (each GPU has N-1 peers)."""
    values = [float(v) for v in rtotal_values]
    n = len(values)
    if n < 2:
        raise ValueError(f'need at least 2 GPU RTotal values, got {n}')
    return [v / (n - 1) for v in values]


def a2a_per_link_average(rtotal_values):
    """Mean per-link GB/s from per-GPU RTotal values (each GPU has N-1 peers)."""
    per_link = a2a_per_link_values(rtotal_values)
    return sum(per_link) / len(per_link)


def parse_tb_a2a_bw(out_dict, exp_dict):
    for node in out_dict.keys():
        log.info("%s", exp_dict)
        rtotal_list = re.findall(
            r'(?:│\s+)?RTotal\s+(?:│\s+)?([0-9\.]+)\s+([0-9\.]+)\s+([0-9\.]+)\s+([0-9\.]+)\s+([0-9\.]+)\s+([0-9\.]+)\s+([0-9\.]+)\s+([0-9\.]+)\s*',
            out_dict[node],
        )
        if not rtotal_list:
            fail_test(f"RTotal row not found in TransferBench a2a output on node {node}")
            continue
        # Guide bar is per-link GB/s (≥32.9); every GPU must clear it (AIMVT-449 / PB-1).
        gate_key, per_link_min = transferbench_rundeck.resolve_a2a_per_link_min(exp_dict)
        if per_link_min is None:
            fail_test(f"Missing {gate_key} in transferbench.results for a2a gate on node {node}")
            continue
        try:
            per_link = a2a_per_link_values(rtotal_list[0])
        except ValueError as exc:
            fail_test(f"Cannot derive a2a per-link values on node {node}: {exc}")
            continue
        threshold = float(per_link_min)
        min_bw = min(per_link)
        avg_bw = sum(per_link) / len(per_link)
        if min_bw < threshold:
            fail_test(
                f"Actual a2a min per-link {min_bw:.3f} GB/s (mean {avg_bw:.3f}) lower than expected "
                f"{per_link_min} on node {node}"
            )


def parse_tb_p2p_bw(out_dict, exp_dict):
    for node in out_dict.keys():
        out = out_dict[node]
        match = re.search(r'Averages\s+\(During\s+UniDir\):\s+[0-9\.]+\s+[0-9\.]+\s+[0-9\.]+\s+([0-9\.]+)', out, re.I)
        if not match:
            fail_test(
                f"TransferBench p2p UniDir averages not found on node {node}. {_TB_NUMA_ABORT_HINT} "
                f"Output: {_tb_output_excerpt(out)}"
            )
            continue
        avg_unidir = float(match.group(1))
        if float(avg_unidir) < float(exp_dict['avg_gpu_to_gpu_p2p_unidir_bw']):
            fail_test(
                f"Actual Avg UniDir GPU to GPU bandwidth {avg_unidir} is less than expected {exp_dict['avg_gpu_to_gpu_p2p_unidir_bw']} on node {node}"
            )
        match = re.search(r'Averages\s+\(During\s+BiDir\):\s+[0-9\.]+\s+[0-9\.]+\s+[0-9\.]+\s+([0-9\.]+)', out, re.I)
        if not match:
            fail_test(
                f"TransferBench p2p BiDir averages not found on node {node}. {_TB_NUMA_ABORT_HINT} "
                f"Output: {_tb_output_excerpt(out)}"
            )
            continue
        avg_bidir = float(match.group(1))
        if float(avg_bidir) < float(exp_dict['avg_gpu_to_gpu_p2p_bidir_bw']):
            fail_test(
                f"Actual Avg BiDir GPU to GPU bandwidth {avg_bidir} is less than expected {exp_dict['avg_gpu_to_gpu_p2p_bidir_bw']} on node {node}"
            )


def parse_tb_scaling_bw(out_dict, exp_dict):
    for node in out_dict.keys():
        log.info(f"^^^^^ {out_dict[node]} ^^^^^^")
        # Best summary row: skip CPU00/CPU01 columns, capture GPU00 peak bandwidth.
        # CU counts in parentheses may be padded (e.g. "(  8)" vs "( 32)").
        match = re.search(
            r'(?m)^[ \t]*Best\s+'
            r'(?:[0-9\.]+\(\s*[0-9]+\)\s+){2}'
            r'([0-9\.]+)',
            out_dict[node],
        )
        if not match:
            out = out_dict[node]
            tail = 6000
            if len(out) > tail:
                out = f"...[truncated {len(out) - tail} chars; Best row is usually near the end]...\n{out[-tail:]}"
            fail_test(f"TransferBench scaling Best row GPU00 bandwidth not found on node {node}. Output: {out}")
            continue
        gpu0_bw = float(match.group(1))
        if float(gpu0_bw) < float(exp_dict['best_gpu0_bw']):
            fail_test(
                f"Actual Best BW from GPU0 in scaling test is lower than expected {exp_dict['best_gpu0_bw']} on node {node}"
            )


def parse_tb_schmoo_bw(out_dict, exp_dict):
    for node in out_dict.keys():
        # Line-anchored schmoo data row: leading indent + optional |/│, then whole 32 (not 132/320).
        # Use (?<![0-9])32(?![0-9]) instead of \b32\b so indented lines (spaces are non-word) still match.
        match = re.search(
            r'(?m)^[ \t]*(?:[|│][ \t]*)*(?<![0-9])32(?![0-9])(?:[ \t]*[|│])?[ \t]+'
            r'([0-9\.]+)[ \t]+([0-9\.]+)[ \t]+([0-9\.]+)[ \t]+([0-9\.]+)[ \t]+([0-9\.]+)[ \t]+([0-9\.]+)',
            out_dict[node],
        )
        if not match:
            out = out_dict[node]
            tail = 6000
            if len(out) > tail:
                out = f"...[truncated {len(out_dict[node]) - tail} chars; schmoo table is usually near the end]...\n{out_dict[node][-tail:]}"
            fail_test(f"TransferBench schmoo row for 32 CU not found on node {node}. Output: {out}")
            continue
        local_read = float(match.group(1))
        local_write = float(match.group(2))
        local_copy = float(match.group(3))
        remote_read = float(match.group(4))
        remote_write = float(match.group(5))
        remote_copy = float(match.group(6))
        if float(local_read) < float(exp_dict['32_cu_local_read']):
            fail_test(
                f"Actual local read for 32 CU {local_read} is less than expected {exp_dict['32_cu_local_read']} for node {node}"
            )
        if float(local_write) < float(exp_dict['32_cu_local_write']):
            fail_test(
                f"Actual local write for 32 CU {local_write} is less than expected {exp_dict['32_cu_local_write']} for node {node}"
            )
        if float(local_copy) < float(exp_dict['32_cu_local_copy']):
            fail_test(
                f"Actual local copy for 32 CU {local_copy} is less than expected {exp_dict['32_cu_local_copy']} for node {node}"
            )
        if float(remote_read) < float(exp_dict['32_cu_rem_read']):
            fail_test(
                f"Actual remote read for 32 CU {remote_read} is less than expected {exp_dict['32_cu_rem_read']} for node {node}"
            )
        if float(remote_write) < float(exp_dict['32_cu_rem_write']):
            fail_test(
                f"Actual remote write for 32 CU {remote_write} is less than expected {exp_dict['32_cu_rem_write']} for node {node}"
            )
        if float(remote_copy) < float(exp_dict['32_cu_rem_copy']):
            fail_test(
                f"Actual remote copy for 32 CU {remote_copy} is less than expected {exp_dict['32_cu_rem_copy']} for node {node}"
            )


# e.g. "Testing all-to-all XGMI copies             ........FAIL (56 test(s))"
_TB_HEALTHCHECK_FAIL_RE = re.compile(r'(?m)^[ \t]*Testing\s+(.+?)\s*\.{2,}\s*FAIL(?:\s*\((\d+)\s+test\(s\)\))?')


def parse_tb_healthcheck(results, expected_hosts):
    """Fail on a non-zero TransferBench healthcheck exit code, naming failed sub-tests from the output.

    Sharded SSH runs omit hosts pruned as unreachable earlier, so every expected host must have a result.
    """
    for node in expected_hosts:
        if node not in results:
            fail_test(f"TransferBench healthcheck returned no result for node {node}")
    for node, res in results.items():
        output = res.get('output') or ''
        failed = _TB_HEALTHCHECK_FAIL_RE.findall(output)
        for name, count in failed:
            fail_test(f"TransferBench healthcheck '{name.strip()}' FAIL ({count or '?'} test(s)) on node {node}")
        if res.get('exit_code') != 0 and not failed:
            fail_test(
                f"TransferBench healthcheck exited with code {res.get('exit_code')} on node {node}. "
                f"Output: {_tb_output_excerpt(output)}"
            )


def _capture_tb_rundeck(res_dict, cluster_dict, recorder, *args):
    """Best-effort: a reporting problem must not change the TransferBench pass/fail."""
    if res_dict is None:
        return
    try:
        meta = transferbench_rundeck.make_meta(cluster_dict, 'transferbench_cvs')
        recorder(res_dict, *args, meta=meta)
    except Exception as exc:
        log.warning('TransferBench: could not capture Run Deck results: %s', exc)


def test_transfer_bench_a2a(
    orch,
    config_dict,
    transferbench_res_dict,
    cluster_dict,
    lifecycle,
):
    globals.error_list = []
    log.info('Testcase Run Transferbench a2a')
    preset = config_dict.get('a2a_preset') or 'a2a'
    out_dict = run_transferbench(orch, config_dict, preset, timeout=(60 * 5), lifecycle=lifecycle, stage='a2a')
    print_test_output(log, out_dict)
    scan_test_results(out_dict)
    parse_tb_a2a_bw(out_dict, config_dict['results'])
    scan_test_results(out_dict)
    _capture_tb_rundeck(
        transferbench_res_dict,
        cluster_dict,
        transferbench_rundeck.record_a2a,
        out_dict,
        config_dict['results'],
    )
    update_test_result()


def test_transfer_bench_p2p(
    orch,
    config_dict,
    transferbench_res_dict,
    cluster_dict,
    lifecycle,
):
    globals.error_list = []
    log.info('Testcase Run Transferbench p2p')
    preset = config_dict.get('p2p_preset') or 'p2p'
    out_dict = run_transferbench(orch, config_dict, preset, timeout=(60 * 5), lifecycle=lifecycle, stage='p2p')
    print_test_output(log, out_dict)
    parse_tb_p2p_bw(out_dict, config_dict['results'])
    scan_test_results(out_dict)
    _capture_tb_rundeck(
        transferbench_res_dict,
        cluster_dict,
        transferbench_rundeck.record_p2p,
        out_dict,
        config_dict['results'],
    )
    update_test_result()


def test_transfer_bench_healthcheck(
    orch,
    config_dict,
    transferbench_res_dict,
    cluster_dict,
    lifecycle,
):
    globals.error_list = []
    log.info('Testcase Run TransferBench healthcheck')
    preset = config_dict.get('healthcheck_preset') or 'healthcheck'
    results = run_transferbench(
        orch, config_dict, preset, timeout=(60 * 3), lifecycle=lifecycle, stage='healthcheck', detailed=True
    )
    out_dict = {node: res.get('output') or '' for node, res in results.items()}
    print_test_output(log, out_dict)
    scan_test_results(out_dict)
    parse_tb_healthcheck(results, orch.hosts)
    _capture_tb_rundeck(
        transferbench_res_dict,
        cluster_dict,
        transferbench_rundeck.record_completion,
        'healthcheck',
        out_dict,
    )
    update_test_result()


def test_transfer_bench_a2asweep(
    orch,
    config_dict,
    transferbench_res_dict,
    cluster_dict,
    lifecycle,
):
    globals.error_list = []
    log.info('Testcase Run TransferBench a2asweep')
    preset = config_dict.get('a2asweep_preset') or 'a2asweep'
    timeout = resolve_a2asweep_timeout(config_dict)
    log.info('TransferBench a2asweep orch timeout: %ss', timeout)
    out_dict = run_transferbench(orch, config_dict, preset, timeout=timeout, lifecycle=lifecycle, stage='a2asweep')
    print_test_output(log, out_dict)
    scan_test_results(out_dict)
    _capture_tb_rundeck(
        transferbench_res_dict,
        cluster_dict,
        transferbench_rundeck.record_completion,
        'a2asweep',
        out_dict,
    )
    update_test_result()


def test_transfer_bench_scaling(
    orch,
    config_dict,
    transferbench_res_dict,
    cluster_dict,
    lifecycle,
):
    globals.error_list = []
    log.info('Testcase Run TransferBench scaling')
    preset = config_dict.get('scaling_preset') or 'scaling'
    out_dict = run_transferbench(
        orch,
        config_dict,
        preset,
        timeout=(60 * 10),
        extra_env={'GFX_TEMPORAL': '3', 'GFX_UNROLL': '32'},
        lifecycle=lifecycle,
        stage='scaling',
    )
    print_test_output(log, out_dict)
    parse_tb_scaling_bw(out_dict, config_dict['results'])
    scan_test_results(out_dict)
    _capture_tb_rundeck(
        transferbench_res_dict,
        cluster_dict,
        transferbench_rundeck.record_scaling,
        out_dict,
        config_dict['results'],
    )
    update_test_result()


def test_transfer_bench_schmoo(
    orch,
    config_dict,
    transferbench_res_dict,
    cluster_dict,
    lifecycle,
):
    globals.error_list = []
    log.info('Testcase Run TransferBench schmoo')
    preset = config_dict.get('schmoo_preset') or 'schmoo'
    out_dict = run_transferbench(
        orch,
        config_dict,
        preset,
        timeout=(60 * 5),
        extra_env={'GFX_UNROLL': '32', 'SWEEP_MIN': '32'},
        lifecycle=lifecycle,
        stage='schmoo',
    )
    print_test_output(log, out_dict)
    scan_test_results(out_dict)
    parse_tb_schmoo_bw(out_dict, config_dict['results'])
    _capture_tb_rundeck(
        transferbench_res_dict,
        cluster_dict,
        transferbench_rundeck.record_schmoo,
        out_dict,
        config_dict['results'],
    )
    update_test_result()
