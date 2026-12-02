'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.
'''

import json
import os
import shlex
import time

import pytest

from cvs.lib import globals
from cvs.lib.inference.atom.atom_config_loader import expand_sweep_parametrize, server_session_key
from cvs.lib.inference.atom.atom_inference_config import load_inference_config
from cvs.lib.inference.atom.atom_dmesg import verify_dmesg_window
from cvs.lib.inference.atom.atom_gpu_metrics import (
    capture_gpu_snap,
    gpu_results_from_poll,
    merge_gpu_into_results,
)
from cvs.lib.inference.atom.atom_mtp_quality import (
    chat_template_ok,
    chat_template_sha256,
    degenerate_decode_ratio,
    extract_completion_text,
    parse_mtp_log_metrics,
)
from cvs.lib.inference.atom.atom_niah_job import run_niah_cell
from cvs.lib.inference.atom.atom_orch import AtomJob
from cvs.lib.support_matrix.support_matrix_lib import run_support_matrix_gate, served_model_name
from cvs.lib.inference.atom.atom_parsing import (
    CLIENT_METRIC_UNITS as _METRIC_UNITS,
)
from cvs.lib.inference.atom.atom_parsing import (
    METRIC_TIERS,
    RECORD_METRICS,
    SCALING_METRIC_UNITS,
    evaluate_specs_for_actuals,
    tier_metric_specs,
)
from cvs.lib.inference.atom.atom_quant_parity import (
    extract_completion_text as quant_extract_completion_text,
)
from cvs.lib.inference.atom.atom_quant_parity import (
    run_quant_parity_probe,
)
from cvs.lib.inference.utils.inference_suite_lifecycle import (
    sweep_cell_result_key,
    test_accuracy_eval,  # noqa: F401
    test_launch_container,  # noqa: F401
    test_model_fetch,  # noqa: F401
    test_setup_sshd,  # noqa: F401
    test_teardown,  # noqa: F401
)
from cvs.lib.utils.verdict import evaluate_all
from cvs.lib.utils_lib import resolve_cluster_config_placeholders
from cvs.parsers.schemas import parse_cell_key
from cvs.tests.inference.atom._shared import test_print_results_table  # noqa: F401

log = globals.log

_SMOKE_ISL = 128
_SMOKE_OSL = 32
_SMOKE_MAX_MODEL_LEN = 512


def _tier_display_metric(tier):
    if tier == "record":
        return RECORD_METRICS[0] if RECORD_METRICS else "output_throughput"
    names = METRIC_TIERS.get(tier, ())
    return names[0] if names else tier


def test_discover_topology(orch, variant_config, lifecycle, request):
    """Discover IB HCAs and socket netdev on all nodes before the benchmark sweep."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")

    nn = variant_config.server_params.nnodes or 1
    if nn == 1:
        lifecycle.ib_hcas = []
        lifecycle.ib_netdev = ""
        return

    from cvs.lib.utils.ib_discovery import resolve_multinode_fabric

    t = time.monotonic()
    master_addr = (variant_config.atom.master_addr or "").strip() or orch.hosts[0]
    try:
        resolved_hcas, resolved_netdev = resolve_multinode_fabric(
            orch,
            ib_hca_devices=variant_config.atom.ib_hca_devices,
            ib_netdev=variant_config.atom.ib_netdev,
            master_addr=master_addr,
        )
    except RuntimeError as e:
        lifecycle.failed = True
        lifecycle.record(request.node.nodeid, "topology_discovery", time.monotonic() - t)
        pytest.fail(str(e))

    lifecycle.ib_hcas = resolved_hcas
    lifecycle.ib_netdev = resolved_netdev
    lifecycle.record(request.node.nodeid, "topology_discovery", time.monotonic() - t)
    log.info(
        "test_discover_topology: resolved netdev=%s HCAs=%s",
        resolved_netdev,
        resolved_hcas,
    )


def test_support_matrix_gate(orch, variant_config, lifecycle, request):
    """Stop the run if atom/<model> is unsupported on the detected GPU arch or ROCm
    version. Inference passes no params; enforcement is controlled by
    CVS_SUPPORT_MATRIX_GATE (see cvs/lib/support_matrix/README.md)."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    result = run_support_matrix_gate("inference", "atom", served_model_name(variant_config), {}, orch)
    if not result.passed:
        lifecycle.failed = True
        pytest.fail("support matrix gate blocked this run: " + "; ".join(result.violations))


def _mtp_quality_requested(variant_config) -> bool:
    if variant_config.accuracy.mtp_quality.enabled:
        return True
    args = variant_config.atom.atom_args or []
    joined = " ".join(str(a) for a in args).lower()
    return "--method" in joined and "mtp" in joined


def _quant_parity_requested(variant_config) -> bool:
    return bool(variant_config.accuracy.quant_parity.enabled)


def _spec_dicts(cell):
    """One threshold cell's specs as plain ``{kind, value}`` dicts."""
    return {metric: spec.model_dump(exclude_unset=True) for metric, spec in (cell or {}).items()}


def _collection_variant(config, config_file):
    """The config as the ``variant_config`` fixture will load it, for collection-time parametrization."""
    profile = config.getoption("config_profile", default=None)
    if not profile:
        profile = os.environ.get("CVS_CONFIG_PROFILE")
    profile = (profile or "").strip() or None
    cluster = {}
    cluster_file = config.getoption("cluster_file", default=None)
    if cluster_file:
        with open(cluster_file) as fp:
            cluster = resolve_cluster_config_placeholders(json.load(fp))
    try:
        return load_inference_config(config_file, cluster, warn=False, profile=profile)
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from None


def pytest_generate_tests(metafunc):
    config_file = metafunc.config.getoption("config_file")
    if not config_file or not os.path.isfile(config_file):
        raise pytest.UsageError(f"--config_file not found or not specified: {config_file!r}")
    variant = _collection_variant(metafunc.config, config_file)
    if "accuracy_task" in metafunc.fixturenames:
        task_ids = [t.id for t in variant.lm_eval_tasks()]
        metafunc.parametrize("accuracy_task", task_ids, ids=task_ids)
        return
    if "long_context_acc_cell" in metafunc.fixturenames:
        cell_ids = [c.id for c in variant.accuracy.custom_eval]
        metafunc.parametrize("long_context_acc_cell", cell_ids, ids=cell_ids)
        return
    spec = expand_sweep_parametrize(variant, metafunc.fixturenames)
    if spec:
        argnames, argvalues, ids = spec
        metafunc.parametrize(argnames, argvalues, ids=ids)


def test_openai_compatible_smoke(orch, variant_config, hf_token, lifecycle, request):
    """FUNC-1: OpenAI-compatible HTTP smoke when ``functional.api_smoke`` is enabled."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    if not variant_config.functional.api_smoke:
        pytest.skip("functional.api_smoke not enabled for this variant")

    job = AtomJob.from_variant(
        orch=orch,
        variant=variant_config,
        hf_token=hf_token,
        isl=_SMOKE_ISL,
        osl=_SMOKE_OSL,
        concurrency=1,
        num_prompts=1,
    )
    if variant_config.atom.driver == "atom" and "--max-model-len" not in job.atom_server_args:
        job.atom_server_args = list(job.atom_server_args) + [
            "--max-model-len",
            str(_SMOKE_MAX_MODEL_LEN),
        ]
    t = time.monotonic()
    try:
        job.stop_server()
        job.build_server_cmd()
        job.start_server()
        job.wait_ready()
        summary = job.probe_openai_endpoints()
    except Exception:
        lifecycle.failed = True
        job.dump_server_log()
        raise
    finally:
        job.stop_server()
    lifecycle.record(request.node.nodeid, "openai_smoke", time.monotonic() - t)
    log.info("OpenAI-compatible smoke results:\n%s", "\n".join(summary))


def test_server_health(orch, variant_config, hf_token, lifecycle, request):
    """FUNC-2: /health, model list, and max_tokens=1 liveness when ``functional.health_check`` is enabled."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    if not variant_config.functional.health_check:
        pytest.skip("functional.health_check not enabled for this variant")

    job = AtomJob.from_variant(
        orch=orch,
        variant=variant_config,
        hf_token=hf_token,
        isl=_SMOKE_ISL,
        osl=_SMOKE_OSL,
        concurrency=1,
        num_prompts=1,
    )
    if variant_config.atom.driver == "atom" and "--max-model-len" not in job.atom_server_args:
        job.atom_server_args = list(job.atom_server_args) + [
            "--max-model-len",
            str(_SMOKE_MAX_MODEL_LEN),
        ]
    t = time.monotonic()
    try:
        job.stop_server()
        job.build_server_cmd()
        job.start_server()
        job.wait_ready()
        summary = job.probe_server_health()
    except Exception:
        lifecycle.failed = True
        job.dump_server_log()
        raise
    finally:
        job.stop_server()
    lifecycle.record(request.node.nodeid, "server_health", time.monotonic() - t)
    log.info("Server health check results:\n%s", "\n".join(summary))


def test_atom_inference(
    orch,
    variant_config,
    hf_token,
    seq_combo,
    concurrency,
    inf_res_dict,
    server_session,
    lifecycle,
    request,
):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")

    isl = seq_combo["isl"]
    osl = seq_combo["osl"]
    reuse_across_sweep = variant_config.atom.reuse_server_across_sweep
    job = AtomJob.from_variant(
        orch=orch,
        variant=variant_config,
        hf_token=hf_token,
        isl=isl,
        osl=osl,
        concurrency=concurrency,
        ib_hcas=getattr(lifecycle, "ib_hcas", []),
        ib_netdev=getattr(lifecycle, "ib_netdev", None),
    )

    session_key = server_session_key(variant_config, isl, osl)
    reuse = reuse_across_sweep and server_session.get("key") == session_key
    poll_gpu = variant_config.platform.gpu_metrics_poll
    poll_readings = []
    load_s = None
    load_mb = None

    try:
        if not reuse:
            job.stop_server()
            job.build_server_cmd()
            pre_snap = capture_gpu_snap(orch) if poll_gpu else {}
            t = time.monotonic()
            job.start_server()
            job.wait_ready()
            ready_s = time.monotonic() - t
            lifecycle.record(request.node.nodeid, "server_ready", ready_s)
            lifecycle.record(request.node.nodeid, "server.time_to_ready_s", ready_s, "s")
            if poll_gpu:
                load_s = ready_s
                post_snap = capture_gpu_snap(orch)
                load_mb = ((post_snap.get("gpu.used_vram") or 0) - (pre_snap.get("gpu.used_vram") or 0)) or None
            if reuse_across_sweep:
                server_session["key"] = session_key
        else:
            log.info("reusing ATOM server across sweep cell (key=%s)", session_key)
            job.prepare_cell_out_dir()
        poller = None
        if poll_gpu:
            from cvs.lib.utils.gpu import start_gpu_poller, stop_and_collect_gpu_poller

            poller = start_gpu_poller(
                orch,
                run_id=f"{request.node.nodeid}_{isl}_{osl}_{concurrency}",
                nodes=None if (variant_config.server_params.nnodes or 1) <= 1 else list(orch.hosts),
            )
        t_client = time.monotonic()
        try:
            job.run_client()
            job.wait_client_complete()
            results = job.parse_results()
        finally:
            if poller is not None:
                from cvs.lib.utils.gpu import stop_and_collect_gpu_poller

                poll_readings = stop_and_collect_gpu_poller(
                    orch,
                    poller,
                    model_load_s=load_s,
                    model_load_memory_mb=load_mb,
                )
    except Exception:
        lifecycle.failed = True
        raise

    if poll_gpu and poll_readings:
        gpu_results = gpu_results_from_poll(poll_readings, load_s=load_s, load_mb=load_mb)
        merge_gpu_into_results(results, gpu_results)
        peak = gpu_results.get("gpu.peak_gpu_memory_mb")
        if peak is not None:
            lifecycle.record(request.node.nodeid, "gpu.peak_gpu_memory_mb", peak, "MB")

    inf_res_dict[sweep_cell_result_key(variant_config, seq_combo, isl, osl, concurrency)] = results
    client_s = time.monotonic() - t_client
    lifecycle.record(request.node.nodeid, "client_complete", client_s)
    lifecycle.record(request.node.nodeid, "server.client_wall_s", client_s, "s")


def test_cell_metrics(
    seq_combo,
    concurrency,
    metric_tier,
    inf_res_dict,
    variant_config,
    lifecycle,
    request,
):
    """One pytest row per metric tier per sweep cell (W1 gate batches).

    Fails when ``enforce_thresholds`` is on and either (1) the cell has no
    threshold specs for the requested tier, or (2) specs exist but every gated
    metric for that tier is missing from the benchmark artifact (ATOM may omit
    tail percentiles even when ``metric_percentiles`` requests them).
    """
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    isl = seq_combo["isl"]
    osl = seq_combo["osl"]
    key = sweep_cell_result_key(variant_config, seq_combo, isl, osl, concurrency)
    if key not in inf_res_dict:
        pytest.skip(f"no recorded results for cell {key!r} (inference did not run)")
    host_dict = inf_res_dict[key]
    _host, actuals = next(iter(host_dict.items()))
    cell = variant_config.cell_key(isl, osl, concurrency)
    thresholds_cell = variant_config.thresholds.get(cell) or {}
    specs = tier_metric_specs(thresholds_cell, metric_tier)

    display = _tier_display_metric(metric_tier)
    if metric_tier == "scaling":
        full = f"scaling.{display}"
        unit = SCALING_METRIC_UNITS.get(display, "%")
    else:
        full = f"client.{display}"
        unit = _METRIC_UNITS.get(display, metric_tier)
    value = actuals.get(full)
    request.node.user_properties.append(("metric_value", value))
    request.node.user_properties.append(("metric_unit", unit))

    if not variant_config.enforce_thresholds or metric_tier == "record":
        return
    if not specs:
        if metric_tier == "scaling" and (variant_config.server_params.nnodes or 1) <= 1:
            pytest.skip("scaling tier not configured for single-node runs")
        pytest.fail(f"no threshold specs for tier {metric_tier!r} in cell {cell!r}")
    # ATOM benchmark_serving may omit some tail percentiles even when
    # metric_percentiles requests them; only gate metrics present in actuals.
    eval_actuals, eval_specs = evaluate_specs_for_actuals(specs, actuals, metric_tier=metric_tier)
    if not eval_specs:
        pytest.fail(
            f"no assertable threshold specs for tier {metric_tier!r} in cell {cell!r} "
            f"(metrics missing from benchmark artifact)"
        )
    evaluate_all(eval_actuals, eval_specs)


def test_atom_long_context_accuracy(orch, variant_config, long_context_acc_cell, lifecycle, request):
    """ACC-12: needle-in-a-haystack long-context accuracy (NIAH) per configured cell."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")

    cells_by_id = {c.id: c for c in variant_config.accuracy.custom_eval}
    cell = cells_by_id.get(long_context_acc_cell)
    if cell is None:
        pytest.skip(f"accuracy.custom_eval entry {long_context_acc_cell!r} not configured")

    cell_specs = _spec_dicts(variant_config.thresholds.accuracy.custom_eval.get(long_context_acc_cell))
    metric_key = f"accuracy.niah_pass_rate__{cell.id}"
    min_spec = cell_specs.get(metric_key)
    gate = variant_config.enforce_thresholds and isinstance(min_spec, dict) and min_spec.get("kind") == "min"
    expected = float(min_spec["value"]) if gate else 0.0

    max_ctx = variant_config.max_model_length
    if cell.isl > max_ctx:
        pytest.skip(
            f"accuracy.custom_eval entry {cell.id!r} isl={cell.isl} exceeds server_params.max_model_length={max_ctx}"
        )

    output_dir = f"{variant_config.paths.log_dir}/long_context_accuracy"
    t = time.monotonic()
    try:
        actuals = run_niah_cell(
            orch=orch,
            variant=variant_config,
            cell=cell,
            expected_pass_rate=expected,
            output_dir=output_dir,
        )
    except RuntimeError as e:
        lifecycle.record(request.node.nodeid, "long_context_accuracy", time.monotonic() - t)
        pytest.fail(str(e))
    lifecycle.record(request.node.nodeid, "long_context_accuracy", time.monotonic() - t)
    for key, value in actuals.items():
        lifecycle.record(request.node.nodeid, key, value, "")

    if not variant_config.enforce_thresholds or not cell_specs:
        return
    specs = {
        k: v
        for k, v in cell_specs.items()
        if k in actuals and actuals[k] is not None and isinstance(v, dict) and v.get("kind") != "info"
    }
    if specs:
        evaluate_all(actuals, specs)


def test_atom_mtp_quality(orch, variant_config, lifecycle, request):
    """ACC-4/5/13: MTP acceptance, degenerate decode, and chat-template checks."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    if not _mtp_quality_requested(variant_config):
        pytest.skip("mtp_quality not enabled for this variant")

    mq = variant_config.accuracy.mtp_quality
    first_run = parse_cell_key(variant_config.runs[0])
    job = AtomJob.from_variant(
        orch=orch,
        variant=variant_config,
        hf_token="",
        isl=first_run["isl"],
        osl=first_run["osl"],
        concurrency=first_run["concurrency"],
    )
    base = f"http://127.0.0.1:{variant_config.server_params.port}"
    model_id = variant_config.model.id

    t = time.monotonic()
    log_out = orch.exec_on_head(f"tail -500 {shlex.quote(job.server_log)} 2>/dev/null || true", timeout=30)
    log_text = next(iter(log_out.values()), "") or ""
    client_out = orch.exec_on_head(f"tail -500 {shlex.quote(job.client_log)} 2>/dev/null || true", timeout=30)
    client_text = next(iter(client_out.values()), "") or ""

    actuals = parse_mtp_log_metrics(log_text + "\n" + client_text)
    actuals["mtp.empty_or_repeat_ratio"] = degenerate_decode_ratio(client_text)

    probe_body = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": mq.chat_template_prompt}],
            "max_tokens": 64,
        }
    )
    curl_cmd = (
        f"curl -sS -X POST {shlex.quote(base + '/v1/chat/completions')} "
        f"-H 'Content-Type: application/json' -d {shlex.quote(probe_body)}"
    )
    probe_out = orch.exec_on_head(curl_cmd, timeout=120)
    probe_text = next(iter(probe_out.values()), "") or ""
    completion = extract_completion_text(probe_text)
    actuals["accuracy.chat_template_sha256"] = chat_template_sha256(completion)
    ok = chat_template_ok(completion, mq.chat_template_expected_sha256)
    if ok is not None:
        actuals["accuracy.chat_template_ok"] = ok

    lifecycle.record(request.node.nodeid, "mtp_quality", time.monotonic() - t)
    for metric_key, value in actuals.items():
        lifecycle.record(request.node.nodeid, metric_key, value, "")

    if not variant_config.enforce_thresholds:
        return
    mtp_thresholds = _spec_dicts(variant_config.thresholds.accuracy.mtp_quality)
    if mtp_thresholds:
        specs = {k: v for k, v in mtp_thresholds.items() if k in actuals and actuals[k] is not None}
        if specs:
            evaluate_all(actuals, specs)


def test_atom_quant_parity(orch, variant_config, lifecycle, request):
    """ACC-7: fixed-prompt completion fingerprint for quant parity (reference pairing TBD)."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    if not _quant_parity_requested(variant_config):
        pytest.skip("quant_parity not enabled for this variant")

    qp = variant_config.accuracy.quant_parity
    base = f"http://127.0.0.1:{variant_config.server_params.port}"
    model_id = variant_config.model.id

    t = time.monotonic()
    probe_body = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": qp.probe_prompt}],
            "max_tokens": 32,
            "temperature": 0,
        }
    )
    curl_cmd = (
        f"curl -sS -X POST {shlex.quote(base + '/v1/chat/completions')} "
        f"-H 'Content-Type: application/json' -d {shlex.quote(probe_body)}"
    )
    probe_out = orch.exec_on_head(curl_cmd, timeout=120)
    probe_text = next(iter(probe_out.values()), "") or ""
    completion = quant_extract_completion_text(probe_text)
    actuals = run_quant_parity_probe(probe_text=completion)

    lifecycle.record(request.node.nodeid, "quant_parity", time.monotonic() - t)
    for metric_key, value in actuals.items():
        lifecycle.record(request.node.nodeid, metric_key, value, "")

    if not variant_config.enforce_thresholds:
        return
    qp_thresholds = _spec_dicts(variant_config.thresholds.accuracy.quant_parity)
    if qp_thresholds:
        specs = {k: v for k, v in qp_thresholds.items() if k in actuals and actuals[k] is not None}
        if specs:
            evaluate_all(actuals, specs)


def test_verify_dmesg(orch, variant_config, lifecycle, request):
    """INF-6: time-bounded kernel log scan when ``platform.dmesg_scan`` is enabled."""
    if not variant_config.platform.dmesg_scan:
        pytest.skip("platform.dmesg_scan not enabled for this variant")
    start_time = getattr(lifecycle, "dmesg_start", None)
    if not start_time:
        pytest.skip("dmesg start timestamps were not captured")

    t = time.monotonic()
    end_time = orch.exec('date +"%a %b %e %H:%M:%S"') or {}
    verify_dmesg_window(orch, start_time, end_time)
    lifecycle.record(request.node.nodeid, "dmesg_scan", time.monotonic() - t)
