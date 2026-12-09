'''Shared vLLM lifecycle stages called by the single and distributed suite tests.'''

import json
import pathlib
import shlex
import time

import pytest

from cvs.lib import globals
from cvs.lib.inference.utils.vllm_config_loader import MORIIO_CONNECTOR, connector_of, load_variant
from cvs.lib.inference.utils.vllm_metrics import (
    METRIC_REGISTRY,
    VLLM_RESULTS_COLUMNS,
    is_finite_number,
    merge_metric_sources,
    metric_contract,
)
from cvs.lib.inference.utils.vllm_server_metrics import to_prom_metrics
from cvs.lib.inference.utils.vllm_verification import evaluate_metric_verdicts
from cvs.lib.inference.vllm_disagg_job import VllmDisaggJob, is_disaggregated
from cvs.lib.inference.vllm_job import VllmJob, scrape_vllm_metrics
from cvs.lib.inference.vllm_wide_ep import (
    GPU_COUNT_CMD,
    GPU_COUNT_TIMEOUT_SEC,
    MORI_CHECK_CMD,
    MORI_CHECK_TIMEOUT_SEC,
    mori_failures,
    wide_ep_enabled,
    wide_ep_gpu_failures,
    wide_ep_uses_mori,
)
from cvs.lib.report.benchmark_metric_registry import record_benchmark_metric_rows
from cvs.lib.support_matrix.support_matrix_lib import run_support_matrix_gate, served_model_name
from cvs.lib.utils.gpu import (
    agg_readings,
    capture_gpu_metrics,
    start_gpu_poller,
    stop_and_collect_gpu_poller,
)
from cvs.parsers.schemas import container_ib_hcas

log = globals.log

_FETCH_PRESENCE_RETRIES = 5
_FETCH_POLL_WAIT_S = 30
_SMOKE_ISL = 128
_SMOKE_OSL = 32
_SMOKE_MAX_MODEL_LEN = 512
VLLM_JUNIT_PROPERTY = "cvs_vllm_metrics_v1"


def pytest_generate_tests(metafunc):
    config_file = metafunc.config.getoption("config_file")
    if not config_file or not pathlib.Path(config_file).is_file():
        return
    variant = load_variant(config_file, {}, warn=False)
    runs = variant.resolved_runs()
    ids = [run.cell.key for run in runs]
    if "accuracy_task" in metafunc.fixturenames:
        tasks = [task.id for task in variant.accuracy.lm_eval.tasks]
        metafunc.parametrize("accuracy_task", tasks, ids=tasks)
    elif "run" in metafunc.fixturenames and runs:
        metafunc.parametrize("run", runs, ids=ids)


def _cell_result_key(variant, run):
    return (
        variant.model_id,
        "",
        str(run.cell.isl),
        str(run.cell.osl),
        run.cell.key,
        run.cell.concurrency,
    )


def launch_container(orch, vllm_targets, lifecycle, request):
    started = time.monotonic()
    launched = orch.setup_containers()
    lifecycle.record(request.node.nodeid, "container_launch", time.monotonic() - started)
    if not launched:
        lifecycle.failed = True
        pytest.fail("setup_containers() returned False")
    name = orch.get_container_name(orch.container_config, orch.container_config["image"])
    if not orch.verify_containers_running(name):
        lifecycle.failed = True
        pytest.fail(f"container {name} not running after setup_containers()")


def setup_sshd():
    pytest.skip("vLLM uses host-network NCCL/gloo rather than in-container sshd")


def support_matrix_gate(orch, variant_config, lifecycle, request):
    """Stop the run when vllm/<model> is unsupported on the detected GPU arch or
    ROCm version. Inference passes no params; enforcement is controlled by
    CVS_SUPPORT_MATRIX_GATE (see cvs/lib/support_matrix/README.md)."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    result = run_support_matrix_gate("inference", "vllm", served_model_name(variant_config), {}, orch)
    if not result.passed:
        lifecycle.failed = True
        pytest.fail("support matrix gate blocked this run: " + "; ".join(result.violations))


def _mori_needed_by(variant_config):
    """What in the config needs mori in the container: a MoRI all-to-all backend on a wide-EP run, a MoRIIO KV connector."""
    needed_by = []
    if wide_ep_enabled(variant_config) and wide_ep_uses_mori(variant_config):
        needed_by.append("the MoRI all2all backend")
    if is_disaggregated(variant_config) and connector_of(variant_config.server_params) == MORIIO_CONNECTOR:
        needed_by.append("server_params.kv_transfer_backend mori")
    return needed_by


def wide_ep_mori(orch, variant_config, lifecycle, request):
    """Check that every node's container can import mori when a MoRI all-to-all backend or the MoRIIO KV connector
    needs it; on a miss the run stops here and the later stages skip."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    needed_by = _mori_needed_by(variant_config)
    if not needed_by:
        pytest.skip("neither a MoRI all2all backend on a wide-EP run nor the MoRIIO KV connector is configured")
    started = time.monotonic()
    try:
        out = orch.exec(MORI_CHECK_CMD, timeout=MORI_CHECK_TIMEOUT_SEC, detailed=True)
    except Exception:
        lifecycle.failed = True
        raise
    lifecycle.record(request.node.nodeid, "wide_ep_mori", time.monotonic() - started)
    failures = mori_failures(out, " and ".join(needed_by))
    if failures:
        lifecycle.failed = True
        pytest.fail("mori check failed:\n" + "\n".join(failures))


def _new_job(orch, variant_config, **kwargs):
    """The job for the suite the variant is bound to: one disaggregated job, or one plain server job."""
    if is_disaggregated(variant_config):
        return VllmDisaggJob(orch=orch, variant=variant_config, **kwargs)
    return VllmJob(orch=orch, variant=variant_config, **kwargs)


def _check_wide_ep_gpus(orch, variant_config, nnodes, lifecycle, request):
    started = time.monotonic()
    out = orch.exec(GPU_COUNT_CMD, timeout=GPU_COUNT_TIMEOUT_SEC)
    lifecycle.record(request.node.nodeid, "topology_discovery", time.monotonic() - started)
    failures = wide_ep_gpu_failures(out, tp=variant_config.server_params.tp, nnodes=nnodes)
    if failures:
        lifecycle.failed = True
        pytest.fail("wide-EP GPU count check failed:\n" + "\n".join(failures))


def _check_disagg_gpus(orch, variant_config, vllm_targets, lifecycle, request):
    """Each role's hosts must show the GPUs its instance spreads over them."""
    params = variant_config.server_params
    # wide_ep_gpu_failures counts the GPUs of the whole group, which for a role is every tensor and pipeline rank.
    gpus_per_role = params.tp * params.pp
    started = time.monotonic()
    failures = []
    for role, hosts in zip(("prefill", "decode"), vllm_targets):
        out = orch.exec(GPU_COUNT_CMD, hosts=list(hosts), timeout=GPU_COUNT_TIMEOUT_SEC)
        failures += [
            f"{role}: {line}"
            for line in wide_ep_gpu_failures(
                out,
                tp=gpus_per_role,
                nnodes=len(hosts),
                needs="the role needs server_params.tp * server_params.pp / hosts",
            )
        ]
    lifecycle.record(request.node.nodeid, "topology_discovery", time.monotonic() - started)
    if failures:
        lifecycle.failed = True
        pytest.fail("disaggregated GPU count check failed:\n" + "\n".join(failures))


def discover_topology(orch, variant_config, vllm_targets, lifecycle, request):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    disaggregated = is_disaggregated(variant_config)
    if disaggregated:
        _check_disagg_gpus(orch, variant_config, vllm_targets, lifecycle, request)
    elif wide_ep_enabled(variant_config):
        _check_wide_ep_gpus(orch, variant_config, len(vllm_targets[0]), lifecycle, request)
    if not disaggregated and len(vllm_targets[0]) == 1:
        lifecycle.ib_hcas = []
        return
    from cvs.lib.utils.ib_discovery import discover_ib_hca_names, validate_ib_hca_preflight

    started = time.monotonic()
    try:
        discovered = discover_ib_hca_names(orch)
    except RuntimeError as exc:
        lifecycle.failed = True
        lifecycle.record(request.node.nodeid, "topology_discovery", time.monotonic() - started)
        pytest.fail(str(exc))
    container_hcas = container_ib_hcas(variant_config.container)
    requested = container_hcas if container_hcas is not None else variant_config.ib_hca_devices
    if requested and requested != "auto":
        try:
            validate_ib_hca_preflight(discovered, requested)
        except RuntimeError as exc:
            lifecycle.failed = True
            lifecycle.record(request.node.nodeid, "topology_discovery", time.monotonic() - started)
            pytest.fail(str(exc))
        lifecycle.ib_hcas = [] if container_hcas is not None else requested
    else:
        lifecycle.ib_hcas = next(iter(discovered.values()))
    lifecycle.record(request.node.nodeid, "topology_discovery", time.monotonic() - started)


def model_fetch(orch, variant_config, lifecycle, request):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    path = variant_config.paths.models_dir
    if not path:
        pytest.skip("paths.models_dir unset; cannot verify model cache")
    cmd = f"du -sb {shlex.quote(path)} 2>/dev/null | cut -f1"
    started = time.monotonic()
    final = {}
    for _ in range(_FETCH_PRESENCE_RETRIES):
        out = orch.exec(cmd)
        final = {host: int(text.strip()) if (text or "").strip().isdigit() else 0 for host, text in out.items()}
        if final and all(final.values()):
            break
        time.sleep(_FETCH_POLL_WAIT_S)
    if not final or not all(final.values()):
        lifecycle.failed = True
        missing = [host for host, size in final.items() if not size]
        pytest.fail(f"no model bytes under {path} on {missing or 'any host'}")
    lifecycle.record(request.node.nodeid, "model_fetch", time.monotonic() - started)
    lifecycle.record(request.node.nodeid, "model_size", max(final.values()) / 1e9, "GB")


def _gpu_snap(orch):
    try:
        return capture_gpu_metrics(orch)
    except Exception:
        return {}


def _clear_live_server(lifecycle):
    lifecycle.live_server_sig = None
    lifecycle.live_server_job = None
    lifecycle.model_load_s = None
    lifecycle.model_load_memory_mb = None


def _live_server_measurements(lifecycle, signature):
    if getattr(lifecycle, "live_server_sig", None) != signature:
        return None
    if getattr(lifecycle, "live_server_job", None) is None:
        return None
    return (
        getattr(lifecycle, "model_load_s", None),
        getattr(lifecycle, "model_load_memory_mb", None),
    )


def _load_measurements(before, after, elapsed):
    before_vram = before.get("gpu.used_vram")
    after_vram = after.get("gpu.used_vram")
    load_s = elapsed if is_finite_number(elapsed) else None
    load_mb = after_vram - before_vram if is_finite_number(before_vram) and is_finite_number(after_vram) else None
    return load_s, load_mb


def _finite_or_none(value):
    return value if is_finite_number(value) else None


def _record_junit_metrics(node, actuals_by_host):
    actuals = {}
    for host in sorted(actuals_by_host, key=str):
        host_actuals = actuals_by_host[host]
        actuals[str(host)] = {
            definition.name: _finite_or_none(host_actuals[definition.name])
            for definition in METRIC_REGISTRY
            if definition.name in host_actuals
        }
    payload = json.dumps(
        {
            "actuals_by_host": actuals,
            "metric_contract": metric_contract(),
        },
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    properties = [(key, value) for key, value in getattr(node, "user_properties", []) if key != VLLM_JUNIT_PROPERTY]
    properties.append((VLLM_JUNIT_PROPERTY, payload))
    node.user_properties = properties


def openai_compatible_smoke(orch, variant_config, vllm_targets, lifecycle, request):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    job = _new_job(
        orch,
        variant_config,
        isl=_SMOKE_ISL,
        osl=_SMOKE_OSL,
        concurrency=1,
        num_prompts=1,
        ib_hcas=getattr(lifecycle, "ib_hcas", []),
    )
    if job.derive_max_model_len:
        job.max_model_len = _SMOKE_MAX_MODEL_LEN
    started = time.monotonic()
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
    lifecycle.record(request.node.nodeid, "openai_smoke", time.monotonic() - started)
    log.info("OpenAI-compatible smoke results:\n%s", "\n".join(summary))


def _cell_job(orch, variant_config, run, lifecycle):
    return _new_job(
        orch,
        variant_config,
        isl=run.cell.isl,
        osl=run.cell.osl,
        concurrency=run.cell.concurrency,
        num_prompts=run.benchmark_params["num_prompts"],
        benchmark_params=run.benchmark_params,
        ib_hcas=getattr(lifecycle, "ib_hcas", []),
    )


def _launched_job(lifecycle):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    job = getattr(lifecycle, "live_server_job", None)
    if job is None:
        pytest.skip("no disaggregated servers were launched")
    return job


def _run_launch_step(lifecycle, request, label, step):
    started = time.monotonic()
    try:
        step()
    except Exception:
        lifecycle.failed = True
        job = getattr(lifecycle, "live_server_job", None)
        _clear_live_server(lifecycle)
        if job is not None:
            job.dump_server_log()
        raise
    lifecycle.record(request.node.nodeid, label, time.monotonic() - started)


def launch_prefill_servers(orch, variant_config, lifecycle, request):
    """Launch the prefill instance for the first sweep cell; later cells with the same server signature reuse it."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    runs = variant_config.resolved_runs()
    if not runs:
        pytest.skip("the config has no runs")
    _clear_live_server(lifecycle)
    job = _cell_job(orch, variant_config, runs[0], lifecycle)
    lifecycle.live_server_job = job

    def step():
        job.stop_server()
        job.build_server_cmd()
        lifecycle.launch_gpu_before = _gpu_snap(orch)
        lifecycle.launch_started = time.monotonic()
        job.start_prefill()

    _run_launch_step(lifecycle, request, "prefill_launch", step)


def launch_decode_servers(lifecycle, request):
    job = _launched_job(lifecycle)
    _run_launch_step(lifecycle, request, "decode_launch", job.start_decode)


def poll_for_server_ready(orch, lifecycle, request):
    """Wait for both instances to answer, and record the model load time and memory from the prefill launch on."""
    job = _launched_job(lifecycle)

    def step():
        job.wait_servers_ready()
        elapsed = time.monotonic() - lifecycle.launch_started
        load_s, load_mb = _load_measurements(lifecycle.launch_gpu_before, _gpu_snap(orch), elapsed)
        lifecycle.model_load_s = load_s
        lifecycle.model_load_memory_mb = load_mb

    _run_launch_step(lifecycle, request, "server_ready", step)


def launch_proxy_router(lifecycle, request):
    job = _launched_job(lifecycle)

    def step():
        job.start_proxy()
        lifecycle.live_server_sig = job.server_signature()

    _run_launch_step(lifecycle, request, "proxy_router_launch", step)


def disagg_openai_smoke(lifecycle, request):
    """Check the OpenAI-compatible endpoints answer through the live proxy."""
    job = _launched_job(lifecycle)
    summary = []

    def step():
        summary.extend(job.probe_openai_endpoints())

    _run_launch_step(lifecycle, request, "openai_smoke", step)
    log.info("OpenAI-compatible smoke results:\n%s", "\n".join(summary))


def vllm_inference(orch, variant_config, vllm_targets, run, inf_res_dict, lifecycle, request, subtests):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    isl = run.cell.isl
    osl = run.cell.osl
    job = None
    load_s = None
    load_mb = None
    poll_readings = []
    try:
        job = _cell_job(orch, variant_config, run, lifecycle)
        signature = job.server_signature()
        measurements = _live_server_measurements(lifecycle, signature)
        if measurements is not None:
            load_s, load_mb = measurements
            lifecycle.record(request.node.nodeid, "server_ready", 0.0)
        else:
            _clear_live_server(lifecycle)
            job.stop_server()
            job.build_server_cmd()
            before = _gpu_snap(orch)
            started = time.monotonic()
            job.start_server()
            job.wait_ready()
            elapsed = time.monotonic() - started
            lifecycle.record(request.node.nodeid, "server_ready", elapsed)
            after = _gpu_snap(orch)
            load_s, load_mb = _load_measurements(before, after, elapsed)
            lifecycle.live_server_sig = signature
            lifecycle.live_server_job = job
            lifecycle.model_load_s = load_s
            lifecycle.model_load_memory_mb = load_mb

        html_path = getattr(request.config.option, "htmlpath", None)
        html_dir = getattr(request.config, "_test_html_dir", "test_html")
        gpu_log = (
            pathlib.Path(html_path).parent / html_dir / f"gpu_poll_isl{isl}_osl{osl}_conc{run.cell.concurrency}.log"
            if html_path
            else None
        )
        handle = start_gpu_poller(
            orch,
            run_id=f"{request.node.nodeid}_{isl}_{osl}_{run.cell.concurrency}",
            nodes=None if int(job.nnodes) == 1 else list(job.hosts),
        )
        before_prom = scrape_vllm_metrics(orch, job.base_url, job.port_no)
        try:
            job.run_client()
            job.wait_client_complete()
        finally:
            poll_readings = stop_and_collect_gpu_poller(
                orch,
                handle,
                log_path=str(gpu_log) if gpu_log else None,
                model_load_s=load_s,
                model_load_memory_mb=load_mb,
            )
        after_prom = scrape_vllm_metrics(orch, job.base_url, job.port_no)
        results = job.parse_results()

        aggregate = agg_readings(poll_readings)
        gpu_results = {
            "peak_gpu_memory_mb": _finite_or_none(aggregate.get("peak_gpu_memory_mb")),
            "model_load_memory_mb": load_mb,
            "model_load_s": load_s,
            "gpu_bandwidth_util_pct": _finite_or_none(aggregate.get("gpu_bandwidth_util_pct")),
            "gpu_compute_util_pct": _finite_or_none(aggregate.get("gpu_compute_util_pct")),
        }
        prom_results = to_prom_metrics(before_prom, after_prom)
        published_results = {
            host: merge_metric_sources(actuals, gpu_results, prom_results) for host, actuals in results.items()
        }
        inf_res_dict[_cell_result_key(variant_config, run)] = published_results
    except Exception:
        lifecycle.failed = True
        dump_job = getattr(lifecycle, "live_server_job", None) or job
        _clear_live_server(lifecycle)
        if dump_job is not None:
            dump_job.dump_server_log()
        raise
    # Outside the try: a missed threshold fails this cell but must not mark the
    # lifecycle failed, tear down the live server, or skip later cells.
    _verify_cell_metrics(published_results, run, variant_config, lifecycle, request, subtests)


def _verify_cell_metrics(host_dict, run, variant_config, lifecycle, request, subtests):
    """Report the cell's metrics and verify active gates as pytest subtests."""
    verdicts = evaluate_metric_verdicts(
        host_dict,
        variant_config.thresholds.get(run.cell.key) or {},
        enforce_thresholds=variant_config.enforce_thresholds,
    )
    if not verdicts:
        return

    record_benchmark_metric_rows(request.node, verdicts, columns=VLLM_RESULTS_COLUMNS)
    _record_junit_metrics(request.node, host_dict)
    asserted_verdicts = [verdict for verdict in verdicts if verdict["enforced"]]
    started = time.monotonic()
    for verdict in asserted_verdicts:
        with subtests.test(node=verdict["node"], metric=verdict["metric"]):
            if verdict["status"] != "pass":
                pytest.fail(verdict["reason"])
    lifecycle.record(request.node.nodeid, "metric_verification", time.monotonic() - started)


def teardown(orch, lifecycle, request):
    name = orch.get_container_name(orch.container_config, orch.container_config["image"])
    started = time.monotonic()
    orch.teardown_containers()
    lifecycle.record(request.node.nodeid, "teardown", time.monotonic() - started)
    if orch.verify_containers_running(name):
        pytest.fail(f"container {name} still running after teardown_containers()")
    lifecycle.torn_down = True
