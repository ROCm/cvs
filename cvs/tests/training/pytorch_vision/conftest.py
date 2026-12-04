"""Fixtures and sweep parametrization for the PyTorch Vision training suites.

Shared by ``pytorch_vision_single`` and ``pytorch_vision_distributed``.
"""

import json
import os
from pathlib import Path

import pytest

from cvs.core.orchestrators.factory import OrchestratorConfig, OrchestratorFactory
from cvs.lib import globals
from cvs.lib.report.benchmark_metric_registry import (
    benchmark_metric_columns_for_nodeid,
    benchmark_metric_rows_from_item,
    benchmark_metric_rows_from_report,
    mark_collapsible_result_cell,
    patch_benchmark_metrics_into_html,
    stamp_benchmark_metric_rows_on_report,
)
from cvs.lib.report.render.perf_metric_table import render_benchmark_metrics_html
from cvs.lib.training.pytorch_vision.staging import staged_container
from cvs.lib.training.pytorch_vision.utils.config_loader import (
    load_vision_variant,
    validate_sweep_selector,
)
from cvs.lib.training.pytorch_vision.utils.metrics import METRICS
from cvs.lib.utils_lib import resolve_cluster_config_placeholders


log = globals.log


def _deep_merge(base, override):
    if not (isinstance(base, dict) and isinstance(override, dict)):
        return override
    merged = dict(base)
    for key, value in override.items():
        merged[key] = _deep_merge(base[key], value) if key in base else value
    return merged


@pytest.fixture(scope="module")
def cluster_dict(pytestconfig):
    cluster_file = pytestconfig.getoption("cluster_file")
    if not cluster_file:
        pytest.fail("--cluster_file is required")
    with open(cluster_file) as stream:
        return resolve_cluster_config_placeholders(json.load(stream))


@pytest.fixture(scope="module")
def variant_config(pytestconfig, cluster_dict):
    config_file = pytestconfig.getoption("config_file")
    if not config_file:
        pytest.fail("--config_file is required")
    return load_vision_variant(config_file, cluster_dict)


@pytest.fixture(scope="module", autouse=True)
def _guard_topology(pytestconfig, cluster_dict, variant_config):
    """Fail fast when the suite, the config, and the cluster file disagree.

    A distributed config launched under the single-node suite would silently
    train on one node and report it as a scaled result, so the mismatch is a
    hard failure rather than a warning.
    """
    if not variant_config.training.enabled:
        pytest.skip(
            f"protected {variant_config.training.run_mode} profile is disabled; set training.enabled=true explicitly"
        )

    suite = getattr(pytestconfig, "_suite_name", "") or ""
    suite_is_distributed = suite.endswith("_distributed")
    config_is_distributed = variant_config.training.distributed
    if suite_is_distributed != config_is_distributed:
        wanted = "true" if suite_is_distributed else "false"
        pytest.fail(
            f"{suite or 'this suite'} requires training.distributed={wanted}, "
            f"config has {str(config_is_distributed).lower()}"
        )

    nodes = list((cluster_dict.get("node_dict") or {}).keys())
    if config_is_distributed:
        if len(nodes) < 2:
            pytest.fail(f"pytorch_vision_distributed requires two or more cluster nodes, received {nodes}")
    elif len(nodes) != 1:
        pytest.fail(f"pytorch_vision_single requires exactly one cluster node, received {nodes}")


class Lifecycle:
    def __init__(self):
        self.failed = False
        self.torn_down = False
        self.image_ids = {}
        self.repeat_schedule_done = False
        self.sweep_failures = {}
        self.grad_norm_series = {}
        self.report = {}
        self.artifacts = {}

    def record(self, nodeid, label, value, unit="s"):
        self.report.setdefault(nodeid, []).append((label, value, unit))

    def add_artifact(self, nodeid, name, rel_path, abs_path):
        """Register a per-test report artifact (e.g. loss-curve PNG) for linking."""
        self.artifacts.setdefault(nodeid, []).append((name, rel_path, abs_path))


@pytest.fixture(scope="module")
def lifecycle():
    return Lifecycle()


@pytest.fixture(scope="module")
def training_results():
    return {}


@pytest.fixture(scope="module")
def loss_series():
    """Ordered (step, loss) pairs per sweep, used to render loss-curve PNGs."""
    return {}


@pytest.fixture(scope="module")
def metric_rows():
    """Accumulated metric verdicts rendered into the shared metric-results page."""
    return []


@pytest.fixture(scope="module")
def train_res_dict():
    """Flat deck-facing sweep results. The Run Deck profile binds this fixture."""
    return {}


_METRIC_TEST_NAME = "test_metric"


def _nodeid_test_name(nodeid):
    return nodeid.rsplit("::", 1)[-1].split("[", 1)[0]


def _is_url_extra(extra):
    return isinstance(extra, dict) and extra.get("format_type") == "url"


def _attach_metric_verdict_extras(report, nodeid, rows):
    """Keep link extras and add the collapsible per-metric verdict panel."""
    if not rows:
        return
    try:
        import pytest_html
    except ImportError:
        return
    extras = [extra for extra in getattr(report, "extras", []) or [] if _is_url_extra(extra)]
    columns = benchmark_metric_columns_for_nodeid(nodeid)
    extras.append(pytest_html.extras.html(render_benchmark_metrics_html(rows, columns=columns)))
    report.extras = extras
    stamp_benchmark_metric_rows_on_report(report, rows)


@pytest.fixture(scope="module")
def orch(cluster_dict, variant_config, lifecycle):
    container = staged_container(
        _deep_merge(cluster_dict.get("container", {}), variant_config.container.model_dump()),
        variant_config.training.dataset_staging,
    )
    config = OrchestratorConfig.from_configs(
        cluster_dict,
        {"orchestrator": "container", "container": container},
    )
    orchestrator = OrchestratorFactory.create_orchestrator(log, config)
    yield orchestrator
    if not lifecycle.torn_down:
        log.info("PyTorch Vision leak guard: tearing down container")
        orchestrator.teardown_containers()


def pytest_collection_modifyitems(items):
    order = {
        "test_stage_dataset": -1,
        "test_launch_container": 0,
        "test_support_matrix_gate": 1,
        "test_verify_environment": 2,
        "test_real_data_smoke": 3,
        "test_training": 4,
        "test_rocal_overhead_comparisons": 5,
        "test_metric": 6,
        "test_loss_curve": 7,
        "test_convergence": 8,
        "test_print_results_table": 9,
        "test_teardown": 10,
    }
    items.sort(key=lambda item: order.get(item.originalname or item.name.split("[")[0], 99))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call":
        return
    if _nodeid_test_name(report.nodeid) == _METRIC_TEST_NAME:
        extras = getattr(report, "extras", [])
        if report.outcome != "skipped":
            mgr = getattr(item.config, "_html_report_manager", None)
            if mgr is not None and getattr(mgr, "is_enabled", False):
                try:
                    import pytest_html

                    link = f"{mgr._test_html_dir}/metric_results.html"
                    extras.append(pytest_html.extras.url(link, name="Metric Results"))
                    report.extras = extras
                except ImportError:
                    pass
        _attach_metric_verdict_extras(report, item.nodeid, benchmark_metric_rows_from_item(item))
        return
    current = item.funcargs.get("lifecycle")
    rows = getattr(current, "report", {}).get(item.nodeid) if current else None
    artifacts = getattr(current, "artifacts", {}).get(item.nodeid) if current else None

    # Every metric row also links to the one shared metric-results page written
    # by test_print_results_table, alongside its own per-test log link.
    metric_link = None
    if (item.originalname or "") == "test_metric":
        mgr = getattr(item.config, "_html_report_manager", None)
        if mgr is not None and getattr(mgr, "is_enabled", False):
            metric_link = f"{mgr._test_html_dir}/metric_results.html"

    if not rows and not artifacts and not metric_link:
        return
    try:
        import pytest_html
    except ImportError:
        return

    extras = getattr(report, "extras", [])

    if metric_link:
        extras.append(pytest_html.extras.url(metric_link, name="Metric Results"))

    if rows:
        body = "".join(f"<tr><td>{label}</td><td>{value:.3f}</td><td>{unit}</td></tr>" for label, value, unit in rows)
        extras.append(
            pytest_html.extras.html(f"<table><tr><th>stage</th><th>value</th><th>unit</th></tr>{body}</table>")
        )

    for name, rel_path, abs_path in artifacts or []:
        extras.append(pytest_html.extras.url(rel_path, name=name))
        try:
            import base64

            with open(abs_path, "rb") as fp:
                b64 = base64.b64encode(fp.read()).decode("ascii")
            extras.append(pytest_html.extras.png(b64, name=name))
        except Exception:  # noqa: BLE001 - a missing thumbnail must not fail the row
            log.debug("could not inline thumbnail %s", abs_path, exc_info=True)

    report.extras = extras


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_runtest_logreport(report):
    """Re-attach the per-metric panel after pytest-html stores the call report."""
    yield
    if report.when != "call" or _nodeid_test_name(report.nodeid) != _METRIC_TEST_NAME:
        return
    rows = benchmark_metric_rows_from_report(report)
    if rows:
        _attach_metric_verdict_extras(report, report.nodeid, rows)


@pytest.hookimpl(trylast=True)
def pytest_html_results_table_html(report, data):
    """Drop the inline log for test_metric rows; the collapsible panel replaces it."""
    if _nodeid_test_name(report.nodeid) != _METRIC_TEST_NAME:
        return
    if benchmark_metric_rows_from_report(report):
        del data[:]


@pytest.hookimpl(trylast=True)
def pytest_html_results_table_row(report, cells):
    """Mark test_metric result cells collapsible so the metric panel expands."""
    if report.when != "call" or _nodeid_test_name(report.nodeid) != _METRIC_TEST_NAME:
        return
    if benchmark_metric_rows_from_report(report):
        cells[0] = mark_collapsible_result_cell(str(cells[0]))


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Patch pytest-html so test_metric rows expose the collapsible panel."""
    yield
    htmlpath = getattr(session.config.option, "htmlpath", None)
    if htmlpath:
        patch_benchmark_metrics_into_html(Path(htmlpath), benchmark_test_name=_METRIC_TEST_NAME)


def pytest_generate_tests(metafunc):
    config_file = metafunc.config.getoption("config_file")
    if not config_file or not os.path.isfile(config_file):
        return
    with open(config_file) as stream:
        raw = json.load(stream)

    training = raw.get("training", {})
    sweeps = training.get("sweeps", [])
    by_name = {sweep["name"]: sweep for sweep in sweeps}
    enabled = training.get("enabled_sweep_list") or list(by_name)
    validate_sweep_selector(
        by_name.keys(),
        enabled,
        [sweep["label"] for sweep in sweeps],
    )

    if "metric" in metafunc.fixturenames:
        cases = [(sweep_name, metric) for sweep_name in enabled for metric, _unit in METRICS]
        metafunc.parametrize(
            "sweep_name,metric",
            cases,
            ids=[f"{by_name[sweep_name]['label']}-{metric}" for sweep_name, metric in cases],
        )
    elif "sweep_name" in metafunc.fixturenames:
        metafunc.parametrize(
            "sweep_name",
            enabled,
            ids=[by_name[sweep_name]["label"] for sweep_name in enabled],
        )
