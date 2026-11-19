"""
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
"""

import importlib.metadata
from pathlib import Path

import pytest

from cvs.lib.report.platform_info import record_platform_once
from cvs.lib.report.pytest_hooks import (
    attach_rundeck_row_extras,
    cvs_rundeck_bind_module_fixture,
    cvs_rundeck_session_fixture,
)
from cvs.lib.report.run_record import mark_run_started
from cvs.lib.report.subtest_reports import called_from_subtest_context
from cvs.lib.report_plugins import HtmlReportManager, cli_option_value


def _sync_suite_name_from_args(config):
    """Derive suite stem from the first ``*.py`` target in ``config.args``."""
    suite_name = "test"
    for arg in config.args:
        bare = arg.split("::")[0]
        if not bare.startswith("-") and bare.endswith(".py"):
            suite_name = Path(bare).stem
            break
    config._suite_name = suite_name
    config._test_html_dir = f"{suite_name}_html"


def _ensure_html_report_manager(config):
    """Create ``HtmlReportManager`` once; safe if ``pytest_configure`` did not run."""
    _sync_suite_name_from_args(config)
    mgr = getattr(config, "_html_report_manager", None)
    if mgr is not None:
        return mgr

    config._html_report_manager = HtmlReportManager(config)
    return config._html_report_manager


def _auto_register_suite_report(config):
    from cvs.lib.report.auto_register import try_auto_register_suite_report

    _sync_suite_name_from_args(config)
    return try_auto_register_suite_report(config)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    _sync_suite_name_from_args(config)
    _ensure_html_report_manager(config)
    _auto_register_suite_report(config)


@pytest.fixture(scope="session", autouse=True)
def _cvs_rundeck_session(request):
    yield from cvs_rundeck_session_fixture(request)


@pytest.fixture(scope="module", autouse=True)
def _cvs_rundeck_bind_module(request, _cvs_rundeck_session):
    yield from cvs_rundeck_bind_module_fixture(request, _cvs_rundeck_session)


# Add all additional cmd line arguments for the script
def pytest_addoption(parser):
    # Check if options already exist (they might be added by cvs core package)
    try:
        parser.addoption(
            "--cluster_file",
            action="store",
            required=True,
            help="Input file with all the details of the cluster, nodes, switches in JSON format",
        )
    except ValueError:
        # Option already exists, skip
        pass

    try:
        parser.addoption(
            "--config_file",
            action="store",
            required=True,
            help="Input file with all configurations and parameters for tests in JSON format",
        )
    except ValueError:
        # Option already exists, skip
        pass

    try:
        parser.addoption(
            "--config_profile",
            action="store",
            default=None,
            help="Schema v2 config profile name (ATOM and other multi-profile suites)",
        )
    except ValueError:
        pass


def pytest_metadata(metadata):
    """Add CVS version metadata for both console output and HTML report."""

    # Get CVS version - try package metadata first, fallback to version.txt
    try:
        cvs_version = importlib.metadata.version("cvs")
    except importlib.metadata.PackageNotFoundError:
        # Fallback for development mode (running from cloned repo)
        try:
            version_file = Path(__file__).parent.parent / "version.txt"
            cvs_version = version_file.read_text().strip()
        except Exception as e:
            cvs_version = f"Unknown (Error: {e})"

    # Parse command line arguments to get our custom options (just for display).
    # Handles both `--opt value` and `--opt=value` forms.
    cluster_arg = cli_option_value("--cluster_file")
    config_arg = cli_option_value("--config_file")
    cluster_file = Path(cluster_arg).name if cluster_arg else "Not specified"
    config_file = Path(config_arg).name if config_arg else "Not specified"

    # Add custom metadata
    metadata["CVS version"] = cvs_version
    metadata["Cluster File"] = cluster_file
    metadata["Config File"] = config_file


# Order of execution of hooks: (function names are standard names recognized by plugin manager)
# pytest_sessionstart
# pytest_runtest_call (each test's call phase)
# pytest_runtest_makereport (for each test phase)
# pytest_html_results_table_html (when pytest-html renders each row)
# pytest_html_results_summary (when pytest-html builds summary section)
# pytest_sessionfinish (end of session)


# Prepare a clean per-run log directory before tests start.
def pytest_sessionstart(session):
    mark_run_started(session.config)
    _auto_register_suite_report(session.config)
    _ensure_html_report_manager(session.config).setup_log_dir()


# Read the GPU model and ROCm version for the Run Deck after the first test that has a cluster handle.
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    yield
    record_platform_once(item)


# Capture each test report and attach a per-test external log link.
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):  # noqa: ARG001
    outcome = yield
    report = outcome.get_result()
    # Sub-test reports inherit setup capture; their log links would shadow the parent's.
    if not called_from_subtest_context():
        report.extras = _ensure_html_report_manager(item.config).write_test_log(report, item.originalname)
    attach_rundeck_row_extras(item, report)


# Replace inline pytest-html log content with a short externalized-log message.
def pytest_html_results_table_html(report, data):
    HtmlReportManager.replace_table_html(report, data)


# Inject CSS overrides in Summary section.
def pytest_html_results_summary(prefix, summary, postfix):
    HtmlReportManager.inject_style_overrides(prefix)


# Bundle the final HTML report and per-test log files into a zip at session end.
@pytest.hookimpl(hookwrapper=True)
def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    yield  # wait for pytest-html and all other plugins to finish writing the report
    mgr = _ensure_html_report_manager(session.config)
    mgr.generate_suite_reports(session)
    mgr.create_zip_bundle(session)
