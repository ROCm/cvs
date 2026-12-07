'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

RCCL acceptance sweep: the AMD Instinct System Acceptance guide's multi-node RCCL test.

Runs the guide's collectives on every node in the cluster file, cycle after cycle, for the guide's
10 hours. Needs a config with "profile": "acceptance" (rccl/rccl_acceptance_config.json).
'''

import json
import time

import pytest

from cvs.core.run_layout import RunLayout
from cvs.lib import acceptance_profile, globals, rccl_acceptance, rccl_lib
from cvs.lib.report.profiles.hooks.rccl_session import publish_graph
from cvs.lib.utils_lib import fail_test, get_passwordless_sudo_status, update_test_result
from cvs.lib.verify_lib import DmesgWindow, dmesg_during_test_enabled
from cvs.lib.rocm_plib import skipped_sudo_work
from cvs.tests.rccl._case_report import RcclCaseReporter
from cvs.tests.rccl.rccl_perf import (  # noqa: F401  pytest collects these setup steps for this suite too
    test_collect_hostinfo,
    test_collect_networkinfo,
    test_disable_firewall,
    test_print_env_once,
)

log = globals.log

rccl_res_dict = {}
rccl_verdicts = []

SUMMARY_FILE = 'rccl_acceptance_summary.json'


@pytest.fixture(scope="module")
def acceptance_config(config_dict, node_list):
    """The rccl config with the acceptance profile's guide values pinned."""
    try:
        return acceptance_profile.apply_rccl_profile(config_dict, len(node_list))
    except acceptance_profile.AcceptanceProfileError as error:
        pytest.fail(str(error), pytrace=False)


def _base_result_file(config):
    configured = (config.get('cvs_params') or {}).get('rccl_result_file')
    return str(configured) if configured else str(RunLayout.get().run_dir / 'rccl_result_file.json')


def _cycle_config(config, base_result_file, cycle):
    cycle_config = dict(config)
    cycle_config['cvs_params'] = dict(config['cvs_params'])
    cycle_config['cvs_params']['rccl_result_file'] = rccl_acceptance.cycle_result_file(base_result_file, cycle)
    return cycle_config


def _write_summary(summary):
    path = RunLayout.get().run_dir / SUMMARY_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        log.info('RCCL acceptance summary written to %s', path)
    except OSError as error:
        log.error('Could not write RCCL acceptance summary %s: %s', path, error)


def test_rccl_acceptance_sweep(orch, node_list, vpc_node_list, acceptance_config, request, subtests):
    """
    Run the guide's collectives on the full cluster in cycles until the sweep duration has passed.

    Fails on a launch failure or hang (the sweep stops there), corrupted results (#wrong > 0),
    errors in the RCCL output or dmesg, and bus bandwidth that does not rise with message size.
    The guide's all_reduce bars are two-node figures and do not gate this full-cluster sweep.
    """
    globals.error_list = []
    duration_s, overridden = acceptance_profile.sweep_duration(acceptance_config)
    tolerance = rccl_acceptance.monotonic_tolerance(acceptance_config)
    gate_min_size = rccl_acceptance.monotonic_gate_min_size(acceptance_config)
    collectives = list(rccl_lib.configured_collectives(acceptance_config))
    base_result_file = _base_result_file(acceptance_config)

    sudo_status = get_passwordless_sudo_status(orch.all)
    can_use_sudo = all(sudo_status.values())
    if not can_use_sudo:
        log.warning(
            'Skipping %s because passwordless sudo is unavailable on at least one node',
            skipped_sudo_work(acceptance_config),
        )

    reporter = RcclCaseReporter(request, subtests)
    schedule = rccl_acceptance.SweepSchedule(duration_s, clock=time.monotonic)
    runs = []
    stopped_reason = 'duration reached'
    cycle = 0
    log.info(
        'RCCL acceptance sweep: %d nodes, %d collectives, %d s%s',
        len(node_list),
        len(collectives),
        duration_s,
        ' (shortened by override)' if overridden else '',
    )
    while stopped_reason == 'duration reached':
        started_in_cycle = 0
        for collective in collectives:
            if not schedule.should_start(collective, cycle):
                break
            started_in_cycle += 1
            label = f'{collective} cycle {cycle}'
            dmesg_window = None
            if can_use_sudo:
                dmesg_window = DmesgWindow(orch.all, label, dmesg_during_test_enabled(acceptance_config))
                dmesg_window.open()

            errors_before = len(globals.error_list)
            started = time.monotonic()
            job = rccl_lib.RcclJob.from_config(
                orch, collective, _cycle_config(acceptance_config, base_result_file, cycle), node_list, vpc_node_list
            )
            rows = job.run_perf()
            run_s = time.monotonic() - started
            schedule.record(collective, run_s)

            verdicts = list(job.verdicts)
            recorded_dips = []
            if rows:
                shape, recorded_dips = rccl_acceptance.monotonic_check(rows, tolerance, gate_min_size)
                for dip in recorded_dips:
                    log.warning('%s (below the %d-byte gate; recorded, not failed)', dip, gate_min_size)
                for verdict in shape:
                    if verdict['status'] == 'fail':
                        fail_test(verdict['message'])
                verdicts.extend(shape)
                rccl_res_dict.setdefault(collective, []).extend(rows)
            reporter.report_verdicts(verdicts, label)
            rccl_verdicts.extend(verdicts)

            if dmesg_window:
                dmesg_window.close_and_scan()

            new_errors = globals.error_list[errors_before:]
            runs.append(
                {
                    'cycle': cycle,
                    'collective': collective,
                    'elapsed_s': round(run_s, 1),
                    'rows': len(rows or []),
                    'status': 'fail' if new_errors else 'pass',
                    'errors': list(new_errors),
                    'recorded_dips': recorded_dips,
                }
            )
            if not rows:
                stopped_reason = f'{collective} produced no results in cycle {cycle}'
                log.error('Stopping the RCCL acceptance sweep: %s', stopped_reason)
                break
        if started_in_cycle < len(collectives):
            break
        cycle += 1

    summary = rccl_acceptance.sweep_summary(duration_s, overridden, schedule.elapsed(), runs, stopped_reason)
    _write_summary(summary)
    log.info(
        'RCCL acceptance sweep finished: %d cycle(s), %d run(s), %d failed, %.0f s elapsed (target %d s); %s',
        summary['cycles_started'],
        summary['collective_runs'],
        summary['failed_runs'],
        summary['elapsed_s'],
        duration_s,
        stopped_reason,
    )
    if overridden:
        log.warning('Duration override set: this is not a guide-conformant acceptance run')
    update_test_result()


def test_gen_graph(cvs_results_dict):
    """Publish every cycle's results to the Run Deck; repeated sizes are averaged per collective."""
    publish_graph(rccl_res_dict, cvs_results_dict)
