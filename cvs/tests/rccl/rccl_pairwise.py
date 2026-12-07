import json

import pytest

from cvs.core.scheduler import Scheduler, detect_scheduler, is_managed_compute
from cvs.lib import rccl_lib
from cvs.lib.utils_lib import *
from cvs.lib.verify_lib import *
from cvs.lib import globals
from cvs.lib.report.profiles.hooks.rccl_session import publish_graph
from cvs.tests.rccl._case_report import RcclCaseReporter

log = globals.log

SPUR_SUBSET_SKIP = (
    'SPUR 0.11 ignores --nodelist on job steps; pairwise/incremental RCCL is not '
    'supported until Spur applies -w to nested steps.'
)

rccl_res_dict = {}
rccl_run_nodes = {}
rccl_verdicts = []


class _HostSubset:
    """Expose host-level command results only for one pairwise node subset."""

    def __init__(self, orch, hosts):
        self.orch = orch
        self.hosts = list(hosts)

    def exec(self, cmd, **kwargs):
        return self.orch.exec_on_host(cmd, hosts=self.hosts, **kwargs)


def _skip_if_spur_cannot_select_nodes():
    if is_managed_compute() and detect_scheduler() == Scheduler.SPUR:
        pytest.skip(SPUR_SUBSET_SKIP)


def run_pairwise_rccl(orch, node_pair_vpc, node_pair_mgmt, config_dict, phase_label):
    """
    Run all_reduce_perf across exactly len(node_pair_mgmt) nodes and report
    whether the run was clean (no new entries in globals.error_list).

    Used for Phase 0 (1 node), Phase 1 (2 nodes: reference + candidate), and
    Phase 2 (N nodes: current valid group + candidate) — no_of_nodes always
    matches the number of nodes actually passed in, so callers do not need to
    special-case the node count.

    Cluster-specific NCCL/UCX tuning that the original bash tool hardcoded
    inline (NCCL_IB_HCA, NCCL_IB_GID_INDEX, NCCL_SOCKET_IFNAME, NCCL_DMABUF_ENABLE,
    forced UCX PML) is expected to come from config_dict['env_source_script']
    here — it is not reproduced inline, so that script must be kept in sync
    with the target cluster's fabric for results to be comparable to the bash
    tool's.

    Args:
        orch:             Orchestrator for RCCL execution.
        node_pair_vpc:    List of VPC IPs to pass to mpirun.
        node_pair_mgmt:   List of mgmt hostnames (used as cluster_node_list).
        config_dict:      RCCL config dict (mpi_params, rccl_test_params, cvs_params).
        phase_label:      Human-readable label for logging (e.g. 'Phase1 nodeA<->nodeB').

    Returns:
        (result_dict, clean_run, errors) tuple.
        result_dict is the raw list returned by RcclJob.run_perf(), or None on exception.
        clean_run is True only if no new failures were recorded during the call.
        errors contains those new failures.
    """
    log.info('─' * 60)
    log.info('Running pairwise RCCL: %s', phase_label)
    log.info('Nodes (VPC): %s', node_pair_vpc)

    mpi_params_pair = dict(config_dict['mpi_params'])
    mpi_params_pair['no_of_nodes'] = str(len(node_pair_mgmt))

    error_count_before = len(globals.error_list)
    diagnostic_hosts = _HostSubset(orch, node_pair_mgmt)
    can_scan_dmesg = False
    start_time = None
    try:
        sudo_status = get_passwordless_sudo_status(diagnostic_hosts)
        can_scan_dmesg = set(sudo_status) == set(node_pair_mgmt) and all(sudo_status.values())
        if can_scan_dmesg:
            diagnostic_hosts.exec('sudo echo "Starting RCCL pairwise phase" | sudo tee /dev/kmsg')
        else:
            no_sudo_nodes = [node for node in node_pair_mgmt if not sudo_status.get(node, False)]
            log.warning(
                "Skipping pairwise dmesg markers/verification because passwordless sudo is unavailable on nodes: %s",
                no_sudo_nodes,
            )
        start_time = diagnostic_hosts.exec('date +"%a %b %e %H:%M:%S"')
    except Exception as exc:
        log.warning('Pairwise pre-run host diagnostics failed for %s: %s', phase_label, exc)
        can_scan_dmesg = False

    result_dict = None
    job = None
    try:
        pair_config = dict(config_dict)
        pair_config['mpi_params'] = mpi_params_pair
        # Flat results.<test_name> thresholds aren't rank-count scoped; keep named references, and let a missing
        # rank key warn instead of failing, since pairwise_min_bw is this suite's own gate.
        reference_namespaces = (*rccl_lib.NIC_TYPES, rccl_lib.SCALE_OUT, rccl_lib.SCALE_UP)
        pair_config['results'] = {
            key: value for key, value in config_dict.get('results', {}).items() if key in reference_namespaces
        }
        job = rccl_lib.RcclJob.from_config(
            orch,
            'all_reduce_perf',
            pair_config,
            node_pair_mgmt,
            node_pair_vpc,
            require_reference=False,
        )
        result_dict = job.run_perf()
        log.info('Pairwise result for %s: %s', phase_label, result_dict)
    except Exception as exc:
        log.error('Pairwise RCCL failed for %s: %s', phase_label, exc)
        fail_test(f'Pairwise RCCL for {phase_label} raised {exc!r}')
        result_dict = None
    finally:
        rccl_res_dict[phase_label] = result_dict or []
        rccl_run_nodes[phase_label] = list(node_pair_mgmt)
        if job is not None:
            rccl_verdicts.extend(
                dict(verdict, label=phase_label) for verdict in (job.verdicts or []) if isinstance(verdict, dict)
            )
        try:
            if can_scan_dmesg:
                diagnostic_hosts.exec('sudo echo "End of RCCL pairwise phase" | sudo tee /dev/kmsg')
            end_time = diagnostic_hosts.exec('date +"%a %b %e %H:%M:%S"')
            if can_scan_dmesg and start_time is not None:
                verify_dmesg_for_errors(diagnostic_hosts, start_time, end_time, till_end_flag=False)
        except Exception as exc:
            log.warning('Pairwise post-run host diagnostics failed for %s: %s', phase_label, exc)

    errors = list(globals.error_list[error_count_before:])
    clean_run = not errors
    if not clean_run:
        log.error('Pairwise RCCL for %s reported errors: %s', phase_label, errors)
    return result_dict, clean_run, errors


def _failure_reason(summary, errors):
    """Case-row reason with failures recorded during the phase."""
    return '\n'.join([summary, *errors]) if errors else summary


# ─────────────────────────────────────────────
# Helper: evaluate pass / fail from result_dict
# ─────────────────────────────────────────────


def _extract_best_bw(result_dict):
    """
    Return the measured busBw (GB/s) for the in-place all_reduce measurement
    at the largest message size tested, or None if unavailable.

    RcclJob.run_perf() returns a flat list of raw rccl-tests JSON entries
    (schema cvs/schema/rccl.py:RcclTests), each keyed 'busBw' (float),
    'size' (int, bytes), and 'inPlace' (0 or 1) — NOT a 'bus_bw' dict.
    Selecting the largest-size, in-place row mirrors RcclVerifier.check_bus_bw's
    in-place branch and matches bash's get_final_bw_only at the largest swept
    size. With the shipped end_msg_size of 8g, that is 8589934592 bytes.
    """
    if not result_dict:
        return None

    inplace_entries = [
        entry for entry in result_dict if isinstance(entry, dict) and entry.get('inPlace') == 1 and 'busBw' in entry
    ]
    if not inplace_entries:
        return None

    largest = max(inplace_entries, key=lambda entry: entry.get('size', 0))
    try:
        return float(largest['busBw'])
    except (TypeError, ValueError):
        return None


def _is_pairwise_pass(result_dict, clean_run, min_bw_gbps, require_bw_check):
    """
    Pass criterion for a pairwise/incremental RCCL run:
      - the rccl_perf call completed without raising, AND
      - clean_run is True (no new entries were added to globals.error_list
        during the call — i.e. no ORTE/NCCL error, no missing-bandwidth-marker
        failure, no schema validation failure), AND
      - result_dict is non-empty, AND
      - (only when require_bw_check and min_bw_gbps > 0) the measured busBw at
        the largest message size meets or exceeds min_bw_gbps.

    require_bw_check=False reproduces bash's Phase 1 semantics (clean exit
    only, no pairwise_min_bw gate). With verify_bus_bw on, clean_run is already
    False when a configured NIC/rank results entry is not met; a sub-run whose
    rank count has no entry is not gated on bus bandwidth. require_bw_check=True
    reproduces bash's Phase 2 semantics (clean exit AND BusBW >= MIN_BW).
    min_bw_gbps <= 0 always skips the pairwise_min_bw comparison.
    """
    if not (clean_run and result_dict):
        return False

    if not require_bw_check or min_bw_gbps <= 0:
        return True

    best_bw = _extract_best_bw(result_dict)
    if best_bw is None:
        log.error('No in-place busBw measurement found in result — treating as failure.')
        return False

    log.info('Best bus BW observed: %.2f GB/s  (threshold: %.2f GB/s)', best_bw, min_bw_gbps)
    return best_bw >= min_bw_gbps


def _persist_pairwise_artifact(config_dict, phase_key, data):
    """
    Persist minimal pass/fail bookkeeping for a phase to a local JSON file so
    the outcome of a run survives beyond the log. Merges into any existing
    file under the same path so Phase 1 and Phase 2 results end up together.
    """
    results_file = config_dict.get('cvs_params', {}).get('pairwise_results_file', '/tmp/rccl_pairwise_results.json')
    try:
        try:
            with open(results_file) as f:
                existing = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            existing = {}
        existing[phase_key] = data
        with open(results_file, 'w') as f:
            json.dump(existing, f, indent=2)
        log.info('Persisted %s results to %s', phase_key, results_file)
    except OSError as exc:
        log.error('Failed to persist %s results to %s: %s', phase_key, results_file, exc)


# Phase 1 survivors (mgmt hostnames, reference node excluded), populated by
# test_rccl_pairwise for test_rccl_incremental to consume. None until Phase 1
# has run in this process.
_phase1_survivors = None


# ─────────────────────────────────────────────
# Test cases
# ─────────────────────────────────────────────


def test_collect_hostinfo(orch):
    """Collect basic ROCm / host info from all nodes."""
    globals.error_list = []
    orch.all.exec('cat /opt/rocm/.info/version')
    orch.all.exec('hipconfig')
    orch.all.exec('rocm_agent_enumerator')
    update_test_result()


def test_collect_networkinfo(orch):
    """Collect basic RDMA / verbs info from all nodes."""
    globals.error_list = []
    orch.all.exec('rdma link')
    orch.all.exec('ibv_devinfo')
    update_test_result()


def test_rccl_pairwise(orch, node_list, config_dict, vpc_node_list, request, subtests):
    """
    Phase 0 + Phase 1: reference-node sanity check then pairwise validation.

    Phase 0 — single-node sanity check on the reference (first) node.
    Phase 1 — for every remaining node, run all_reduce_perf between the
               reference node and the candidate node.

    Passes if:
      - Phase 0 succeeds on the reference node, AND
      - Every pairwise test in Phase 1 succeeds.

    Failures are accumulated and reported at the end so that all pairs are
    always tested regardless of individual failures.
    Each phase/candidate is reported as a pytest sub-test and HTML case row.

    Config knobs consumed from config_dict['cvs_params']:
      - pairwise_min_bw   (float, GB/s, default 0 → no BW check)
    """
    _skip_if_spur_cannot_select_nodes()
    globals.error_list = []
    reporter = RcclCaseReporter(request, subtests)

    min_bw = float(config_dict.get('cvs_params', {}).get('pairwise_min_bw', 0))

    if len(node_list) < 1:
        fail_test('No nodes found in cluster_dict — cannot run pairwise test.')
        update_test_result()
        return

    # ── Phase 0: single-node sanity on the reference node ────────────────────
    ref_mgmt = node_list[0]
    ref_vpc = vpc_node_list[0]

    log.info('=' * 60)
    log.info('PHASE 0 — Single-node sanity check on reference node: %s', ref_mgmt)
    log.info('=' * 60)

    sanity_label = f'Phase0 sanity {ref_mgmt}'
    sanity_result, sanity_clean, sanity_errors = run_pairwise_rccl(
        orch,
        node_pair_vpc=[ref_vpc],
        node_pair_mgmt=[ref_mgmt],
        config_dict=config_dict,
        phase_label=sanity_label,
    )

    sanity_ok = bool(sanity_clean and sanity_result)
    sanity_failure = (
        f'PHASE 0 FAILED: Reference node {ref_mgmt} did not pass the '
        f'single-node sanity check.  Aborting pairwise phase.'
    )
    reporter.report_phase(
        '0',
        ref_mgmt,
        sanity_label,
        sanity_ok,
        _failure_reason(sanity_failure, sanity_errors),
        best_bw=_extract_best_bw(sanity_result),
    )
    if not sanity_ok:
        fail_test(sanity_failure)
        update_test_result()
        return

    log.info('PHASE 0 PASSED: Reference node %s is healthy.', ref_mgmt)

    # ── Phase 1: pairwise tests ───────────────────────────────────────────────
    log.info('=' * 60)
    log.info('PHASE 1 — Pairwise validation (reference node: %s)', ref_mgmt)
    log.info('=' * 60)

    phase1_pass = []
    phase1_fail = []

    for idx in range(1, len(node_list)):
        cand_mgmt = node_list[idx]
        cand_vpc = vpc_node_list[idx]
        label = f'Phase1 {ref_mgmt} <-> {cand_mgmt}'

        result, clean_run, errors = run_pairwise_rccl(
            orch,
            node_pair_vpc=[ref_vpc, cand_vpc],
            node_pair_mgmt=[ref_mgmt, cand_mgmt],
            config_dict=config_dict,
            phase_label=label,
        )

        # Phase 1 does not add the Phase 2 pairwise_min_bw gate.
        passed = _is_pairwise_pass(result, clean_run, min_bw, require_bw_check=False)
        failure = f'Pairwise test failed: {label}'
        if passed:
            log.info('PHASE 1 PASS: %s', label)
            phase1_pass.append(cand_mgmt)
        else:
            log.error('PHASE 1 FAIL: %s', label)
            phase1_fail.append(cand_mgmt)
            fail_test(failure)
        reporter.report_phase(
            '1', cand_mgmt, label, passed, _failure_reason(failure, errors), best_bw=_extract_best_bw(result)
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info('=' * 60)
    log.info('PAIRWISE SUMMARY')
    log.info('Reference node  : %s', ref_mgmt)
    log.info('Passed (%d)     : %s', len(phase1_pass), phase1_pass)
    log.info('Failed (%d)     : %s', len(phase1_fail), phase1_fail)
    log.info('=' * 60)

    global _phase1_survivors
    _phase1_survivors = list(phase1_pass)
    _persist_pairwise_artifact(
        config_dict,
        'phase1',
        {'reference_node': ref_mgmt, 'passed': phase1_pass, 'failed': phase1_fail},
    )

    update_test_result()


def test_rccl_incremental(orch, node_list, config_dict, vpc_node_list, request, subtests):
    """
    Phase 2: incremental cluster build.

    Starting from the reference node, add one candidate at a time.
    A candidate is accepted into the valid cluster only when all_reduce_perf
    across [current valid nodes + candidate] runs cleanly AND meets the
    bandwidth threshold. Candidates are Phase 1 survivors only (matching
    bash, which reads phase1_successful_hosts.txt) — a node that failed
    Phase 1 is not retried here.

    Config knobs consumed from config_dict['cvs_params']:
      - pairwise_min_bw   (float, GB/s, default 0 → no BW check for Phase 2)
    Each phase/candidate is reported as a pytest sub-test and HTML case row.
    """
    _skip_if_spur_cannot_select_nodes()
    globals.error_list = []
    reporter = RcclCaseReporter(request, subtests)

    min_bw = float(config_dict.get('cvs_params', {}).get('pairwise_min_bw', 0))

    if len(node_list) < 2:
        log.warning('Only %d node(s) in cluster — skipping incremental phase.', len(node_list))
        update_test_result()
        return

    log.info('=' * 60)
    log.info('PHASE 2 — Incremental cluster build')
    log.info('=' * 60)

    ref_mgmt = node_list[0]
    ref_vpc = vpc_node_list[0]
    mgmt_to_vpc = dict(zip(node_list, vpc_node_list))

    global _phase1_survivors
    if _phase1_survivors is not None:
        candidate_mgmt_list = _phase1_survivors
        log.info('Phase 2 consuming %d Phase 1 survivor(s): %s', len(candidate_mgmt_list), candidate_mgmt_list)
    else:
        candidate_mgmt_list = node_list[1:]
        log.warning(
            'Phase 1 survivor list unavailable (test_rccl_pairwise did not run first in this '
            'session) — falling back to testing all %d candidate node(s).',
            len(candidate_mgmt_list),
        )

    # Seed the valid set with the reference node
    valid_mgmt = [ref_mgmt]
    valid_vpc = [ref_vpc]

    phase2_pass = []
    phase2_fail = []

    for cand_mgmt in candidate_mgmt_list:
        cand_vpc = mgmt_to_vpc[cand_mgmt]

        trial_mgmt = valid_mgmt + [cand_mgmt]
        trial_vpc = valid_vpc + [cand_vpc]
        label = f'Phase2 {len(trial_mgmt)}-node cluster (adding {cand_mgmt})'

        log.info('Attempting to add node: %s  (cluster size would be %d)', cand_mgmt, len(trial_mgmt))

        result, clean_run, errors = run_pairwise_rccl(
            orch,
            node_pair_vpc=trial_vpc,
            node_pair_mgmt=trial_mgmt,
            config_dict=config_dict,
            phase_label=label,
        )

        # Phase 2 pass criterion matches bash: clean exit AND BusBW >= pairwise_min_bw.
        passed = _is_pairwise_pass(result, clean_run, min_bw, require_bw_check=True)
        failure = f'Incremental test failed when adding {cand_mgmt}: {label}'
        if passed:
            log.info('PHASE 2 PASS: %s', label)
            valid_mgmt.append(cand_mgmt)
            valid_vpc.append(cand_vpc)
            phase2_pass.append(cand_mgmt)
        else:
            log.error('PHASE 2 FAIL: Node %s degraded cluster — excluding.', cand_mgmt)
            phase2_fail.append(cand_mgmt)
            fail_test(failure)
        reporter.report_phase(
            '2',
            cand_mgmt,
            label,
            passed,
            _failure_reason(failure, errors),
            best_bw=_extract_best_bw(result),
            min_bw=min_bw if min_bw > 0 else None,
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info('=' * 60)
    log.info('PHASE 2 SUMMARY')
    log.info('Final valid cluster (%d nodes) : %s', len(valid_mgmt), valid_mgmt)
    log.info('Excluded nodes      (%d)       : %s', len(phase2_fail), phase2_fail)
    log.info('=' * 60)

    _persist_pairwise_artifact(
        config_dict,
        'phase2',
        {'final_valid_cluster': valid_mgmt, 'excluded_nodes': phase2_fail},
    )

    update_test_result()


def test_gen_graph(cvs_results_dict):
    globals.error_list = []
    log.info('Final pairwise result dict')
    log.info("%s", rccl_res_dict)
    try:
        graph = publish_graph(rccl_res_dict, cvs_results_dict)
        log.info("%s", graph)
    except Exception:
        log.warning("RCCL pairwise Run Deck results unavailable", exc_info=True)
    update_test_result()
