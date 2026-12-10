"""
Report Generation Module

This module provides functionality for generating preflight test reports in various formats.
"""

import csv
import html
import json
from pathlib import Path

from cvs.lib.preflight.base import PreflightCheck
from cvs.lib.preflight.ifoe_l2_connectivity import gpu_bdf_from_ifoe
from cvs.lib.preflight.mtu_check import (
    DEFAULT_MIN_ACTIVE_MTU,
    DEFAULT_MIN_NETDEV_MTU,
    INFINIBAND,
    transport_label,
)
from cvs.lib.preflight.node_smoke import (
    DEFAULT_ARTIFACTS_ROOT_DIR,
    NODE_SMOKE_TIER1_LABEL,
    NODE_SMOKE_TIER2_LABEL,
    NODE_SMOKE_TIER3_LABEL,
    get_nested_config,
)
from cvs.lib.preflight.node_smoke_counts import (
    aggregate_node_smoke_test_counts,
    aggregate_tier3_test_counts,
    format_tests_run_suffix,
)
from cvs.lib.preflight.node_smoke_rows import (
    build_tier1_metric_rows,
    build_tier2_metric_rows,
    build_tier3_metric_rows,
    check_warnings,
    row_is_failure,
    tier1_runner_outcome,
    tier2_runner_outcome,
    unexplained_tier1_nodes,
)
from cvs.lib.report.render.perf_metric_table import render_benchmark_metrics_html
from cvs.lib import globals

log = globals.log

PREFLIGHT_CHECK_DISPLAY_NAMES = {
    'rdma_mtu': 'RDMA MTU',
    'node_smoke_tier1': NODE_SMOKE_TIER1_LABEL,
    'node_smoke_tier2': NODE_SMOKE_TIER2_LABEL,
    'node_smoke_tier3': NODE_SMOKE_TIER3_LABEL,
    'node_smoke': NODE_SMOKE_TIER1_LABEL,
    'tier3_info': NODE_SMOKE_TIER3_LABEL,
}
CRASHED_CHECKS_KEY = 'crashed_checks'
_FAILING_STATUSES = ('FAIL', 'BLOCKED', 'ERROR')
# Stage labels match summary keys except reachability, which the summary calls ssh_reachability.
_CRASH_SUMMARY_KEYS = {'node_reachability': 'ssh_reachability'}


def preflight_check_display_name(check_name: str) -> str:
    """Return human-readable preflight check name for console and HTML summaries."""
    return PREFLIGHT_CHECK_DISPLAY_NAMES.get(check_name, check_name.replace('_', ' ').title())


def _config_flag_enabled(value, default=True):
    """Normalize mixed bool/string config flags."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


def _result_disposition(result):
    """Classify a check payload before scoring it.

    Not-run backfill stores ``status`` without the ``skipped`` or ``blocked`` flag.
    A missing payload was not run. A payload that ran with nothing to score is neither.
    """
    if not isinstance(result, dict) or not result:
        return 'missing'
    status = str(result.get('status') or '').upper()
    if result.get('blocked') or status == 'BLOCKED':
        return 'blocked'
    if result.get('skipped') or status == 'SKIPPED':
        return 'skipped'
    return 'ran'


def _inactive_check_summary(result, skipped_message, blocked_message, counts, missing_message=None):
    """Return a SKIPPED or BLOCKED summary, or None when the check ran."""
    disposition = _result_disposition(result)
    if disposition == 'ran':
        return None
    summary = dict(counts)
    if disposition == 'blocked':
        summary['status'] = 'BLOCKED'
        message = result.get('message') if isinstance(result, dict) else None
        summary['summary'] = message or blocked_message
        return summary
    summary['status'] = 'SKIPPED'
    if disposition == 'missing':
        summary['summary'] = missing_message if missing_message is not None else skipped_message
    else:
        message = result.get('message') if isinstance(result, dict) else None
        summary['summary'] = message or skipped_message
    return summary


def _empty_tested_summary(message, counts):
    """A check that ran and tested nothing is an error, not a pass."""
    summary = dict(counts)
    summary['status'] = 'ERROR'
    summary['summary'] = message
    return summary


def _warning_list_items(warnings):
    """Render amber warning list items shared by preflight checks."""
    return [f'<li style="color:#664d03;">&#9888; {html.escape(str(warning))}</li>' for warning in warnings]


def _notice_list_items(notices):
    """Render neutral notice list items shared by preflight checks.

    A notice is a statement of fact about what could be read, not a report of
    degradation, so it carries its own marker and colour and never feeds the
    degraded-fabric banner the way a warning does.
    """
    return [f'<li style="color:#0c5460;">&#8505; {html.escape(str(notice))}</li>' for notice in notices]


def _check_warnings_html(warnings):
    """Render check-level warnings once above a section's table."""
    if not warnings:
        return ''
    return '<ul class="cvs-check-warnings" style="margin:8px 0;">' + ''.join(_warning_list_items(warnings)) + '</ul>'


def _apply_crashed_checks(checks, crashed, results=None):
    """Score each check that raised before it finished as ERROR.

    A crash leaves no payload, or a partial one that would score as skipped or
    passed. A check that already recorded a failure keeps its own status and text.
    A generic ERROR for a missing payload gives way to the crash detail.
    Returns the summary keys that were changed, in ``crashed`` order.
    """
    if not isinstance(crashed, dict) or not crashed:
        return []

    changed = []
    for label, message in crashed.items():
        name = _CRASH_SUMMARY_KEYS.get(label, label)
        current = checks.get(name) or {}
        status = str(current.get('status') or '').upper()
        if status in _FAILING_STATUSES and (status != 'ERROR' or results is None or results.get(label)):
            continue
        entry = dict(current)
        entry['status'] = 'ERROR'
        entry['summary'] = f"Check did not finish: {message}"
        checks[name] = entry
        changed.append(name)
    return changed


class PreflightReportGenerator(PreflightCheck):
    """Generate preflight test reports."""

    def __init__(self, orch, results, config_dict=None):
        """
        Initialize report generator.

        Args:
            orch: Orchestrator or parallel handle for cluster nodes
            results: Preflight test results to generate reports from
            config_dict: Optional configuration dictionary
        """
        super().__init__(orch, config_dict)
        self.results = results

    def run(self):
        """
        Generate all configured reports.

        Returns:
            dict: Report generation results
        """
        report_results = {}

        summary = self._generate_preflight_summary()
        report_results['summary'] = summary
        self.results['summary'] = summary

        if _config_flag_enabled(get_nested_config(self.config_dict, 'reporting', 'generate_html_report', 'true')):
            html_path, rdma_csv_path = self._generate_html_report()
            report_results['html_report'] = html_path
            if rdma_csv_path:
                report_results['rdma_pairs_csv'] = rdma_csv_path

        return report_results

    def _generate_preflight_summary(self):
        """Build summary dict from ``self.results`` (preflight_results bundle)."""
        gid_results = self.results.get('gid_consistency', {})
        mtu_results = self.results.get('rdma_mtu', {})
        connectivity_results = self.results.get('rdma_connectivity', {})
        rocm_results = self.results.get('rocm_versions', {})
        interface_results = self.results.get('interface_names', {})
        node_health_results = self.results.get('node_health', {})
        ifoe_l2_results = self.results.get('ifoe_l2_connectivity', {})
        tb_smoke_results = self.results.get('transferbench_smoke', {})
        node_smoke_tier1_results = self.results.get('node_smoke_tier1') or self.results.get('node_smoke', {})
        node_smoke_tier3_results = self.results.get('node_smoke_tier3') or self.results.get('tier3_info', {})
        reachability_results = self.results.get('node_reachability')
        ssh_connectivity_results = self.results.get('ssh_connectivity')
        summary = {
            'overall_status': 'PASS',
            'checks': {
                'ssh_reachability': self._summarize_reachability_results(reachability_results),
                'node_health': self._summarize_node_health_results(node_health_results),
                'gid_consistency': self._summarize_gid_results(gid_results),
                'rdma_mtu': self._summarize_rdma_mtu_results(mtu_results),
                'node_smoke_tier1': self._summarize_node_smoke_tier1_results(node_smoke_tier1_results),
                'node_smoke_tier2': self._summarize_node_smoke_tier2_results(node_smoke_tier1_results),
                'node_smoke_tier3': self._summarize_node_smoke_tier3_results(node_smoke_tier3_results),
                'ifoe_l2_connectivity': self._summarize_ifoe_l2_results(ifoe_l2_results),
                'transferbench_smoke': self._summarize_transferbench_smoke_results(tb_smoke_results),
                'rdma_connectivity': self._summarize_connectivity_results(connectivity_results),
                'rocm_versions': self._summarize_rocm_results(rocm_results),
                'interface_names': self._summarize_interface_results(interface_results),
            },
            'recommendations': [],
        }

        if ssh_connectivity_results:
            summary['checks']['ssh_connectivity'] = self._summarize_ssh_connectivity_results(ssh_connectivity_results)

        crashed = _apply_crashed_checks(summary['checks'], self.results.get(CRASHED_CHECKS_KEY), self.results)

        # A skip by configuration stays out of the overall status. A check that did not finish is ERROR.
        for check_name, check_summary in summary['checks'].items():
            if check_summary['status'] in _FAILING_STATUSES:
                summary['overall_status'] = 'FAIL'

        # Generate recommendations
        if summary['checks']['gid_consistency']['status'] == 'FAIL':
            summary['recommendations'].append(
                "Fix GID configuration on RDMA interfaces before running performance tests"
            )

        if summary['checks']['rdma_mtu']['status'] == 'FAIL':
            summary['recommendations'].extend(self._rdma_mtu_recommendations(summary['checks']['rdma_mtu']))

        if summary['checks']['node_health']['status'] == 'FAIL':
            summary['recommendations'].append(
                "Restore GPU node health and, when enabled, MI4XX AIFM/AFM/vPOD fabric state before scale-up"
            )

        if summary['checks']['ifoe_l2_connectivity']['status'] == 'FAIL':
            summary['recommendations'].append(
                "Address IFoE L2 ping failures via afmctl on affected nodes before benchmarking"
            )

        if summary['checks']['transferbench_smoke']['status'] == 'FAIL':
            summary['recommendations'].append(
                "Investigate TransferBench smoketest failures (likely IFoE data-path or pod-membership "
                "issue) on affected nodes before benchmarking"
            )
        elif summary['checks']['transferbench_smoke']['status'] == 'WARNING':
            summary['recommendations'].append(
                "Review TransferBench smoketest skip-budget warnings -- some tests were skipped beyond "
                "the configured tolerance"
            )

        if summary['checks']['rdma_connectivity']['status'] == 'FAIL':
            summary['recommendations'].append("Address RDMA connectivity issues between node pairs")
        elif summary['checks']['rdma_connectivity']['status'] == 'SKIPPED':
            summary['recommendations'].append("Consider running RDMA connectivity tests for comprehensive validation")

        if summary['checks']['rocm_versions']['status'] == 'FAIL':
            summary['recommendations'].append("Ensure consistent ROCm versions across all cluster nodes")

        if summary['checks']['interface_names']['status'] == 'FAIL':
            summary['recommendations'].append("Standardize RDMA interface naming across cluster nodes")

        if summary['checks']['node_smoke_tier1']['status'] == 'FAIL':
            summary['recommendations'].append(
                f"Review {NODE_SMOKE_TIER1_LABEL} failures (GPU health, RDMA roll-call, host limits) before benchmarking"
            )
        elif summary['checks']['node_smoke_tier1']['status'] == 'SKIPPED':
            summary['recommendations'].append(
                "Consider enabling node_smoke_tier1.connectivity_mode='run' for per-node GPU/RDMA health screening"
            )

        if summary['checks']['node_smoke_tier2']['status'] == 'FAIL':
            summary['recommendations'].append(
                f"Review {NODE_SMOKE_TIER2_LABEL} perf sanity failures before benchmarking"
            )
        elif summary['checks']['node_smoke_tier2']['status'] == 'SKIPPED':
            summary['recommendations'].append(
                "Consider enabling node_smoke_tier1.tier2_perf=true for Node Smoke Tier 2 perf sanity checks"
            )

        if summary['checks']['node_smoke_tier3']['status'] == 'FAIL':
            summary['recommendations'].append(
                f"Review {NODE_SMOKE_TIER3_LABEL} failures (Host/GPU/Network inventory) before benchmarking"
            )
        elif summary['checks']['node_smoke_tier3']['status'] == 'SKIPPED':
            summary['recommendations'].append(
                "Consider enabling node_smoke_tier3.connectivity_mode='run' for full Host/GPU/Network info screening"
            )

        if crashed:
            names = ', '.join(preflight_check_display_name(name) for name in crashed)
            summary['recommendations'].append(
                f"Fix the error that stopped {names} and rerun preflight; those checks did not finish"
            )

        if summary['overall_status'] == 'PASS':
            summary['recommendations'].append("All preflight checks passed - cluster is ready for performance testing")

        return summary

    def _generate_html_report(self, output_path=None):
        """Write HTML report for preflight test results.

        Returns:
            tuple: (html_path_str, rdma_pairs_csv_path_str_or_None)
        """
        from datetime import datetime

        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = get_nested_config(
                self.config_dict, 'reporting', 'artifacts_root_dir', DEFAULT_ARTIFACTS_ROOT_DIR
            )
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            output_path = Path(output_dir) / f"preflight_report_{timestamp}.html"
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        html_content = self._generate_html_content()

        # Write HTML file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        log.info(f"HTML report generated: {output_path}")

        rdma_csv_path = None
        if _config_flag_enabled(get_nested_config(self.config_dict, 'reporting', 'generate_rdma_pairs_csv', 'true')):
            rdma_csv_path = self._write_rdma_pairs_csv(output_path)
            if rdma_csv_path:
                log.info(f"RDMA pairs CSV generated: {rdma_csv_path}")

        return str(output_path), rdma_csv_path

    def _summarize_gid_results(self, gid_results):
        """Summarize GID consistency check results."""
        inactive = _inactive_check_summary(
            gid_results,
            'RDMA GID validation skipped',
            'RDMA GID validation blocked',
            {'total_interfaces': 0, 'ok_interfaces': 0, 'failed_nodes': []},
            missing_message='Not run',
        )
        if inactive:
            return inactive
        total_interfaces = 0
        ok_interfaces = 0
        failed_nodes = []

        for node, result in gid_results.items():
            for interface, interface_result in result['interfaces'].items():
                total_interfaces += 1
                if interface_result.get('status') == 'OK':
                    ok_interfaces += 1

            if result['status'] == 'FAIL':
                failed_nodes.append(node)

        return {
            'status': 'PASS' if not failed_nodes else 'FAIL',
            'total_interfaces': total_interfaces,
            'ok_interfaces': ok_interfaces,
            'failed_nodes': failed_nodes,
            'summary': f"{ok_interfaces}/{total_interfaces} interfaces have valid GID",
        }

    def _summarize_rdma_mtu_results(self, mtu_results):
        """Summarize RDMA MTU measurements across nodes."""
        inactive = _inactive_check_summary(
            mtu_results,
            'Not run',
            'RDMA MTU validation blocked',
            {'total_interfaces': 0, 'ok_interfaces': 0, 'failed_nodes': []},
            missing_message='Not run',
        )
        if inactive:
            return inactive
        total_interfaces = 0
        ok_interfaces = 0
        failed_nodes = []
        netdev_mtus = set()
        active_mtus = set()
        transports = {}
        failed_transports = set()
        min_netdev_mtu = DEFAULT_MIN_NETDEV_MTU
        min_active_mtu = DEFAULT_MIN_ACTIVE_MTU
        for node, result in mtu_results.items():
            if not isinstance(result, dict):
                continue
            min_netdev_mtu = result.get('min_netdev_mtu', min_netdev_mtu)
            min_active_mtu = result.get('min_active_mtu', min_active_mtu)
            for iface in (result.get('interfaces') or {}).values():
                total_interfaces += 1
                transport = transport_label(iface.get('link_layer'))
                if transport:
                    transports[transport] = transports.get(transport, 0) + 1
                if iface.get('status') == 'OK':
                    ok_interfaces += 1
                elif iface.get('status') == 'FAIL':
                    failed_transports.add(transport)
                if iface.get('netdev_mtu') is not None and transport != INFINIBAND:
                    netdev_mtus.add(iface['netdev_mtu'])
                if iface.get('active_mtu') is not None:
                    active_mtus.add(iface['active_mtu'])
            if result.get('status') == 'FAIL':
                failed_nodes.append(node)
        netdev_mtus = sorted(netdev_mtus)
        active_mtus = sorted(active_mtus)
        summary = f"{ok_interfaces}/{total_interfaces} interfaces meet MTU minimums"
        if transports:
            summary += ' (' + ', '.join(f"{count} {name}" for name, count in sorted(transports.items())) + ')'
        measured = []
        if netdev_mtus:
            measured.append(f"netdev MTU(s) {', '.join(map(str, netdev_mtus))}")
        if active_mtus:
            measured.append(f"active MTU(s) {', '.join(map(str, active_mtus))}")
        if measured:
            summary += '; ' + ', '.join(measured)
        return {
            'status': 'FAIL' if failed_nodes else 'PASS',
            'total_interfaces': total_interfaces,
            'ok_interfaces': ok_interfaces,
            'failed_nodes': failed_nodes,
            'netdev_mtus': netdev_mtus,
            'active_mtus': active_mtus,
            'transports': transports,
            'failed_transports': sorted(failed_transports),
            'min_netdev_mtu': min_netdev_mtu,
            'min_active_mtu': min_active_mtu,
            'summary': summary,
        }

    def _rdma_mtu_recommendations(self, mtu_summary):
        """Name the configured MTU minimums in the fix for each failing transport."""
        failed_transports = mtu_summary.get('failed_transports') or ['']
        min_netdev_mtu = mtu_summary.get('min_netdev_mtu', DEFAULT_MIN_NETDEV_MTU)
        min_active_mtu = mtu_summary.get('min_active_mtu', DEFAULT_MIN_ACTIVE_MTU)
        recommendations = []
        if any(transport != INFINIBAND for transport in failed_transports):
            netdev_target = f"MTU >= {min_netdev_mtu} " if min_netdev_mtu else ''
            active_target = f" so RoCE negotiates an active MTU of at least {min_active_mtu}" if min_active_mtu else ''
            recommendations.append(
                f"Enable jumbo frames on RoCE netdevs ({netdev_target}end-to-end, including switches)"
                f"{active_target}; low MTU reduces GPU-Direct RDMA bandwidth"
            )
        if INFINIBAND in failed_transports:
            active_target = f" so active_mtu reaches at least {min_active_mtu}" if min_active_mtu else ''
            recommendations.append(
                "Raise the InfiniBand port MTU (subnet manager partition MTU and switch ports)"
                f"{active_target}; low MTU reduces GPU-Direct RDMA bandwidth"
            )
        return recommendations

    def _summarize_node_health_results(self, health_results):
        """Summarize mandatory GPU and optional MI4XX fabric admission."""
        disposition = _result_disposition(health_results)
        if disposition != 'ran':
            if disposition == 'blocked':
                message = health_results.get('message') or 'Node-health admission blocked'
                status = 'BLOCKED'
            elif disposition == 'missing':
                message = 'Node-health admission skipped'
                status = 'SKIPPED'
            else:
                message = (
                    health_results.get('message', 'Node-health admission is not enabled')
                    if isinstance(health_results, dict)
                    else ''
                )
                message = message or 'Node-health admission skipped'
                status = 'SKIPPED'
            return {
                'status': status,
                'total_nodes': 0,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': message,
            }

        node_results = health_results.get('node_results') or {}
        total_nodes = len(node_results)
        failed_nodes = list(health_results.get('failed_nodes') or [])
        if not failed_nodes:
            failed_nodes = sorted(node for node, result in node_results.items() if result.get('status') == 'FAIL')
        coverage = health_results.get('coverage') or {}
        missing_nodes = list(coverage.get('missing_nodes') or [])
        if (
            total_nodes == 0
            and not failed_nodes
            and not missing_nodes
            and str(health_results.get('status') or '').upper() not in ('FAIL', 'ERROR')
        ):
            return _empty_tested_summary(
                'Node-health admission tested no nodes',
                {'total_nodes': 0, 'passing_nodes': 0, 'failed_nodes': []},
            )
        membership = health_results.get('vpod_membership') or {}
        status = health_results.get('status') or ('FAIL' if failed_nodes or missing_nodes else 'PASS')
        passing_nodes = total_nodes - len(failed_nodes)
        fabric_checks = bool(health_results.get('fabric_checks'))
        warned_nodes = list(health_results.get('warned_nodes') or [])
        if not warned_nodes:
            warned_nodes = sorted(
                node
                for node, result in node_results.items()
                if result.get('status') == 'PASS' and result.get('warnings')
            )
        summary = f"{passing_nodes}/{total_nodes} nodes passed node-health admission"
        if fabric_checks and membership.get('status') == 'PASS':
            accelerators = membership.get('vpod_accelerators') or []
            summary += f"; AFM vPOD accelerator membership {accelerators}"
        if warned_nodes:
            summary += f"; {len(warned_nodes)} node(s) on a degraded IFoE fabric (reduced throughput)"
        if missing_nodes:
            summary += f"; {len(missing_nodes)} declared node(s) were not admitted"
        return {
            'status': status,
            'total_nodes': total_nodes,
            'passing_nodes': passing_nodes,
            'failed_nodes': failed_nodes,
            'warned_nodes': warned_nodes,
            'missing_nodes': missing_nodes,
            'vpod_accelerators': membership.get('vpod_accelerators') or [],
            'fabric_checks': fabric_checks,
            'summary': summary,
        }

    def _summarize_connectivity_results(self, connectivity_results):
        """Summarize RDMA connectivity check results."""
        if _result_disposition(connectivity_results) == 'blocked':
            return {
                'status': 'BLOCKED',
                'total_pairs': 0,
                'successful_pairs': 0,
                'failed_pairs': 0,
                'mode': connectivity_results.get('mode', 'blocked'),
                'summary': connectivity_results.get('message', 'RDMA connectivity blocked by mandatory admission'),
            }
        # Handle skipped tests (either by configuration or due to failures)
        if _result_disposition(connectivity_results) == 'skipped':
            msg = connectivity_results.get('message', 'RDMA connectivity test skipped')
            excl_if = connectivity_results.get('excluded_nodes_interface_check') or []
            excl_gid = connectivity_results.get('excluded_nodes_gid') or []
            extra = []
            if excl_if:
                extra.append(f"{len(excl_if)} failed interface presence")
            if excl_gid:
                extra.append(f"{len(excl_gid)} failed GID consistency")
            if extra:
                msg += " (" + "; ".join(extra) + ")"
            return {
                'status': 'SKIPPED',
                'total_pairs': 0,
                'successful_pairs': 0,
                'failed_pairs': 0,
                'mode': connectivity_results.get('mode', 'unknown'),
                'summary': msg,
            }

        # Handle normal test results
        if 'failed_pairs' not in connectivity_results:
            # Fallback for malformed results
            return {
                'status': 'ERROR',
                'total_pairs': 0,
                'successful_pairs': 0,
                'failed_pairs': 0,
                'mode': connectivity_results.get('mode', 'unknown'),
                'summary': 'RDMA connectivity test failed to complete properly',
            }

        if connectivity_results.get('total_pairs', 0) == 0 and connectivity_results.get('failed_pairs', 0) == 0:
            return {
                'status': 'ERROR',
                'total_pairs': 0,
                'successful_pairs': connectivity_results.get('successful_pairs', 0),
                'failed_pairs': 0,
                'mode': connectivity_results.get('mode', 'unknown'),
                'summary': 'RDMA connectivity tested no pairs',
            }

        summary = f"{connectivity_results['successful_pairs']}/{connectivity_results['total_pairs']} pairs connected successfully"
        pruned = connectivity_results.get('pruned_nodes_after_intra') or []
        if pruned:
            summary += f"; {len(pruned)} node(s) excluded from inter-group after Round 1 (intra-group)"
        excl_iface = connectivity_results.get('excluded_nodes_interface_check') or []
        if excl_iface:
            summary += f"; {len(excl_iface)} node(s) excluded from RDMA (failed interface presence check before mesh)"
        excl_gid = connectivity_results.get('excluded_nodes_gid') or []
        if excl_gid:
            summary += f"; {len(excl_gid)} node(s) excluded from RDMA (failed GID consistency before mesh)"

        return {
            'status': 'PASS' if connectivity_results['failed_pairs'] == 0 else 'FAIL',
            'total_pairs': connectivity_results['total_pairs'],
            'successful_pairs': connectivity_results['successful_pairs'],
            'failed_pairs': connectivity_results['failed_pairs'],
            'mode': connectivity_results['mode'],
            'summary': summary,
        }

    def _summarize_rocm_results(self, rocm_results):
        """Summarize ROCm version check results."""
        inactive = _inactive_check_summary(
            rocm_results,
            'ROCm validation skipped',
            'ROCm validation blocked',
            {'total_nodes': 0, 'consistent_nodes': 0, 'failed_nodes': []},
            missing_message='Not run',
        )
        if inactive:
            return inactive
        total_nodes = len(rocm_results)
        consistent_nodes = sum(1 for result in rocm_results.values() if result['status'] == 'PASS')
        failed_nodes = [node for node, result in rocm_results.items() if result['status'] == 'FAIL']

        return {
            'status': 'PASS' if consistent_nodes == total_nodes else 'FAIL',
            'total_nodes': total_nodes,
            'consistent_nodes': consistent_nodes,
            'failed_nodes': failed_nodes,
            'summary': f"{consistent_nodes}/{total_nodes} nodes have consistent ROCm version",
        }

    def _summarize_interface_results(self, interface_results):
        """Summarize interface name check results."""
        inactive = _inactive_check_summary(
            interface_results,
            'RDMA interface validation skipped',
            'RDMA interface validation blocked',
            {'total_nodes': 0, 'compliant_nodes': 0, 'failed_nodes': []},
            missing_message='Not run',
        )
        if inactive:
            return inactive
        total_nodes = len(interface_results)
        compliant_nodes = sum(1 for result in interface_results.values() if result['status'] == 'PASS')
        failed_nodes = [node for node, result in interface_results.items() if result['status'] == 'FAIL']

        return {
            'status': 'PASS' if compliant_nodes == total_nodes else 'FAIL',
            'total_nodes': total_nodes,
            'compliant_nodes': compliant_nodes,
            'failed_nodes': failed_nodes,
            'summary': f"{compliant_nodes}/{total_nodes} nodes have compliant interface names",
        }

    def _summarize_ifoe_l2_results(self, ifoe_results):
        """Summarize IFoE L2 connectivity (afmctl) check results."""
        disposition = _result_disposition(ifoe_results)
        if disposition == 'blocked':
            return {
                'status': 'BLOCKED',
                'total_nodes': 0,
                'failed_nodes': [],
                'total_invocations': 0,
                'failed_invocations': 0,
                'summary': ifoe_results.get('message', 'IFoE L2 connectivity blocked by mandatory admission'),
            }
        if disposition in ('missing', 'skipped'):
            msg = (
                ifoe_results.get('message')
                if isinstance(ifoe_results, dict)
                else 'IFoE L2 connectivity test not performed'
            )
            return {
                'status': 'SKIPPED',
                'total_nodes': 0,
                'failed_nodes': [],
                'total_invocations': 0,
                'failed_invocations': 0,
                'summary': msg or 'IFoE L2 connectivity test skipped',
            }

        node_results = ifoe_results.get('node_results') or {}
        total_nodes = len(node_results)
        failed_nodes = list(
            ifoe_results.get('failed_nodes') or [n for n, r in node_results.items() if r.get('status') == 'FAIL']
        )
        coverage = ifoe_results.get('coverage') or {}
        missing_nodes = list(coverage.get('missing_nodes') or [])
        incomplete_nodes = list(coverage.get('incomplete_nodes') or [])
        coverage_complete = coverage.get('complete', not missing_nodes and not incomplete_nodes)
        if total_nodes == 0 and not failed_nodes and coverage_complete:
            return _empty_tested_summary(
                'IFoE L2 connectivity tested no nodes',
                {
                    'total_nodes': 0,
                    'failed_nodes': [],
                    'total_invocations': 0,
                    'failed_invocations': 0,
                },
            )
        passing_nodes = total_nodes - len(failed_nodes)
        total_invocations = int(ifoe_results.get('total_invocations', 0))
        failed_invocations = int(ifoe_results.get('failed_invocations', 0))
        status = 'PASS' if not failed_nodes and coverage_complete else 'FAIL'
        summary_text = f"{passing_nodes}/{total_nodes} nodes passed IFoE L2 ping"
        if total_invocations:
            summary_text += (
                f"; {total_invocations - failed_invocations}/{total_invocations} afmctl invocations succeeded"
            )
        if missing_nodes:
            summary_text += f"; {len(missing_nodes)} required node(s) not tested"
        if incomplete_nodes:
            summary_text += f"; {len(incomplete_nodes)} node(s) had incomplete coverage"
        return {
            'status': status,
            'total_nodes': total_nodes,
            'passing_nodes': passing_nodes,
            'failed_nodes': failed_nodes,
            'total_invocations': total_invocations,
            'failed_invocations': failed_invocations,
            'missing_nodes': missing_nodes,
            'incomplete_nodes': incomplete_nodes,
            'coverage_complete': coverage_complete,
            'summary': summary_text,
        }

    def _summarize_transferbench_smoke_results(self, tb_results):
        """Summarize TransferBench smoketest results (AIMVT-181)."""
        disposition = _result_disposition(tb_results)
        if disposition == 'blocked':
            return {
                'status': 'BLOCKED',
                'nodes_total': 0,
                'nodes_pass': 0,
                'nodes_warning': 0,
                'nodes_fail': 0,
                'failed_nodes': [],
                'summary': tb_results.get('message', 'TransferBench smoketest blocked by mandatory admission'),
            }
        if disposition in ('missing', 'skipped'):
            msg = tb_results.get('message') if isinstance(tb_results, dict) else 'TransferBench smoketest not performed'
            return {
                'status': 'SKIPPED',
                'nodes_total': 0,
                'nodes_pass': 0,
                'nodes_warning': 0,
                'nodes_fail': 0,
                'failed_nodes': [],
                'summary': msg or 'TransferBench smoketest skipped',
            }

        totals = tb_results.get('totals') or {}
        nodes = tb_results.get('nodes') or {}
        failed_nodes = sorted(n for n, r in nodes.items() if r.get('status') == 'FAIL')
        warning_nodes = sorted(n for n, r in nodes.items() if r.get('status') == 'WARNING')
        nodes_total = totals.get('nodes_total', len(nodes))
        explicit_status = str(tb_results.get('status') or '').upper()
        if nodes_total == 0 and not nodes and explicit_status not in ('FAIL', 'ERROR'):
            return _empty_tested_summary(
                'TransferBench smoketest tested no nodes',
                {
                    'nodes_total': 0,
                    'nodes_pass': 0,
                    'nodes_warning': 0,
                    'nodes_fail': 0,
                    'failed_nodes': [],
                },
            )

        status = tb_results.get('status') or ('FAIL' if failed_nodes else ('WARNING' if warning_nodes else 'PASS'))
        summary_text = (
            f"{totals.get('nodes_pass', 0)}/{totals.get('nodes_total', 0)} nodes passed TransferBench smoketest"
        )
        if warning_nodes:
            summary_text += f" ({len(warning_nodes)} with skip-budget warnings)"
        if totals.get('tests_fail', 0) or totals.get('tests_skip', 0):
            summary_text += (
                f"; tests pass/fail/skip = "
                f"{totals.get('tests_pass', 0)}/{totals.get('tests_fail', 0)}/"
                f"{totals.get('tests_skip', 0)}"
            )
        return {
            'status': status,
            'nodes_total': totals.get('nodes_total', 0),
            'nodes_pass': totals.get('nodes_pass', 0),
            'nodes_warning': totals.get('nodes_warning', 0),
            'nodes_fail': totals.get('nodes_fail', 0),
            'failed_nodes': failed_nodes,
            'warning_nodes': warning_nodes,
            'rank_mode': tb_results.get('rank_mode'),
            'scope': tb_results.get('scope'),
            'profile': tb_results.get('profile'),
            'summary': summary_text,
        }

    def _summarize_node_smoke_tier1_results(self, node_smoke_results):
        """Summarize Node Smoke Tier 1 check results."""
        disposition = _result_disposition(node_smoke_results)
        if disposition == 'blocked':
            return {
                'status': 'BLOCKED',
                'total_nodes': 0,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': node_smoke_results.get('message') or f'{NODE_SMOKE_TIER1_LABEL} blocked',
            }
        if disposition in ('missing', 'skipped'):
            msg = (
                node_smoke_results.get('message')
                if isinstance(node_smoke_results, dict)
                else f'{NODE_SMOKE_TIER1_LABEL} check not performed'
            )
            return {
                'status': 'SKIPPED',
                'total_nodes': 0,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': msg or f'{NODE_SMOKE_TIER1_LABEL} check skipped',
            }

        node_results = node_smoke_results.get('node_results') or {}
        total_nodes = len(node_results)
        if total_nodes == 0:
            return _empty_tested_summary(
                f'{NODE_SMOKE_TIER1_LABEL} tested no nodes',
                {'total_nodes': 0, 'passing_nodes': 0, 'failed_nodes': []},
            )
        tier1_rows = build_tier1_metric_rows(node_smoke_results)
        tier2_rows = build_tier2_metric_rows(node_smoke_results) if node_smoke_results.get('tier2_perf') else []
        outcome = tier1_runner_outcome(node_smoke_results, tier1_rows, tier2_rows)
        if outcome == 'skip':
            return {
                'status': 'SKIPPED',
                'total_nodes': total_nodes,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': f'{NODE_SMOKE_TIER1_LABEL}: Primus reported no Tier 1 checks',
            }
        failed_nodes = sorted(
            {row.get('node') for row in tier1_rows if row_is_failure(row)}
            | set(unexplained_tier1_nodes(node_smoke_results, tier2_rows))
        )
        unknown_nodes = list(
            node_smoke_results.get('unknown_nodes')
            or [n for n, r in node_results.items() if r.get('status') not in ('PASS', 'FAIL')]
        )
        passing_nodes = total_nodes - len(failed_nodes)
        status = 'FAIL' if outcome == 'fail' else 'PASS'
        test_counts = self._node_smoke_test_counts(node_smoke_results)
        summary_text = f"{passing_nodes}/{total_nodes} nodes passed {NODE_SMOKE_TIER1_LABEL}" + format_tests_run_suffix(
            test_counts.get('tier1_tests_run'),
            per_node=True,
            total_nodes=total_nodes,
        )
        if unknown_nodes:
            summary_text += f"; {len(unknown_nodes)} unknown"
        return {
            'status': status,
            'total_nodes': total_nodes,
            'passing_nodes': passing_nodes,
            'failed_nodes': failed_nodes,
            'unknown_nodes': unknown_nodes,
            'tier1_tests_run': test_counts.get('tier1_tests_run', 0),
            'summary': summary_text,
        }

    def _summarize_node_smoke_tier2_results(self, node_smoke_results):
        """Summarize Node Smoke Tier 2 check results (runs when tier2_perf is enabled)."""
        disposition = _result_disposition(node_smoke_results)
        if disposition == 'blocked':
            return {
                'status': 'BLOCKED',
                'total_nodes': 0,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': node_smoke_results.get('message') or f'{NODE_SMOKE_TIER2_LABEL} blocked',
            }
        if disposition in ('missing', 'skipped'):
            msg = (
                node_smoke_results.get('message')
                if isinstance(node_smoke_results, dict) and node_smoke_results
                else None
            )
            return {
                'status': 'SKIPPED',
                'total_nodes': 0,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': msg or f'{NODE_SMOKE_TIER2_LABEL} not run ({NODE_SMOKE_TIER1_LABEL} skipped)',
            }
        if not node_smoke_results.get('tier2_perf'):
            return {
                'status': 'SKIPPED',
                'total_nodes': 0,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': f'{NODE_SMOKE_TIER2_LABEL} not enabled (set node_smoke_tier1.tier2_perf=true)',
            }

        node_results = node_smoke_results.get('node_results') or {}
        total_nodes = len(node_results)
        if total_nodes == 0:
            return _empty_tested_summary(
                f'{NODE_SMOKE_TIER2_LABEL} tested no nodes',
                {'total_nodes': 0, 'passing_nodes': 0, 'failed_nodes': []},
            )
        tier2_rows = build_tier2_metric_rows(node_smoke_results)
        if tier2_runner_outcome(tier2_rows) == 'skip':
            return {
                'status': 'SKIPPED',
                'total_nodes': total_nodes,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': f'{NODE_SMOKE_TIER2_LABEL}: Primus reported no Tier 2 metrics',
            }
        failed_nodes = sorted({row.get('node') for row in tier2_rows if row_is_failure(row)})
        test_counts = self._node_smoke_test_counts(node_smoke_results)
        thresholds = node_smoke_results.get('tier2_thresholds') or {}
        summary_text = (
            f"{total_nodes - len(failed_nodes)}/{total_nodes} nodes passed {NODE_SMOKE_TIER2_LABEL} "
            f"(GEMM>={thresholds.get('gemm_tflops_min', '?')} TFLOPS, "
            f"HBM>={thresholds.get('hbm_gbs_min', '?')} GB/s, "
            f"RCCL>={thresholds.get('rccl_gbs_min', '?')} GB/s)"
            + format_tests_run_suffix(
                test_counts.get('tier2_tests_run'),
                per_node=True,
                total_nodes=total_nodes,
            )
        )
        return {
            'status': 'FAIL' if failed_nodes else 'PASS',
            'total_nodes': total_nodes,
            'passing_nodes': total_nodes - len(failed_nodes),
            'failed_nodes': failed_nodes,
            'unknown_nodes': list(node_smoke_results.get('unknown_nodes') or []),
            'tier2_tests_run': test_counts.get('tier2_tests_run', 0),
            'summary': summary_text,
        }

    def _summarize_node_smoke_tier3_results(self, tier3_results):
        """Summarize Node Smoke Tier 3 check results."""
        disposition = _result_disposition(tier3_results)
        if disposition == 'blocked':
            return {
                'status': 'BLOCKED',
                'total_nodes': 0,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': tier3_results.get('message') or f'{NODE_SMOKE_TIER3_LABEL} blocked',
            }
        if disposition in ('missing', 'skipped'):
            msg = (
                tier3_results.get('message')
                if isinstance(tier3_results, dict)
                else f'{NODE_SMOKE_TIER3_LABEL} check not performed'
            )
            return {
                'status': 'SKIPPED',
                'total_nodes': 0,
                'passing_nodes': 0,
                'failed_nodes': [],
                'summary': msg or f'{NODE_SMOKE_TIER3_LABEL} check skipped',
            }

        node_results = tier3_results.get('node_results') or {}
        total_nodes = len(node_results)
        failed_nodes = list(
            tier3_results.get('failed_nodes') or [n for n, r in node_results.items() if r.get('status') == 'FAIL']
        )
        unknown_nodes = list(
            tier3_results.get('unknown_nodes')
            or [n for n, r in node_results.items() if r.get('status') not in ('PASS', 'FAIL', 'WARN')]
        )
        if total_nodes == 0 and not failed_nodes and not unknown_nodes:
            return _empty_tested_summary(
                f'{NODE_SMOKE_TIER3_LABEL} tested no nodes',
                {'total_nodes': 0, 'passing_nodes': 0, 'failed_nodes': [], 'unknown_nodes': []},
            )
        passing_nodes = total_nodes - len(failed_nodes) - len(unknown_nodes)
        status = 'FAIL' if failed_nodes or unknown_nodes else 'PASS'
        test_counts = aggregate_tier3_test_counts(tier3_results)
        summary_text = f"{passing_nodes}/{total_nodes} nodes passed {NODE_SMOKE_TIER3_LABEL}" + format_tests_run_suffix(
            test_counts.get('tier3_tests_run'),
            cluster_wide=True,
            total_nodes=total_nodes,
        )
        warn_nodes = list(
            tier3_results.get('warn_nodes') or [n for n, r in node_results.items() if r.get('status') == 'WARN']
        )
        if warn_nodes:
            summary_text += f"; {len(warn_nodes)} with warnings"
        if unknown_nodes:
            summary_text += f"; {len(unknown_nodes)} unknown"
        return {
            'status': status,
            'total_nodes': total_nodes,
            'passing_nodes': passing_nodes,
            'failed_nodes': failed_nodes,
            'warn_nodes': warn_nodes,
            'unknown_nodes': unknown_nodes,
            'tier3_tests_run': test_counts.get('tier3_tests_run', 0),
            'summary': summary_text,
        }

    _summarize_node_smoke_results = _summarize_node_smoke_tier1_results
    _summarize_tier3_info_results = _summarize_node_smoke_tier3_results

    @staticmethod
    def _infer_node_smoke_gpus_per_node(node_smoke_results):
        """Infer GPU count from embedded Primus payloads when config is unavailable."""
        for result in (node_smoke_results.get('node_results') or {}).values():
            payload = result.get('node_payload') if isinstance(result, dict) else None
            if not isinstance(payload, dict):
                continue
            per_gpu = (payload.get('tier1') or {}).get('per_gpu') or []
            if per_gpu:
                return len(per_gpu)
        return None

    def _node_smoke_test_counts(self, node_smoke_results):
        gpus_per_node = node_smoke_results.get('gpus_per_node') if isinstance(node_smoke_results, dict) else None
        if gpus_per_node is None:
            gpus_per_node = self._infer_node_smoke_gpus_per_node(node_smoke_results)
        if node_smoke_results.get('tier1_tests_run') is not None:
            return {
                'tier1_tests_run': node_smoke_results.get('tier1_tests_run', 0),
                'tier2_tests_run': node_smoke_results.get('tier2_tests_run', 0),
            }
        return aggregate_node_smoke_test_counts(node_smoke_results, gpus_per_node=gpus_per_node)

    def _summarize_reachability_results(self, reachability_results):
        """Summarize SSH reachability check results."""
        disposition = _result_disposition(reachability_results)
        if disposition == 'missing':
            return {
                'status': 'UNKNOWN',
                'total_nodes': 0,
                'reachable_nodes': 0,
                'unreachable_nodes': [],
                'summary': 'SSH reachability test not performed',
            }
        if disposition == 'blocked':
            return {
                'status': 'BLOCKED',
                'total_nodes': 0,
                'reachable_nodes': 0,
                'unreachable_nodes': [],
                'summary': reachability_results.get('message') or 'SSH reachability blocked',
            }
        if disposition == 'skipped':
            return {
                'status': 'SKIPPED',
                'total_nodes': 0,
                'reachable_nodes': 0,
                'unreachable_nodes': [],
                'summary': reachability_results.get('message') or 'SSH reachability test skipped',
            }

        total_nodes = reachability_results.get('total_nodes', 0)
        reachable_nodes = reachability_results.get('reachable_nodes', 0)
        unreachable_nodes = reachability_results.get('unreachable_nodes', [])
        if total_nodes == 0 and not unreachable_nodes:
            return _empty_tested_summary(
                'SSH reachability tested no nodes',
                {'total_nodes': 0, 'reachable_nodes': 0, 'unreachable_nodes': []},
            )

        status = 'PASS' if len(unreachable_nodes) == 0 else 'WARNING'

        return {
            'status': status,
            'total_nodes': total_nodes,
            'reachable_nodes': reachable_nodes,
            'unreachable_nodes': unreachable_nodes,
            'summary': f"{reachable_nodes}/{total_nodes} nodes reachable",
        }

    def _summarize_ssh_connectivity_results(self, ssh_connectivity_results):
        """Summarize SSH full mesh connectivity check results."""
        disposition = _result_disposition(ssh_connectivity_results)
        if disposition == 'missing':
            return {
                'status': 'UNKNOWN',
                'total_pairs': 0,
                'successful_pairs': 0,
                'failed_pairs': 0,
                'summary': 'SSH connectivity test not performed',
            }
        if disposition == 'blocked':
            return {
                'status': 'BLOCKED',
                'total_pairs': 0,
                'successful_pairs': 0,
                'failed_pairs': 0,
                'summary': ssh_connectivity_results.get('message') or 'SSH connectivity test blocked',
            }
        if disposition == 'skipped':
            return {
                'status': 'SKIPPED',
                'total_pairs': 0,
                'successful_pairs': 0,
                'failed_pairs': 0,
                'summary': ssh_connectivity_results.get('message') or 'SSH connectivity test skipped',
            }

        total_pairs = ssh_connectivity_results.get('total_pairs', 0)
        successful_pairs = ssh_connectivity_results.get('successful_pairs', 0)
        failed_pairs = ssh_connectivity_results.get('failed_pairs', 0)

        # Determine status based on results
        if total_pairs == 0 and failed_pairs == 0 and 'error' not in ssh_connectivity_results:
            status = 'ERROR'
            summary = 'SSH connectivity tested no pairs'
        elif 'error' in ssh_connectivity_results:
            status = 'ERROR'
            summary = f"SSH connectivity test failed: {ssh_connectivity_results['error']}"
        elif failed_pairs == 0:
            status = 'PASS'
            summary = f"{successful_pairs}/{total_pairs} pairs connected successfully"
        else:
            status = 'FAIL'
            success_rate = (successful_pairs / total_pairs * 100) if total_pairs > 0 else 0
            summary = f"{successful_pairs}/{total_pairs} pairs connected successfully ({success_rate:.1f}%)"

        return {
            'status': status,
            'total_pairs': total_pairs,
            'successful_pairs': successful_pairs,
            'failed_pairs': failed_pairs,
            'summary': summary,
        }

    def _generate_html_content(self):
        """Generate the complete HTML content for the preflight report."""
        from datetime import datetime

        results = self.results
        config_dict = self.config_dict
        summary = results.get('summary', {})
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>GPU Cluster Preflight Check Report</title>
        <style>
            {self._get_html_styles()}
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <h1>GPU Cluster Preflight Check Report</h1>
                <div class="report-meta">
                    <p><strong>Generated:</strong> {timestamp}</p>
                    <p><strong>Overall Status:</strong> <span class="status-{summary.get('overall_status', 'UNKNOWN').lower()}">{summary.get('overall_status', 'UNKNOWN')}</span></p>
                </div>
            </header>

            {self._generate_executive_summary_html(summary)}
            {self._generate_node_health_html(results.get('node_health', {}))}
            {self._generate_gid_consistency_html(results.get('gid_consistency', {}))}
            {self._generate_rdma_mtu_html(results.get('rdma_mtu', {}))}
            {self._generate_node_smoke_tier1_html(results.get('node_smoke_tier1') or results.get('node_smoke', {}))}
            {self._generate_node_smoke_tier2_html(results.get('node_smoke_tier1') or results.get('node_smoke', {}))}
            {self._generate_node_smoke_tier3_html(results.get('node_smoke_tier3') or results.get('tier3_info', {}))}
            {self._generate_ifoe_l2_html(results.get('ifoe_l2_connectivity', {}))}
            {self._generate_transferbench_smoke_html(results.get('transferbench_smoke', {}))}
            {self._generate_connectivity_html(results.get('rdma_connectivity', {}))}
            {self._generate_ssh_connectivity_html(results.get('ssh_connectivity', {}))}
            {self._generate_rocm_versions_html(results.get('rocm_versions', {}))}
            {self._generate_interface_names_html(results.get('interface_names', {}))}
            {self._generate_configuration_html(config_dict)}
            {self._generate_recommendations_html(summary.get('recommendations', []))}
        </div>
        {self._node_smoke_sort_script()}
    </body>
    </html>
    """
        return html

    def _get_html_styles(self):
        """Return CSS styles for the HTML report."""
        return """
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                line-height: 1.6;
                margin: 0;
                padding: 0;
                background-color: #f5f5f5;
            }
            .container {
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: white;
                box-shadow: 0 0 10px rgba(0,0,0,0.1);
            }
            header {
                border-bottom: 3px solid #007acc;
                padding-bottom: 20px;
                margin-bottom: 30px;
            }
            h1 {
                color: #333;
                margin: 0;
            }
            h2 {
                color: #007acc;
                border-bottom: 2px solid #e0e0e0;
                padding-bottom: 10px;
            }
            h3 {
                color: #555;
            }
            .report-meta {
                margin-top: 10px;
                color: #666;
            }
            .status-pass {
                color: #28a745;
                font-weight: bold;
            }
            .status-fail {
                color: #dc3545;
                font-weight: bold;
            }
            .status-skipped {
                color: #6c757d;
                font-weight: bold;
            }
            .status-blocked {
                color: #a45b00;
                font-weight: bold;
            }
            .error-summary {
                color: #dc3545;
                font-weight: bold;
                margin-bottom: 15px;
                padding: 10px;
                background-color: #f8d7da;
                border: 1px solid #f5c6cb;
                border-radius: 4px;
            }
            .summary-table {
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }
            .summary-table th {
                background-color: #f8f9fa;
                font-weight: bold;
                padding: 15px 12px;
                text-align: left;
                border-bottom: 2px solid #dee2e6;
            }
            .summary-table td {
                padding: 12px;
                border-bottom: 1px solid #dee2e6;
            }
            .summary-table tr:hover {
                background-color: #f8f9fa;
            }
            .check-name {
                font-weight: 600;
                color: #495057;
            }
            .status-cell {
                text-align: center;
                width: 120px;
            }
            .status-badge {
                display: inline-block;
                padding: 6px 12px;
                border-radius: 20px;
                font-size: 0.9em;
                font-weight: 600;
                white-space: nowrap;
            }
            .status-badge.status-pass {
                background-color: #d4edda;
                color: #155724;
                border: 1px solid #c3e6cb;
            }
            .status-badge.status-fail {
                background-color: #f8d7da;
                color: #721c24;
                border: 1px solid #f5c6cb;
            }
            .status-badge.status-skipped {
                background-color: #e2e3e5;
                color: #6c757d;
                border: 1px solid #d6d8db;
            }
            .status-badge.status-blocked {
                background-color: #fff3cd;
                color: #856404;
                border: 1px solid #ffeeba;
            }
            .results-cell {
                text-align: center;
                font-weight: 600;
                color: #495057;
                width: 100px;
            }
            .details-cell {
                color: #6c757d;
                font-size: 0.95em;
            }
            .summary-row-pass {
                border-left: 4px solid #28a745;
            }
            .summary-row-fail {
                border-left: 4px solid #dc3545;
            }
            .summary-row-skipped {
                border-left: 4px solid #6c757d;
            }
            .summary-row-blocked {
                border-left: 4px solid #d39e00;
            }
            table {
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
            }
            th, td {
                border: 1px solid #ddd;
                padding: 12px;
                text-align: left;
            }
            th {
                background-color: #f2f2f2;
                font-weight: bold;
            }
            tr:nth-child(even) {
                background-color: #f9f9f9;
            }
            .gid-cell {
                font-family: 'Monaco', 'Menlo', 'Ubuntu Mono', monospace;
                font-size: 0.9em;
                word-break: break-all;
                max-width: 200px;
            }
            .gid-cell small {
                color: #666;
                font-weight: normal;
            }
            code {
                background-color: #f8f9fa;
                border: 1px solid #e9ecef;
                border-radius: 3px;
                padding: 2px 6px;
                font-family: 'Monaco', 'Menlo', 'Ubuntu Mono', monospace;
                font-size: 0.85em;
                color: #495057;
                word-break: break-all;
                display: block;
                margin: 2px 0;
            }
            .connectivity-matrix {
                display: grid;
                gap: 2px;
                margin: 20px 0;
            }
            .matrix-cell {
                padding: 8px;
                text-align: center;
                border: 1px solid #ddd;
                font-size: 12px;
            }
            .matrix-cell.header {
                background-color: #f2f2f2;
                font-weight: bold;
            }
            .matrix-cell.pass {
                background-color: #d4edda;
                color: #155724;
            }
            .matrix-cell.fail {
                background-color: #f8d7da;
                color: #721c24;
            }
            .matrix-cell.not-tested {
                background-color: #e2e3e5;
                color: #6c757d;
            }
            .error-list {
                background-color: #f8d7da;
                border: 1px solid #f5c6cb;
                border-radius: 4px;
                padding: 15px;
                margin: 10px 0;
            }
            .error-list ul {
                margin: 0;
                padding-left: 20px;
            }
            .error-list li {
                color: #721c24;
            }
            .recommendations {
                background-color: #d1ecf1;
                border: 1px solid #bee5eb;
                border-radius: 4px;
                padding: 20px;
                margin: 20px 0;
            }
            .recommendations h3 {
                color: #0c5460;
                margin-top: 0;
            }
            .recommendations ul {
                margin: 0;
                padding-left: 20px;
            }
            .config-section {
                background-color: #f8f9fa;
                border: 1px solid #dee2e6;
                border-radius: 4px;
                padding: 15px;
                margin: 10px 0;
            }
            .config-section pre {
                background-color: #e9ecef;
                padding: 10px;
                border-radius: 4px;
                overflow-x: auto;
            }
        
            /* Collapsible details styling */
            details {
                border: 1px solid #ddd;
                border-radius: 6px;
                margin: 15px 0;
                overflow: hidden;
            }
            details summary {
                background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
                padding: 12px 15px;
                cursor: pointer;
                font-weight: 600;
                border-bottom: 1px solid #ddd;
                outline: none;
                transition: background-color 0.2s ease;
            }
            details summary:hover {
                background: linear-gradient(135deg, #e9ecef 0%, #dee2e6 100%);
            }
            details[open] summary {
                background: linear-gradient(135deg, #007acc 0%, #0056b3 100%);
                color: white;
                border-bottom-color: #0056b3;
            }
            details summary::marker {
                font-size: 1.2em;
            }
            details .content {
                padding: 15px;
                background-color: #fafbfc;
            }
            details table {
                margin-top: 0;
            }
            .cvs-node-smoke-results {
                font-size: 13px;
            }
            .cvs-node-smoke-results th[data-sort] {
                cursor: pointer;
            }
            .cvs-node-smoke-results th[data-sort]:hover {
                color: #007acc;
            }
            .cvs-benchmark-metrics-table .passed,
            .cvs-node-smoke-results .passed {
                color: #155724;
                font-weight: 600;
            }
            .cvs-benchmark-metrics-table .failed,
            .cvs-node-smoke-results .failed {
                color: #721c24;
                font-weight: 600;
            }
            .cvs-benchmark-metrics-table .skipped,
            .cvs-node-smoke-results .skipped {
                color: #856404;
                font-weight: 600;
            }
            .cvs-node-smoke-filter {
                margin: 8px 0 0;
                color: #495057;
            }
        """

    def _generate_executive_summary_html(self, summary):
        """Generate summary section with table layout."""
        if not summary or 'checks' not in summary:
            return "<section><h2>Summary</h2><p>No summary data available.</p></section>"

        html_content = """
        <section>
            <h2>Summary</h2>
            <table class="summary-table">
                <thead>
                    <tr>
                        <th>Check</th>
                        <th>Status</th>
                        <th>Results</th>
                        <th>Details</th>
                    </tr>
                </thead>
                <tbody>
        """

        for check_name, check_summary in summary['checks'].items():
            status = check_summary['status']
            if status == 'PASS':
                status_class = 'pass'
                status_icon = '✅'
            elif status == 'FAIL':
                status_class = 'fail'
                status_icon = '❌'
            elif status == 'BLOCKED':
                status_class = 'blocked'
                status_icon = '⛔'
            elif status == 'ERROR':
                status_class = 'fail'
                status_icon = '❌'
            else:  # SKIPPED
                status_class = 'skipped'
                status_icon = '⏭️'

            display_name = check_name.replace('_', ' ').title()

            # Extract key metrics from summary for the Results column
            summary_text = check_summary['summary']
            results_text = summary_text

            # Try to extract numbers for cleaner display
            if '/' in summary_text:
                # Extract fraction like "102/102" or "48/51"
                import re

                fraction_match = re.search(r'(\d+/\d+)', summary_text)
                if fraction_match:
                    results_text = fraction_match.group(1)

            summary_text = html.escape(str(summary_text))
            results_text = html.escape(str(results_text))

            html_content += f"""
                    <tr class="summary-row-{status_class}">
                        <td class="check-name">{display_name}</td>
                        <td class="status-cell">
                            <span class="status-badge status-{status_class}">
                                {status_icon} {status}
                            </span>
                        </td>
                        <td class="results-cell">{results_text}</td>
                        <td class="details-cell">{summary_text}</td>
                    </tr>
            """

        html_content += """
                </tbody>
            </table>
        </section>
        """
        return html_content

    def _generate_rdma_mtu_html(self, mtu_results):
        """Render failing RDMA interfaces and their measured MTUs."""
        if not mtu_results or mtu_results.get('skipped') or mtu_results.get('status') == 'SKIPPED':
            return ''
        rows = []
        for node, result in mtu_results.items():
            if not isinstance(result, dict) or result.get('status') != 'FAIL':
                continue
            for dev, iface in (result.get('interfaces') or {}).items():
                if iface.get('status') != 'FAIL':
                    continue
                values = (
                    node,
                    dev,
                    transport_label(iface.get('link_layer')) or iface.get('link_layer') or 'unknown',
                    iface.get('netdev', ''),
                    iface.get('netdev_mtu'),
                    iface.get('active_mtu'),
                    iface.get('max_mtu'),
                    '; '.join(iface.get('errors') or []),
                )
                rows.append('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in values) + '</tr>')
        if not rows:
            return ''
        section = '''
        <section>
            <h2>RDMA MTU Issues</h2>
            <table>
                <thead><tr><th>Node</th><th>Interface</th><th>Transport</th><th>Netdev</th><th>Netdev MTU</th><th>Active MTU</th><th>Max MTU</th><th>Issues</th></tr></thead>
                <tbody>
        '''
        section += '\n'.join(rows)
        section += '</tbody></table></section>'
        return section

    def _generate_gid_consistency_html(self, gid_results):
        """Generate GID inconsistencies section - only show failed nodes."""
        if not gid_results or gid_results.get('skipped') or gid_results.get('status') == 'SKIPPED':
            return ""

        # Filter to only failed nodes
        failed_nodes = {node: result for node, result in gid_results.items() if result['status'] == 'FAIL'}

        if not failed_nodes:
            return ""  # No failures, no section needed

        html = """
        <section>
            <h2>GID Inconsistencies</h2>
            <p class="error-summary">The following nodes have GID consistency issues:</p>
            <table>
                <thead>
                    <tr>
                        <th>Node</th>
                        <th>Failed Interfaces</th>
                        <th>Issues</th>
                    </tr>
                </thead>
                <tbody>
        """

        for node, result in failed_nodes.items():
            # Build details for failed interfaces only
            failed_interfaces = []
            issues = []

            for iface_name, iface_result in result.get('interfaces', {}).items():
                if iface_result.get('status') != 'OK':
                    failed_interfaces.append(iface_name)
                    status = iface_result.get('status', 'UNKNOWN')
                    error = iface_result.get('error', '')
                    issues.append(f"{iface_name}: {status} ({error})" if error else f"{iface_name}: {status}")

            # Add general errors
            if result.get('errors'):
                issues.extend(result['errors'])

            failed_ifaces_str = ', '.join(failed_interfaces) if failed_interfaces else 'Multiple'
            issues_str = '; '.join(issues)

            html += f"""
                <tr>
                    <td>{node}</td>
                    <td>{failed_ifaces_str}</td>
                    <td>{issues_str}</td>
                </tr>
            """

        html += """
                </tbody>
            </table>
        </section>
        """
        return html

    def _generate_node_health_html(self, health_results):
        """Render generic GPU and optional MI4XX fabric health diagnostics."""
        if not health_results:
            return ""
        if health_results.get('skipped') or health_results.get('status') == 'SKIPPED':
            message = health_results.get('message', 'Node-health admission is not enabled')
            return f"""
        <section>
            <h2>Node-Health Admission</h2>
            <p><em>{html.escape(str(message))}</em></p>
        </section>
        """

        node_results = health_results.get('node_results') or {}
        membership = health_results.get('vpod_membership') or {}
        fabric_checks = bool(health_results.get('fabric_checks'))
        coverage = health_results.get('coverage') or {}
        shared_vpod = membership.get('vpod_accelerators') or []
        missing_nodes = coverage.get('missing_nodes') or []
        status = health_results.get('status', 'UNKNOWN')
        status_class = 'status-pass' if status == 'PASS' else 'status-fail'
        vpod_text = (
            f"shared AFM accelerator membership <code>{html.escape(str(shared_vpod))}</code>"
            if shared_vpod
            else ('AFM vPOD accelerator membership unavailable' if fabric_checks else 'fabric checks disabled')
        )
        coverage_text = ''
        if missing_nodes:
            coverage_text = (
                '<p class="error-summary">Declared node(s) not admitted: '
                + html.escape(', '.join(map(str, missing_nodes)))
                + '</p>'
            )
        membership_errors = membership.get('errors') or []
        membership_error_html = ''
        if membership_errors:
            membership_error_html = (
                '<ul class="error-list">'
                + ''.join(f'<li>{html.escape(str(error))}</li>' for error in membership_errors)
                + '</ul>'
            )

        degraded_banner = ''
        degraded_warnings = [
            (node, warning)
            for node in sorted(node_results)
            if node_results[node].get('status') == 'PASS'
            for warning in (node_results[node].get('warnings') or [])
        ]
        if degraded_warnings:
            degraded_banner = (
                '<div style="margin:12px 0;padding:16px;border:3px solid #b8860b;'
                'background:#fff3cd;color:#664d03;border-radius:6px;">'
                '<p style="margin:0 0 8px 0;font-size:1.15em;font-weight:bold;">'
                '&#9888; DEGRADED IFoE FABRIC &mdash; FIT FOR PROCESSING, REDUCED THROUGHPUT</p>'
                '<p style="margin:0 0 8px 0;">One or more admitted nodes have some, but not all, IFoE '
                'scale-up stations enabled. Local GPU compute is unaffected, but scale-up data transfer '
                '(multi-GPU collectives) will run below full-fabric throughput.</p>'
                '<ul style="margin:0;">'
                + ''.join(
                    f'<li><code>{html.escape(str(node))}</code>: {html.escape(str(warning))}</li>'
                    for node, warning in degraded_warnings
                )
                + '</ul></div>'
            )

        rows = []
        for node in sorted(node_results):
            result = node_results[node]
            devices = result.get('afm_devices') or []
            device_states = (
                '; '.join(
                    f"{device.get('bdf', '?')}: {device.get('config_phase', '?')}/"
                    f"{device.get('virtualization_mode', '?')}"
                    for device in devices
                )
                or 'not reported'
            )
            masks = result.get('station_masks') or {}
            unpublished_masks = sorted(result.get('unpublished_station_masks') or [])
            mask_items = [f"{bdf}: {mask}" for bdf, mask in sorted(masks.items())]
            mask_items += [f"{bdf}: not published" for bdf in unpublished_masks]
            mask_items += [f"{bdf}: unreadable" for bdf in sorted(result.get('unreadable_station_masks') or [])]
            mask_text = '; '.join(mask_items) or 'not reported'
            port_inventory = result.get('afm_port_inventory') or {}
            up_port_items = []
            for bdf, entry in sorted(port_inventory.items()):
                # A present-but-null station_mask means the driver published none,
                # so there is no mask-enabled subset to quote; an absent key is an
                # inventory written before that distinction existed.
                if 'station_mask' in entry and entry['station_mask'] is None:
                    # A mask that exists but could not be read is not the same
                    # as one the driver never published; saying "no published
                    # mask" for it is a false sentence in the one report an
                    # operator reads while debugging that exact failure.
                    reason = (
                        'no published station mask'
                        if gpu_bdf_from_ifoe(bdf) in unpublished_masks
                        else 'station mask unavailable'
                    )
                    up_port_items.append(f"{bdf}: {entry.get('up_ports', 0)} UP ({reason})")
                else:
                    up_port_items.append(
                        f"{bdf}: {entry.get('enabled_station_up_ports', 0)}/"
                        f"{entry.get('expected_enabled_ports', 0)} mask-enabled UP "
                        f"({entry.get('up_ports', 0)} physical UP)"
                    )
            up_port_text = '; '.join(up_port_items) or 'not reported'
            node_status = result.get('status', 'UNKNOWN')
            errors = result.get('errors') or []
            # A degraded-fabric warning means "fit for processing"; never render it
            # against a FAIL node, whose errors are the real verdict.
            warnings = result.get('warnings') or [] if node_status == 'PASS' else []
            issue_items = [f'<li style="color:#721c24;">{html.escape(str(error))}</li>' for error in errors]
            issue_items += _warning_list_items(warnings)
            issue_items += _notice_list_items(result.get('notices') or [])
            error_html = '—' if not issue_items else '<ul style="margin:0;">' + ''.join(issue_items) + '</ul>'
            if node_status == 'PASS' and warnings:
                status_cell = '<span class="status-pass">PASS</span> <span title="degraded fabric">&#9888; WARN</span>'
            else:
                status_cell = (
                    f'<span class="status-{"pass" if node_status == "PASS" else "fail"}">'
                    f'{html.escape(str(node_status))}</span>'
                )
            fabric_cells = ''
            if fabric_checks:
                fabric_cells = (
                    f'<td>{html.escape(device_states)}</td>'
                    f'<td><code>{html.escape(mask_text)}</code></td>'
                    f'<td>{html.escape(up_port_text)}</td>'
                )
            rows.append(
                '<tr>'
                f'<td><code>{html.escape(str(node))}</code></td>'
                f'<td>{status_cell}</td>'
                f'<td>{len(result.get("gpu_inventory") or [])}</td>'
                f'{fabric_cells}'
                f'<td>{error_html}</td>'
                '</tr>'
            )

        fabric_headers = (
            '<th>AFM devices</th><th>Station masks</th><th>AFM enabled-station ports</th>' if fabric_checks else ''
        )
        return f"""
        <section>
            <h2>Node-Health Admission</h2>
            <p><span class="{status_class}">{html.escape(str(status))}</span>. This mandatory, read-only gate validates
            AMDGPU/KFD, GPU inventory, and kernel health{'; with fabric checks enabled it also validates AIFM, AFM ACTIVE bare-metal vPOD state, and IFoE station/port coherence' if fabric_checks else ''}.
            vPOD: {vpod_text}.</p>
            {degraded_banner}
            {coverage_text}
            {membership_error_html}
            <table>
                <thead>
                    <tr><th>Node</th><th>Status</th><th>GPUs</th>{fabric_headers}<th>Issues</th></tr>
                </thead>
                <tbody>{''.join(rows)}</tbody>
            </table>
        </section>
        """

    def _node_smoke_sort_script(self):
        return """
        <script>
        (function () {
            const ORDER = {Failed: 0, Error: 1, Skipped: 2, Recorded: 3, Passed: 4};
            function sortTable(table, key) {
                const tbody = table.tBodies[0];
                if (!tbody) {
                    return;
                }
                const rows = Array.from(tbody.querySelectorAll('tr'));
                rows.sort(function (left, right) {
                    const leftText = (left.querySelector('.col-result') || left.cells[0] || {}).textContent || '';
                    const rightText = (right.querySelector('.col-result') || right.cells[0] || {}).textContent || '';
                    if (key === 'result') {
                        const leftRank = ORDER[leftText.trim()] != null ? ORDER[leftText.trim()] : 9;
                        const rightRank = ORDER[rightText.trim()] != null ? ORDER[rightText.trim()] : 9;
                        if (leftRank !== rightRank) {
                            return leftRank - rightRank;
                        }
                    }
                    const leftName = (left.querySelector('.col-testId') || left.cells[1] || {}).textContent || '';
                    const rightName = (right.querySelector('.col-testId') || right.cells[1] || {}).textContent || '';
                    return leftName.localeCompare(rightName);
                });
                rows.forEach(function (row) { tbody.appendChild(row); });
            }
            function applyQuerySort() {
                const params = new URLSearchParams(window.location.search);
                const sort = params.get('sort') || 'result';
                document.querySelectorAll('table.cvs-node-smoke-results').forEach(function (table) {
                    sortTable(table, sort);
                });
            }
            document.addEventListener('DOMContentLoaded', applyQuerySort);
            document.addEventListener('click', function (event) {
                const header = event.target.closest('th[data-sort]');
                if (!header) {
                    return;
                }
                const table = header.closest('table');
                sortTable(table, header.getAttribute('data-sort'));
            });
        })();
        </script>
        """

    def _metric_row_counts(self, rows):
        passed = failed = skipped = 0
        for row in rows:
            status = str(row.get('status') or '').lower()
            if status == 'pass':
                passed += 1
            elif status == 'skip':
                skipped += 1
            else:
                failed += 1
        return passed, failed, skipped

    def _render_node_smoke_metric_section(self, title, rows, skipped_message=None, extra_html=""):
        if skipped_message:
            return f"""
        <section>
            <h2>{html.escape(title)}</h2>
            <p><em>{html.escape(skipped_message)}</em></p>
        </section>
        """
        if not rows:
            return ""
        passed, failed, skipped = self._metric_row_counts(rows)
        table = render_benchmark_metrics_html(rows).replace(
            "cvs-benchmark-metrics-table",
            "cvs-benchmark-metrics-table cvs-node-smoke-results",
            1,
        )
        table = table.replace("<th>Result</th>", '<th data-sort="result">Result</th>', 1)
        table = table.replace("<th>Metric</th>", '<th data-sort="name">Check</th>', 1)
        summary = f"{failed} Failed, {passed} Passed, {skipped} Skipped"
        return f"""
        <section>
            <h2>{html.escape(title)}</h2>
            {extra_html}
            <p class="cvs-node-smoke-filter">{html.escape(str(len(rows)))} checks. {html.escape(summary)}. Sort with <code>?sort=result</code>.</p>
            {table}
        </section>
        """

    def _generate_node_smoke_tier1_html(self, node_smoke_results):
        """Generate Node Smoke Tier 1 section with per-check rows."""
        if not node_smoke_results:
            return ""
        if _result_disposition(node_smoke_results) in ('skipped', 'blocked'):
            msg = node_smoke_results.get('message', f'{NODE_SMOKE_TIER1_LABEL} check skipped')
            return self._render_node_smoke_metric_section(NODE_SMOKE_TIER1_LABEL, [], skipped_message=msg)
        rows = build_tier1_metric_rows(node_smoke_results)
        extra = ""
        dump_path = node_smoke_results.get('dump_path', '')
        if dump_path:
            extra = (
                f"<p>Per-node JSON written under <code>{html.escape(str(dump_path))}/smoke/</code> on each node.</p>"
            )
        return self._render_node_smoke_metric_section(NODE_SMOKE_TIER1_LABEL, rows, extra_html=extra)

    def _generate_node_smoke_tier2_html(self, node_smoke_results):
        """Generate Node Smoke Tier 2 section with per-check rows."""
        if not node_smoke_results:
            return ""
        if _result_disposition(node_smoke_results) in ('skipped', 'blocked'):
            return ""
        if not node_smoke_results.get('tier2_perf'):
            return self._render_node_smoke_metric_section(
                NODE_SMOKE_TIER2_LABEL,
                [],
                skipped_message=f'{NODE_SMOKE_TIER2_LABEL} not enabled (set node_smoke_tier1.tier2_perf=true)',
            )
        rows = build_tier2_metric_rows(node_smoke_results)
        thresholds = node_smoke_results.get('tier2_thresholds') or {}
        extra = (
            _check_warnings_html(check_warnings(node_smoke_results))
            + f"""
            <p>Thresholds: GEMM &ge; {html.escape(str(thresholds.get('gemm_tflops_min', '?')))} TFLOPS,
            HBM &ge; {html.escape(str(thresholds.get('hbm_gbs_min', '?')))} GB/s,
            local RCCL &ge; {html.escape(str(thresholds.get('rccl_gbs_min', '?')))} GB/s.</p>
        """
        )
        return self._render_node_smoke_metric_section(NODE_SMOKE_TIER2_LABEL, rows, extra_html=extra)

    def _generate_node_smoke_tier3_html(self, tier3_results):
        """Generate Node Smoke Tier 3 section with per-check rows."""
        if not tier3_results:
            return ""
        if _result_disposition(tier3_results) in ('skipped', 'blocked'):
            msg = tier3_results.get('message', f'{NODE_SMOKE_TIER3_LABEL} check skipped')
            return self._render_node_smoke_metric_section(NODE_SMOKE_TIER3_LABEL, [], skipped_message=msg)
        rows = build_tier3_metric_rows(tier3_results)
        extra_parts = []
        warning_html = _check_warnings_html(check_warnings(tier3_results))
        if warning_html:
            extra_parts.append(warning_html)
        dump_path = tier3_results.get('dump_path', '')
        report_name = tier3_results.get('report_file_name', 'node_smoke_tier3')
        if dump_path:
            extra_parts.append(
                f"<p>Markdown report: <code>{html.escape(str(dump_path))}/{html.escape(str(report_name))}.md</code></p>"
            )
        report_md = tier3_results.get('report_markdown')
        if report_md:
            preview = report_md[:4000]
            if len(report_md) > 4000:
                preview += "\n\n... (truncated)"
            extra_parts.append(f"<pre>{html.escape(preview)}</pre>")
        for host, node_result in sorted((tier3_results.get('node_results') or {}).items()):
            rank_logs = node_result.get('rank_logs') if isinstance(node_result, dict) else None
            if not rank_logs:
                continue
            log_dir = node_result.get('rank_log_dir', '')
            entries = ''.join(
                f"<h5><code>{html.escape(str(path))}</code></h5><pre>{html.escape(str(body))}</pre>"
                for path, body in sorted(rank_logs.items())
            )
            extra_parts.append(
                f"<details><summary>Per-rank torchrun logs on {html.escape(str(host))} "
                f"(<code>{html.escape(str(log_dir))}</code>)</summary>{entries}</details>"
            )
        return self._render_node_smoke_metric_section(
            NODE_SMOKE_TIER3_LABEL,
            rows,
            extra_html=''.join(extra_parts),
        )

    _generate_node_smoke_html = _generate_node_smoke_tier1_html
    _generate_tier3_info_html = _generate_node_smoke_tier3_html

    def _generate_ifoe_l2_html(self, ifoe_results):
        """Generate IFoE L2 connectivity section - failure details and a per-node breakdown."""
        if not ifoe_results:
            return ""

        if _result_disposition(ifoe_results) == 'blocked':
            return f"""
        <section>
            <h2>IFoE L2 Connectivity (afmctl)</h2>
            <p class="error-summary">{html.escape(str(ifoe_results.get('message', 'IFoE L2 connectivity blocked by mandatory admission')))}</p>
        </section>
        """

        if _result_disposition(ifoe_results) == 'skipped':
            msg = ifoe_results.get('message', 'IFoE L2 connectivity test skipped')
            return f"""
        <section>
            <h2>IFoE L2 Connectivity (afmctl)</h2>
            <p><em>{html.escape(msg)}</em></p>
        </section>
        """

        node_results = ifoe_results.get('node_results') or {}
        if not node_results:
            return ""

        failed_nodes = sorted(n for n, r in node_results.items() if r.get('status') == 'FAIL')
        total_invocations = int(ifoe_results.get('total_invocations', 0))
        failed_invocations = int(ifoe_results.get('failed_invocations', 0))
        pings_per_port = int(ifoe_results.get('pings_per_port', 3))
        loss_threshold = ifoe_results.get('loss_threshold_pct', 0.0)
        ping_timeout = ifoe_results.get('ping_timeout', ifoe_results.get('ssh_timeout'))
        ping_timeout_txt = f"{ping_timeout}s" if ping_timeout is not None else "600s (default)"
        traffic_types = ifoe_results.get('traffic_types') or []
        mesh_mode = ifoe_results.get('mesh_mode', 'full_mesh')
        ports = ifoe_results.get('ports', 'up')
        failure_mode = ifoe_results.get('failure_mode', 'gate')
        coverage = ifoe_results.get('coverage') or {}
        missing_nodes = coverage.get('missing_nodes') or []
        incomplete_nodes = coverage.get('incomplete_nodes') or []
        coverage_complete = coverage.get('complete', not missing_nodes and not incomplete_nodes)

        header = f"""
        <section>
            <h2>IFoE L2 Connectivity (afmctl)</h2>
            <p>Tested via <code>afmctl test ping</code>.
            Mesh mode: <code>{html.escape(str(mesh_mode))}</code>;
            port selection: <code>{html.escape(str(ports))}</code>;
            pings per port: <code>{pings_per_port}</code>;
            result mode: <code>{html.escape(str(failure_mode))}</code>;
            Traffic types enforced: <code>{html.escape(", ".join(str(t) for t in traffic_types))}</code>;
            loss threshold: <code>{html.escape(str(loss_threshold))}%</code>;
            ping timeout: <code>{html.escape(str(ping_timeout_txt))}</code>;
            invocations: <code>{total_invocations - failed_invocations}/{total_invocations}</code> succeeded.</p>
        """

        coverage_rows = []
        for node in sorted(node_results):
            node_block = node_results[node]
            node_coverage = node_block.get('coverage') or {}
            port_inventory = node_block.get('port_inventory') or {}
            up_port_parts = []
            for bdf, port_info in sorted(port_inventory.items()):
                up_ports = port_info.get('up_ports') or []
                up_port_parts.append(f"{bdf}: {len(up_ports)} UP")
            up_ports_text = "; ".join(up_port_parts) or "not discovered"
            coverage_rows.append(
                "<tr>"
                f"<td><code>{html.escape(str(node))}</code></td>"
                f"<td>{html.escape(str(node_block.get('status', 'UNKNOWN')))}</td>"
                f"<td>{html.escape(str(node_coverage.get('expected_pairs', '—')))}</td>"
                f"<td>{html.escape(str(node_coverage.get('planned_pairs', '—')))}</td>"
                f"<td>{html.escape(str(node_coverage.get('expected_invocations', '—')))}</td>"
                f"<td>{html.escape(str(node_coverage.get('completed_invocations', '—')))}</td>"
                f"<td>{html.escape(up_ports_text)}</td>"
                f"<td>{'complete' if node_coverage.get('complete', True) else 'incomplete'}</td>"
                "</tr>"
            )
        coverage_note = "complete" if coverage_complete else "incomplete"
        coverage_detail = []
        if missing_nodes:
            coverage_detail.append("missing required nodes: " + ", ".join(str(n) for n in missing_nodes))
        if incomplete_nodes:
            coverage_detail.append("incomplete node coverage: " + ", ".join(str(n) for n in incomplete_nodes))
        coverage_table = f"""
            <h3>Mesh and Port Coverage</h3>
            <p><strong>Overall coverage:</strong> <span class="status-{'pass' if coverage_complete else 'fail'}">{coverage_note}</span>
            {html.escape('; '.join(coverage_detail))}</p>
            <table>
                <thead>
                    <tr>
                        <th>Node</th><th>Result</th><th>Expected pairs</th><th>Planned pairs</th>
                        <th>Expected invocations</th><th>Completed invocations</th><th>Selected source ports</th><th>Coverage</th>
                    </tr>
                </thead>
                <tbody>{''.join(coverage_rows)}</tbody>
            </table>
        """

        if not failed_nodes and coverage_complete:
            return (
                header
                + coverage_table
                + """
            <p class="status-pass">All reachable nodes passed IFoE L2 ping.</p>
        </section>
        """
            )

        if not failed_nodes:
            return (
                header
                + coverage_table
                + """
            <p class="error-summary">IFoE L2 execution completed, but the required mesh coverage was incomplete.</p>
        </section>
        """
            )

        rows = []
        for node in failed_nodes:
            node_block = node_results[node]
            node_errors = node_block.get('errors') or []
            node_has_failed_invocation = False
            for bdf, invocations in (node_block.get('accelerators') or {}).items():
                for dst, invocation in invocations.items():
                    if invocation.get('status') != 'FAIL':
                        continue
                    node_has_failed_invocation = True
                    parsed = invocation.get('parsed') or {}
                    summary_lines = []
                    for ttype, label in (
                        ('ifoe_req', 'IFoE Request'),
                        ('ifoe_resp', 'IFoE Response'),
                        ('non_ifoe', 'Non-IFoE'),
                    ):
                        s = (parsed.get('summary') or {}).get(ttype)
                        if not s:
                            continue
                        summary_lines.append(
                            f"{html.escape(label)}: {s['pass']}/{s['total']} "
                            f"PASS, {s['fail']}/{s['total']} fail ({s['loss_pct']:.2f}% loss)"
                        )
                    failed_ports = []
                    for port, port_result in (parsed.get('ports') or {}).items():
                        bad = [
                            (label, port_result[k])
                            for k, label in (
                                ('ifoe_req', 'IFoE Req'),
                                ('ifoe_resp', 'IFoE Rsp'),
                                ('non_ifoe', 'Non-IFoE'),
                            )
                            if isinstance(port_result.get(k), dict) and port_result[k].get('status') == 'FAIL'
                        ]
                        if bad:
                            parts = ", ".join(f"{lbl}={rr['pass']}/{rr['total']}" for lbl, rr in bad)
                            failed_ports.append(f"port {html.escape(str(port))} ({parts})")

                    detail_html = ""
                    if summary_lines:
                        detail_html += "<ul style='margin:6px 0;'>"
                        for line in summary_lines:
                            detail_html += f"<li>{line}</li>"
                        detail_html += "</ul>"
                    if failed_ports:
                        detail_html += "<p><strong>Failed ports:</strong> " + "; ".join(failed_ports) + "</p>"
                    invocation_errors = invocation.get('errors') or []
                    if invocation_errors:
                        detail_html += "<ul style='margin:6px 0;color:#721c24;'>"
                        for err in invocation_errors[:20]:
                            detail_html += f"<li>{html.escape(str(err))}</li>"
                        detail_html += "</ul>"

                    raw = invocation.get('raw_output') or ''
                    if raw.strip():
                        snippet = raw if len(raw) <= 4000 else raw[:4000] + "\n... (truncated) ..."
                        detail_html += (
                            "<details><summary>afmctl output</summary>"
                            f"<pre style='white-space:pre-wrap;'>{html.escape(snippet)}</pre>"
                            "</details>"
                        )

                    rows.append(f"""
                <tr>
                    <td><code>{html.escape(str(node))}</code></td>
                    <td><code>{html.escape(str(bdf))}</code></td>
                    <td>{html.escape(str(dst))}</td>
                    <td><code>{html.escape(invocation.get('command', ''))}</code></td>
                    <td>{detail_html}</td>
                </tr>
                """)
            if not node_has_failed_invocation and node_errors:
                node_err_html = (
                    "<ul style='margin:6px 0;color:#721c24;'>"
                    + "".join(f"<li>{html.escape(str(e))}</li>" for e in node_errors)
                    + "</ul>"
                )
                rows.append(f"""
                <tr>
                    <td><code>{html.escape(str(node))}</code></td>
                    <td colspan='3'><em>No failed afmctl invocation was recorded</em></td>
                    <td>{node_err_html}</td>
                </tr>
                """)

        table = (
            """
            <p class="error-summary">The following IFoE L2 ping invocations failed:</p>
            <table>
                <thead>
                    <tr>
                        <th>Node</th>
                        <th>BDF</th>
                        <th>--dst-accelerator</th>
                        <th>Command</th>
                        <th>Failure Details</th>
                    </tr>
                </thead>
                <tbody>
        """
            + "".join(rows)
            + """
                </tbody>
            </table>
        </section>
        """
        )

        return header + coverage_table + table

    def _generate_transferbench_smoke_html(self, tb_results):
        """Generate TransferBench smoketest section (AIMVT-181)."""
        if not tb_results:
            return ""

        if _result_disposition(tb_results) == 'blocked':
            return f"""
        <section>
            <h2>IFoE TransferBench Smoketest</h2>
            <p class="error-summary">{html.escape(str(tb_results.get('message', 'TransferBench smoketest blocked by mandatory admission')))}</p>
        </section>
        """

        if _result_disposition(tb_results) == 'skipped':
            msg = tb_results.get('message', 'TransferBench smoketest skipped')
            return f"""
        <section>
            <h2>IFoE TransferBench Smoketest</h2>
            <p><em>{html.escape(msg)}</em></p>
        </section>
        """

        nodes = tb_results.get('nodes') or {}
        totals = tb_results.get('totals') or {}
        pod_membership = tb_results.get('pod_membership') or {}
        scope = tb_results.get('scope') or 'node'
        profile = tb_results.get('profile') or 'smoketest'
        message_sizes = tb_results.get('message_sizes') or ['1K', '16M']
        iterations = int(tb_results.get('iterations', 2))
        warmup_iterations = int(tb_results.get('warmup_iterations', 0))
        rank_mode = tb_results.get('rank_mode') or 'per_node'
        max_skip = tb_results.get('max_skip_pct', 25.0)
        cluster_errors = tb_results.get('errors') or []

        pod_summary_parts = []
        if isinstance(pod_membership, dict):
            if pod_membership.get('status') == 'SKIPPED':
                pod_summary_parts.append('<em>pod-membership precondition skipped by config</em>')
            else:
                vpod_id = pod_membership.get('vpod_id')
                ppod_id = pod_membership.get('ppod_id')
                if vpod_id is not None:
                    pod_summary_parts.append(f'shared vpod_id=<code>{html.escape(str(vpod_id))}</code>')
                if ppod_id is not None:
                    pod_summary_parts.append(f'shared ppod_id=<code>{html.escape(str(ppod_id))}</code>')
                if pod_membership.get('status') == 'FAIL':
                    pod_summary_parts.append('<span class="status-fail">precondition FAILED</span>')
        pod_summary_html = '; '.join(pod_summary_parts) if pod_summary_parts else 'pod-membership info unavailable'

        header_html = f"""
        <section>
            <h2>IFoE TransferBench Smoketest</h2>
            <p>Tested via TransferBench profile <code>{html.escape(str(profile))}</code>.
            Scope: <code>{html.escape(str(scope))}</code>
            (effective rank mode: <code>{html.escape(rank_mode)}</code>);
            message sizes: <code>{html.escape(', '.join(str(size) for size in message_sizes))}</code>;
            iterations/warmups: <code>{iterations}/{warmup_iterations}</code>;
            skip budget: <code>{html.escape(str(max_skip))}%</code>;
            nodes pass/warn/fail: <code>{totals.get('nodes_pass', 0)}/{totals.get('nodes_warning', 0)}/{totals.get('nodes_fail', 0)}</code>
            (of {totals.get('nodes_total', 0)} total);
            tests pass/fail/skip: <code>{totals.get('tests_pass', 0)}/{totals.get('tests_fail', 0)}/{totals.get('tests_skip', 0)}</code>.
            Pod membership: {pod_summary_html}.</p>
        """

        cluster_err_html = ''
        if cluster_errors:
            err_items = ''.join(f'<li>{html.escape(str(e))}</li>' for e in cluster_errors)
            cluster_err_html = (
                f'<div class="error-list"><strong>Cluster-level errors:</strong><ul>{err_items}</ul></div>'
            )

        failing = sorted(
            (n for n, r in nodes.items() if r.get('status') in ('FAIL', 'WARNING')),
            key=str,
        )

        if not failing:
            return (
                header_html
                + cluster_err_html
                + ('<p class="status-pass">All reachable nodes passed TransferBench smoketest.</p></section>')
            )

        rows = []
        for node in failing:
            entry = nodes[node]
            verdict = entry.get('status', 'FAIL')
            exit_code = entry.get('exit_code')
            parsed = entry.get('parsed') or {}
            errors = entry.get('errors') or []
            warnings = parsed.get('warnings') or []
            stdout_errors = parsed.get('errors') or []

            detail_bits = []
            counts = (
                f"pass={parsed.get('num_pass', 0)}, "
                f"fail={parsed.get('num_fail', 0)}, "
                f"skip={parsed.get('num_skip', 0)}, "
                f"total={parsed.get('num_tests', 0)}"
            )
            detail_bits.append(f'<p><strong>Test marker counts:</strong> <code>{html.escape(counts)}</code></p>')
            if exit_code is not None:
                detail_bits.append(f'<p><strong>Exit code:</strong> <code>{html.escape(str(exit_code))}</code></p>')
            if errors:
                detail_bits.append(
                    '<p><strong>Verdict errors:</strong></p><ul style="color:#721c24;margin:6px 0;">'
                    + ''.join(f'<li>{html.escape(str(e))}</li>' for e in errors)
                    + '</ul>'
                )
            if stdout_errors:
                detail_bits.append(
                    '<details><summary>stdout fatal lines</summary><ul>'
                    + ''.join(f'<li>{html.escape(str(e))}</li>' for e in stdout_errors[:25])
                    + '</ul></details>'
                )
            if warnings:
                detail_bits.append(
                    '<details><summary>stdout warning lines</summary><ul>'
                    + ''.join(f'<li>{html.escape(str(w))}</li>' for w in warnings[:25])
                    + '</ul></details>'
                )
            raw = entry.get('raw_output') or ''
            if raw.strip():
                snippet = raw if len(raw) <= 4000 else raw[:4000] + '\n... (truncated) ...'
                detail_bits.append(
                    '<details><summary>TransferBench output</summary>'
                    f'<pre style="white-space:pre-wrap;">{html.escape(snippet)}</pre>'
                    '</details>'
                )

            status_class = 'status-fail' if verdict == 'FAIL' else 'status-skipped'
            rows.append(f"""
                <tr>
                    <td><code>{html.escape(str(node))}</code></td>
                    <td><span class="status-badge {status_class}">{html.escape(verdict)}</span></td>
                    <td><code>{html.escape(entry.get('command', '') or '')}</code></td>
                    <td>{''.join(detail_bits)}</td>
                </tr>
            """)

        table_html = (
            """
            <p class="error-summary">The following nodes failed or warned on the TransferBench smoketest:</p>
            <table>
                <thead>
                    <tr>
                        <th>Node</th>
                        <th>Status</th>
                        <th>Command</th>
                        <th>Details</th>
                    </tr>
                </thead>
                <tbody>
        """
            + ''.join(rows)
            + """
                </tbody>
            </table>
        </section>
        """
        )
        return header_html + cluster_err_html + table_html

    @staticmethod
    def _rdma_pair_row_fields(pair_key, pair_result):
        """Parse one RDMA pair result for HTML/CSV rows. Returns None if ``pair_result`` is not a dict."""
        if not isinstance(pair_result, dict):
            return None
        error_details = pair_result.get('error_details', [])
        error_msg = 'Connection failed'
        if error_details:
            for err in error_details:
                if '|' in err:
                    error_msg = err.split('|')[0].strip()
                else:
                    error_msg = err
        if '(' in pair_key:
            base_pair = pair_key.split(' (')[0]
            interface = pair_key.split('(')[1].rstrip(')')
        else:
            base_pair = pair_key
            interface = pair_result.get('interface', 'default')
        return {
            'base_pair': base_pair,
            'interface': interface,
            'server_cmd': pair_result.get('server_cmd', 'N/A'),
            'client_cmd': pair_result.get('client_cmd', 'N/A'),
            'server_node': pair_result.get('server_node', 'unknown'),
            'client_node': pair_result.get('client_node', 'unknown'),
            'error_msg': error_msg,
            'server_output': pair_result.get('server_output', ''),
            'client_output': pair_result.get('client_output', ''),
            'status': pair_result.get('status'),
        }

    @staticmethod
    def _rdma_pair_error_plaintext(fields, max_log_chars=4096):
        """Build plain-text error column for CSV (mirrors HTML failure detail content without markup)."""
        if fields.get('status') != 'FAIL':
            return ''
        parts = [f"Error: {fields['error_msg']}"]
        so = '' if fields.get('server_output') is None else str(fields.get('server_output'))
        co = '' if fields.get('client_output') is None else str(fields.get('client_output'))
        if so.strip() and 'EMPTY_LOG' not in so:
            parts.append(f"Server Log:\n{so.strip()[:max_log_chars]}")
        elif 'EMPTY_LOG' in so:
            parts.append('Server Log: EMPTY_LOG')
        if co.strip() and 'EMPTY_LOG' not in co:
            parts.append(f"Client Log:\n{co.strip()[:max_log_chars]}")
        elif 'EMPTY_LOG' in co:
            parts.append('Client Log: EMPTY_LOG')
        return '\n'.join(parts)

    def _write_rdma_pairs_csv(self, html_path: Path):
        """
        Write **failed** RDMA ``pair_results`` rows to a UTF-8 CSV next to the HTML report.

        If there are no failures, no file is written (returns None).

        Columns match the HTML failure table: node pair, interface, ssh-wrapped commands, error text.
        """
        rc = self.results.get('rdma_connectivity') or {}
        if rc.get('skipped') or not rc.get('pair_results'):
            return None
        pair_results = rc['pair_results']
        failed_rows = []
        for pair_key in sorted(pair_results.keys()):
            pr = pair_results[pair_key]
            fields = self._rdma_pair_row_fields(pair_key, pr)
            if fields is None or fields.get('status') != 'FAIL':
                continue
            failed_rows.append(
                [
                    fields['base_pair'],
                    fields['interface'],
                    f'ssh {fields["server_node"]} "{fields["server_cmd"]}"',
                    f'ssh {fields["client_node"]} "{fields["client_cmd"]}"',
                    self._rdma_pair_error_plaintext(fields),
                ]
            )
        if not failed_rows:
            return None
        out_path = html_path.parent / f'{html_path.stem}_rdma_pairs.csv'
        headers = [
            'Failed Node Pair',
            'Interface',
            'Server Command',
            'Client Command',
            'Error Details',
        ]
        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(failed_rows)
        return str(out_path)

    def _generate_rdma_topology_html(self, connectivity_results):
        """
        Partition groups, hosts per group, inter-group mode, and multi-wave schedule for full_mesh runs.
        """
        partition = connectivity_results.get('partition_groups') or {}
        if not partition:
            return ""

        inter_groups = connectivity_results.get('inter_groups') or {}
        mode = connectivity_results.get('inter_group_mode') or ''
        waves = connectivity_results.get('inter_group_waves') or []

        def _group_block(title, groups_map):
            parts = [f"<h4>{html.escape(title)}</h4>", '<dl style="margin:0 0 12px 0;">']
            for gid in sorted(groups_map.keys(), key=lambda x: (str(type(x)), str(x))):
                hosts = groups_map[gid]
                if not isinstance(hosts, (list, tuple)):
                    hosts = [hosts]
                host_list = ', '.join(html.escape(str(h)) for h in hosts)
                parts.append(
                    f"<dt style=\"margin-top:8px;font-weight:600;\"><code>{html.escape(str(gid))}</code></dt>"
                    f"<dd style=\"margin:4px 0 0 1em;\">{host_list}</dd>"
                )
            parts.append('</dl>')
            return '\n'.join(parts)

        blocks = [
            '<div class="rdma-topology" style="margin:12px 0;padding:12px;background:#f8f9fa;border:1px solid #dee2e6;border-radius:4px;">',
            '<h3>Topology (partition groups)</h3>',
            '<p style="margin-top:0;">Reachable nodes were partitioned for intra-group (Round 1) and inter-group (Round 2) testing.</p>',
            _group_block('Groups and hosts (initial partition)', partition),
        ]

        if inter_groups and inter_groups != partition:
            blocks.append(_group_block('Groups and hosts (inter-group phase, after prune)', inter_groups))

        mode_label = {
            'single_shot': 'single shot (one coordination round for all ordered group-pairs)',
            'multi_wave': 'multi-wave (ordered group-pairs split across waves)',
            'none': 'no inter-group phase (single group or empty)',
        }.get(mode, html.escape(str(mode)))

        blocks.append(f'<p><strong>Inter-group mode:</strong> {mode_label}</p>')

        ng = len(inter_groups) if inter_groups else len(partition)
        chunk = connectivity_results.get('inter_group_wave_chunk')
        if chunk is None and ng >= 2:
            chunk = max(1, ng - 1)
        elif chunk is None:
            chunk = 1
        if ng >= 2 and mode == 'multi_wave':
            n_ordered = ng * (ng - 1)
            n_waves_approx = (n_ordered + chunk - 1) // chunk
            blocks.append(
                '<p style="font-size:0.95em;color:#333;">'
                '<em>Why this many waves?</em> With <strong>G</strong> partition groups, inter-group '
                'testing schedules <strong>G×(G−1)</strong> <em>ordered</em> directed group-pairs '
                '(every Gi→Gj with i≠j), not one wave per source group where one group is server for all others. '
                'Multi-wave splits that ordered list into chunks of up to '
                f'<code>inter_full_mesh_group_pairs_per_wave</code> (resolved chunk size <strong>{chunk}</strong>; '
                'default <strong>max(1, G−1)</strong> when unset or <code>auto</code>), so the wave count is '
                f'<strong>ceil(G×(G−1) / {chunk})</strong>. With G={ng}, that is {n_ordered} ordered pairs '
                f'→ <strong>{n_waves_approx}</strong> wave(s).'
                '</p>'
            )

        if waves:
            blocks.append('<h4>Inter-group waves (ordered group-pair keys)</h4>')
            blocks.append('<ul style="margin-top:4px;">')
            total_w = len(waves)
            for w in waves:
                wi = w.get('wave', '?')
                n_gp = w.get('num_group_pairs', 0)
                keys = w.get('group_pair_keys') or []
                preview = ', '.join(html.escape(str(k)) for k in keys[:8])
                if len(keys) > 8:
                    preview += f' … (+{len(keys) - 8} more)'
                blocks.append(
                    f'<li style="margin-bottom:10px;"><strong>Wave {wi}/{total_w}</strong> — '
                    f'{n_gp} ordered group-pair(s)'
                    f'<br><span style="font-size:0.9em;color:#444;">{preview}</span></li>'
                )
            blocks.append('</ul>')

        blocks.append('</div>')
        return '\n'.join(blocks)

    def _generate_pruned_nodes_after_intra_html(self, records):
        """HTML block listing nodes removed after Round 1 before inter-group tests."""
        if not records:
            return ""
        rows = []
        for r in records:
            rows.append(
                f"<tr><td><code>{html.escape(str(r.get('node', '')))}</code></td>"
                f"<td>{html.escape(str(r.get('group_id', '')))}</td>"
                f"<td>{html.escape(str(r.get('reason', '')))}</td></tr>"
            )
        return f"""
        <div class="pruned-nodes" style="margin:15px 0;padding:12px;background:#fff3cd;border:1px solid #ffc107;border-radius:4px;">
            <h3>Nodes excluded before Round 2 (inter-group)</h3>
            <p style="margin-top:0;">These nodes met the configured <strong>intra-group peer failure fraction</strong> threshold (see <code>prune_failure_threshold</code>): enough distinct peers in the same partition group had at least one failing intra test versus that node. They were omitted from inter-group tests.</p>
            <table class="summary-table">
                <thead><tr><th>Node</th><th>Group</th><th>Reason</th></tr></thead>
                <tbody>{''.join(rows)}</tbody>
            </table>
        </div>
        """

    def _rdma_failure_detail_table_rows(self, pair_results, round_tag, max_detail_rows, inter_wave=None):
        """
        Build <tr>…</tr> fragments for failed pairs. ``round_tag`` None = all failures.
        ``inter_wave`` filters inter-group rows to one wave (legacy rows without ``inter_wave`` count as wave 1).
        Returns (html_fragment, rows_emitted).
        """
        row_fragments = []
        if not pair_results:
            return '', 0

        for pair_key, pair_result in pair_results.items():
            if not isinstance(pair_result, dict) or pair_result.get('status') != 'FAIL':
                continue
            if round_tag is not None and pair_result.get('round') != round_tag:
                continue
            if inter_wave is not None:
                if pair_result.get('round') != 'inter_group':
                    continue
                pw = pair_result.get('inter_wave') or 1
                if pw != inter_wave:
                    continue
            if max_detail_rows > 0 and len(row_fragments) >= max_detail_rows:
                break

            fields = self._rdma_pair_row_fields(pair_key, pair_result)
            if fields is None:
                continue
            base_pair = fields['base_pair']
            interface = fields['interface']
            server_cmd = fields['server_cmd']
            client_cmd = fields['client_cmd']
            server_node = fields['server_node']
            client_node = fields['client_node']
            error_msg = fields['error_msg']

            error_details_html = f"<strong>Error:</strong> {html.escape(str(error_msg))}<br>"

            server_output = fields.get('server_output', '')
            if server_output and server_output.strip() and 'EMPTY_LOG' not in server_output:
                so = html.escape(server_output.strip()[:4096])
                error_details_html += f"<br><strong>Server Log:</strong><br><pre style='font-size:0.8em;max-height:100px;overflow-y:auto;background:#f5f5f5;padding:5px;'>{so}</pre>"
            elif 'EMPTY_LOG' in str(server_output):
                error_details_html += "<br><strong>Server Log:</strong> <span style='color:#888;'>EMPTY_LOG</span>"

            client_output = fields.get('client_output', '')
            if client_output and client_output.strip() and 'EMPTY_LOG' not in client_output:
                co = html.escape(client_output.strip()[:4096])
                error_details_html += f"<br><strong>Client Log:</strong><br><pre style='font-size:0.8em;max-height:100px;overflow-y:auto;background:#f5f5f5;padding:5px;'>{co}</pre>"
            elif 'EMPTY_LOG' in str(client_output):
                error_details_html += "<br><strong>Client Log:</strong> <span style='color:#888;'>EMPTY_LOG</span>"

            row_fragments.append(
                f"""
                        <tr>
                            <td>{html.escape(base_pair)}</td>
                            <td>{html.escape(interface)}</td>
                            <td><code>ssh {html.escape(str(server_node))} "{html.escape(str(server_cmd))}"</code></td>
                            <td><code>ssh {html.escape(str(client_node))} "{html.escape(str(client_cmd))}"</code></td>
                            <td style="max-width:400px;">{error_details_html}</td>
                        </tr>
                    """
            )

        return ''.join(row_fragments), len(row_fragments)

    def _generate_connectivity_html(self, connectivity_results):
        """Generate RDMA connectivity section: topology, pruned nodes, and failure analysis."""
        if not connectivity_results:
            return ""

        if _result_disposition(connectivity_results) == 'blocked':
            return f"""
        <section>
            <h2>RDMA connectivity</h2>
            <p class="error-summary">{html.escape(str(connectivity_results.get('message', 'RDMA connectivity blocked by mandatory admission')))}</p>
        </section>
        """

        if _result_disposition(connectivity_results) == 'skipped':
            ex_if = connectivity_results.get('excluded_nodes_interface_check') or []
            ex_gid = connectivity_results.get('excluded_nodes_gid') or []
            if ex_if or ex_gid:
                msg = html.escape(str(connectivity_results.get('message', 'RDMA connectivity test skipped')))
                iface_items = ''.join(f'<li><code>{html.escape(str(n))}</code></li>' for n in ex_if)
                gid_items = ''.join(f'<li><code>{html.escape(str(n))}</code></li>' for n in ex_gid)
                iface_block = (
                    f"""<div style="margin:12px 0;padding:12px;background:#e7f3ff;border:1px solid #b8daff;border-radius:4px;">
            <h3>Excluded (interface presence)</h3><ul style="margin:0;">{iface_items}</ul></div>"""
                    if ex_if
                    else ""
                )
                gid_block = (
                    f"""<div style="margin:12px 0;padding:12px;background:#fff8e7;border:1px solid #f0d28c;border-radius:4px;">
            <h3>Excluded (GID consistency)</h3><ul style="margin:0;">{gid_items}</ul></div>"""
                    if ex_gid
                    else ""
                )
                return f"""
        <section>
            <h2>RDMA connectivity</h2>
            <p class="error-summary">{msg}</p>
            {iface_block}
            {gid_block}
        </section>
        """
            return ""

        failed_pairs = connectivity_results.get('failed_pairs', 0)
        pruned = connectivity_results.get('pruned_nodes_after_intra') or []
        pair_results = connectivity_results.get('pair_results') or {}
        partition_groups = connectivity_results.get('partition_groups') or {}

        topology_html = self._generate_rdma_topology_html(connectivity_results) if partition_groups else ""

        excluded_iface = connectivity_results.get('excluded_nodes_interface_check') or []
        excluded_iface_html = ''
        if excluded_iface:
            items = ''.join(f'<li><code>{html.escape(str(n))}</code></li>' for n in excluded_iface)
            excluded_iface_html = f"""
        <div class="excluded-interface-nodes" style="margin:12px 0;padding:12px;background:#e7f3ff;border:1px solid #b8daff;border-radius:4px;">
            <h3>Nodes excluded before RDMA mesh (interface presence)</h3>
            <p style="margin-top:0;">These nodes failed the <strong>interface presence</strong> check (missing, down, or inactive expected RDMA interfaces) and were not included in RDMA connectivity testing.</p>
            <ul style="margin:0;">{items}</ul>
        </div>
        """

        excluded_gid = connectivity_results.get('excluded_nodes_gid') or []
        excluded_gid_html = ''
        if excluded_gid:
            gitems = ''.join(f'<li><code>{html.escape(str(n))}</code></li>' for n in excluded_gid)
            excluded_gid_html = f"""
        <div class="excluded-gid-nodes" style="margin:12px 0;padding:12px;background:#fff8e7;border:1px solid #f0d28c;border-radius:4px;">
            <h3>Nodes excluded before RDMA mesh (GID consistency)</h3>
            <p style="margin-top:0;">These nodes failed <strong>GID consistency</strong> for the configured index and were not included in RDMA connectivity testing.</p>
            <ul style="margin:0;">{gitems}</ul>
        </div>
        """

        excluded_panels_html = excluded_iface_html + excluded_gid_html

        if failed_pairs == 0 and not pruned and not topology_html and not excluded_panels_html:
            return ""

        cfg = self.config_dict or {}
        try:
            max_detail_rows = int(cfg.get('rdma_report_max_detail_rows', 5000))
        except (TypeError, ValueError):
            max_detail_rows = 5000

        pruned_html = self._generate_pruned_nodes_after_intra_html(pruned)

        if failed_pairs == 0:
            return f"""
        <section>
            <h2>RDMA connectivity</h2>
            {excluded_panels_html}
            {topology_html}
            {pruned_html}
        </section>
        """

        use_rounds = any(
            isinstance(p, dict) and p.get('round') in ('intra_group', 'inter_group') for p in pair_results.values()
        )

        table_header = """
                    <table>
                <thead>
                    <tr>
                        <th>Failed Node Pair</th>
                        <th>Interface</th>
                        <th>Server Command</th>
                        <th>Client Command</th>
                        <th>Error Details</th>
                    </tr>
                </thead>
                <tbody>
        """

        blocks = []

        def append_round_block(title, rtag, inter_wave_idx=None):
            if rtag == 'inter_group' and inter_wave_idx is not None:
                n_fail = sum(
                    1
                    for p in pair_results.values()
                    if isinstance(p, dict)
                    and p.get('status') == 'FAIL'
                    and p.get('round') == 'inter_group'
                    and (p.get('inter_wave') or 1) == inter_wave_idx
                )
            else:
                n_fail = sum(
                    1
                    for p in pair_results.values()
                    if isinstance(p, dict) and p.get('status') == 'FAIL' and p.get('round') == rtag
                )
            if n_fail == 0:
                return
            log_preview = n_fail if max_detail_rows <= 0 else min(n_fail, max_detail_rows)
            iw = inter_wave_idx if rtag == 'inter_group' else None
            detail_body, n_shown = self._rdma_failure_detail_table_rows(
                pair_results, rtag, max_detail_rows, inter_wave=iw
            )
            omitted = n_fail - n_shown if max_detail_rows > 0 and n_fail > n_shown else 0
            omit_note = (
                f"<p><em>{omitted:,} additional failures in this round omitted (rdma_report_max_detail_rows).</em></p>"
                if omitted
                else ""
            )
            safe_title = html.escape(title)
            blocks.append(
                f"""
            <details style="margin-bottom:18px;">
                <summary><strong>{safe_title}</strong> ({n_fail} failed tests)</summary>
                <div class="content" style="margin-top:10px;">
                    <p><em>Detailed rows (up to {log_preview} shown):</em></p>
                    {omit_note}
                    {table_header}
                    {detail_body}
                </tbody>
            </table>
                </div>
            </details>
                    """
            )

        if use_rounds:
            append_round_block('Round 1 — Intra-group failures', 'intra_group')

            inter_mode = connectivity_results.get('inter_group_mode') or ''
            inter_waves = connectivity_results.get('inter_group_waves') or []
            split_inter = inter_mode == 'multi_wave' and len(inter_waves) > 1

            if split_inter:
                total_w = len(inter_waves)
                for wmeta in inter_waves:
                    widx = wmeta.get('wave', 1)
                    n_gp = wmeta.get('num_group_pairs', 0)
                    title = f'Inter-group wave {widx}/{total_w} ({n_gp} ordered group-pairs in this wave)'
                    append_round_block(title, 'inter_group', inter_wave_idx=widx)
            else:
                append_round_block('Round 2 — Inter-group failures', 'inter_group', inter_wave_idx=None)

            rounds_body = '\n'.join(blocks) if blocks else '<p><em>No per-round failure breakdown available.</em></p>'
        else:
            log_preview = failed_pairs if max_detail_rows <= 0 else min(failed_pairs, max_detail_rows)
            detail_body, n_shown = self._rdma_failure_detail_table_rows(pair_results, None, max_detail_rows)
            omitted = failed_pairs - n_shown if max_detail_rows > 0 and failed_pairs > n_shown else 0
            omit_note = (
                f"<p><em>{omitted:,} additional failures omitted (rdma_report_max_detail_rows).</em></p>"
                if omitted
                else ""
            )
            rounds_body = f"""
            <details style="margin-bottom:18px;">
                <summary><strong>All failed connection tests</strong> ({failed_pairs} failed tests)</summary>
                <div class="content" style="margin-top:10px;">
                    <p><em>Detailed rows (up to {log_preview} shown):</em></p>
                    {omit_note}
                    {table_header}
                    {detail_body}
                </tbody>
            </table>
                </div>
            </details>
            """

        return f"""
        <section>
            <h2>RDMA connectivity</h2>
            {excluded_panels_html}
            {topology_html}
            <h3>Connection failures</h3>
            <p class="error-summary">Found {failed_pairs} failed connection(s) out of {connectivity_results.get('total_pairs', 0)} total pairs tested.</p>
            {pruned_html}
            {rounds_body}
        </section>
        """

    def _generate_ssh_connectivity_html(self, ssh_results):
        """Generate SSH connection failures section - only show failed pairs."""
        if not ssh_results:
            return ""

        if _result_disposition(ssh_results) in ('skipped', 'blocked'):
            return ""  # Skip section entirely if test was skipped

        # Check if there are any failures
        failed_pairs = ssh_results.get('failed_pairs', 0)
        if failed_pairs == 0:
            return ""  # No failures, no section needed

        html = f"""
        <section>
            <h2>SSH Connection Failures</h2>
            <p class="error-summary">Found {failed_pairs} failed SSH connection(s) out of {ssh_results.get('total_pairs', 0)} total pairs tested:</p>
            <table>
                <thead>
                    <tr>
                        <th>Source Node</th>
                        <th>Target Node</th>
                        <th>Error Details</th>
                    </tr>
                </thead>
                <tbody>
        """

        # Only show failed pairs
        if ssh_results.get('pair_results'):
            # Sort failed pairs for consistent display
            failed_pairs_list = []
            for pair_key, status in ssh_results['pair_results'].items():
                if status.startswith('FAILED'):
                    # Parse pair key (format: "source → target")
                    if ' → ' in pair_key:
                        source_node, target_node = pair_key.split(' → ', 1)
                        error_msg = (
                            status.replace('FAILED - ', '') if 'FAILED - ' in status else 'SSH connection failed'
                        )
                        failed_pairs_list.append((source_node.strip(), target_node.strip(), error_msg))

            # Sort by source node, then target node
            failed_pairs_list.sort(key=lambda x: (x[0], x[1]))

            # Generate table rows
            for source_node, target_node, error_msg in failed_pairs_list:
                html += f"""
                    <tr>
                        <td>{source_node}</td>
                        <td>{target_node}</td>
                        <td class="error-details">{error_msg}</td>
                    </tr>
                """

        html += """
                </tbody>
            </table>
        </section>
        """

        return html

    def _generate_rocm_versions_html(self, rocm_results):
        """Generate ROCm version inconsistencies section - only show failed nodes."""
        if not rocm_results or rocm_results.get('skipped') or rocm_results.get('status') == 'SKIPPED':
            return ""

        # Filter to only failed nodes
        failed_nodes = {node: result for node, result in rocm_results.items() if result['status'] == 'FAIL'}

        if not failed_nodes:
            return ""  # No failures, no section needed

        html = """
        <section>
            <h2>ROCm Version Inconsistencies</h2>
            <p class="error-summary">The following nodes have ROCm version mismatches:</p>
            <table>
                <thead>
                    <tr>
                        <th>Node</th>
                        <th>Detected Version</th>
                        <th>Expected Version</th>
                        <th>Issue</th>
                    </tr>
                </thead>
                <tbody>
        """

        for node, result in failed_nodes.items():
            errors = ', '.join(result.get('errors', [])) if result.get('errors') else 'Version mismatch'

            html += f"""
                <tr>
                    <td>{node}</td>
                    <td>{result.get('detected_version', 'Unknown')}</td>
                    <td>{result.get('expected_version', 'Unknown')}</td>
                    <td>{errors}</td>
                </tr>
            """

        html += """
                </tbody>
            </table>
        </section>
        """
        return html

    def _generate_interface_names_html(self, interface_results):
        """Generate RDMA interface inconsistencies section - only show failed nodes."""
        if not interface_results or interface_results.get('skipped') or interface_results.get('status') == 'SKIPPED':
            return ""

        # Filter to only failed nodes
        failed_nodes = {node: result for node, result in interface_results.items() if result['status'] == 'FAIL'}

        if not failed_nodes:
            return ""  # No failures, no section needed

        html = """
        <section>
            <h2>RDMA Interface Inconsistencies</h2>
            <p class="error-summary">The following nodes have RDMA interface issues:</p>
            <table>
                <thead>
                    <tr>
                        <th>Node</th>
                        <th>Missing</th>
                        <th>Inactive</th>
                        <th>Down</th>
                        <th>Issues</th>
                    </tr>
                </thead>
                <tbody>
        """

        for node, result in failed_nodes.items():
            missing_interfaces = ', '.join(result.get('missing_interfaces', [])) or 'None'
            inactive_interfaces = ', '.join(result.get('inactive_interfaces', [])) or 'None'
            down_interfaces = ', '.join(result.get('down_interfaces', [])) or 'None'
            errors = ', '.join(result.get('errors', [])) if result.get('errors') else 'Interface issues detected'

            html += f"""
                <tr>
                    <td>{node}</td>
                    <td>{missing_interfaces}</td>
                    <td>{inactive_interfaces}</td>
                    <td>{down_interfaces}</td>
                    <td>{errors}</td>
                </tr>
            """

        html += """
                </tbody>
            </table>
        </section>
        """
        return html

    def _generate_configuration_html(self, config_dict):
        """Generate configuration section."""
        html = """
        <section>
            <h2>Test Configuration</h2>
            <div class="config-section">
                <pre>
        """

        # Filter out comment fields for cleaner display
        clean_config = {k: v for k, v in config_dict.items() if not k.startswith('_comment')}
        html += json.dumps(clean_config, indent=2)

        html += """
                </pre>
            </div>
        </section>
        """
        return html

    def _generate_recommendations_html(self, recommendations):
        """Generate recommendations section."""
        if not recommendations:
            return ""

        html = """
        <section>
            <div class="recommendations">
                <h3>Recommendations</h3>
                <ul>
        """

        for recommendation in recommendations:
            html += f"<li>{recommendation}</li>"

        html += """
                </ul>
            </div>
        </section>
        """
        return html
