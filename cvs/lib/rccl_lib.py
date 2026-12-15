'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

# Standard libraries
import hashlib
import json
import os
import posixpath
import re
import shlex
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import quote

# Third party libraries
import pandas as pd
from pydantic import ValidationError

from cvs.core.orchestrators.base import mpi_rsh_args
from cvs.core.scheduler import Scheduler, detect_scheduler, is_managed_compute, scheduler_hosts
from cvs.lib import globals
from cvs.lib.gpu_env import UNSET_GPU_VISIBILITY
from cvs.schema.rccl import RcclTests, RcclTestsAggregated, RcclTestsMultinodeRaw
from cvs.lib.utils_lib import *
from cvs.lib.verify_lib import *

log = globals.log

TOPOLOGY_FIELDS = ('nodes', 'ranks', 'ranksPerNode', 'gpusPerRank')


def compare_topology(expected, observed):
    """Return requested-vs-reported mismatches without modifying either mapping."""
    return [
        f'{field}: requested {expected[field]}, reported {observed.get(field, "<missing>")}'
        for field in TOPOLOGY_FIELDS
        if field in expected and (field not in observed or expected[field] != observed[field])
    ]


def _result_model(row):
    """Allow rccl-tests output that omits the multinode topology block."""
    return RcclTestsMultinodeRaw if all(field in row for field in TOPOLOGY_FIELDS) else RcclTests


rccl_err_dict = {
    'orte': 'ORTE does not know how to route|ORTE was unable to reliably start',
    'nccl': 'NCCL ERROR|Test failure',
    'fs_err': 'No such file or directory',
}

DEFAULT_END_MSG_SIZE = '8g'


class RcclVerifier:
    """Pass/fail checks on one RCCL result set. Log scan is separate (stdout).

    expected is None when nothing is configured and {} when the collective has no published threshold.
    reference_paths lists the searched config paths for missing-reference messages.
    """

    DEFAULT_BUS_BW_TOLERANCE = 1.0
    DEFAULT_VERIFY_BUS_BW = 'True'

    def __init__(self, test_name, results, expected=None, cvs_params=None, resolver_failed=False, reference_paths=None):
        self.test_name = test_name
        self.results = results
        self.expected = expected
        self.cvs_params = cvs_params or {}
        self.resolver_failed = resolver_failed
        self.reference_paths = tuple(reference_paths) if reference_paths else (f'rccl.results.{test_name}',)
        self.verdicts = []

    def _reference_label(self):
        return ' or '.join(self.reference_paths)

    def _record(self, check, row, passed, message, actual=None, threshold=None, unit=None):
        """Keep each comparison while preserving fail_test side effects."""
        self.verdicts.append(
            {
                'check': check,
                'size': None if row is None else row.get('size'),
                'dtype': None if row is None else row.get('type'),
                'actual': actual,
                'threshold': threshold,
                'unit': unit,
                'status': 'pass' if passed else 'fail',
                'message': '' if passed else message,
            }
        )
        if not passed:
            fail_test(message)

    @staticmethod
    def scan_logs(output):
        """Scan RCCL stdout for ORTE/NCCL/FS errors and require an avg-bus-bw marker.

        Benign NCCL_DEBUG=INFO lines and the libibverbs warning for the unused libvmw_pvrdma
        provider are skipped; output is not modified.
        """
        error_list = []
        warn_list = []
        ignored_pvrdma = 0
        ignored_info = 0
        for line in output.split("\n"):
            if is_unselected_pvrdma_warning(line):
                ignored_pvrdma += 1
                continue
            if is_nccl_debug_info_line(line):
                ignored_info += 1
                continue
            for err_key in rccl_err_dict.keys():
                if re.search(f'{rccl_err_dict[err_key]}', line):
                    error_list.append(line)
                    fail_test(f'ERROR - {line}')
            if re.search('NCCL WARN', line):
                warn_list.append(line)
        if ignored_pvrdma:
            log.info('Ignored %d libibverbs libvmw_pvrdma provider warning line(s) in RCCL output', ignored_pvrdma)
        if ignored_info:
            log.info('Skipped %d NCCL INFO debug line(s) in RCCL output error scan', ignored_info)
        if len(warn_list) > 0:
            log.warning('Following warnings were observed in the RCCL test')
            log.warning('#============#')
            log.warning('%s', warn_list)
            log.warning('#============#')
        if not re.search(r'#\sAvg bus bandwidth', output):
            fail_test('RCCL test did not complete successfully, no bandwidth numbers printed - pls check')

    def bus_bw_tolerance(self):
        """Fraction of reference bus BW required by cvs_params.bus_bw_tolerance (default 1.0, no slack)."""
        value = self.cvs_params.get('bus_bw_tolerance', self.DEFAULT_BUS_BW_TOLERANCE)
        try:
            tolerance = float(value)
        except (TypeError, ValueError):
            tolerance = None
        # NaN fails both comparisons, so it must also be rejected here.
        if tolerance is None or not 0 < tolerance <= 1:
            self._record(
                'bus_bw',
                None,
                False,
                f'Invalid rccl.cvs_params.bus_bw_tolerance {value!r}; expected a fraction in (0, 1], e.g. "1.0"',
            )
            return None
        if tolerance < 1:
            log.warning(
                'rccl.cvs_params.bus_bw_tolerance %s accepts bus BW up to %.1f%% below the reference; '
                'the published acceptance bar is a minimum',
                value,
                (1 - tolerance) * 100,
            )
        return tolerance

    def check_bus_bw(self):
        tolerance = self.bus_bw_tolerance()
        if tolerance is None:
            return
        test_name = self.test_name
        expected = self.expected
        log.info(f'exp_res_dict = {expected}')
        log.info("%s", test_name)
        in_place = 0 if re.search('alltoall|all_to_all', test_name, re.I) else 1
        place_label = 'out-of-place' if in_place == 0 else 'in-place'
        for msg_size, reference in expected.items():
            expected_bw = float(reference['bus_bw'])
            threshold = expected_bw * tolerance
            rows = [
                act_dict
                for act_dict in self.results
                if act_dict['inPlace'] == in_place and str(act_dict['size']) == str(msg_size)
            ]
            if not rows:
                self._record(
                    'bus_bw',
                    {'size': msg_size},
                    False,
                    f'No {place_label} result for {test_name} at configured msg size {msg_size}; '
                    'check that start_msg_size/end_msg_size cover every size in rccl.results',
                    threshold=threshold,
                    unit='GB/s',
                )
                continue
            for act_dict in rows:
                scope = self._series_label(act_dict.get('type'), None)
                actual_bw = float(act_dict['busBw'])
                log.info(f"Comparing: actual={actual_bw}, expected={expected_bw}, threshold={threshold:.2f}")
                self._record(
                    'bus_bw',
                    act_dict,
                    actual_bw >= threshold,
                    f"The actual {place_label} bus BW {actual_bw} for msg size {act_dict['size']} is lower than expected bus BW {expected_bw} (threshold with {(1 - tolerance) * 100:g}% tolerance: {threshold:.2f}){scope}",
                    actual=actual_bw,
                    threshold=threshold,
                    unit='GB/s',
                )

    def check_bw_dip(self):
        self._check_dip('BW dip', 'busBw', 'BusBW', 'BW', 'bw_dip', 'GB/s')

    def check_lat_dip(self):
        self._check_dip('latency dip', 'time', 'latency', 'latency', 'lat_dip', 'us')

    def _dip_series(self):
        """Map (type, numCycle) to reference-size rows sorted by size; each key is one rccl-tests sweep."""
        ref_msg_sizes = set(str(size) for size in self.expected.keys())
        in_place = 0 if re.search('alltoall|all_to_all', self.test_name, re.I) else 1
        series = {}
        for row in self.results:
            if row['inPlace'] != in_place or str(row['size']) not in ref_msg_sizes:
                continue
            series.setdefault((row.get('type'), row.get('numCycle')), []).append(row)
        for rows in series.values():
            rows.sort(key=lambda row: int(row['size']))
        return series

    @staticmethod
    def _series_label(dtype, cycle):
        parts = []
        if dtype is not None:
            parts.append(f'type={dtype}')
        if cycle is not None:
            parts.append(f'cycle={cycle}')
        return f" [{', '.join(parts)}]" if parts else ''

    @staticmethod
    def split_series_label(name):
        """Invert _series_label on a series name: return (base name, data type or None)."""
        match = re.fullmatch(r'(?P<base>.+?) \[type=(?P<dtype>[^,\]]+)(?:, cycle=[^\]]+)?\]', str(name))
        if not match:
            return str(name), None
        return match.group('base'), match.group('dtype')

    def _check_dip(self, check_name, field, metric, value_name, record_key, unit):
        tolerance = 0.95
        if not self.expected:
            if self.resolver_failed:
                return
            label = 'BW' if record_key == 'bw_dip' else 'latency'
            self._record(
                record_key,
                None,
                False,
                f'No reference message sizes for {label} dip check of {self.test_name} in {self._reference_label()}',
            )
            return
        if not self.results:
            log.warning(f"No RCCL results available for {check_name} check, skipping validation for {self.test_name}")
            return
        ref_msg_sizes = set(str(size) for size in self.expected.keys())
        log.info(f"Validating {check_name} only for reference message sizes: {ref_msg_sizes}")
        for (dtype, cycle), rows in self._dip_series().items():
            scope = self._series_label(dtype, cycle)
            last_value = 0.0
            last_msg_size = None
            for row in rows:
                current = float(row[field])
                threshold = last_value * tolerance
                passed = not (last_value > 0 and current < threshold)
                if last_value > 0:
                    self._record(
                        record_key,
                        row,
                        passed,
                        f"The {metric} for msg size {row['size']} = {current} is less than the earlier msg size "
                        f"{last_msg_size} = {value_name} {last_value} (threshold with 5% tolerance: {threshold:.2f}){scope}",
                        actual=current,
                        threshold=threshold,
                        unit=unit,
                    )
                last_value = current
                last_msg_size = row['size']

    def check(self):
        if not self.results:
            self._record('results', None, False, f'RCCL test {self.test_name} produced no result rows')
            return
        if re.search('True', self.cvs_params.get('verify_bus_bw', self.DEFAULT_VERIFY_BUS_BW), re.I):
            if self.expected:
                self.check_bus_bw()
            elif self.expected is not None:
                log.warning(f'No published threshold for {self.test_name}; bus_bw not gated')
            elif not self.resolver_failed:
                self._record(
                    'bus_bw',
                    None,
                    False,
                    f'No bus bandwidth thresholds for {self.test_name} in {self._reference_label()}',
                )
        if re.search('True', self.cvs_params.get('verify_bw_dip', 'False'), re.I):
            self.check_bw_dip()
        if re.search('True', self.cvs_params.get('verify_lat_dip', 'False'), re.I):
            self.check_lat_dip()

    @staticmethod
    def is_severe_wrong_corruption_error(err: ValidationError) -> bool:
        """Detect rccl-tests '#wrong' corruption from a pydantic ValidationError."""
        try:
            for item in err.errors():
                msg = item.get('msg', '') or ''
                if 'SEVERE DATA CORRUPTION' in msg or "'#wrong'" in msg or 'wrong=' in msg:
                    return True
        except Exception:
            pass
        s = str(err)
        return 'SEVERE DATA CORRUPTION' in s or "'#wrong'" in s


def _graph_metrics(row):
    """Return (busBw, algBw, time) as floats, or None when any is missing or not numeric."""
    try:
        return float(row['busBw']), float(row['algBw']), float(row['time'])
    except (KeyError, TypeError, ValueError):
        return None


def _mean_graph_point(points):
    """Average one (series, type, size) across rccl-tests cycles, as aggregate_results does."""
    count = len(points)
    return {
        'bus_bw': sum(point[0] for point in points) / count,
        'alg_bw': sum(point[1] for point in points) / count,
        'time': sum(point[2] for point in points) / count,
    }


def convert_to_graph_dict(result_dict):
    """Map each series to {size: mean bus_bw/alg_bw/time} over the rows RcclVerifier checks.

    Rows are grouped by data type and message size; cycles are averaged and sizes ascend.
    A series holding one data type keeps its name so existing reference JSONs still match;
    several data types become one series per type, labelled like the dip-check messages.
    """
    graph_dict = {}
    for series_name, rows in result_dict.items():
        by_dtype = {}
        dropped = 0
        for row in rows or []:
            # RcclVerifier checks out-of-place rows for alltoall and in-place rows otherwise; chart the same rows.
            collective = str(row.get('name') or series_name)
            in_place = 0 if re.search('alltoall|all_to_all', collective, re.I) else 1
            if row.get('inPlace') != in_place:
                continue
            point = _graph_metrics(row)
            if point is None:
                dropped += 1
                continue
            by_dtype.setdefault(row.get('type'), {}).setdefault(row['size'], []).append(point)
        if dropped:
            log.warning(
                'Dropped %d RCCL rows with missing or non-numeric busBw/algBw/time from graph series %s',
                dropped,
                series_name,
            )
        if not by_dtype:
            if rows:
                log.warning('No usable verified-placement RCCL rows for %s; its graph series is empty', series_name)
            graph_dict[series_name] = {}
            continue
        for dtype, sizes in by_dtype.items():
            name = series_name if len(by_dtype) == 1 else f'{series_name}{RcclVerifier._series_label(dtype, None)}'
            graph_dict[name] = {size: _mean_graph_point(sizes[size]) for size in sorted(sizes, key=int)}
    log.info("%s", graph_dict)
    return graph_dict


DEFAULT_COLLECTIVES = [
    'all_reduce_perf',
    'all_gather_perf',
    'scatter_perf',
    'gather_perf',
    'reduce_perf',
    'reduce_scatter_perf',
    'sendrecv_perf',
    'alltoall_perf',
    'alltoallv_perf',
    'broadcast_perf',
]


NIC_TYPES = ('ainic', 'thor', 'connectx')
SCALE_OUT = 'scale_out'
SCALE_UP = 'scale_up'


def _normalize_cvs_enum(value, choices, default, option_name):
    """Normalize a cvs_params enum, warning and using its default if unknown."""
    normalized_choices = {re.sub(r'[\s_-]', '', choice).lower(): choice for choice in choices}
    value_key = re.sub(r'[\s_-]', '', str(value or default)).lower()
    normalized = normalized_choices.get(value_key)
    if normalized is None:
        log.warning('Unrecognised %s %r; falling back to %s', option_name, value, default)
        return default
    return normalized


def fabric_type(fabric):
    """Normalize cvs_params.fabric; unknown values warn and fall back to scale_out."""
    return _normalize_cvs_enum(fabric, (SCALE_OUT, SCALE_UP), SCALE_OUT, 'fabric')


def configured_collectives(config):
    """Read the collective list, accepting the older top-level config key."""
    test_params_collective = config.get('rccl_test_params', {}).get('rccl_collective')
    if test_params_collective is not None:
        return test_params_collective
    return config.get('rccl_collective', DEFAULT_COLLECTIVES)


def firewall_disable_enabled(config_dict):
    """True only for boolean true or the string "True" (any case) in cvs_params.disable_firewall."""
    value = config_dict.get('cvs_params', {}).get('disable_firewall', False)
    return value is True or (isinstance(value, str) and value.lower() == 'true')


UFW_ACTIVE_RE = re.compile(r'\bactive\b', re.I)


def _ufw_active_nodes(orch):
    # systemctl is-active needs no root. "inactive" does not match: the word boundary fails inside it.
    out_dict = orch.all.exec('systemctl is-active ufw')
    return [node for node, output in out_dict.items() if UFW_ACTIVE_RE.search(output or '')]


def disable_firewall(orch, config_dict):
    """Stop ufw on every node when cvs_params.disable_firewall is "True"; otherwise leave it running.

    With the flag off, a node where ufw is active is logged as a warning. That check does not need
    sudo. Stopping ufw needs passwordless sudo on every node and is skipped with a warning when any
    node lacks it. Calls fail_test for each node where ufw is still running afterwards.
    """
    if not firewall_disable_enabled(config_dict):
        active_nodes = _ufw_active_nodes(orch)
        if active_nodes:
            log.warning(
                'ufw is active and CVS left it running on nodes %s; if MPI or NCCL cannot connect between nodes, '
                'set rccl.cvs_params.disable_firewall to "True" or allow the cluster subnet in ufw',
                active_nodes,
            )
        return
    sudo_status = get_passwordless_sudo_status(orch.all)
    no_sudo_nodes = [node for node in orch.hosts if not sudo_status.get(node, False)]
    if no_sudo_nodes:
        log.warning(
            "Skipping firewall disable check because passwordless sudo is unavailable on nodes: %s", no_sudo_nodes
        )
        return
    orch.all.exec('sudo service ufw stop')
    time.sleep(2)
    out_dict = orch.all.exec('sudo service ufw status')
    for node in out_dict.keys():
        if not re.search('inactive|dead|stopped|disabled|not be found|unrecognized service', out_dict[node], re.I):
            fail_test(f'Service ufw not disabled properly on node {node}')


_MPIRUN_HOSTFILE_PREFIX = 'rccl_hosts_file_'
LAUNCH_OUTPUT_TAIL_LINES = 20
LAUNCH_OUTPUT_TAIL_CHARS = 4000
# RDMA device or driver name prefixes (AMD Pensando AINIC) whose UD transport aborts every UCX rank.
UCX_UNSAFE_NIC_PREFIXES = ('ionic',)


def _result_payload(result):
    """Normalize detailed exec output to (stdout, exit_code). Missing codes are failures."""
    if isinstance(result, dict) and ('output' in result or 'exit_code' in result):
        output = result.get('output') or ''
        exit_code = result.get('exit_code')
        if exit_code is None:
            return output, -1
        return output, exit_code
    return result or '', -1


def normalize_mpi_extra_args(value):
    """Return mpi_params.mpi_extra_args as a list of non-blank strings."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(
            'mpi_params.mpi_extra_args must be a list of strings, '
            f'e.g. ["--mca btl_tcp_if_exclude lo"]; got {type(value).__name__}'
        )
    for index, arg in enumerate(value):
        if not isinstance(arg, str):
            raise ValueError(f'mpi_params.mpi_extra_args[{index}] must be a string; got {type(arg).__name__}')
    return [arg.strip() for arg in value if arg.strip()]


def render_mpi_extra_args(value):
    """Parse each extra-args entry into words and quote them for the launcher shell."""
    rendered = []
    for entry in normalize_mpi_extra_args(value):
        try:
            rendered.extend(shlex.quote(word) for word in shlex.split(entry))
        except ValueError as error:
            raise ValueError(f'mpi_params.mpi_extra_args contains invalid shell quoting: {error}') from error
    return rendered


def launch_output_tail(output, max_lines=LAUNCH_OUTPUT_TAIL_LINES, max_chars=LAUNCH_OUTPUT_TAIL_CHARS):
    """Return at most max_chars of the last output lines, plus '...' when truncated."""
    lines = [line.rstrip() for line in str(output or '').splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    tail = '\n'.join(lines[-max_lines:])
    if len(tail) > max_chars:
        tail = '...' + tail[-max_chars:]
    return tail


class OpenMPI:
    """Open MPI configuration consumed by rccl-tests during MPI_Init."""

    def __init__(self, mpi_params):
        self.mpi_params = mpi_params
        self.prefix = self._install_prefix(mpi_params.get('mpi_dir', '/usr/local'))
        self.oob_port = mpi_params.get('mpi_oob_port', 'eth0') or 'eth0'
        self.pml = 'ob1'
        self.ucx_env = {}
        self.prepared = False

    @staticmethod
    def _install_prefix(mpi_dir):
        path = os.path.normpath(str(mpi_dir or '/usr/local'))
        return os.path.dirname(path) if os.path.basename(path) == 'bin' else path

    def prepare(self, orch, launch_node, hosts=None):
        if self.prepared:
            return self
        self.pml, self.ucx_env = self._determine_pml_config(orch, launch_node, hosts)
        self.prepared = True
        return self

    def _ucx_available(self, orch, launch_node):
        check_ucx_cmd = f'{self.prefix}/bin/ompi_info | grep "pml: ucx" | wc -l'
        try:
            ucx_check_out = orch.exec_on_launch(check_ucx_cmd)
            ucx_available = int(ucx_check_out[launch_node].strip()) > 0
            log.info("UCX available in OpenMPI build" if ucx_available else "UCX not available in OpenMPI build")
            return ucx_available
        except Exception as e:
            log.warning(f"ompi_info check failed: {e}; falling back to ldd check")

        libmpi_path = f'{self.prefix}/lib/libmpi.so'
        check_ldd_cmd = f'ldd {libmpi_path} | grep ucx | wc -l'
        try:
            ldd_out = orch.exec_on_launch(check_ldd_cmd)
            ucx_available = int(ldd_out[launch_node].strip()) > 0
            log.info("UCX linked in libmpi.so" if ucx_available else "UCX not linked in libmpi.so")
            return ucx_available
        except Exception as e:
            log.warning(f"ldd check failed: {e}; assuming UCX is not available")
            return False

    def _ucx_unsafe_nics(self, orch, hosts):
        """Return {node: [rdma_dev, ...]} for RDMA devices that cannot run UCX's UD transport (AMD AINIC, ionic)."""
        try:
            drivers = linux_utils.get_rdma_device_driver_dict(orch, hosts=hosts)
        except Exception as exc:
            log.warning(f'RDMA device driver probe failed: {exc}; not checking NICs for UCX compatibility')
            return {}
        unsafe = {}
        for node, devices in drivers.items():
            names = sorted(
                dev
                for dev, driver in devices.items()
                if dev.lower().startswith(UCX_UNSAFE_NIC_PREFIXES) or driver.lower().startswith(UCX_UNSAFE_NIC_PREFIXES)
            )
            if names:
                unsafe[node] = names
        return unsafe

    def _determine_pml_config(self, orch, launch_node, hosts):
        """Choose PML from mpi_params.mpi_pml, falling back to ob1 if UCX is unusable."""
        mpi_pml = str(self.mpi_params.get('mpi_pml', 'auto')).lower()
        ucx_tls = self.mpi_params.get('ucx_tls', 'rc,self,sm,tcp') or 'rc,self,sm,tcp'

        if mpi_pml not in ('ucx', 'auto'):
            if mpi_pml == 'ob1':
                log.info('mpi_pml val in config is ob1')
            else:
                log.warning(f'mpi_pml val in config is {mpi_pml} (incorrect), falling back to pml ob1')
            log.info('PML: ob1  UCX params: ')
            return 'ob1', {}

        log.info(f'mpi_pml val in config is {mpi_pml}')
        if not self._ucx_available(orch, launch_node):
            log.warning('UCX not detected — falling back to pml ob1')
            log.info('PML: ob1  UCX params: ')
            return 'ob1', {}

        ucx_unsafe = self._ucx_unsafe_nics(orch, hosts)
        if ucx_unsafe:
            found = '; '.join(f'{node}: {", ".join(devs)}' for node, devs in ucx_unsafe.items())
            if mpi_pml == 'auto':
                log.warning(
                    f'UCX is in the OpenMPI build but these RDMA devices cannot use its UD transport ({found}); '
                    'using pml ob1. Set mpi_pml to ucx to force UCX.'
                )
                log.info('PML: ob1  UCX params: ')
                return 'ob1', {}
            log.warning(
                f'mpi_pml is ucx and these RDMA devices cannot use its UD transport ({found}); '
                'the ranks can abort with "ud_ep.c: Fatal: UD endpoint unhandled timeout". Set mpi_pml to ob1 or auto.'
            )

        log.info('UCX detected in libmpi.so — using pml ucx')
        net_dev_list = self.mpi_params.get('net_dev_list', '')
        if not net_dev_list:
            log.warning("'net_dev_list' missing or empty — auto-detecting from backend NICs...")
            try:
                net_dev_list = linux_utils.get_ucx_net_devices(orch)
            except ValueError as exc:
                log.error(f'UCX net device auto-detection failed: {exc}')
                log.warning('Falling back to pml ob1 due to auto-detection failure')
                log.info('PML: ob1  UCX params: ')
                return 'ob1', {}
        else:
            log.info(f'Using net_dev_list from mpi_params: {net_dev_list}')

        ucx_env = {
            'UCX_UNIFIED_MODE': 'y',
            'UCX_NET_DEVICES': net_dev_list,
            'UCX_TLS': ucx_tls,
        }
        log.info(f'PML: ucx  UCX params: {ucx_env}')
        return 'ucx', ucx_env

    def mpi_init_settings(self):
        """MCA and env consumed by MPI_Init. Launchers format this as --mca/-x or export."""
        return {
            'mca': {
                'btl': '^vader,openib',
                'btl_tcp_if_include': self.oob_port,
                'oob_tcp_if_include': self.oob_port,
                'pml': self.pml or 'ob1',
            },
            'env': dict(self.ucx_env),
        }


class MpiRun:
    """Launch rccl-tests through Open MPI's mpirun in the orchestrator environment."""

    def __init__(self, openmpi, orch, cluster_nodes, vpc_nodes, global_ranks, launch_node, extra_args=None):
        self.openmpi = openmpi
        self.orch = orch
        self.cluster_nodes = cluster_nodes
        self.vpc_nodes = vpc_nodes
        self.global_ranks = global_ranks
        self.launch_node = launch_node
        self.extra_args = extra_args
        self._rendered_extra_args = []
        self.hosts_file_path = ''
        self.hosts_file_cleanup_pending = False

    def topology(self):
        """Return the topology requested by -np and the uniform hostfile slots."""
        nodes = len(self.cluster_nodes)
        return {'nodes': nodes, 'ranks': self.global_ranks, 'ranksPerNode': self.global_ranks // nodes}

    def prepare(self):
        """Create the mpirun hostfile on the launch node once.

        mktemp creates the file exclusively with a random name and mode 0600, so
        another user on a shared launch node cannot pre-place or redirect it.
        """
        self._rendered_extra_args = render_mpi_extra_args(self.extra_args)
        if self.hosts_file_cleanup_pending:
            self.cleanup()
            if self.hosts_file_path:
                raise RuntimeError(f'Could not remove stale MPI hostfile on {self.launch_node}: {self.hosts_file_path}')
        if self.hosts_file_path:
            return self
        slots = self.topology()['ranksPerNode']
        host_file = ''.join(f'{node} slots={slots}\n' for node in self.vpc_nodes)
        cmd = (
            '(umask 077 && f=$(mktemp -p "${TMPDIR:-/tmp}" ' + _MPIRUN_HOSTFILE_PREFIX + 'XXXXXXXXXX)'
            f' && printf %s {shlex.quote(host_file)} > "$f" && printf %s "$f")'
        )
        result = self.orch.exec_on_launch(cmd, timeout=30, detailed=True)
        output, exit_code = _result_payload((result or {}).get(self.launch_node))
        path = output.strip()
        if (
            exit_code != 0
            or not posixpath.isabs(path)
            or not posixpath.basename(path).startswith(_MPIRUN_HOSTFILE_PREFIX)
        ):
            raise RuntimeError(f'Could not create MPI hostfile on {self.launch_node} (exit {exit_code}): {output}')
        self.hosts_file_path = path
        return self

    def cleanup(self):
        """Remove the hostfile created by prepare()."""
        if not self.hosts_file_path:
            return
        self.hosts_file_cleanup_pending = True
        try:
            result = self.orch.exec_on_launch(
                f'rm -f -- {shlex.quote(self.hosts_file_path)}', timeout=30, detailed=True
            )
            output, exit_code = _result_payload((result or {}).get(self.launch_node))
        except Exception as exc:
            log.warning('Could not remove MPI hostfile %s on %s: %r', self.hosts_file_path, self.launch_node, exc)
            return
        if exit_code != 0:
            log.warning(
                'Could not remove MPI hostfile %s on %s (exit %s): %s',
                self.hosts_file_path,
                self.launch_node,
                exit_code,
                output,
            )
            return
        self.hosts_file_path = ''
        self.hosts_file_cleanup_pending = False

    def command(self, binary_cmd, env_file=None, env_overrides=None):
        self.prepare()
        mpi_init = self.openmpi.mpi_init_settings()
        rank_cmds = []
        if env_file and str(env_file).lower() != 'none':
            rank_cmds.append(f'source {shlex.quote(str(env_file))}')
        if env_overrides:
            rank_cmds.extend(f'export {k}={shlex.quote(str(v))}' for k, v in env_overrides.items())
        rank_cmds.append(binary_cmd)
        rank_cmd = f'bash -c {shlex.quote(" && ".join(rank_cmds))}'
        mpirun_args = [
            f'{self.openmpi.prefix}/bin/mpirun',
            '--allow-run-as-root',
            f'-np {self.global_ranks}',
            f'--hostfile {shlex.quote(self.hosts_file_path)}',
            '--bind-to numa',
        ]
        mpirun_args.extend(
            [
                '--mca plm_rsh_agent ssh',
                f'--mca plm_rsh_args "{mpi_rsh_args(self.orch.ssh_port, self.orch.ssh_identity_file)}"',
            ]
        )
        mpirun_args.extend(f'-x {key}={value}' for key, value in mpi_init['env'].items())
        mpirun_args.extend(f'--mca {key} {value}' for key, value in mpi_init['mca'].items())
        mpirun_args.extend(self._rendered_extra_args)
        mpirun_args.append(rank_cmd)
        return ' '.join(mpirun_args)


class Srun:
    """Launch a nested PMIx step through Slurm srun or Spur's spur run."""

    def __init__(self, openmpi, orch, cluster_nodes, no_of_nodes, local_ranks, global_ranks):
        self.openmpi = openmpi
        self.orch = orch
        self.cluster_nodes = cluster_nodes
        self.no_of_nodes = no_of_nodes
        self.local_ranks = local_ranks
        self.global_ranks = global_ranks
        self.session_dir = ''

    def topology(self):
        """Return the topology requested by -N, -n and --ntasks-per-node."""
        return {'nodes': self.no_of_nodes, 'ranks': self.global_ranks, 'ranksPerNode': self.local_ranks}

    def prepare(self):
        """Create a private ORTE session directory on every node.

        Ranks run with orte_create_session_dirs=0, so this path must exist before
        MPI_Init. PMIx's own rendezvous directory is separate and slurmstepd
        creates it. Resolving the path here instead of in the rank shell keeps
        every rank on every node in agreement even when SLURM_JOB_ID is absent.

        The name is random and mkdir runs without -p, so creation fails if
        anything already exists at the path: the directory is always new, owned
        by this user and mode 700, and no other user can pre-create it.
        """
        if self.session_dir:
            return self
        user = os.environ.get('USER', 'cvs')
        job = os.environ.get('SLURM_JOB_ID') or f'cvs-{os.getpid()}'
        token = uuid.uuid4().hex[:16]
        session_dir = f'/tmp/ompi-{user}-{job}-{token}'  # nosec B108 - random name, created exclusively with mkdir -m 700
        results = (
            self.orch.exec(
                f'mkdir -m 700 -- {shlex.quote(session_dir)}', hosts=self.cluster_nodes, timeout=30, detailed=True
            )
            or {}
        )
        failed = sorted(
            node
            for node in self.cluster_nodes
            if not isinstance(results.get(node), dict) or results[node].get('exit_code') != 0
        )
        self.session_dir = session_dir
        if not results or failed:
            self.cleanup()
            raise RuntimeError(
                f'Cannot create private ORTE session directory {session_dir} on '
                f'{", ".join(failed) if failed else "any node"}{" (no exec results)" if not results else ""}. '
                'Check that /tmp is writable on those nodes.'
            )
        return self

    def cleanup(self):
        """Remove the session directory created by prepare(); RcclJob calls this after each run."""
        if not self.session_dir:
            return
        try:
            self.orch.exec(f'rm -rf {shlex.quote(self.session_dir)}', hosts=self.cluster_nodes, timeout=30)
        except Exception as exc:
            log.warning(f'Session dir cleanup for {self.session_dir} raised {exc!r} (continuing)')
        self.session_dir = ''

    def command(self, binary_cmd, env_file=None, env_overrides=None):
        self.prepare()
        on_spur = detect_scheduler() == Scheduler.SPUR
        rank_cmds = list(self.mpi_init_exports())
        # Spur sets these to KFD gpu_ids, which ROCm can't parse. Cleared before the env script,
        # so a GPU subset set there still applies.
        if on_spur:
            rank_cmds.append(UNSET_GPU_VISIBILITY)
        if env_file and str(env_file).lower() != 'none':
            rank_cmds.append(f'source {shlex.quote(str(env_file))}')
        if env_overrides:
            rank_cmds.extend(f'export {k}={shlex.quote(str(v))}' for k, v in env_overrides.items())
        rank_cmds.append(binary_cmd)
        rank_cmd = f'bash -c {shlex.quote(" && ".join(rank_cmds))}'
        launcher = 'spur run' if on_spur else 'srun'
        srun_args = [
            launcher,
            '--overlap',
            '--mpi=pmix',
            f'-N {self.no_of_nodes}',
            f'-n {self.global_ranks}',
            f'--ntasks-per-node {self.local_ranks}',
            '--gpu-bind=none',
        ]
        cpus = self._cpus_per_nested_task(self.local_ranks)
        if cpus is not None:
            srun_args.append(f'-c {cpus}')
        nodelist_flag = self._nodelist_flag(self.cluster_nodes)
        if nodelist_flag:
            srun_args.append(nodelist_flag)
        srun_args.extend(['--', rank_cmd])
        return ' '.join(srun_args)

    def mpi_init_exports(self):
        """Rank env for a PMIx step: prefix/session, then MCA/UCX from OpenMPI.mpi_init_settings."""
        prefix = self.openmpi.prefix
        session_dir = shlex.quote(self.session_dir)
        commands = [
            'export PMIX_MCA_gds=hash',
            f'export OPAL_PREFIX={shlex.quote(prefix)}',
            f'export PATH={shlex.quote(prefix + "/bin")}:$PATH',
            'export LD_LIBRARY_PATH="${OPAL_PREFIX}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
            f'export OMPI_MCA_orte_tmpdir_base={session_dir}',
            f'export OMPI_MCA_orte_top_session_dir={session_dir}',
            'export OMPI_MCA_orte_create_session_dirs=0',
        ]
        settings = self.openmpi.mpi_init_settings()
        commands.extend(f'export OMPI_MCA_{key}={shlex.quote(str(value))}' for key, value in settings['mca'].items())
        commands.extend(f'export {key}={shlex.quote(str(value))}' for key, value in settings['env'].items())
        return commands

    @staticmethod
    def _cpus_per_nested_task(local_ranks):
        """CPU count per inner PMIx task. Matches rccl-sn-ar.sh: SLURM_CPUS_ON_NODE / local ranks."""
        override = os.environ.get('RCCL_CPUS_PER_TASK')
        if override:
            return max(1, int(override))
        cpus_on_node = os.environ.get('SLURM_CPUS_ON_NODE')
        if cpus_on_node:
            return max(1, int(cpus_on_node) // max(1, int(local_ranks)))
        return None

    @staticmethod
    def _nodelist_flag(cluster_node_list):
        """Slurm: -w for subset steps. Spur 0.11: omit -w on the full allocation, else raise."""
        if not cluster_node_list:
            return None
        if detect_scheduler() != Scheduler.SPUR:
            return f'-w {",".join(cluster_node_list)}'
        allocated = scheduler_hosts()
        if set(cluster_node_list) != set(allocated):
            raise RuntimeError(
                'SPUR 0.11 does not apply --nodelist to job steps; '
                f'cannot restrict RCCL to {list(cluster_node_list)} inside allocation {allocated}. '
                'Pairwise/incremental RCCL is not supported on this Spur version.'
            )
        return None


class RcclJob:
    """One rccl-tests job composed from OpenMPI and a rank launcher.

    OpenMPI owns the settings consumed by MPI_Init. MpiRun or Srun owns rank
    creation. RcclJob owns the rccl-tests binary, NCCL environment, execution,
    and result collection. RcclVerifier owns pass/fail checks and records one
    verdict per comparison (`verdicts`).
    """

    def __init__(
        self,
        orch,
        test_name,
        env_file,
        mpi_params,
        rccl_test_params,
        cvs_params,
        cluster_node_list,
        vpc_node_list,
        env_overrides=None,
        expected_results=None,
        require_reference=True,
    ):
        if not cluster_node_list:
            raise ValueError('cluster_node_list must contain at least one node')

        self.orch = orch
        self.test_name = test_name
        self.env_file = env_file
        self.mpi_params = mpi_params
        self.rccl_test_params = rccl_test_params
        self.cvs_params = cvs_params
        self.cluster_node_list = cluster_node_list
        self.vpc_node_list = vpc_node_list
        self.env_overrides = env_overrides
        self.expected_results = cvs_params.get('results', {}) if expected_results is None else expected_results
        self.require_reference = bool(require_reference)

        self.no_of_nodes = int(mpi_params.get('no_of_nodes', 2))
        self.no_of_local_ranks = int(mpi_params.get('no_of_local_ranks', 8))
        self.no_of_global_ranks = self.no_of_nodes * self.no_of_local_ranks
        self.head_node = getattr(orch, 'head_node', None) or cluster_node_list[0]
        self.launch_node = getattr(orch, 'mpi_launch_node', None) or self.head_node
        self.rccl_tests_dir = rccl_test_params.get('rccl_tests_dir', '/usr/local/rccl-tests/build')
        self.cvs_exec_timeout = int(cvs_params.get('cvs_exec_timeout', 2400))
        self.managed = is_managed_compute()
        self.openmpi = OpenMPI(mpi_params)
        if self.managed:
            self.launcher = Srun(
                self.openmpi,
                orch,
                cluster_node_list,
                self.no_of_nodes,
                self.no_of_local_ranks,
                self.no_of_global_ranks,
            )
            if mpi_params.get('mpi_extra_args'):
                log.warning(
                    'mpi_params.mpi_extra_args applies only to mpirun launches; '
                    'ignored for the managed-compute srun/spur step'
                )
        else:
            self.launcher = MpiRun(
                self.openmpi,
                orch,
                cluster_node_list,
                vpc_node_list,
                self.no_of_global_ranks,
                self.launch_node,
                extra_args=mpi_params.get('mpi_extra_args'),
            )
        self.output_flag = ''
        self.prepared = False
        self.topology_checks = []
        self.verdicts = []
        self.topology_check_mode = _normalize_cvs_enum(
            cvs_params.get('topology_check'), ('off', 'warn', 'strict'), 'warn', 'topology_check mode'
        )
        self.fabric = fabric_type(cvs_params.get('fabric'))

    @classmethod
    def from_config(
        cls,
        orch,
        test_name,
        config_dict,
        cluster_node_list,
        vpc_node_list,
        *,
        env_overrides=None,
        require_reference=True,
    ):
        """Build a job directly from the grouped RCCL configuration."""
        expected_results = config_dict.get('results')
        if expected_results is None:
            cvs_params_results = config_dict.get('cvs_params', {}).get('results')
            if cvs_params_results:
                log.warning('rccl.cvs_params.results is deprecated; move it to rccl.results')
                expected_results = cvs_params_results
        rccl_test_params = config_dict['rccl_test_params'].copy()
        if 'rccl_collective' not in rccl_test_params and 'rccl_collective' in config_dict:
            rccl_test_params['rccl_collective'] = config_dict['rccl_collective']
        return cls(
            orch=orch,
            test_name=test_name,
            env_file=config_dict.get('env_source_script', '/dev/null'),
            mpi_params=config_dict['mpi_params'],
            rccl_test_params=rccl_test_params,
            cvs_params=config_dict['cvs_params'],
            expected_results=expected_results,
            cluster_node_list=cluster_node_list,
            vpc_node_list=vpc_node_list,
            env_overrides=env_overrides,
            require_reference=require_reference,
        )

    def prepare(self):
        """Prepare OpenMPI, launcher resources, and output support once."""
        if self.prepared:
            return self

        self._require_spur_job_step()
        self._prepare_result_directory()
        log.info(f'Starting RCCL Test ..........................................{self.test_name}')
        log.info(f'%% VPC Node IPs {self.vpc_node_list}')

        self.openmpi.prepare(self.orch, self.launch_node, hosts=self.cluster_node_list)
        self.launcher.prepare()

        binary_path = f'{self.rccl_tests_dir}/{self.test_name}'
        self.output_flag = self._detect_output_flag(binary_path)
        self.prepared = True
        return self

    @property
    def result_file(self):
        """Configured base path; regression derives per-case paths and perf derives per-collective paths."""
        configured = self.cvs_params.get('rccl_result_file')
        if configured:
            return str(configured)
        from cvs.core.run_layout import RunLayout

        return str(RunLayout.get().run_dir / 'rccl_result_file.json')

    @property
    def perf_result_path(self):
        """Path for this collective's combined performance results."""
        return self.derived_json_path(self.result_file, self.test_name)

    @property
    def regression_result_path(self):
        """Path for this collective and regression parameter combination."""
        return self.derived_json_path(self.result_file, *self._regression_name_parts(self.test_name))

    def _regression_name_parts(self, collective):
        name_parts = [collective]
        if self.env_overrides:
            serialized_overrides = json.dumps(self.env_overrides, sort_keys=True, separators=(',', ':'))
            case_hash = hashlib.sha256(serialized_overrides.encode('utf-8')).hexdigest()[:12]
            name_parts.append(case_hash)
        return name_parts

    @property
    def perf_result_file(self):
        return str(self.perf_result_path)

    @staticmethod
    def derived_json_path(base_path, *name_parts):
        """Path next to ``base_path`` named ``<stem>_<part>_<part>.json``, with each part URL-quoted."""
        base_path = Path(base_path)
        suffix = '_'.join(quote(str(part), safe='') for part in name_parts)
        return base_path.with_name(f'{base_path.stem}_{suffix}.json')

    def _configured_collectives(self):
        collectives = self.rccl_test_params.get('rccl_collective', [self.test_name])
        if isinstance(collectives, str):
            collectives = [collectives]
        elif not collectives:
            collectives = [self.test_name]
        elif self.test_name not in collectives:
            collectives = [*collectives, self.test_name]
        return collectives

    @staticmethod
    def _check_result_path_collisions(artifacts):
        paths = {}
        for path, owner in artifacts:
            previous_owner = paths.get(path)
            if previous_owner is not None:
                raise ValueError(
                    f'RCCL result path collision at {path}: {previous_owner} and {owner}. '
                    'Resolve the duplicate output names.'
                )
            paths[path] = owner

    def _validate_perf_result_paths(self):
        collectives = self._configured_collectives()

        data_types = self.rccl_test_params.get('data_types', ['float'])
        if isinstance(data_types, str):
            data_types = [data_types]

        artifacts = []
        for collective in collectives:
            combined = self.derived_json_path(self.result_file, collective)
            artifacts.extend(
                [
                    (combined, f'collective {collective!r} combined results'),
                    (self.derived_json_path(combined, 'aggregated'), f'collective {collective!r} aggregated results'),
                    (self.derived_json_path(combined, 'topology_check'), f'collective {collective!r} topology audit'),
                ]
            )
            artifacts.extend(
                (self.derived_json_path(combined, dtype), f'collective {collective!r} dtype {dtype!r}')
                for dtype in data_types
            )
        self._check_result_path_collisions(artifacts)

    def _validate_regression_result_paths(self):
        artifacts = []
        for collective in self._configured_collectives():
            result_path = self.derived_json_path(self.result_file, *self._regression_name_parts(collective))
            artifacts.extend(
                (
                    (result_path, f'collective {collective!r} regression results'),
                    (
                        self.derived_json_path(result_path, 'topology_check'),
                        f'collective {collective!r} regression topology audit',
                    ),
                )
            )
        self._check_result_path_collisions(artifacts)

    def _prepare_result_directory(self):
        """Require a result directory CVS can create and read back via download_from_head."""
        directory = Path(self.result_file).parent
        token = uuid.uuid4().hex
        sentinel = directory / f'.cvs-rccl-{token}'
        cmd = (
            f'mkdir -p -- {shlex.quote(str(directory))}'
            f' && (umask 077; printf %s {token} > {shlex.quote(str(sentinel))})'
        )
        try:
            result = self.orch.exec_on_head(cmd, timeout=30, detailed=True)
            output, exit_code = _result_payload((result or {}).get(self.head_node))
            if exit_code != 0:
                raise OSError(f'head-node directory check failed (exit {exit_code}): {output}')

            # download_from_head suffixes the local path per host; read back the actual path it returns.
            with tempfile.TemporaryDirectory(prefix='cvs-rccl-sentinel-') as tmpdir:
                local_prefix = os.path.join(tmpdir, sentinel.name)
                paths = self.orch.download_from_head(str(sentinel), local_prefix)
                local_sentinel = Path(paths[self.head_node])
                if local_sentinel.read_text(encoding='utf-8') != token:
                    raise OSError('head-node sentinel is not visible through download_from_head')
        except Exception as exc:
            raise RuntimeError(
                f'Cannot use RCCL result directory {directory} on {self.head_node}: {exc}. '
                'Set --workspace or CVS_WORKSPACE to writable shared storage and use '
                'cvs_params.rccl_result_file="{run_dir}/rccl_result_file.json". '
                'With the container backend, bind-mount the result directory at the same path.'
            ) from exc
        finally:
            try:
                self.orch.exec_on_head(f'rm -f -- {shlex.quote(str(sentinel))}', timeout=30)
            except Exception as exc:
                log.warning('Could not remove RCCL sentinel %s on %s: %s', sentinel, self.head_node, exc)

    @staticmethod
    def _require_spur_job_step():
        """Prevent a bare Spur allocation from silently falling back to SSH/mpirun."""
        in_job = os.environ.get('SPUR_JOB_ID') or os.environ.get('SLURM_JOB_ID')
        if detect_scheduler() == Scheduler.SPUR and in_job and not is_managed_compute():
            raise RuntimeError(
                'CVS RCCL requires a SPUR job step. '
                'Launch with `spur run --mpi=none` (one task per node). '
                'An allocation shell alone does not start the per-node CVS agents.'
            )

    def test_flags(self):
        """Flags shared by perf and regression rccl-tests commands."""
        flags = ''
        rccl_timeout = self.rccl_test_params.get('rccl_timeout')
        if rccl_timeout is not None:
            flags += f' -T {rccl_timeout}'
        if bool(self.rccl_test_params.get('output_algo_proto_channels', False)):
            flags += ' -A 1'
        return flags

    def launch_command(self, binary_cmd, env_overrides=None):
        """Ask the launcher to spawn this rccl-tests binary."""
        self.prepare()
        overrides = self.env_overrides if env_overrides is None else env_overrides
        return self.launcher.command(binary_cmd, self.env_file, overrides)

    def _launch_failure_message(self, summary, cmd, output):
        """Append launcher stdout and stderr to a launch failure summary."""
        tail = launch_output_tail(output)
        if tail:
            return f'{summary}: {cmd}\nLast lines of launcher output:\n{tail}'
        return f'{summary}: {cmd}\nLauncher produced no output.'

    def execute(self, binary_cmd, reason, env_overrides=None):
        """Build and execute one collective command, returning launch output."""
        error_count_before = len(globals.error_list)
        try:
            cmd = self.launch_command(binary_cmd, env_overrides)
        except Exception as error:
            return self._fail(reason, f'RCCL launch for {binary_cmd} raised {error!r}', cleanup_processes=False)
        try:
            log.info('%%%%%%%%%%%%%%%%')
            log.info("%s", cmd)
            log.info('%%%%%%%%%%%%%%%%')
            out_dict = self.orch.exec_on_launch(cmd, timeout=self.cvs_exec_timeout, detailed=True)
            if not out_dict or self.launch_node not in out_dict:
                return self._fail(reason, f'RCCL launch produced no result from {self.launch_node}: {cmd}')
            output, exit_code = _result_payload(out_dict[self.launch_node])
            if exit_code != 0:
                return self._fail(
                    reason,
                    self._launch_failure_message(
                        f'RCCL launch failed with exit code {exit_code} on {self.launch_node}', cmd, output
                    ),
                )
            RcclVerifier.scan_logs(output)
            if len(globals.error_list) > error_count_before:
                return self._fail(reason, self._launch_failure_message('RCCL launch output failed checks', cmd, output))
            return output
        except Exception as error:
            return self._fail(reason, f'RCCL launch for {binary_cmd} raised {error!r}')

    def _fail(self, reason, message, cleanup_processes=True):
        log.error("%s", message)
        if cleanup_processes:
            self._cleanup_stale_processes(reason)
        else:
            self.launcher.cleanup()
        self.verdicts.append(
            {
                'check': 'launch',
                'size': None,
                'dtype': None,
                'actual': None,
                'threshold': None,
                'unit': None,
                'status': 'fail',
                'message': message,
            }
        )
        fail_test(message)
        return None

    def _cleanup_stale_processes(self, reason):
        """Best-effort kill of leftover mpirun/prterun/rccl-tests processes.

        Pssh.exec()'s timeout is a client-side SSH read timeout. It does not
        signal remote ranks, so a timed-out launch can leave mpirun and the
        rccl-tests binary holding GPUs on every node the orchestrator can reach. Cleanup
        runs on job failure so the next pairwise/incremental sub-test does not
        oversubscribe those GPUs. Patterns cover both MpiRun leftovers and the
        job binary; they must not match srun or spur.
        """
        log.warning(f'Cleaning up stale RCCL/mpirun processes on all reachable hosts ({reason})')
        for pattern in ('prterun', f'mpirun.*{_MPIRUN_HOSTFILE_PREFIX}', self.test_name):
            try:
                self.orch.exec(f"pkill -9 -f '{pattern}' || true", timeout=30)
            except Exception as kill_exc:
                log.warning(f'Cleanup pkill for pattern {pattern!r} raised {kill_exc!r} (continuing)')
        self.launcher.cleanup()

    def _detect_output_flag(self, binary_path):
        """Return -X if the binary supports --rccl_output_file, else legacy -x."""
        try:
            # Stderr is merged into this output, so a grep warning (grep 3.8+ warns on escaped dashes)
            # must not stop the NEW marker from matching.
            check_new_cmd = f'strings {shlex.quote(binary_path)} | grep -Fq -e --rccl_output_file'
            result = self.orch.exec_on_head(f'{check_new_cmd} && echo "NEW" || echo "OLD"')
            output_lines = [line.strip() for line in str(result[self.head_node]).splitlines()]
            if "NEW" in output_lines:
                log.debug(f"Detected new RCCL test format: using -X/--rccl_output_file for {binary_path}")
                return '-X'
            log.debug(f"Detected legacy RCCL test format: using -x/--output_file for {binary_path}")
            return '-x'
        except Exception as e:
            log.warning(f"Failed to detect RCCL output flag format for {binary_path}: {e}. Defaulting to legacy -x")
            return '-x'

    def read_results(self, result_file, label=None):
        log_label = label or self.test_name
        # HTTP transfers copy locally because agents rely on shared storage;
        # container results must also be visible at this path on the host.
        with tempfile.TemporaryDirectory(prefix='cvs_rccl_dl_') as tmpdir:
            local_prefix = os.path.join(tmpdir, os.path.basename(result_file))
            paths = self.orch.download_from_head(result_file, local_prefix)
            local_path = paths[self.head_node]
            log.info('Result download succeeded for %s <- %s:%s', log_label, self.head_node, result_file)
            with open(local_path, 'r', encoding='utf-8') as f:
                raw_output = f.read()
            try:
                results = json.loads(raw_output)
            except json.JSONDecodeError:
                msg = (
                    f'Unable to parse RCCL JSON result file {result_file} on {self.head_node}. '
                    f'Raw content: {raw_output.strip() or "<empty>"}'
                )
                log.error(msg)
                fail_test(msg)
                return []
            if not isinstance(results, list) or any(not isinstance(row, dict) for row in results):
                fail_test(
                    f'Invalid RCCL JSON result structure in {result_file} on {self.head_node}: '
                    'expected an array of result objects'
                )
                return []
            return results

    def save_results(self, result_file, payload, label):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w',
                encoding='utf-8',
                delete=False,
                prefix='cvs_rccl_json_',
                suffix='.json',
                dir='/tmp',
            ) as tf:
                json.dump(payload, tf, indent=2)
                tmp_path = tf.name
            try:
                # HTTP copies require the same shared path as the ranks; host
                # transfers reach containers only through a bind mount.
                self.orch.upload_to_head(tmp_path, result_file)
                log.info('Result upload succeeded for %s -> %s:%s', label, self.head_node, result_file)
                return True
            except Exception as e:
                fail_test(
                    f'Failed to save RCCL results for {label} to {self.head_node}:{result_file}: {e}. '
                    'Check result-directory permissions and shared storage (--workspace or CVS_WORKSPACE); '
                    'containers require a bind mount at the same path.'
                )
                return False
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError as e:
                    log.warning('Failed to remove temp file %s: %r', tmp_path, e)

    def collect_gpu_info(self):
        smi_out_dict = self.orch.exec_on_head('rocm-smi -a | head -30')
        get_model_from_rocm_smi_output(smi_out_dict[self.head_node])

    def expected_topology(self, gpus_per_rank):
        """Combine launcher rank placement with rccl-tests' total GPUs per rank (-t times -g)."""
        return {**self.launcher.topology(), 'gpusPerRank': gpus_per_rank}

    def _check_reported_topology(self, observed_rows, label, gpus_per_rank):
        """Record topology discrepancies and apply the configured warning/failure policy."""
        mode = self.topology_check_mode
        if mode == 'off':
            log.debug('Topology check disabled for %s', label)
            return

        requested = self.expected_topology(gpus_per_rank)
        record = {
            'label': label,
            'requested': requested,
            'reported': {},
            'mismatches': [],
            'mode': mode,
            'verdict': 'skipped',
        }
        self.topology_checks.append(record)
        if not isinstance(observed_rows, list) or any(not isinstance(row, dict) for row in observed_rows):
            record['reason'] = 'Invalid result structure: expected an array of result objects'
            return
        if not observed_rows:
            record['reason'] = 'No result rows available'
            return
        reported_rows = [{field: row[field] for field in TOPOLOGY_FIELDS if field in row} for row in observed_rows]
        if not any(reported_rows):
            record['reason'] = 'Producer did not report topology fields'
            return
        baseline_index, reported = next((index, row) for index, row in enumerate(reported_rows) if row)
        record['reported'] = reported
        if isinstance(self.launcher, MpiRun) and requested['ranks'] % requested['nodes']:
            record['reason'] = (
                'MPI ranks are not evenly divisible by the number of cluster nodes; only uniform launches are supported'
            )
            log.warning('Topology check skipped for %s: %s', label, record['reason'])
            return

        reported_union = {}
        for row_topology in reported_rows:
            for field, value in row_topology.items():
                reported_union.setdefault(field, value)

        mismatches = compare_topology(requested, reported_union)
        for index, row_topology in enumerate(reported_rows):
            if index == baseline_index or not row_topology:
                continue
            mismatches.extend(
                f'row {index}: {field} differs from row {baseline_index} '
                f'(row {baseline_index} reported {reported[field]}, row {index} reported {row_topology[field]})'
                for field in TOPOLOGY_FIELDS
                if field in reported and field in row_topology and reported[field] != row_topology[field]
            )
        record['mismatches'] = mismatches
        record['verdict'] = 'mismatch' if mismatches else 'pass'
        if not mismatches:
            return

        details = '\n'.join(mismatches)
        message = (
            '\n==================== RCCL TOPOLOGY MISMATCH ====================\n'
            f'{label}\n{details}\n'
            'Check the rccl-tests output and the requested launcher/binary flags.\n'
        )
        if (
            requested['nodes'] > 1
            and reported_union.get('nodes') == 1
            and reported_union.get('ranks') == requested['ranks']
            and reported_union.get('ranksPerNode') == requested['ranks']
        ):
            message += (
                'rccl-tests may report the global MPI size as ranksPerNode in common.cu, '
                'which also produces an incorrect node count. The upstream fix must pass localSize.\n'
                'See AIMVT-334: https://amd-hub.atlassian.net/browse/AIMVT-334\n'
            )
        message += (
            'Producer topology is preserved in the result files.\n'
            '===============================================================\n'
        )
        if mode == 'strict':
            fail_test(message)
        else:
            log.warning('%s', message)

    def _save_topology_checks(self, result_file):
        """Persist the audit beside the producer results, including checks before an aborted run."""
        path = str(self.derived_json_path(result_file, 'topology_check'))
        payload = {'mode': self.topology_check_mode, 'checks': self.topology_checks}
        if not self.save_results(path, payload, 'rccl_topology_check'):
            log.error('Failed to save topology checks to %s on head node %s', path, self.head_node)

    def run_regression(self):
        self.verdicts = []
        self._validate_regression_result_paths()
        try:
            self.prepare()
        except (RuntimeError, ValueError) as error:
            self._fail(
                f'exception in rccl_regression: {self.test_name}',
                f'RCCL preparation failed: {error}',
                cleanup_processes=False,
            )
            return []
        self.topology_checks = []
        params = self.rccl_test_params
        threads = int(params.get('threads_per_gpu', 1))
        result_file = str(self.regression_result_path)
        binary_cmd = (
            f'{self.rccl_tests_dir}/{self.test_name} '
            f'-b {params.get("start_msg_size", "1024")} '
            f'-e {params.get("end_msg_size", DEFAULT_END_MSG_SIZE)} '
            f'-f {params.get("step_function", 2)} '
            f'-t {threads} '
            f'-w {params.get("warmup_iterations", 10)} '
            f'-n {params.get("no_of_iterations", 20)} '
            f'-N {params.get("no_of_cycles", 1)} '
            f'-c {params.get("check_iteration_count", 1)}{self.test_flags()} '
            f'-Z json {self.output_flag} {shlex.quote(result_file)}'
        )
        result_out = []
        try:
            if self.execute(binary_cmd, f'exception in rccl_regression: {self.test_name}') is not None:
                result_out = self.read_results(result_file)
            self._check_reported_topology(result_out, self.test_name, gpus_per_rank=threads)
        finally:
            self.launcher.cleanup()
            self._save_topology_checks(result_file)
        if not result_out:
            return []
        self.collect_gpu_info()
        error_count_before = len(globals.error_list)
        expected = self._expected_results(['float'])
        resolver_failed = len(globals.error_list) > error_count_before
        self._verify_results(result_out, expected, resolver_failed, ['float'])
        return result_out

    def run_perf(self):
        self.verdicts = []
        self._validate_perf_result_paths()
        try:
            self.prepare()
        except (RuntimeError, ValueError) as error:
            self._fail(
                f'exception in rccl_perf: {self.test_name}',
                f'RCCL preparation failed: {error}',
                cleanup_processes=False,
            )
            return []
        self.topology_checks = []
        params = self.rccl_test_params
        data_types = params.get('data_types', ['float'])
        base_path = self.perf_result_path
        result_file = str(base_path)
        raw_results = []
        validated_results = []

        try:
            for dtype in data_types:
                dtype_file = str(self.derived_json_path(base_path, dtype))
                results, validated = self._run_perf_dtype(dtype, dtype_file)
                if results is None:
                    return raw_results
                raw_results.extend(results)
                validated_results.extend(validated)

            if self.save_results(result_file, raw_results, 'combined_rccl_results'):
                log.info(f'Saved combined results from all data types to {result_file}')
            else:
                log.error('Failed to save combined results to %s on head node %s', result_file, self.head_node)
        finally:
            self.launcher.cleanup()
            self._save_topology_checks(result_file)

        if not raw_results:
            return []
        aggregated = self._aggregate_perf_results(validated_results, base_path)
        self.collect_gpu_info()
        verification_results = self._verification_results(aggregated, raw_results)
        error_count_before = len(globals.error_list)
        expected = self._expected_results(data_types)
        resolver_failed = len(globals.error_list) > error_count_before
        self._verify_results(verification_results, expected, resolver_failed, data_types)
        return raw_results

    def _run_perf_dtype(self, dtype, result_file):
        params = self.rccl_test_params
        gpus_per_rank = int(params.get('threads_per_gpu', 1))
        label = f'{self.test_name}_{dtype}'
        log.info(f'Running {self.test_name} with dtype={dtype}')
        binary_cmd = (
            f'{self.rccl_tests_dir}/{self.test_name} '
            f'-b {params.get("start_msg_size", "1024")} '
            f'-e {params.get("end_msg_size", DEFAULT_END_MSG_SIZE)} '
            f'-f {params.get("step_function", 2)} '
            f'-g {gpus_per_rank} '
            f'-c {params.get("check_iteration_count", 1)} '
            f'-w {params.get("warmup_iterations", 10)} '
            f'-d {dtype} '
            f'-n {params.get("no_of_iterations", 20)} '
            f'-N {params.get("no_of_cycles", 1)}{self.test_flags()} '
            f'-Z json {self.output_flag} {shlex.quote(result_file)}'
        )
        if self.execute(binary_cmd, f'exception in rccl_perf ({dtype})') is None:
            self._check_reported_topology([], label, gpus_per_rank)
            return None, None

        results = self.read_results(result_file, label)
        try:
            validated = [_result_model(result).model_validate(result) for result in results]
            log.info(f'{dtype}: {len(validated)} rccl-tests row(s) passed schema validation')
            self._check_reported_topology(results, label, gpus_per_rank)
            return results, validated
        except ValidationError as error:
            if RcclVerifier.is_severe_wrong_corruption_error(error):
                message = (
                    "\n"
                    "==================== SEVERE DATA CORRUPTION ====================\n"
                    "RCCL rccl-tests JSON schema validation failed due to '#wrong' > 0.\n"
                    "This indicates invalid/corrupted rccl-tests results.\n\n"
                    f"data_type: {dtype}\n"
                    f"result_file: {result_file}\n\n"
                    "Action: aborting further RCCL iterations/data types.\n"
                    "Please inspect the rccl-tests stdout/stderr and re-run.\n"
                    "================================================================\n"
                )
                log.error("%s", message)
                fail_test(message)
            else:
                log.error(f'Validation Failed: {error}')
                fail_test(f'RCCL Test {dtype} schema validation failed: {error}')
            self._check_reported_topology(results, label, gpus_per_rank)
            raise RuntimeError(f'RCCL Test {dtype} schema validation failed') from error

    def _aggregate_perf_results(self, validated_results, base_path):
        if not validated_results:
            log.warning('Aggregation skipped: no validated results found')
            return None
        try:
            aggregated = self.aggregate_results(validated_results)
            log.info(f'Aggregation passed: {len(aggregated)} RcclTestsAggregated schema validation passed')
            path = str(self.derived_json_path(base_path, 'aggregated'))
            payload = [result.model_dump() for result in aggregated]
            if self.save_results(path, payload, 'aggregated_rccl_results'):
                log.info(f'Saved aggregated results to {path}')
            else:
                log.error('Failed to save aggregated results to %s on head node %s', path, self.head_node)
            return aggregated
        except (ValidationError, ValueError) as error:
            log.error(f'Aggregation failed: {error}')
            fail_test(f'RCCL Test aggregation failed: {error}')
            return None

    @staticmethod
    def _verification_results(aggregated, raw_results):
        if not aggregated:
            log.info('Using raw results for verification (no aggregation performed)')
            return raw_results
        results = [
            {
                'name': result.name,
                'size': result.size,
                'type': result.type,
                'inPlace': result.inPlace,
                'busBw': result.busBw_mean,
                'algBw': result.algBw_mean,
                'time': result.time_mean,
            }
            for result in aggregated
        ]
        log.info(f'Converted {len(results)} aggregated results for verification')
        return results

    def _reference_key(self, data_types):
        nic_model = self.cvs_params.get('nic_model', 'ainic')
        if re.search('ainic|pensando|amd', nic_model, re.I):
            nic_type = 'ainic'
        elif re.search('broadcom|thor|bnxt', nic_model, re.I):
            nic_type = 'thor'
        elif re.search('mellanox|connectx|cx|nvidia', nic_model, re.I):
            nic_type = 'connectx'
        else:
            nic_type = 'ainic'
        if self.fabric == SCALE_UP:
            nic_type = SCALE_UP
        result_key = f'{self.test_name}-{"_".join(data_types)}-{self.no_of_global_ranks}'
        return nic_type, result_key, nic_model

    def _reference_paths(self, data_types):
        namespace, result_key, _ = self._reference_key(data_types)
        path = f'rccl.results.{namespace}.{result_key}'
        if self.fabric == SCALE_UP or not self.require_reference:
            return (path,)
        return (path, f'rccl.results.{self.test_name}')

    def _expected_results(self, data_types):
        """Resolve NIC/rank then flat thresholds; {} is not gated, None fails the missing-reference gate."""
        if not isinstance(self.expected_results, dict):
            fail_test('Invalid rccl.results; expected a dictionary of collectives')
            return None
        nic_type, result_key, nic_model = self._reference_key(data_types)
        path = f'rccl.results.{nic_type}.{result_key}'
        log.info(f'Detected NIC type: {nic_type} from nic_model: {nic_model}')
        if self.fabric == SCALE_UP:
            # Scale-up traffic never reaches the NIC, so NIC-keyed references don't describe it.
            log.info(f'fabric is {SCALE_UP}; looking in rccl.results.{SCALE_UP} instead of NIC-keyed references')
        log.info(f'Looking up {path} (nic_model: {nic_model}, fabric: {self.fabric})')
        nic_results = self.expected_results.get(nic_type, {})
        if isinstance(nic_results, dict) and result_key in nic_results:
            log.info(f'Found expected results: {path}')
            return self._normalize_thresholds(nic_results[result_key], path)
        if self.require_reference and self.fabric != SCALE_UP and self.test_name in self.expected_results:
            return self._normalize_thresholds(self.expected_results[self.test_name], f'rccl.results.{self.test_name}')
        if not self.require_reference:
            log.warning(
                f'No bus bandwidth reference at {path} for {self.no_of_global_ranks} ranks; '
                'bus_bw is not gated for this run'
            )
            return {}
        if self.fabric == SCALE_UP:
            log.warning(
                f'No scale-up reference at rccl.results.{SCALE_UP}.{result_key}; '
                'NIC-keyed and flat references describe scale-out runs and are not used'
            )
            return None
        return None

    @staticmethod
    def _normalize_thresholds(entry, path):
        """Return {str(size): {'bus_bw': float}}, {} for a null entry, or None."""
        if entry is None:
            return {}
        if not entry:
            return None
        if not isinstance(entry, dict):
            fail_test(f'Invalid {path}; expected a dictionary of message sizes')
            return None
        thresholds = entry.get('bus_bw', entry)
        if not isinstance(thresholds, dict):
            fail_test(f'Invalid {path}.bus_bw; expected a dictionary of message sizes')
            return None
        expected = {}
        for size, value in thresholds.items():
            try:
                bandwidth = value['bus_bw'] if isinstance(value, dict) else value
                expected[str(size)] = {'bus_bw': float(bandwidth)}
            except (KeyError, TypeError, ValueError) as error:
                fail_test(f'Invalid bus bandwidth threshold in {path}.{size}: {error}')
        return expected or None

    def _verify_results(self, results, expected, resolver_failed=False, data_types=None):
        paths = self._reference_paths(data_types) if data_types else None
        verifier = RcclVerifier(self.test_name, results, expected, self.cvs_params, resolver_failed, paths)
        verifier.check()
        self.verdicts = verifier.verdicts

    @staticmethod
    def aggregate_results(validated_results):
        """Aggregate rccl-test rows into mean/std per (name, size, type, inPlace)."""
        if not validated_results:
            raise ValueError("validated_results list cannot be empty")

        multinode = isinstance(validated_results[0], RcclTestsMultinodeRaw)
        for i, result in enumerate(validated_results):
            if isinstance(result, RcclTestsMultinodeRaw) != multinode:
                raise ValueError(f"Mixed single-node and multi-node results at index {i}")

        multinode_config = None
        if multinode:
            first = validated_results[0]
            multinode_config = {
                'nodes': first.nodes,
                'ranks': first.ranks,
                'ranksPerNode': first.ranksPerNode,
                'gpusPerRank': first.gpusPerRank,
            }
            for i, result in enumerate(validated_results):
                if (
                    result.nodes != multinode_config['nodes']
                    or result.ranks != multinode_config['ranks']
                    or result.ranksPerNode != multinode_config['ranksPerNode']
                    or result.gpusPerRank != multinode_config['gpusPerRank']
                ):
                    raise ValueError(
                        f"Inconsistent cluster config at index {i}: "
                        f"expected {multinode_config}, got "
                        f"nodes={result.nodes}, ranks={result.ranks}, "
                        f"ranksPerNode={result.ranksPerNode}, gpusPerRank={result.gpusPerRank}"
                    )
            log.info(f"Validated consistent multinode config: {multinode_config}")

        log.info(f"Aggregating {len(validated_results)} RCCL test results")
        data = [result.model_dump() for result in validated_results]
        df = pd.DataFrame(data)
        agg_df = df.groupby(['name', 'size', 'type', 'inPlace'], as_index=False).agg(
            busBw_mean=('busBw', 'mean'),
            busBw_std=('busBw', 'std'),
            algBw_mean=('algBw', 'mean'),
            algBw_std=('algBw', 'std'),
            time_mean=('time', 'mean'),
            time_std=('time', 'std'),
            num_runs=('numCycle', 'count'),
        )
        if multinode_config:
            for key, value in multinode_config.items():
                agg_df[key] = value

        agg_results = []
        errors = []
        for row_dict in agg_df.to_dict('records'):
            try:
                agg_results.append(RcclTestsAggregated.model_validate(row_dict))
            except ValidationError as e:
                error_msg = f"Validation failed for row {row_dict}: {e}"
                log.error("%s", error_msg)
                errors.append(error_msg)
        if errors:
            fail_test("Aggregation validation failed:\n" + "\n".join(errors))
        log.info(f"Successfully validated {len(agg_results)} aggregated results")
        return agg_results
