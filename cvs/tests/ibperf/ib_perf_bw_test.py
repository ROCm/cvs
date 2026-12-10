'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import logging
import re
import json
import os
import time
from types import SimpleNamespace

import pytest

from cvs.lib import acceptance_profile, ibperf_acceptance, ibperf_lib, ibperf_reporting
from cvs.core.orchestrators.factory import OrchestratorConfig, OrchestratorFactory
from cvs.lib.rdma_gid_lib import DEFAULT_GID_TYPE
from cvs.tests.ibperf.conftest import close_orch, launch_containers, teardown_containers

from cvs.lib.utils_lib import *
from cvs.lib.verify_lib import *

from cvs.lib import globals

log = logging.getLogger(__name__)

ib_bw_dict = {}
ib_lat_dict = {}
ib_dmabuf_dict = {}

rccl_res_dict = {}


def pytest_generate_tests(metafunc):
    """Parametrize bandwidth and latency test names, and path types when ``path_type_list`` is set."""
    wants_bw = 'bw_test' in metafunc.fixturenames
    wants_lat = 'lat_test' in metafunc.fixturenames
    if not (wants_bw or wants_lat):
        return

    ibperf_config = {}
    config_file = metafunc.config.getoption('config_file')
    if config_file and os.path.exists(config_file):
        with open(config_file) as fp:
            ibperf_config = json.load(fp).get('ibperf', {})
    # The acceptance profile pins the test and path lists, so parametrize from the pinned values.
    ibperf_config = acceptance_profile.apply_ibperf_profile(ibperf_config)

    if wants_bw:
        metafunc.parametrize('bw_test', ibperf_lib.configured_bw_tests(ibperf_config))
    if wants_lat:
        metafunc.parametrize('lat_test', ibperf_lib.configured_lat_tests(ibperf_config))
    # Without the key the tests keep their plain ids and run the default path only.
    if 'path_type' in metafunc.fixturenames and 'path_type_list' in ibperf_config:
        metafunc.parametrize('path_type', ibperf_lib.configured_path_types(ibperf_config))


@pytest.fixture
def path_type():
    """The path under test; ``pytest_generate_tests`` replaces it when ``path_type_list`` is configured."""
    return ibperf_lib.DEFAULT_PATH_TYPES[0]


def _fail_unmapped_gpus(orch):
    """Map GPUs to RDMA NICs on orch, failing each card left without one before perftest starts."""
    gpu_nic_dict = linux_utils.get_gpu_nic_mapping_dict(orch, use_sudo=False)
    for node, card_dict in gpu_nic_dict.items():
        for card, nic_info in card_dict.items():
            if not nic_info.get('rdma_dev'):
                fail_test(
                    f'No active backend RDMA NIC in the PCI domain of {card} '
                    f'(GPU {nic_info.get("gpu_bdf")}) on node {node}; not running perftest over a NIC outside it'
                )
    return gpu_nic_dict


def _create_orch(cluster_dict, nodes):
    node_dict = {node: cluster_dict['node_dict'][node] for node in nodes}
    cfg = OrchestratorConfig.from_configs({**cluster_dict, 'node_dict': node_dict}, {})
    return OrchestratorFactory.create_orchestrator(log, cfg)


@pytest.fixture(scope="module")
def node_pairing(cluster_dict, config_dict):
    """Resolve server/client pairs from the cluster and ibperf configuration."""
    node_list = list(cluster_dict['node_dict'])
    discovery_orchs = []
    # A loopback-only run uses every node on its own, so it needs no pairs.
    require_pairs = any(path != 'loopback' for path in ibperf_lib.configured_path_types(config_dict))

    def make_handle(nodes):
        discovery_orch = _create_orch(cluster_dict, nodes)
        discovery_orchs.append(discovery_orch)
        if not discovery_orch.sudo_prefix():
            raise ValueError('ibperf.vpod_source afm needs passwordless sudo for afmctl')
        return discovery_orch.all

    try:
        return ibperf_lib.resolve_ibperf_node_pairing(
            node_list, config_dict, cluster_dict, phdl_factory=make_handle, require_pairs=require_pairs
        )
    finally:
        for discovery_orch in discovery_orchs:
            discovery_orch.close()


@pytest.fixture(scope="module")
def orch(cluster_dict, node_pairing, lifecycle, config_dict):
    """Orchestrator over the paired nodes, or over every cluster node when a loopback path is configured.

    Overrides the suite conftest's even-prefix ``orch``.
    """
    if 'loopback' in ibperf_lib.configured_path_types(config_dict):
        node_list = list(cluster_dict['node_dict'])
    else:
        node_list = [node for pair in node_pairing['pairs'] for node in pair]
    log.info('Connecting to %d cluster nodes', len(node_list))
    log.debug('Cluster nodes: %s', node_list)
    o = _create_orch(cluster_dict, node_list)
    yield o
    close_orch(o, lifecycle)


def test_launch_containers(orch, lifecycle):
    launch_containers(orch, lifecycle)


def can_read_dmesg(orch):
    if all(get_passwordless_sudo_status(orch.all).values()):
        return True
    log.warning('SKIPPING the dmesg error check: no passwordless sudo to read dmesg on one or more nodes')
    return False


def _note_run_facts(variant, use_dmabuf, gpu_nic_dict):
    variant.update(dmabuf=use_dmabuf, nic_count=max((len(cards) for cards in gpu_nic_dict.values()), default=None))


def _path_nodes(bck_nic_dict, path_type, node_pairing):
    """The nodes a path runs on: every node for loopback, only the paired nodes otherwise."""
    if path_type == 'loopback':
        return dict(bck_nic_dict)
    paired = {node for pair in node_pairing['pairs'] for node in pair}
    return {node: nics for node, nics in bck_nic_dict.items() if node in paired}


def _perf_setup(orch, perf_test, config_dict, request, ibperf_variant_config):
    """Probe the cluster once per test: dmesg access, ROCm, dmabuf, GPU/NIC maps and the GID index."""
    scan_dmesg = can_read_dmesg(orch)
    rocm_path = ibperf_lib.detect_rocm_path(orch, config_dict.get('rocm_dir', ''))
    app_path = f'{config_dict["install_dir"]}/perftest/bin'
    use_dmabuf = ibperf_lib.check_perftest_dmabuf(
        orch,
        f'{app_path}/{perf_test}',
        rocm_path=rocm_path,
        require_dmabuf=ibperf_lib.is_dmabuf_required(config_dict),
    )
    ib_dmabuf_dict[perf_test] = use_dmabuf
    request.node.user_properties.append(("dmabuf", "on" if use_dmabuf else "off"))
    update_test_result()

    gpu_nic_dict = _fail_unmapped_gpus(orch)
    update_test_result()
    gpu_numa_dict = linux_utils.get_gpu_numa_dict(orch, use_sudo=False)
    hip_dev_dict = ibperf_lib.get_hip_device_dict(orch, gpu_nic_dict)
    _note_run_facts(ibperf_variant_config, use_dmabuf, gpu_nic_dict)

    bck_nic_dict_lshw = linux_utils.get_backend_nic_dict(orch, use_sudo=False)
    rdma_nic_dict = linux_utils.get_active_rdma_nic_dict(orch)

    bck_nic_dict = {}
    for node in rdma_nic_dict.keys():
        bck_nic_dict[node] = {}
        for rdma_dev in rdma_nic_dict[node].keys():
            if rdma_nic_dict[node][rdma_dev]['eth_device'] in bck_nic_dict_lshw[node]:
                bck_nic_dict[node][rdma_dev] = rdma_nic_dict[node][rdma_dev]

    gid_index = ibperf_lib.resolve_gid_index(
        orch,
        ibperf_lib.get_ibperf_rdma_devices(gpu_nic_dict, bck_nic_dict),
        config_dict.get('gid_index'),
        config_dict.get('gid_type', DEFAULT_GID_TYPE),
    )
    update_test_result()
    return SimpleNamespace(
        scan_dmesg=scan_dmesg,
        rocm_path=rocm_path,
        app_path=app_path,
        use_dmabuf=use_dmabuf,
        gpu_nic_dict=gpu_nic_dict,
        gpu_numa_dict=gpu_numa_dict,
        hip_dev_dict=hip_dev_dict,
        bck_nic_dict=bck_nic_dict,
        rdma_nic_dict=rdma_nic_dict,
        gid_index=gid_index,
    )


def _gate_path_bars(orch, bw_test, path_type, config_dict, setup, results, cvs_results_dict, variant):
    """Gate ib_write_bw on the guide's per-path bar, once per QP count, from the peak across the sweep."""
    path_bars = ibperf_lib.resolve_path_bars(config_dict)
    if not path_bars.get(path_type):
        log.info('No path bar configured for %s; not gated', path_type)
        return
    speeds = ibperf_lib.get_instance_link_speeds(orch, setup.gpu_nic_dict, setup.rdma_nic_dict)
    expected_speed = ibperf_lib.configured_nic_link_speed(config_dict)
    for qp_count in config_dict['qp_count_list']:
        by_size = {size: per_qp[qp_count] for size, per_qp in results.items() if qp_count in per_qp}
        verdicts = ibperf_lib.verify_path_peak_bw(
            bw_test, path_type, qp_count, by_size, speeds, path_bars, expected_speed
        )
        ibperf_reporting.record_path_gate(cvs_results_dict, bw_test, path_type, qp_count, verdicts, variant)


def _verify_enabled(config_dict):
    return re.search('True', config_dict.get('verify_bw', ''), re.I)


def _sweep_plan(config_dict, perf_test, path_type, node_pairs):
    """Yield ``(node_pairs, swapped)`` for each sweep: once normally, repeatedly under the acceptance profile.

    The acceptance profile gives each test ``acceptance.test_duration_s`` split equally across its paths,
    and swaps server and client roles halfway through each path.
    """
    if not acceptance_profile.is_acceptance(config_dict):
        yield list(node_pairs), False
        return
    duration_s, _ = acceptance_profile.sweep_duration(
        config_dict, key='test_duration_s', default=acceptance_profile.IBPERF_TEST_DURATION_S
    )
    slice_s = ibperf_acceptance.path_slice_s(duration_s, len(ibperf_lib.configured_path_types(config_dict)))
    log.info('Acceptance profile: %s on %s repeats its sweep for %.0f s', perf_test, path_type, slice_s)
    sweeps = 0
    for pairs, swapped in ibperf_acceptance.time_boxed_pairs(slice_s, node_pairs, clock=time.monotonic):
        sweeps += 1
        yield pairs, swapped
    log.info('Acceptance profile: %s on %s ran %d sweep(s)', perf_test, path_type, sweeps)


def _run_perf_sweep(
    orch, perf_test, path_type, config_dict, setup, qp_counts, node_pairs, run, store, record, verify_size
):
    """Run the configured sweep of one perftest on one path and hand every result to the callbacks.

    ``run(msg_size, qp_count, sweep_mode, node_pairs)`` returns one run's results, or ``{msg_size: results}``
    in ``all`` mode, where ``msg_size`` is None because one run walks every size. ``store(msg_size, qp_count,
    results)`` returns the value to record, which under the acceptance profile combines every sweep so far.
    ``record`` and ``verify_size`` take ``(msg_size, qp_count, results)``. Latency has no QP count, so it
    passes ``qp_counts=[None]``.
    """
    sweep_mode = ibperf_lib.configured_sweep_mode(config_dict)
    verify = _verify_enabled(config_dict)
    for sweep, (pairs, swapped) in enumerate(_sweep_plan(config_dict, perf_test, path_type, node_pairs)):
        roles = ' roles swapped' if swapped else ''
        log.info('%s on %s: sweep %d%s', perf_test, path_type, sweep, roles)
        for msg_size in [None] if sweep_mode == 'all' else config_dict['msg_size_list']:
            label = 'all message sizes' if msg_size is None else msg_size
            for qp_count in qp_counts:
                qp_label = '' if qp_count is None else f' and QP count {qp_count}'
                start_time = orch.all.exec('date +"%a %b %e %H:%M"', print_console=False)
                if setup.scan_dmesg:
                    orch.all.exec(
                        f'echo "Starting Test {perf_test} {path_type} for {label}{qp_label} sweep {sweep}{roles}"'
                        ' | sudo -n tee /dev/kmsg',
                        print_console=False,
                    )
                result = run(msg_size, qp_count, sweep_mode, pairs)
                by_size = result if sweep_mode == 'all' else {msg_size: result}
                for size, per_node in by_size.items():
                    record(size, qp_count, store(size, qp_count, per_node))
                end_time = orch.all.exec('date +"%a %b %e %H:%M"', print_console=False)
                if setup.scan_dmesg:
                    verify_dmesg_for_errors(orch.all, start_time, end_time, till_end_flag=True)
                if verify:
                    for size, per_node in by_size.items():
                        verify_size(size, qp_count, per_node)


def test_ib_bw_perf(
    orch, bw_test, config_dict, request, cvs_results_dict, ibperf_variant_config, node_pairing, path_type
):
    globals.error_list = []
    results = ib_bw_dict.setdefault(bw_test, {})[path_type] = {}
    setup = _perf_setup(orch, bw_test, config_dict, request, ibperf_variant_config)
    path_nodes = _path_nodes(setup.bck_nic_dict, path_type, node_pairing)

    def run(msg_size, qp_count, sweep_mode, pairs):
        return ibperf_lib.run_ib_perf_bw_test(
            orch,
            bw_test,
            setup.gpu_numa_dict,
            setup.gpu_nic_dict,
            path_nodes,
            setup.app_path,
            msg_size,
            setup.gid_index,
            qp_count,
            int(config_dict['port_no']),
            # -a walks every size with a fixed iteration count, so duration applies to list mode only.
            int(config_dict['duration']) if sweep_mode == 'list' else None,
            rocm_path=setup.rocm_path,
            use_dmabuf=setup.use_dmabuf,
            hip_dev_dict=setup.hip_dev_dict,
            node_pairs=pairs,
            path_type=path_type,
            sweep_mode=sweep_mode,
        )

    def store(size, qp_count, per_node):
        by_qp = results.setdefault(size, {})
        by_qp[qp_count] = ibperf_acceptance.keep_peak(by_qp.get(qp_count), per_node)
        return by_qp[qp_count]

    def record(size, qp_count, per_node):
        ibperf_reporting.record_bw_results(
            cvs_results_dict, bw_test, size, qp_count, per_node, ibperf_variant_config, path_type
        )

    def verify_size(size, qp_count, per_node):
        ibperf_lib.verify_expected_bw(bw_test, size, qp_count, per_node, config_dict.get('expected_results', {}))

    _run_perf_sweep(
        orch,
        bw_test,
        path_type,
        config_dict,
        setup,
        config_dict['qp_count_list'],
        node_pairing['pairs'],
        run,
        store,
        record,
        verify_size,
    )
    # Logged as each case ends, so an interrupted run keeps the peaks it already measured.
    for qp_count in config_dict['qp_count_list']:
        span = ibperf_acceptance.peak_range(results, qp_count)
        if span:
            log.info(
                '%s on %s qp=%s: peak %.2f to %.2f Gbps across %d GPU instances',
                bw_test,
                path_type,
                qp_count,
                span[1],
                span[2],
                span[0],
            )
    if _verify_enabled(config_dict) and bw_test == 'ib_write_bw':
        _gate_path_bars(orch, bw_test, path_type, config_dict, setup, results, cvs_results_dict, ibperf_variant_config)

    log.debug('ib_bw_dict: %s', ib_bw_dict)
    for err in node_pairing['errors']:
        fail_test(err)
    update_test_result()


def test_ib_lat_perf(
    orch, lat_test, config_dict, request, cvs_results_dict, ibperf_variant_config, node_pairing, path_type
):
    globals.error_list = []
    results = ib_lat_dict.setdefault(lat_test, {})[path_type] = {}
    setup = _perf_setup(orch, lat_test, config_dict, request, ibperf_variant_config)
    path_nodes = _path_nodes(setup.bck_nic_dict, path_type, node_pairing)

    def run(msg_size, _qp_count, sweep_mode, pairs):
        return ibperf_lib.run_ib_perf_lat_test(
            orch,
            lat_test,
            setup.gpu_numa_dict,
            setup.gpu_nic_dict,
            path_nodes,
            setup.app_path,
            msg_size,
            setup.gid_index,
            int(config_dict['port_no']),
            rocm_path=setup.rocm_path,
            use_dmabuf=setup.use_dmabuf,
            hip_dev_dict=setup.hip_dev_dict,
            node_pairs=pairs,
            path_type=path_type,
            sweep_mode=sweep_mode,
        )

    def store(size, _qp_count, per_node):
        results[size] = per_node
        return per_node

    def record(size, _qp_count, per_node):
        ibperf_reporting.record_lat_results(
            cvs_results_dict, lat_test, size, per_node, ibperf_variant_config, path_type
        )

    def verify_size(size, _qp_count, per_node):
        ibperf_lib.verify_expected_lat(lat_test, size, per_node, config_dict.get('expected_results', {}))

    _run_perf_sweep(
        orch, lat_test, path_type, config_dict, setup, [None], node_pairing['pairs'], run, store, record, verify_size
    )

    log.debug('ib_lat_dict: %s', ib_lat_dict)
    for err in node_pairing['errors']:
        fail_test(err)
    update_test_result()


def test_build_ib_bw_perf_chart():
    globals.error_list = []
    ibperf_lib.generate_ibperf_bw_chart(ib_bw_dict, excel_file='ib_bw_pps_perf.xlsx', dmabuf_dict=ib_dmabuf_dict)
    update_test_result()


def test_build_ib_lat_perf_chart():
    globals.error_list = []
    try:
        ibperf_lib.generate_ibperf_lat_chart(ib_lat_dict, excel_file='ib_lat_perf.xlsx', dmabuf_dict=ib_dmabuf_dict)
    except ValueError as exc:
        fail_test(str(exc))
    update_test_result()


def test_teardown_containers(orch, lifecycle):
    teardown_containers(orch, lifecycle)
