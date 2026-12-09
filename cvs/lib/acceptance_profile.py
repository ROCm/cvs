'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Opt-in acceptance profile: pins the AMD Instinct System Acceptance guide's values over a suite config.

A config opts in with ``"profile": "acceptance"``. Pinned keys take the guide's value; a config that sets
a pinned key to anything else fails, so an acceptance run cannot silently drift from the guide.
Keys the profile does not pin (install paths, environment, timeouts) stay configurable.
'''

import copy
import os

from cvs.lib import globals

log = globals.log

PROFILE_KEY = 'profile'
ACCEPTANCE = 'acceptance'

# AMD Instinct System Acceptance guide, multi-node RCCL: "Run the following tests on the full cluster ...
# for a total duration of 10 hours".
RCCL_GUIDE_COLLECTIVES = (
    'all_reduce_perf',
    'all_gather_perf',
    'scatter_perf',
    'gather_perf',
    'reduce_scatter_perf',
    'sendrecv_perf',
    'alltoall_perf',
    'alltoallv_perf',
)
RCCL_SWEEP_DURATION_S = 36000

# AMD Instinct System Acceptance guide, OFED performance tests: "Run the following tests for a total duration
# of 2 hours each ... Testing should include GPU-to-adjacent-NIC pairs, NIC-to-NIC (through switch), and
# GPU-to-GPU (through switch)". Commands are ib_write_bw -x 3 -a -b -F --report_gbits with the default QP count.
IBPERF_GUIDE_BW_TESTS = ('ib_write_bw', 'ib_send_bw')
IBPERF_GUIDE_LAT_TESTS = ('ib_write_lat', 'ib_send_lat', 'ib_read_lat')
IBPERF_GUIDE_PATH_TYPES = ('loopback', 'nic_switch_nic', 'gpu_switch_gpu')
# ib_write_bw pass bars from the guide, in Gbps per 400G NIC.
IBPERF_GUIDE_PATH_BARS = {
    'loopback': {'400000': '390'},
    'nic_switch_nic': {'400000': '770'},
    'gpu_switch_gpu': {'400000': '770'},
}
IBPERF_TEST_DURATION_S = 7200

# Shortens a run for hardware smoke tests; such a run is reported as not guide-conformant.
DURATION_OVERRIDE_ENV = 'CVS_ACCEPTANCE_DURATION_OVERRIDE_S'


class AcceptanceProfileError(ValueError):
    """The config cannot run under the acceptance profile."""


def profile_name(config):
    """The config's profile, lower-cased; '' when the key is absent or empty."""
    return str((config or {}).get(PROFILE_KEY) or '').strip().lower()


def is_acceptance(config):
    """True when the config opts in to the acceptance profile; an unknown profile name is an error."""
    name = profile_name(config)
    if name and name != ACCEPTANCE:
        raise AcceptanceProfileError(f'Unknown {PROFILE_KEY} {name!r}; the only supported value is {ACCEPTANCE!r}')
    return name == ACCEPTANCE


def rccl_pins(node_count):
    """Guide values the RCCL acceptance sweep pins, keyed by config path."""
    return {
        ('mpi_params', 'no_of_nodes'): str(node_count),
        ('rccl_test_params', 'rccl_collective'): list(RCCL_GUIDE_COLLECTIVES),
        ('rccl_test_params', 'start_msg_size'): '8',
        # The guide sweeps to 8G; 16G shows that bus bandwidth saturates rather than falls.
        ('rccl_test_params', 'end_msg_size'): '16g',
        ('rccl_test_params', 'step_function'): '2',
        ('rccl_test_params', 'threads_per_gpu'): '1',
        ('rccl_test_params', 'no_of_cycles'): '1',
        # The guide's bars are two-node figures; a full-cluster sweep gates on cluster-wide failures instead.
        ('cvs_params', 'verify_bus_bw'): 'False',
        ('cvs_params', 'verify_bw_dip'): 'False',
        ('cvs_params', 'verify_lat_dip'): 'False',
        ('acceptance', 'duration_s'): str(RCCL_SWEEP_DURATION_S),
    }


def _normalize(value):
    if isinstance(value, dict):
        return {_normalize(key): _normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return str(value).strip().lower()


def _lookup(config, path):
    node = config
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return False, None
        node = node[key]
    return True, node


def _assign(config, path, value):
    node = config
    for key in path[:-1]:
        child = node.get(key)
        if not isinstance(child, dict):
            child = {}
            node[key] = child
        node = child
    node[path[-1]] = value


def apply_pins(config, pins):
    """Return a copy of ``config`` with ``pins`` applied; raise listing every key set to another value."""
    conflicts = []
    for path, pinned in pins.items():
        present, value = _lookup(config, path)
        if present and _normalize(value) != _normalize(pinned):
            conflicts.append(f'{".".join(path)} is {value!r}; the acceptance profile requires {pinned!r}')
    if conflicts:
        raise AcceptanceProfileError(
            'Config conflicts with the acceptance profile. Remove these keys or set them to the profile value:\n  '
            + '\n  '.join(conflicts)
        )
    pinned_config = copy.deepcopy(config)
    for path, pinned in pins.items():
        _assign(pinned_config, path, copy.deepcopy(pinned))
    return pinned_config


def apply_rccl_profile(config, node_count):
    """Pin the RCCL acceptance sweep values; the config must opt in with the acceptance profile."""
    if not is_acceptance(config):
        raise AcceptanceProfileError(
            f'The RCCL acceptance sweep needs "{PROFILE_KEY}": "{ACCEPTANCE}" in the rccl config; '
            'start from rccl/rccl_acceptance_config.json'
        )
    if node_count < 2:
        raise AcceptanceProfileError(f'The RCCL acceptance sweep runs on the full cluster; got {node_count} node(s)')
    return apply_pins(config, rccl_pins(node_count))


def ibperf_pins():
    """Guide values the ibperf acceptance profile pins, keyed by config path."""
    return {
        ('ib_bw_test_list',): list(IBPERF_GUIDE_BW_TESTS),
        ('ib_lat_test_list',): list(IBPERF_GUIDE_LAT_TESTS),
        ('path_type_list',): list(IBPERF_GUIDE_PATH_TYPES),
        ('path_bars',): copy.deepcopy(IBPERF_GUIDE_PATH_BARS),
        ('sweep_mode',): 'all',
        ('qp_count_list',): ['1'],
        ('verify_bw',): 'True',
        ('acceptance', 'test_duration_s'): str(IBPERF_TEST_DURATION_S),
    }


def apply_ibperf_profile(config):
    """Pin the ibperf acceptance values when the config opts in; return any other config unchanged."""
    if not is_acceptance(config):
        return config
    return apply_pins(config, ibperf_pins())


def sweep_duration(config, environ=None, key='duration_s', default=RCCL_SWEEP_DURATION_S):
    """Return (seconds, overridden) for ``acceptance.<key>``.

    The override env var shortens a run and marks it non-conformant.
    """
    environ = os.environ if environ is None else environ
    duration = int((config.get('acceptance') or {}).get(key, default))
    override = str(environ.get(DURATION_OVERRIDE_ENV, '') or '').strip()
    if not override:
        return duration, False
    try:
        seconds = int(override)
    except ValueError as exc:
        raise AcceptanceProfileError(
            f'{DURATION_OVERRIDE_ENV} must be a whole number of seconds, got {override!r}'
        ) from exc
    if seconds <= 0:
        raise AcceptanceProfileError(f'{DURATION_OVERRIDE_ENV} must be positive, got {seconds}')
    log.warning(
        '%s=%d shortens the acceptance run from %d s; the result is not a guide-conformant acceptance run',
        DURATION_OVERRIDE_ENV,
        seconds,
        duration,
    )
    return seconds, True


__all__ = [
    'ACCEPTANCE',
    'IBPERF_GUIDE_BW_TESTS',
    'IBPERF_GUIDE_LAT_TESTS',
    'IBPERF_GUIDE_PATH_BARS',
    'IBPERF_GUIDE_PATH_TYPES',
    'IBPERF_TEST_DURATION_S',
    'apply_ibperf_profile',
    'ibperf_pins',
    'AcceptanceProfileError',
    'DURATION_OVERRIDE_ENV',
    'PROFILE_KEY',
    'RCCL_GUIDE_COLLECTIVES',
    'RCCL_SWEEP_DURATION_S',
    'apply_pins',
    'apply_rccl_profile',
    'is_acceptance',
    'profile_name',
    'rccl_pins',
    'sweep_duration',
]
