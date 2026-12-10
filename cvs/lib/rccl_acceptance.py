'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Time-boxed RCCL acceptance sweep: cycle scheduling, the bus-bandwidth shape check and the run summary.
'''

import time
from pathlib import Path

from cvs.lib.rccl_lib import RcclJob

MONOTONIC_CHECK = 'busbw_monotonic'
DEFAULT_MONOTONIC_TOLERANCE_PCT = 5.0
# RCCL switches algorithm and protocol below this size, so dips there are recorded but not gated.
DEFAULT_MONOTONIC_GATE_MIN_SIZE = 1 << 30


class SweepSchedule:
    """Decides whether another collective fits before the sweep's deadline.

    The first cycle always runs every collective, so each one has at least one result. After that a
    collective starts only if its previous run time still fits, so the sweep ends close to the
    deadline instead of overrunning it by a whole collective.
    """

    def __init__(self, duration_s, clock=time.monotonic):
        self.duration_s = duration_s
        self._clock = clock
        self._start = clock()
        self._last_run_s = {}

    def elapsed(self):
        return self._clock() - self._start

    def should_start(self, collective, cycle):
        if cycle == 0:
            return True
        return self.elapsed() + self._last_run_s.get(collective, 0.0) <= self.duration_s

    def record(self, collective, seconds):
        self._last_run_s[collective] = seconds


def _series_key(row):
    return (row.get('name'), row.get('type'), row.get('inPlace'))


def monotonic_violations(rows, tolerance_pct=DEFAULT_MONOTONIC_TOLERANCE_PCT):
    """Points where bus bandwidth falls below the best smaller size by more than ``tolerance_pct``.

    Each (collective, dtype, in-place) series is checked on its own. Comparing with the running
    maximum, not just the previous size, also catches a slow decline made of steps that are each
    within tolerance. A flat tail, where the links saturate, passes.
    """
    series = {}
    for row in rows or []:
        if row.get('size') is None or row.get('busBw') is None:
            continue
        series.setdefault(_series_key(row), []).append((int(row['size']), float(row['busBw'])))
    floor = 1.0 - tolerance_pct / 100.0
    violations = []
    # rccl-tests reports inPlace as an int or a string depending on the version, so compare keys as strings
    # to keep a mixed set sortable.
    for (name, dtype, in_place), points in sorted(series.items(), key=lambda item: tuple(str(k) for k in item[0])):
        best_size, best_bw = None, None
        for size, bus_bw in sorted(points):
            if best_bw is not None and bus_bw < best_bw * floor:
                violations.append(
                    {
                        'collective': name,
                        'dtype': dtype,
                        'in_place': in_place,
                        'size': size,
                        'bus_bw': bus_bw,
                        'best_size': best_size,
                        'best_bus_bw': best_bw,
                    }
                )
            if best_bw is None or bus_bw > best_bw:
                best_size, best_bw = size, bus_bw
    return violations


def _violation_message(v, tolerance_pct):
    placement = 'in-place' if str(v['in_place']) in ('1', 'True', 'true') else 'out-of-place'
    return (
        f'{v["collective"]} {v["dtype"]} {placement}: bus bandwidth fell to {v["bus_bw"]:.2f} GB/s '
        f'at {v["size"]} bytes, below {v["best_bus_bw"]:.2f} GB/s at {v["best_size"]} bytes '
        f'by more than {tolerance_pct:g}%'
    )


def monotonic_check(
    rows,
    tolerance_pct=DEFAULT_MONOTONIC_TOLERANCE_PCT,
    gate_min_size=DEFAULT_MONOTONIC_GATE_MIN_SIZE,
):
    """Return (verdicts, recorded): verdicts in the RcclVerifier shape for sizes from ``gate_min_size`` up,
    and messages for dips below it, which are reported without failing the run.

    The verdicts are one pass, or one fail per gated point that broke the shape.
    """
    violations = monotonic_violations(rows, tolerance_pct)
    gated = [v for v in violations if v['size'] >= gate_min_size]
    recorded = [_violation_message(v, tolerance_pct) for v in violations if v['size'] < gate_min_size]
    if not gated:
        verdicts = [
            {
                'check': MONOTONIC_CHECK,
                'size': None,
                'dtype': None,
                'actual': None,
                'threshold': None,
                'unit': None,
                'status': 'pass',
                'message': '',
            }
        ]
        return verdicts, recorded
    verdicts = [
        {
            'check': MONOTONIC_CHECK,
            'size': v['size'],
            'dtype': v['dtype'],
            'actual': v['bus_bw'],
            'threshold': v['best_bus_bw'],
            'unit': 'GB/s',
            'status': 'fail',
            'message': _violation_message(v, tolerance_pct),
        }
        for v in gated
    ]
    return verdicts, recorded


def monotonic_tolerance(config):
    """``acceptance.monotonic_tolerance_pct``: allowed fall below the best smaller size, in percent."""
    value = (config.get('acceptance') or {}).get('monotonic_tolerance_pct', DEFAULT_MONOTONIC_TOLERANCE_PCT)
    try:
        tolerance = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'acceptance.monotonic_tolerance_pct must be a number, got {value!r}') from exc
    if not 0 <= tolerance < 100:
        raise ValueError(f'acceptance.monotonic_tolerance_pct must be from 0 to below 100, got {tolerance}')
    return tolerance


def monotonic_gate_min_size(config):
    """``acceptance.monotonic_gate_min_size``: smallest message size, in bytes, the shape check gates."""
    value = (config.get('acceptance') or {}).get('monotonic_gate_min_size', DEFAULT_MONOTONIC_GATE_MIN_SIZE)
    try:
        size = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f'acceptance.monotonic_gate_min_size must be a whole number of bytes, got {value!r}') from exc
    if size < 0:
        raise ValueError(f'acceptance.monotonic_gate_min_size must not be negative, got {size}')
    return size


def cycle_result_file(base_path, cycle):
    """Per-cycle result base path, so each cycle keeps its own rccl-tests JSON files."""
    return str(RcclJob.derived_json_path(Path(base_path), f'cycle{cycle:03d}'))


def sweep_summary(duration_s, overridden, elapsed_s, runs, stopped_reason):
    """JSON-ready summary of the sweep: target, actual time, cycles and every collective run."""
    cycles = sorted({run['cycle'] for run in runs})
    return {
        'target_duration_s': duration_s,
        'duration_overridden': overridden,
        'elapsed_s': round(elapsed_s, 1),
        'cycles_started': len(cycles),
        'collective_runs': len(runs),
        'failed_runs': sum(1 for run in runs if run['status'] != 'pass'),
        'stopped_reason': stopped_reason,
        'runs': runs,
    }


__all__ = [
    'DEFAULT_MONOTONIC_GATE_MIN_SIZE',
    'DEFAULT_MONOTONIC_TOLERANCE_PCT',
    'MONOTONIC_CHECK',
    'SweepSchedule',
    'cycle_result_file',
    'monotonic_check',
    'monotonic_gate_min_size',
    'monotonic_tolerance',
    'monotonic_violations',
    'sweep_summary',
]
