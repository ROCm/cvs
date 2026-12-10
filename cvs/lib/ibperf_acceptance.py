'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Time-boxing for the ibperf acceptance profile: each test spends its guide duration across the paths,
repeating perftest -a sweeps, with server and client roles swapped halfway through each path.
'''

import math
import time


def path_slice_s(test_duration_s, path_count):
    """Seconds each path gets when one test's duration is split equally across ``path_count`` paths."""
    if path_count < 1:
        raise ValueError(f'path_count must be at least 1, got {path_count}')
    return test_duration_s / path_count


def swapped_pairs(node_pairs):
    """The same pairs with server and client exchanged, so each NIC is also measured in the other role."""
    return [(client, server) for server, client in node_pairs]


def time_boxed_pairs(slice_s, node_pairs, clock=time.monotonic):
    """Yield ``(pairs, swapped)`` once per sweep until ``slice_s`` seconds have passed since the first.

    The first sweep always runs. Sweeps that start in the second half of the slice use swapped roles,
    covering the guide's send and receive runs for each interface.
    """
    start = clock()
    sweeps = 0
    while True:
        elapsed = clock() - start
        if sweeps and elapsed >= slice_s:
            return
        swapped = elapsed >= slice_s / 2
        yield (swapped_pairs(node_pairs) if swapped else list(node_pairs)), swapped
        sweeps += 1


def _bw(result):
    try:
        value = float((result or {}).get('bw'))
    except (TypeError, ValueError):
        return math.nan
    return value


def keep_peak(best, per_node):
    """Merge one sweep's ``{node: {instance: {'bw': ...}}}`` into ``best``, keeping each instance's highest bw.

    The guide passes a path when it reaches the bar at some point during the test, so the peak over all
    sweeps is what the bar is compared with. A result with an unreadable bw never replaces a readable one,
    and is kept only when the instance has nothing else, so the bar check still reports it.
    """
    merged = {node: dict(instances) for node, instances in (best or {}).items()}
    for node, instances in (per_node or {}).items():
        node_best = merged.setdefault(node, {})
        for instance, result in instances.items():
            current = node_best.get(instance)
            new_bw, current_bw = _bw(result), _bw(current)
            # Negating >= lets a finite value replace an unreadable current value (NaN).
            # The finite check prevents an unreadable new value from replacing a readable one.
            if current is None or (math.isfinite(new_bw) and not (current_bw >= new_bw)):
                node_best[instance] = result
    return merged


def peak_range(results_by_size, qp_count):
    """Return ``(instances, lowest peak, highest peak)`` in Gbps for one QP count, or None without readable bw.

    ``results_by_size`` is ``{msg_size: {qp_count: {node: {instance: {'bw': ...}}}}}``. Each GPU instance's
    peak is its highest bw over every size; the range spans those peaks.
    """
    peaks = {}
    for per_qp in (results_by_size or {}).values():
        for node, instances in ((per_qp or {}).get(qp_count) or {}).items():
            for instance, result in instances.items():
                bw = _bw(result)
                if math.isfinite(bw) and bw > peaks.get((node, instance), -math.inf):
                    peaks[(node, instance)] = bw
    if not peaks:
        return None
    return len(peaks), min(peaks.values()), max(peaks.values())


__all__ = ['keep_peak', 'path_slice_s', 'peak_range', 'swapped_pairs', 'time_boxed_pairs']
