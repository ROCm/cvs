"""Shape PyTorch training per-sweep results for the shared training Run Deck."""

import math

from cvs.lib.training.pytorch_common.config import METRIC_PREFIX


def sweep_record(variant_config, sweep_name):
    """The variant's sweep named ``sweep_name``, or None when it has no such sweep."""
    getter = getattr(variant_config, "sweep", None)
    if not callable(getter):
        return None
    try:
        return getter(sweep_name)
    except (KeyError, TypeError, ValueError):
        return None


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _flat_metrics(actuals, metrics):
    out = {}
    for short, _unit in metrics:
        value = (actuals or {}).get(METRIC_PREFIX + short)
        if _finite(value):
            out[short] = [str(value)]
    return out


def _loss_curve(points):
    curve = []
    for point in points or []:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        step, loss = point[0], point[1]
        if _finite(step) and _finite(loss):
            curve.append([int(step), float(loss)])
    return curve


def flat_train_res(training_results, metrics, loss_series=None):
    """Build the flat ``train_res_dict`` the training Run Deck consumes.

    ``training_results[sweep_name]`` is ``{host: {training.<metric>: value}}`` and
    ``metrics`` the suite's ``(short, unit)`` pairs. Every host reads the same
    rank-zero artifact, and the metric stage fails a sweep whose hosts disagree,
    so the first host stands for the cell. Loss samples from
    ``loss_series[sweep_name]`` become ``_loss_curve``.
    """
    flat = {}
    series = loss_series or {}
    for name, host_results in (training_results or {}).items():
        if not isinstance(host_results, dict) or not host_results:
            continue
        actuals = next(iter(host_results.values()))
        if not isinstance(actuals, dict):
            continue
        combo = _flat_metrics(actuals, metrics)
        curve = _loss_curve(series.get(name))
        if curve:
            combo["_loss_curve"] = curve
        flat[name] = combo
    return flat
