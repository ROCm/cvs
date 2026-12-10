"""Step-time and loss-curve statistics of the in-container LLM trainer; standard library only."""

import math


def percentile(values, pct):
    """Linear-interpolated percentile, matching numpy's default method."""
    ordered = sorted(float(v) for v in values)
    rank = (len(ordered) - 1) * pct / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def loss_decreased(losses, minimum_points):
    """Whether the least-squares slope of ``losses`` is finite and negative."""
    if len(losses) < minimum_points or not all(math.isfinite(v) for v in losses):
        return False
    x_mean = (len(losses) - 1) / 2.0
    y_mean = sum(losses) / len(losses)
    numerator = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(losses))
    denominator = sum((i - x_mean) ** 2 for i in range(len(losses)))
    return denominator > 0 and numerator / denominator < 0


def perplexity(eval_loss):
    """exp(mean token cross-entropy), capped so a diverged run stays finite."""
    return math.exp(min(eval_loss, 700.0))


def milestone_losses(loss_series, milestones):
    """``loss_step_<n>`` for every milestone step the sampled series holds."""
    by_step = {point["step"]: point["loss"] for point in loss_series}
    return {f"loss_step_{step}": by_step[step] for step in milestones if step in by_step}


def target_point(loss_series, evaluations, train_loss=None, eval_loss=None):
    """First sample at which every configured loss target holds, or None.

    An unset target is not a criterion and a target never reached yields None,
    so an uncalibrated target can neither gate nor mislead. With both targets
    set, the later of the two points counts.
    """
    if train_loss is None and eval_loss is None:
        return None
    candidates = []
    if train_loss is not None:
        candidates.append(next((p for p in loss_series if p["loss"] <= train_loss), None))
    if eval_loss is not None:
        candidates.append(next((e for e in evaluations if e["eval_loss"] <= eval_loss), None))
    if any(candidate is None for candidate in candidates):
        return None
    return max(candidates, key=lambda candidate: candidate["step"])
