"""Calibration diagnostics computed on rows that did not fit the calibrator.

Two ways to estimate a calibration intercept are kept apart.

Intercept-only recalibration with a fixed offset: the log odds of the
prediction enter with slope fixed at one, ``logit P(y = 1) = a + z``, where
``z = logit(clip(p))``. The estimate ``a`` solves ``sum(p_a) = sum(y)``. It
measures calibration in the large: the shift in log odds that equates the
mean prediction and the observed frequency. ``a = 0`` means no shift.

Joint estimation: ``logit P(y = 1) = a + b * z`` with both free. ``b`` is
the calibration slope. ``b < 1`` means the predictions are too extreme (the
fitted log odds should be shrunk toward the center), ``b > 1`` means they
are not extreme enough. When ``b`` differs from one, ``a`` is the log odds
shift at ``z = 0`` and is not a calibration-in-the-large statement, so the
two intercepts are not interchangeable.

Both fits are unpenalized maximum likelihood. The standard errors of the
joint fit are model-based: they treat the outcomes as independent Bernoulli
draws given the predictions and the logit-linear form as the model. They are
descriptive. Bootstrap intervals elsewhere are conditional on the fixed
predictions.

Expected calibration error is the weighted mean absolute gap between the
mean prediction and the observed frequency across bins:
``ECE = sum_k (n_k / n) |mean(y_k) - mean(p_k)|``. It depends on the binning
convention. Equal-frequency bins use sample quantile edges with duplicate
edges merged, so tied predictions stay in one bin and the bin count can fall
below the requested number. Equal-width bins use fixed edges on ``[0, 1]``
and leave sparse bins at high probabilities. The statistic is biased upward
in finite samples because each bin mean carries sampling noise, and a coarser
partition can hide miscalibration that a finer one shows. It is a
descriptive summary and not a test.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from credit_risk.calibration.calibrators import logit
from credit_risk.statistics.inference import wilson_interval

__all__ = [
    "calibration_intercept",
    "calibration_line",
    "calibration_summary",
    "expected_calibration_error",
    "reliability_table",
    "tie_summary",
]

INTERCEPT_SEARCH = 30.0


def _pair(y: Sequence[int] | np.ndarray, p: Sequence[float] | np.ndarray):
    outcome = np.asarray(y, dtype=float)
    probability = np.asarray(p, dtype=float)
    if outcome.ndim != 1 or outcome.shape != probability.shape or outcome.size == 0:
        raise ValueError("outcome and probability must be equal-length one-dimensional sequences")
    if not np.isin(outcome, (0.0, 1.0)).all():
        raise ValueError("outcome must be coded 0 or 1")
    if not np.isfinite(probability).all() or probability.min() < 0.0 or probability.max() > 1.0:
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    return outcome, probability


def calibration_intercept(y: Sequence[int] | np.ndarray, p: Sequence[float] | np.ndarray) -> float:
    """Fixed-offset intercept: the shift ``a`` with ``sum(expit(a + z)) = sum(y)``.

    Returns ``nan`` when no finite solution exists, which happens when every
    outcome is of one class.
    """
    outcome, probability = _pair(y, p)
    z = logit(probability)
    target = float(outcome.sum())
    if target <= 0.0 or target >= outcome.size:
        return math.nan

    def gap(a: float) -> float:
        return float(expit(a + z).sum() - target)

    low, high = -INTERCEPT_SEARCH, INTERCEPT_SEARCH
    if gap(low) > 0.0 or gap(high) < 0.0:
        return math.nan
    return float(brentq(gap, low, high, xtol=1e-12, rtol=1e-12))


def calibration_line(
    y: Sequence[int] | np.ndarray, p: Sequence[float] | np.ndarray
) -> dict[str, float]:
    """Joint intercept and slope of ``logit P(y = 1) = a + b * logit(p)``, by Newton's method.

    The result carries model-based standard errors. A degenerate design (a
    constant prediction) or a singular information matrix returns ``nan``.
    """
    outcome, probability = _pair(y, p)
    z = logit(probability)
    nan = {
        "intercept": math.nan,
        "slope": math.nan,
        "intercept_se": math.nan,
        "slope_se": math.nan,
    }
    if float(np.std(z)) < 1e-10 or outcome.min() == outcome.max():
        return nan
    design = np.column_stack([np.ones_like(z), z])
    theta = np.array([0.0, 1.0])
    info = np.eye(2)
    for _ in range(100):
        mu = expit(design @ theta)
        gradient = design.T @ (outcome - mu)
        weights = mu * (1.0 - mu)
        info = design.T @ (design * weights[:, None])
        try:
            step = np.linalg.solve(info, gradient)
        except np.linalg.LinAlgError:
            return nan
        # Step halving keeps the log likelihood from decreasing on a poor start.
        scale = 1.0
        current = _loglik(design, outcome, theta)
        while scale > 1e-8 and _loglik(design, outcome, theta + scale * step) < current - 1e-12:
            scale /= 2.0
        theta = theta + scale * step
        if float(np.max(np.abs(scale * step))) < 1e-10:
            break
    mu = expit(design @ theta)
    info = design.T @ (design * (mu * (1.0 - mu))[:, None])
    try:
        covariance = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return nan
    return {
        "intercept": float(theta[0]),
        "slope": float(theta[1]),
        "intercept_se": float(math.sqrt(covariance[0, 0])),
        "slope_se": float(math.sqrt(covariance[1, 1])),
    }


def _loglik(design: np.ndarray, outcome: np.ndarray, theta: np.ndarray) -> float:
    eta = design @ theta
    return float(np.sum(outcome * eta - np.logaddexp(0.0, eta)))


def _bin_index(p: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if n_bins < 1:
        raise ValueError("n_bins must be at least one")
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        if edges.size < 2:
            return np.zeros(p.size, dtype=int)
        return np.searchsorted(edges[1:-1], p, side="right")
    if strategy == "width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        return np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, n_bins - 1)
    raise ValueError("strategy must be 'quantile' or 'width'")


def reliability_table(
    y: Sequence[int] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    strategy: str = "quantile",
) -> list[dict[str, float | int]]:
    """Per-bin counts, mean prediction, observed frequency, and a Wilson 95% interval.

    The Wilson interval treats the bin's outcomes as independent Bernoulli
    draws with a common rate. It is descriptive and does not account for the
    selection of the bin edges from the same predictions.
    """
    outcome, probability = _pair(y, p)
    index = _bin_index(probability, n_bins, strategy)
    rows: list[dict[str, float | int]] = []
    for bin_id in np.unique(index):
        member = index == bin_id
        count = int(member.sum())
        events = int(outcome[member].sum())
        low, high = wilson_interval(events, count)
        rows.append(
            {
                "bin": int(bin_id),
                "n": count,
                "n_default": events,
                "mean_predicted": float(probability[member].mean()),
                "observed_rate": events / count,
                "observed_low": float(low),
                "observed_high": float(high),
                "predicted_min": float(probability[member].min()),
                "predicted_max": float(probability[member].max()),
            }
        )
    return rows


def expected_calibration_error(
    y: Sequence[int] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    strategy: str = "quantile",
) -> float:
    """``sum_k (n_k / n) |observed_k - predicted_k|`` under the stated binning."""
    outcome, probability = _pair(y, p)
    index = _bin_index(probability, n_bins, strategy)
    total = 0.0
    for bin_id in np.unique(index):
        member = index == bin_id
        total += member.sum() * abs(outcome[member].mean() - probability[member].mean())
    return float(total / outcome.size)


def calibration_summary(
    y: Sequence[int] | np.ndarray, p: Sequence[float] | np.ndarray
) -> dict[str, float]:
    """Mean prediction, observed prevalence, observed-to-expected ratio, and both intercepts."""
    outcome, probability = _pair(y, p)
    expected = float(probability.sum())
    line = calibration_line(outcome, probability)
    return {
        "mean_predicted": float(probability.mean()),
        "observed_prevalence": float(outcome.mean()),
        "observed_to_expected": float(outcome.sum() / expected) if expected > 0 else math.nan,
        "intercept_fixed_offset": calibration_intercept(outcome, probability),
        "intercept_joint": line["intercept"],
        "slope_joint": line["slope"],
        "intercept_joint_se": line["intercept_se"],
        "slope_joint_se": line["slope_se"],
        "ece_10_quantile": expected_calibration_error(outcome, probability),
    }


def tie_summary(p: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    """Distinct values and the share of rows in the largest group of exactly equal values."""
    values = np.asarray(p, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("probabilities must be a non-empty one-dimensional sequence")
    _unique, counts = np.unique(values, return_counts=True)
    return {
        "n_distinct": int(counts.size),
        "largest_tie_count": int(counts.max()),
        "largest_tie_share": float(counts.max() / values.size),
        "share_in_tied_groups": float(counts[counts > 1].sum() / values.size),
    }
