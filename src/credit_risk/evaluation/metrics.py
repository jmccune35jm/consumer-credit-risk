"""Proper scores and descriptive classification counts.

No calibrator is fit in this module.

Logarithmic loss is the selection score. It is the negative of the mean
Bernoulli log likelihood. The Brier score is the mean squared error of the
probability. ROC AUC and average precision are rank summaries. Accuracy at
one half is computed and is not a selection score.

Probabilities used in the logarithmic loss are clipped to
``[1e-15, 1 - 1e-15]`` so a probability of zero or one cannot make the
score infinite. The Brier score uses the unclipped probability and rejects
a value outside ``[0, 1]``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SCHEDULED_PHASE = "Model evaluation and calibration"
IMPLEMENTATION_STATUS = "development_oof_metrics"
PROBABILITY_CLIP = 1e-15
CONVENTIONAL_CUTOFF = 0.5
AVERAGE_PRECISION_DEFINITION = (
    "step-wise sum of (R_k - R_{k-1}) P_k over distinct score thresholds, "
    "as in scikit-learn; tied scores enter together"
)

__all__ = [
    "AVERAGE_PRECISION_DEFINITION",
    "CONVENTIONAL_CUTOFF",
    "IMPLEMENTATION_STATUS",
    "PROBABILITY_CLIP",
    "SCHEDULED_PHASE",
    "average_precision",
    "brier_score",
    "classification_at_cutoff",
    "clip_probability",
    "logarithmic_loss",
    "roc_auc",
    "score_bundle",
]


def clip_probability(probability: Sequence[float] | np.ndarray) -> np.ndarray:
    """Clip finite probabilities into the open unit interval used by the log loss."""
    values = np.asarray(probability, dtype=float)
    if values.ndim != 1:
        raise ValueError("probabilities must be a one-dimensional sequence")
    if not np.isfinite(values).all():
        raise ValueError("probabilities must be finite")
    return np.clip(values, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)


def _binary(y: Sequence[int] | np.ndarray, *, name: str = "y") -> np.ndarray:
    outcome = np.asarray(y)
    if outcome.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if outcome.size == 0:
        raise ValueError(f"{name} must contain at least one row")
    if not np.isin(outcome, (0, 1)).all():
        raise ValueError(f"{name} must be coded 0 or 1")
    return outcome.astype(float, copy=False)


def logarithmic_loss(
    y: Sequence[int] | np.ndarray, probability: Sequence[float] | np.ndarray
) -> float:
    """Mean Bernoulli logarithmic loss after clipping the probability."""
    outcome = _binary(y)
    predicted = clip_probability(probability)
    if outcome.shape != predicted.shape:
        raise ValueError("y and probability must have the same length")
    contribution = outcome * np.log(predicted) + (1.0 - outcome) * np.log(1.0 - predicted)
    return float(-np.mean(contribution))


def brier_score(y: Sequence[int] | np.ndarray, probability: Sequence[float] | np.ndarray) -> float:
    """Mean squared difference between the probability and the outcome."""
    outcome = _binary(y)
    predicted = np.asarray(probability, dtype=float)
    if predicted.shape != outcome.shape:
        raise ValueError("y and probability must have the same length")
    if not np.isfinite(predicted).all() or np.any(predicted < 0.0) or np.any(predicted > 1.0):
        raise ValueError("Brier score requires probabilities in [0, 1]")
    return float(np.mean((predicted - outcome) ** 2))


def roc_auc(y: Sequence[int] | np.ndarray, score: Sequence[float] | np.ndarray) -> float:
    """Area under the ROC curve, with tie ranks averaged.

    The value is the Mann-Whitney probability that a randomly chosen
    default ranks above a randomly chosen non-default, plus one half when
    the scores are tied.
    """
    outcome = _binary(y)
    ranks = _average_ranks(score, outcome.size)
    n_pos = float(outcome.sum())
    n_neg = float(outcome.size) - n_pos
    if n_pos == 0.0 or n_neg == 0.0:
        raise ValueError("ROC AUC requires both outcome classes")
    positive_ranks = float(ranks[outcome == 1.0].sum())
    return (positive_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def average_precision(y: Sequence[int] | np.ndarray, score: Sequence[float] | np.ndarray) -> float:
    """Average precision, ``sum_k (R_k - R_{k-1}) P_k``, over distinct score thresholds.

    This is the step-wise definition used by scikit-learn, not an
    interpolated area. Accounts with the same score enter the ranking
    together, so the value does not depend on the order of the input rows.
    A constant score therefore returns the prevalence. An earlier version of
    this function broke ties by row order, which let a tied score look
    better than the prevalence by an arbitrary amount.
    """
    outcome = _binary(y)
    values = _as_score(score, outcome.size)
    n_pos = float(outcome.sum())
    if n_pos == 0.0:
        raise ValueError("average precision requires at least one default")
    order = np.argsort(-values, kind="mergesort")
    ordered_scores = values[order]
    ordered = outcome[order]
    last_of_tie = np.append(np.flatnonzero(np.diff(ordered_scores) != 0.0), ordered.size - 1)
    true_positive = np.cumsum(ordered)[last_of_tie]
    predicted = (last_of_tie + 1).astype(float)
    precision = true_positive / predicted
    recall = true_positive / n_pos
    previous_recall = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - previous_recall) * precision))


def classification_at_cutoff(
    y: Sequence[int] | np.ndarray,
    probability: Sequence[float] | np.ndarray,
    *,
    cutoff: float = CONVENTIONAL_CUTOFF,
) -> dict[str, float | int | None]:
    """Counts at a fixed cutoff. These quantities do not select a model.

    Precision and F1 are null when the cutoff predicts no defaults.
    Specificity is null when the sample has no non-defaults.
    """
    outcome = _binary(y)
    predicted_probability = np.asarray(probability, dtype=float)
    if predicted_probability.shape != outcome.shape:
        raise ValueError("y and probability must have the same length")
    if not 0.0 <= float(cutoff) <= 1.0:
        raise ValueError("cutoff must lie in [0, 1]")
    predicted = predicted_probability >= cutoff
    actual = outcome == 1.0
    true_positive = int(np.count_nonzero(predicted & actual))
    false_positive = int(np.count_nonzero(predicted & ~actual))
    true_negative = int(np.count_nonzero(~predicted & ~actual))
    false_negative = int(np.count_nonzero(~predicted & actual))
    precision = _ratio(true_positive, true_positive + false_positive)
    sensitivity = _ratio(true_positive, true_positive + false_negative)
    specificity = _ratio(true_negative, true_negative + false_positive)
    if precision is None or sensitivity is None or precision + sensitivity == 0.0:
        f1 = None
    else:
        f1 = 2.0 * precision * sensitivity / (precision + sensitivity)
    return {
        "cutoff": float(cutoff),
        "accuracy": (true_positive + true_negative) / float(outcome.size),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "predicted_defaults": true_positive + false_positive,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


def score_bundle(
    y: Sequence[int] | np.ndarray, probability: Sequence[float] | np.ndarray
) -> dict[str, object]:
    """Log loss, Brier score, rank summaries, and the descriptive 0.5 counts."""
    return {
        "logarithmic_loss": logarithmic_loss(y, probability),
        "brier_score": brier_score(y, probability),
        "roc_auc": roc_auc(y, probability),
        "average_precision": average_precision(y, probability),
        "at_one_half": classification_at_cutoff(y, probability),
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _as_score(score: Sequence[float] | np.ndarray, n_rows: int) -> np.ndarray:
    values = np.asarray(score, dtype=float)
    if values.shape != (n_rows,):
        raise ValueError("score must have one value per outcome")
    if not np.isfinite(values).all():
        raise ValueError("score must be finite")
    return values


def _average_ranks(score: Sequence[float] | np.ndarray, n_rows: int) -> np.ndarray:
    values = _as_score(score, n_rows)
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ranks = np.empty(n_rows, dtype=float)
    start = 0
    while start < n_rows:
        end = start + 1
        while end < n_rows and ordered[end] == ordered[start]:
            end += 1
        ranks[start:end] = (start + 1 + end) / 2.0
        start = end
    unpacked = np.empty(n_rows, dtype=float)
    unpacked[order] = ranks
    return unpacked
