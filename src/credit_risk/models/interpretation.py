"""Coefficient reading, paired bootstrap, and permutation importance.

Wald intervals are reported only for an unpenalized fit that converged, has
a full-rank design, and has finite, moderate coefficients. Penalized
coefficients do not receive those intervals.

The diagnostics are of three different kinds and are not interchangeable.
Rank deficiency and the condition number describe the design matrix and are
computed. A large coefficient or standard error is a heuristic flag. It
suggests that the likelihood may be nearly flat, and it does not establish
separation. No formal separation test is run, so ``separation_established``
is always false. A singular matrix is a rank finding, not a separation
finding, even when sparse categories make quasi-separation plausible.

The bootstrap resamples development accounts, with their already generated
predictions held fixed. The interval is conditional on those predictions.
It does not retrain the model, does not repeat hyperparameter selection,
and does not represent dependence between accounts. It may therefore
understate the full uncertainty. Its actual coverage is not known.

Permutation importance permutes one raw column at a time inside each outer
test fold and measures the increase in logarithmic loss. Correlated columns
share credit, so a small increase is not evidence that the column is
irrelevant in every specification.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from credit_risk.evaluation.metrics import brier_score, logarithmic_loss, roc_auc
from credit_risk.models.cross_validation import refit_predict
from credit_risk.models.estimators import positive_probability
from credit_risk.preprocessing.design import PAY_REFERENCE, DesignSpec
from credit_risk.splits import IndexSplit

LARGE_COEFFICIENT = 15.0
LARGE_STANDARD_ERROR = 10.0
CONDITION_LIMIT = 1e8

__all__ = [
    "fit_unpenalized_logit",
    "paired_bootstrap",
    "permutation_importance",
]


def fit_unpenalized_logit(
    names: Sequence[str],
    x_columns: np.ndarray,
    y: np.ndarray,
) -> dict[str, object]:
    """Maximum-likelihood logit with an intercept. Intervals are conditional on this sample."""
    outcome = np.asarray(y, dtype=float)
    exog = sm.add_constant(np.asarray(x_columns, dtype=float), has_constant="add")
    column_names = ("intercept", *[str(name) for name in names])
    if exog.shape != (outcome.shape[0], len(column_names)):
        raise ValueError("the interpretation design does not match the outcome")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        condition = float(np.linalg.cond(exog))
        rank = int(np.linalg.matrix_rank(exog))
        n_columns = int(exog.shape[1])
        rank_deficient = rank < n_columns
        try:
            result = sm.Logit(outcome, exog).fit(disp=False, maxiter=200)
        except (ValueError, np.linalg.LinAlgError, RuntimeError, PerfectSeparationError) as exc:
            return {
                "converged": False,
                "finite": False,
                "design_rank": rank,
                "n_columns": n_columns,
                "rank_deficient": rank_deficient,
                "large_coefficient_flag": None,
                "separation_established": False,
                "condition_number": condition,
                "wald_intervals_reported": False,
                "n": int(outcome.size),
                "log_likelihood": None,
                "reference_category": PAY_REFERENCE,
                "failure": str(exc),
                "coefficients": [],
            }
    coefficients = np.asarray(result.params, dtype=float)
    standard_errors = np.asarray(result.bse, dtype=float)
    converged = bool(result.mle_retvals.get("converged", False))
    finite = bool(np.isfinite(coefficients).all() and np.isfinite(standard_errors).all())
    large_coefficient = bool(
        np.any(np.abs(coefficients) > LARGE_COEFFICIENT)
        or np.any(standard_errors > LARGE_STANDARD_ERROR)
    )
    reliable = (
        converged
        and finite
        and not rank_deficient
        and not large_coefficient
        and np.isfinite(condition)
        and condition < CONDITION_LIMIT
    )
    intervals = None
    if finite:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                intervals = np.asarray(result.conf_int(alpha=0.05), dtype=float)
        except (ValueError, np.linalg.LinAlgError, RuntimeError, PerfectSeparationError):
            finite = False
            intervals = None
            reliable = False
    rows = []
    for index, name in enumerate(column_names):
        row: dict[str, object] = {
            "term": name,
            "coefficient": float(coefficients[index]) if finite else None,
            "standard_error": float(standard_errors[index]) if finite else None,
            "odds_ratio": float(np.exp(coefficients[index])) if finite else None,
        }
        if reliable and intervals is not None:
            row["low"] = float(intervals[index, 0])
            row["high"] = float(intervals[index, 1])
            row["odds_low"] = float(np.exp(intervals[index, 0]))
            row["odds_high"] = float(np.exp(intervals[index, 1]))
        rows.append(row)
    return {
        "converged": converged,
        "finite": finite,
        "design_rank": rank,
        "n_columns": n_columns,
        "rank_deficient": rank_deficient,
        "large_coefficient_flag": large_coefficient,
        "separation_established": False,
        "condition_number": condition,
        "wald_intervals_reported": reliable,
        "n": int(outcome.size),
        "log_likelihood": float(result.llf) if finite else None,
        "reference_category": PAY_REFERENCE,
        "coefficients": rows,
    }


def paired_bootstrap(
    y: np.ndarray,
    probability_a: np.ndarray,
    probability_b: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, object]:
    """Account-level bootstrap of score(A) minus score(B), predictions held fixed."""
    outcome = np.asarray(y, dtype=float)
    left = np.asarray(probability_a, dtype=float)
    right = np.asarray(probability_b, dtype=float)
    if not (outcome.shape == left.shape == right.shape):
        raise ValueError("bootstrap inputs must share one row per account")
    rng = np.random.default_rng(seed)
    draw = _bootstrap_rows(rng, outcome, n_bootstrap)
    loss_gap = _loss_contribution(outcome, left) - _loss_contribution(outcome, right)
    brier_gap = (left - outcome) ** 2 - (right - outcome) ** 2
    auc_draws = np.empty(n_bootstrap, dtype=float)
    for replicate, rows in enumerate(draw):
        auc_draws[replicate] = roc_auc(outcome[rows], left[rows]) - roc_auc(
            outcome[rows], right[rows]
        )
    return {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "logarithmic_loss": _summary(
            logarithmic_loss(outcome, left) - logarithmic_loss(outcome, right),
            loss_gap[draw].mean(axis=1),
            logarithmic_loss(outcome, right),
        ),
        "brier_score": _summary(
            brier_score(outcome, left) - brier_score(outcome, right),
            brier_gap[draw].mean(axis=1),
            brier_score(outcome, right),
        ),
        "roc_auc": _summary(
            roc_auc(outcome, left) - roc_auc(outcome, right),
            auc_draws,
            roc_auc(outcome, right),
        ),
    }


def permutation_importance(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    spec: DesignSpec,
    fold_choices: Sequence[dict[str, object]],
    *,
    n_repeats: int,
    seed: int,
    fit_seed: int,
) -> list[dict[str, object]]:
    """Mean increase in outer-fold log loss when one raw column is permuted.

    The model and the design stay fixed at the outer-training fit. Only the
    outer test column is shuffled, so the increase is not a refit.
    """
    rng = np.random.default_rng(seed)
    columns = [*spec.continuous, *spec.median_impute, *spec.categorical]
    increases = {column: [] for column in columns}
    outcome = np.asarray(y)
    for fold_id, (train, test) in enumerate(folds):
        choice = fold_choices[fold_id]
        design, model, baseline = refit_predict(
            frame,
            outcome,
            source_index,
            split,
            train,
            test,
            spec,
            str(choice["kind"]),
            dict(choice["params"]),
            seed=fit_seed + fold_id,
        )
        base_loss = logarithmic_loss(outcome[test], baseline)
        held = frame.iloc[test]
        for column in columns:
            original = held[column].to_numpy(copy=True)
            for _repeat in range(n_repeats):
                shuffled = held.copy()
                shuffled[column] = original[rng.permutation(original.size)]
                probability = positive_probability(model, design.transform(shuffled))
                increases[column].append(logarithmic_loss(outcome[test], probability) - base_loss)
    rows = []
    for column, values in increases.items():
        draws = np.asarray(values, dtype=float)
        rows.append(
            {
                "column": column,
                "mean_log_loss_increase": float(draws.mean()),
                "sd": float(draws.std(ddof=1)) if draws.size > 1 else 0.0,
                "n_evaluations": int(draws.size),
            }
        )
    rows.sort(key=lambda item: float(item["mean_log_loss_increase"]), reverse=True)
    return rows


def _bootstrap_rows(rng: np.random.Generator, y: np.ndarray, n_bootstrap: int) -> np.ndarray:
    """Resample accounts. A draw with one class is replaced so AUC is defined.

    At the development sample size that replacement has probability near zero.
    The same rows are used for every score.
    """
    draws = np.empty((n_bootstrap, y.size), dtype=int)
    for replicate in range(n_bootstrap):
        for _attempt in range(100):
            rows = rng.integers(0, y.size, y.size)
            if y[rows].min() < y[rows].max():
                draws[replicate] = rows
                break
        else:
            raise RuntimeError("a bootstrap replicate did not contain both outcome classes")
    return draws


def _loss_contribution(y: np.ndarray, probability: np.ndarray) -> np.ndarray:
    from credit_risk.evaluation.metrics import clip_probability

    predicted = clip_probability(probability)
    return -(y * np.log(predicted) + (1.0 - y) * np.log(1.0 - predicted))


def _summary(observed: float, draws: np.ndarray, baseline: float) -> dict[str, float | None]:
    low, high = np.quantile(draws, [0.025, 0.975])
    relative = None if baseline == 0.0 else observed / baseline
    return {
        "difference": float(observed),
        "low": float(low),
        "high": float(high),
        "relative_to_reference": None if relative is None else float(relative),
    }
