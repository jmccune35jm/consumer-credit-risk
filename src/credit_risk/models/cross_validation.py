"""Stratified nested cross-validation inside the development partition.

Outer folds are shared by every specification. Hyperparameters are chosen
by mean inner-fold logarithmic loss. The outer test rows are excluded from
the design fit, the estimator fit, and the selection that produces their
predictions.

Folds are stratified on the development outcome. They are not grouped by a
person identifier. The account identifier is unique in this extract and is
not a verified person key, so a grouped fold and a row fold would coincide.
The five fold scores are a description of this partition. They are not five
independent samples, and they are not used in a paired t-test.

A tie in mean inner loss keeps the earlier entry in the documented grid.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from credit_risk.config import DEFAULT_SEED
from credit_risk.evaluation.metrics import logarithmic_loss, score_bundle
from credit_risk.models.estimators import (
    fit_boosting,
    fit_forest,
    fit_logistic,
    intercept_probability,
    logistic_converged,
    positive_probability,
)
from credit_risk.preprocessing.design import DesignSpec, FoldDesign
from credit_risk.splits import IndexSplit

N_OUTER = 5
N_INNER = 3

__all__ = [
    "N_INNER",
    "N_OUTER",
    "outer_folds",
    "predict_intercept",
    "refit_predict",
    "select_grid",
    "tune_logistic",
    "tune_trees",
]


def outer_folds(
    y: np.ndarray, *, n_splits: int = N_OUTER, seed: int = DEFAULT_SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(train_positions, test_positions)`` for a stratified shuffle."""
    if n_splits < 2:
        raise ValueError("cross-validation needs at least two folds")
    outcome = np.asarray(y)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for train, test in splitter.split(np.zeros(outcome.shape[0]), outcome):
        folds.append((train.astype(int), test.astype(int)))
    _assert_partition(folds, outcome.shape[0])
    return folds


def predict_intercept(
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Out-of-fold predictions from the training-fold prevalence."""
    outcome = np.asarray(y, dtype=int)
    predicted = np.empty(outcome.shape[0], dtype=float)
    rows = []
    for fold_id, (train, test) in enumerate(folds):
        _assert_disjoint(train, test)
        probability = intercept_probability(outcome[train], test.size)
        predicted[test] = probability
        rows.append(
            _fold_record(fold_id, outcome, train, test, probability, {"estimator": "intercept"})
        )
    return predicted, rows


def tune_logistic(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    spec: DesignSpec,
    strengths: Sequence[float],
    *,
    seed: int,
    n_inner: int = N_INNER,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Select ``C`` inside each outer training fold, then predict the outer test fold."""
    return _tune(
        frame,
        y,
        source_index,
        split,
        folds,
        spec,
        [{"C": float(value)} for value in strengths],
        kind="logistic",
        seed=seed,
        n_inner=n_inner,
    )


def tune_trees(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    spec: DesignSpec,
    grid: Sequence[dict[str, object]],
    *,
    kind: str,
    seed: int,
    n_inner: int = N_INNER,
    family_by_fold: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Select one tree grid inside each outer training fold.

    ``family_by_fold``, when supplied, restricts fold ``k`` to the grid only
    if ``family_by_fold[k]`` equals ``kind``. Other folds are left unfitted
    and their predictions stay undefined. The caller stitches those folds
    from another family.
    """
    return _tune(
        frame,
        y,
        source_index,
        split,
        folds,
        spec,
        grid,
        kind=kind,
        seed=seed,
        n_inner=n_inner,
        family_by_fold=family_by_fold,
    )


def select_grid(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    train: np.ndarray,
    spec: DesignSpec,
    grid: Sequence[dict[str, object]],
    *,
    kind: str,
    seed: int,
    n_inner: int = N_INNER,
) -> tuple[dict[str, object], float]:
    """Choose one grid entry by inner logarithmic loss on ``train``."""
    losses = _inner_losses(
        frame,
        np.asarray(y, dtype=int),
        source_index,
        split,
        train,
        spec,
        grid,
        kind=kind,
        seed=seed,
        n_inner=n_inner,
    )
    chosen = int(np.argmin(losses))
    return dict(grid[chosen]), float(losses[chosen])


def refit_predict(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    train: np.ndarray,
    test: np.ndarray,
    spec: DesignSpec,
    kind: str,
    params: dict[str, object],
    *,
    seed: int,
    allow_insample: bool = False,
) -> tuple[FoldDesign, object, np.ndarray]:
    """Fit one already chosen specification and score ``test``.

    ``allow_insample`` is only for the calibration handoff, which compares
    the refit distribution on the same development rows. It is not an
    out-of-fold score.
    """
    if not allow_insample:
        _assert_disjoint(train, test)
    design = FoldDesign(spec).fit(frame.iloc[train], source_index[train], split)
    model = _fit(kind, design.transform(frame.iloc[train]), np.asarray(y)[train], params, seed)
    probability = positive_probability(model, design.transform(frame.iloc[test]))
    return design, model, probability


def _tune(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    spec: DesignSpec,
    grid: Sequence[dict[str, object]],
    *,
    kind: str,
    seed: int,
    n_inner: int,
    family_by_fold: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    if not grid:
        raise ValueError("the hyperparameter grid is empty")
    outcome = np.asarray(y, dtype=int)
    predicted = np.full(outcome.shape[0], np.nan, dtype=float)
    rows = []
    for fold_id, (train, test) in enumerate(folds):
        _assert_disjoint(train, test)
        if family_by_fold is not None and family_by_fold[fold_id] != kind:
            continue
        inner_loss = _inner_losses(
            frame,
            outcome,
            source_index,
            split,
            train,
            spec,
            grid,
            kind=kind,
            seed=seed + fold_id,
            n_inner=n_inner,
        )
        chosen = int(np.argmin(inner_loss))
        design = FoldDesign(spec).fit(frame.iloc[train], source_index[train], split)
        model = _fit(
            kind, design.transform(frame.iloc[train]), outcome[train], grid[chosen], seed + fold_id
        )
        probability = positive_probability(model, design.transform(frame.iloc[test]))
        predicted[test] = probability
        record = _fold_record(
            fold_id, outcome, train, test, probability, _public_params(kind, grid[chosen])
        )
        record["inner_logarithmic_loss"] = float(inner_loss[chosen])
        record["inner_gap_to_next"] = _gap(inner_loss, chosen)
        record["converged"] = logistic_converged(model) if kind == "logistic" else True
        record["unseen_category_rows"] = int(
            sum(design.unseen_category_rows(frame.iloc[test]).values())
        )
        rows.append(record)
    return predicted, rows


def _inner_losses(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    train: np.ndarray,
    spec: DesignSpec,
    grid: Sequence[dict[str, object]],
    *,
    kind: str,
    seed: int,
    n_inner: int,
) -> np.ndarray:
    y_train = y[train]
    splitter = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    totals = np.zeros(len(grid), dtype=float)
    n_completed = 0
    for inner_id, (inner_train, inner_valid) in enumerate(
        splitter.split(np.zeros(train.size), y_train)
    ):
        fit_rows = train[inner_train]
        valid_rows = train[inner_valid]
        _assert_disjoint(fit_rows, valid_rows)
        design = FoldDesign(spec).fit(frame.iloc[fit_rows], source_index[fit_rows], split)
        x_fit = design.transform(frame.iloc[fit_rows])
        x_valid = design.transform(frame.iloc[valid_rows])
        for candidate, params in enumerate(grid):
            model = _fit(kind, x_fit, y[fit_rows], params, seed + inner_id)
            probability = positive_probability(model, x_valid)
            totals[candidate] += logarithmic_loss(y[valid_rows], probability)
        n_completed += 1
    return totals / n_completed


def _fit(
    kind: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, object],
    seed: int,
) -> object:
    if kind == "logistic":
        return fit_logistic(x_train, y_train, strength=float(params["C"]), seed=seed)
    if kind == "random_forest":
        return fit_forest(x_train, y_train, params=params, seed=seed)
    if kind == "gradient_boosting":
        return fit_boosting(x_train, y_train, params=params, seed=seed)
    raise ValueError(f"unknown estimator {kind}")


def _public_params(kind: str, params: dict[str, object]) -> dict[str, object]:
    published = dict(params)
    published["estimator"] = kind
    if kind == "logistic":
        published["penalty"] = "none" if not np.isfinite(float(params["C"])) else "l2"
    return published


def _gap(losses: np.ndarray, chosen: int) -> float | None:
    if losses.size < 2:
        return None
    others = np.delete(losses, chosen)
    return float(others.min() - losses[chosen])


def _fold_record(
    fold_id: int,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    probability: np.ndarray,
    params: dict[str, object],
) -> dict[str, object]:
    bundle = score_bundle(y[test], probability)
    bundle["fold"] = fold_id
    bundle["n_train"] = int(train.size)
    bundle["n_test"] = int(test.size)
    bundle["parameters"] = params
    return bundle


def _assert_disjoint(train: np.ndarray, test: np.ndarray) -> None:
    if np.intersect1d(train, test).size:
        raise RuntimeError("a cross-validation fold overlaps its training rows")


def _assert_partition(folds: Sequence[tuple[np.ndarray, np.ndarray]], n_rows: int) -> None:
    covered: list[int] = []
    for train, test in folds:
        _assert_disjoint(train, test)
        covered.extend(int(index) for index in test)
    if sorted(covered) != list(range(n_rows)):
        raise RuntimeError("outer folds do not partition the development rows")
