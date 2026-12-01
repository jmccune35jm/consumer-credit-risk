"""Estimators for the development-sample comparison.

The Bernoulli likelihood is unweighted. ``class_weight`` is left unset, and
the boosting model does not use a positive-class weight. Parallelism is capped
by ``credit_risk.resources`` at two workers unless the caller raises it. An L2 penalty, when
used, is part of the objective. Its strength is chosen by inner
cross-validated logarithmic loss.

XGBoost is not imported. Releases 2.1.4 through 3.4.1 provide a macOS 12
arm64 wheel and a manylinux x86_64 wheel, and each of those releases depends
on the Linux package ``nvidia-nccl-cu12``. That package is a 336 MB NVIDIA
collective library. It was not installed. The gradient-boosting specification
is scikit-learn's histogram gradient-boosting classifier. That estimator has
no row-subsampling parameter. The search varies tree depth, learning rate,
the number of boosting rounds, L2 regularization, and column subsampling.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from credit_risk.evaluation.metrics import clip_probability
from credit_risk.resources import bounded_threads, worker_limit

LOGIT_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
FOREST_GRID = (
    {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 50, "max_features": "sqrt"},
    {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 20, "max_features": "sqrt"},
    {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 50, "max_features": 0.5},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 50, "max_features": "sqrt"},
    {"n_estimators": 400, "max_depth": 4, "min_samples_leaf": 20, "max_features": 0.5},
    {"n_estimators": 400, "max_depth": 8, "min_samples_leaf": 50, "max_features": "sqrt"},
    {"n_estimators": 400, "max_depth": 12, "min_samples_leaf": 20, "max_features": "sqrt"},
    {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 20, "max_features": 0.5},
)
BOOSTING_GRID = (
    {
        "max_depth": 3,
        "learning_rate": 0.05,
        "max_iter": 100,
        "l2_regularization": 1.0,
        "max_features": 0.8,
    },
    {
        "max_depth": 3,
        "learning_rate": 0.05,
        "max_iter": 200,
        "l2_regularization": 10.0,
        "max_features": 1.0,
    },
    {
        "max_depth": 3,
        "learning_rate": 0.1,
        "max_iter": 100,
        "l2_regularization": 10.0,
        "max_features": 0.8,
    },
    {
        "max_depth": 3,
        "learning_rate": 0.1,
        "max_iter": 200,
        "l2_regularization": 1.0,
        "max_features": 1.0,
    },
    {
        "max_depth": 5,
        "learning_rate": 0.05,
        "max_iter": 100,
        "l2_regularization": 10.0,
        "max_features": 1.0,
    },
    {
        "max_depth": 5,
        "learning_rate": 0.05,
        "max_iter": 200,
        "l2_regularization": 1.0,
        "max_features": 0.8,
    },
    {
        "max_depth": 5,
        "learning_rate": 0.1,
        "max_iter": 100,
        "l2_regularization": 1.0,
        "max_features": 1.0,
    },
    {
        "max_depth": 5,
        "learning_rate": 0.1,
        "max_iter": 200,
        "l2_regularization": 10.0,
        "max_features": 0.8,
    },
)
BOOSTING_ESTIMATOR = "HistGradientBoostingClassifier"
XGBOOST_DECISION = (
    "XGBoost was not fit. The PyPI releases that support macOS 12 arm64 and "
    "Ubuntu's manylinux x86_64 interpreter require nvidia-nccl-cu12 on Linux. "
    "That dependency is an NVIDIA GPU collective library of about 336 MB. "
    "The gradient-boosting specification uses scikit-learn histogram gradient boosting."
)

__all__ = [
    "BOOSTING_ESTIMATOR",
    "BOOSTING_GRID",
    "FOREST_GRID",
    "LOGIT_C_GRID",
    "XGBOOST_DECISION",
    "fit_boosting",
    "fit_forest",
    "fit_logistic",
    "intercept_probability",
    "positive_probability",
]


def intercept_probability(y_train: np.ndarray, n_rows: int) -> np.ndarray:
    """Analytical Bernoulli MLE: the training-sample mean, clipped for the log loss.

    The score equation ``k / p - (n - k) / (1 - p) = 0`` is solved by
    ``p = k / n``. A training fold produced by stratification contains both
    classes, so the mean lies in ``(0, 1)`` before clipping.
    """
    if n_rows < 1:
        raise ValueError("a prediction requires at least one row")
    outcome = np.asarray(y_train, dtype=float)
    if outcome.ndim != 1 or outcome.size == 0:
        raise ValueError("the training outcome must be non-empty")
    if not np.isin(outcome, (0.0, 1.0)).all():
        raise ValueError("the training outcome must be coded 0 or 1")
    probability = float(outcome.mean())
    return np.full(n_rows, clip_probability(np.array([probability]))[0], dtype=float)


def fit_logistic(
    x_train: np.ndarray, y_train: np.ndarray, *, strength: float, seed: int
) -> LogisticRegression:
    """L2 logistic regression. ``strength`` is ``C``. Infinity removes the penalty."""
    model = LogisticRegression(
        C=float(strength),
        solver="lbfgs",
        max_iter=2000,
        class_weight=None,
        random_state=seed,
    )
    with warnings.catch_warnings(), bounded_threads():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x_train, y_train)
    return model


def fit_forest(
    x_train: np.ndarray, y_train: np.ndarray, *, params: dict[str, object], seed: int
) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=int(params["n_estimators"]),
        max_depth=None if params["max_depth"] is None else int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=params["max_features"],
        bootstrap=True,
        class_weight=None,
        n_jobs=worker_limit(),
        random_state=seed,
    )
    with bounded_threads():
        model.fit(x_train, y_train)
    return model


def fit_boosting(
    x_train: np.ndarray, y_train: np.ndarray, *, params: dict[str, object], seed: int
) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        max_iter=int(params["max_iter"]),
        l2_regularization=float(params["l2_regularization"]),
        max_features=float(params["max_features"]),
        min_samples_leaf=20,
        early_stopping=False,
        class_weight=None,
        random_state=seed,
    )
    with bounded_threads():
        model.fit(x_train, y_train)
    return model


def positive_probability(model: object, x_rows: np.ndarray) -> np.ndarray:
    """Probability of the coded default class, clipped for later log loss."""
    with bounded_threads():
        proba = model.predict_proba(x_rows)
    classes = [int(label) for label in model.classes_]
    if 1 not in classes:
        raise ValueError("the fitted model has no default class")
    return clip_probability(np.asarray(proba[:, classes.index(1)], dtype=float))


def logistic_converged(model: LogisticRegression) -> bool:
    iterations = np.asarray(model.n_iter_, dtype=int)
    return bool(np.all(iterations < model.max_iter))


def as_records(grid: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    return [dict(item) for item in grid]
