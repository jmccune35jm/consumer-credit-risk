"""Development-sample model comparison.

The frame must already be the development partition. Validation and holdout
outcomes are not an argument of this module. Hyperparameters and preprocessing
are fit inside each outer training fold. Exploratory feature specifications
are computed and labeled separately from H1 and H2.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from credit_risk.config import DEFAULT_SEED
from credit_risk.data.credit_cards import (
    BILL_AMOUNTS,
    EXPANDED_FEATURES,
    ID_COLUMN,
    PAYMENT_AMOUNTS,
    REPAYMENT_STATUS,
    TARGET_COLUMN,
)
from credit_risk.evaluation.metrics import (
    AVERAGE_PRECISION_DEFINITION,
    logarithmic_loss,
    score_bundle,
)
from credit_risk.features.financial import engineer_financial_features
from credit_risk.models.cross_validation import (
    N_INNER,
    N_OUTER,
    outer_folds,
    predict_intercept,
    refit_predict,
    select_grid,
    tune_logistic,
    tune_trees,
)
from credit_risk.models.estimators import (
    BOOSTING_ESTIMATOR,
    BOOSTING_GRID,
    FOREST_GRID,
    LOGIT_C_GRID,
    XGBOOST_DECISION,
)
from credit_risk.models.interpretation import (
    fit_unpenalized_logit,
    paired_bootstrap,
    permutation_importance,
)
from credit_risk.preprocessing.design import PAY_REFERENCE, DesignSpec
from credit_risk.splits import IndexSplit

LIMIT = "LIMIT_BAL"
SEPTEMBER_COLUMNS = ("PAY_0", "BILL_AMT1", "PAY_AMT1")
LIMIT_SPEC = DesignSpec("limit_only", continuous=(LIMIT,))
EXPANDED_SPEC = DesignSpec(
    "expanded_raw",
    continuous=(LIMIT, *BILL_AMOUNTS, *PAYMENT_AMOUNTS),
    categorical=REPAYMENT_STATUS,
)
TEMPORAL_SPEC = DesignSpec(
    "without_september",
    continuous=tuple(
        column
        for column in (LIMIT, *BILL_AMOUNTS, *PAYMENT_AMOUNTS)
        if column not in SEPTEMBER_COLUMNS
    ),
    categorical=tuple(column for column in REPAYMENT_STATUS if column not in SEPTEMBER_COLUMNS),
)
EXPLORATORY_SPEC = DesignSpec(
    "exploratory_financial",
    continuous=(
        LIMIT,
        "delinquency_months",
        "utilization_mean",
        "bill_slope_ntd_per_month",
        "payment_slope_ntd_per_month",
        "payment_mean_ntd",
    ),
    categorical=("PAY_0",),
    median_impute=("payment_ratio_prior_sep",),
)

__all__ = [
    "EXPANDED_SPEC",
    "EXPLORATORY_SPEC",
    "LIMIT_SPEC",
    "TEMPORAL_SPEC",
    "grid_boundary_report",
    "handoff_selection_fields",
    "run_development_study",
]


def run_development_study(
    frame: pd.DataFrame,
    split: IndexSplit,
    *,
    seed: int = DEFAULT_SEED,
    n_outer: int = N_OUTER,
    n_inner: int = N_INNER,
    n_bootstrap: int = 1000,
    n_permutations: int = 5,
    logit_strengths: tuple[float, ...] = LOGIT_C_GRID,
    forest_grid: tuple[dict[str, object], ...] = FOREST_GRID,
    boosting_grid: tuple[dict[str, object], ...] = BOOSTING_GRID,
    run_sensitivity: bool = True,
    run_importance: bool = True,
    run_interpretation: bool = True,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Fit the pre-specified procedures and return aggregates plus out-of-fold probabilities."""
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(
            "a repeated account identifier is present; grouped folds require that identifier "
            "and this extract has no verified person key to group on"
        )
    if frame[list(EXPANDED_FEATURES)].isna().any().any():
        raise ValueError("the expanded raw columns contain a missing value")
    source_index = frame.index.to_numpy(dtype=int)
    if set(source_index.tolist()) != set(split.train):
        raise ValueError("the frame index is not the development partition")
    outcome = frame[TARGET_COLUMN].to_numpy(dtype=int)
    if set(np.unique(outcome).tolist()) - {0, 1}:
        raise ValueError("the development target must be coded 0 or 1")
    working = frame.reset_index(drop=True)
    engineered = engineer_financial_features(working)
    working = pd.concat([working, engineered], axis=1)
    folds = outer_folds(outcome, n_splits=n_outer, seed=seed)
    print("fitting intercept and limit logit", flush=True)
    intercept, intercept_rows = predict_intercept(outcome, folds)
    limit, limit_rows = tune_logistic(
        working,
        outcome,
        source_index,
        split,
        folds,
        LIMIT_SPEC,
        (np.inf,),
        seed=seed,
        n_inner=n_inner,
    )
    print("fitting expanded logit", flush=True)
    expanded, expanded_rows = tune_logistic(
        working,
        outcome,
        source_index,
        split,
        folds,
        EXPANDED_SPEC,
        logit_strengths,
        seed=seed,
        n_inner=n_inner,
    )
    print("fitting random forest", flush=True)
    forest, forest_rows = tune_trees(
        working,
        outcome,
        source_index,
        split,
        folds,
        EXPANDED_SPEC,
        forest_grid,
        kind="random_forest",
        seed=seed,
        n_inner=n_inner,
    )
    print("fitting gradient boosting", flush=True)
    boosting, boosting_rows = tune_trees(
        working,
        outcome,
        source_index,
        split,
        folds,
        EXPANDED_SPEC,
        boosting_grid,
        kind="gradient_boosting",
        seed=seed,
        n_inner=n_inner,
    )
    nested, nested_rows, choices = _stitch_nested(
        outcome, folds, forest, forest_rows, boosting, boosting_rows
    )
    probabilities = {
        "intercept": intercept,
        "limit_logit": limit,
        "expanded_logit": expanded,
        "random_forest": forest,
        "gradient_boosting": boosting,
        "nested_nonlinear": nested,
        "fold_id": _fold_ids(folds, outcome.size),
    }
    models = {
        "intercept": _model_block("intercept", outcome, intercept, intercept_rows),
        "limit_logit": _model_block("limit_logit", outcome, limit, limit_rows),
        "expanded_logit": _model_block("expanded_logit", outcome, expanded, expanded_rows),
        "random_forest": _model_block("random_forest", outcome, forest, forest_rows),
        "gradient_boosting": _model_block("gradient_boosting", outcome, boosting, boosting_rows),
        "nested_nonlinear": _model_block("nested_nonlinear", outcome, nested, nested_rows),
    }
    print("bootstrap comparisons", flush=True)
    h2 = paired_bootstrap(outcome, expanded, limit, n_bootstrap=n_bootstrap, seed=seed + 21)
    h1 = {
        "random_forest": paired_bootstrap(
            outcome, forest, expanded, n_bootstrap=n_bootstrap, seed=seed + 11
        ),
        "gradient_boosting": paired_bootstrap(
            outcome, boosting, expanded, n_bootstrap=n_bootstrap, seed=seed + 12
        ),
        "nested_nonlinear": paired_bootstrap(
            outcome, nested, expanded, n_bootstrap=n_bootstrap, seed=seed + 13
        ),
        "folds_selecting_family": dict(Counter(choice["kind"] for choice in choices)),
        "tie_break": "random_forest when the inner losses are equal",
    }
    expanded_loss = float(models["expanded_logit"]["oof"]["logarithmic_loss"])
    nested_loss = float(models["nested_nonlinear"]["oof"]["logarithmic_loss"])
    selected = "expanded_logit" if expanded_loss <= nested_loss else "nested_nonlinear"
    interpretation = (
        _interpretation(working, outcome) if run_interpretation else {"status": "not_run"}
    )
    importance = (
        _importance(working, outcome, source_index, split, folds, choices, n_permutations, seed)
        if run_importance
        else []
    )
    temporal = (
        _sensitivity(
            working,
            outcome,
            source_index,
            split,
            folds,
            TEMPORAL_SPEC,
            choices,
            logit_strengths,
            forest_grid,
            boosting_grid,
            seed + 200,
            n_inner,
            "temporal",
        )
        if run_sensitivity
        else {"status": "not_run"}
    )
    exploratory = (
        _sensitivity(
            working,
            outcome,
            source_index,
            split,
            folds,
            EXPLORATORY_SPEC,
            choices,
            logit_strengths,
            forest_grid,
            boosting_grid,
            seed + 300,
            n_inner,
            "exploratory",
        )
        if run_sensitivity
        else {"status": "not_run"}
    )
    print("development refit for the calibration handoff", flush=True)
    handoff = _handoff(
        working,
        outcome,
        source_index,
        split,
        probabilities,
        selected,
        logit_strengths,
        forest_grid,
        boosting_grid,
        seed,
        n_inner,
        [str(choice["kind"]) for choice in choices],
    )
    result = {
        "sample": {
            "partition": "development",
            "n": int(outcome.size),
            "n_default": int(outcome.sum()),
            "prevalence": float(outcome.mean()),
            "identifier_unique": True,
            "grouped_folds": False,
        },
        "protocol": {
            "outer_splits": n_outer,
            "inner_splits": n_inner,
            "seed": seed,
            "selection_metric": "logarithmic_loss",
            "class_reweighting": False,
            "reference_category": PAY_REFERENCE,
            "average_precision": AVERAGE_PRECISION_DEFINITION,
            "boosting_estimator": BOOSTING_ESTIMATOR,
            "xgboost_decision": XGBOOST_DECISION,
            "account_split_limitation": (
                "Folds are stratified rows. The account identifier is unique and is not a person key, "
                "so person-level dependence is not blocked."
            ),
        },
        "grids": {
            "logistic_C": [
                None if not np.isfinite(value) else float(value) for value in logit_strengths
            ],
            "random_forest": [dict(item) for item in forest_grid],
            "gradient_boosting": [dict(item) for item in boosting_grid],
            "limit_logit": "unpenalized maximum likelihood",
        },
        "models": models,
        "h1": h1,
        "h2": h2,
        "selected_procedure": selected,
        "interpretation": interpretation,
        "permutation_importance": importance,
        "temporal_sensitivity": temporal,
        "exploratory_features": exploratory,
        "calibration_handoff": handoff,
        "grid_boundary": grid_boundary_report(
            {
                "expanded_logit": [{"C": float(value)} for value in logit_strengths],
                "random_forest": [dict(item) for item in forest_grid],
                "gradient_boosting": [dict(item) for item in boosting_grid],
            },
            models,
        ),
    }
    return result, probabilities


def _stitch_nested(
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    forest: np.ndarray,
    forest_rows: list[dict[str, object]],
    boosting: np.ndarray,
    boosting_rows: list[dict[str, object]],
) -> tuple[np.ndarray, list[dict[str, object]], list[dict[str, object]]]:
    predicted = np.empty(y.shape[0], dtype=float)
    records = []
    choices = []
    for fold_id, (train, test) in enumerate(folds):
        forest_loss = float(forest_rows[fold_id]["inner_logarithmic_loss"])
        boosting_loss = float(boosting_rows[fold_id]["inner_logarithmic_loss"])
        if forest_loss <= boosting_loss:
            kind = "random_forest"
            chosen = forest
            params = dict(forest_rows[fold_id]["parameters"])
            inner = forest_loss
        else:
            kind = "gradient_boosting"
            chosen = boosting
            params = dict(boosting_rows[fold_id]["parameters"])
            inner = boosting_loss
        predicted[test] = chosen[test]
        choice = {"kind": kind, "params": params, "inner_logarithmic_loss": inner}
        choices.append(choice)
        bundle = score_bundle(y[test], predicted[test])
        bundle["fold"] = fold_id
        bundle["n_train"] = int(train.size)
        bundle["n_test"] = int(test.size)
        bundle["parameters"] = choice
        records.append(bundle)
    return predicted, records, choices


def _model_block(
    name: str,
    y: np.ndarray,
    probability: np.ndarray,
    rows: list[dict[str, object]],
) -> dict[str, object]:
    if not np.isfinite(probability).all():
        raise RuntimeError(f"{name} has an undefined out-of-fold probability")
    losses = [float(row["logarithmic_loss"]) for row in rows]
    return {
        "name": name,
        "oof": score_bundle(y, probability),
        "folds": rows,
        "fold_log_loss_mean": float(np.mean(losses)),
        "fold_log_loss_sd": float(np.std(losses, ddof=1)) if len(losses) > 1 else 0.0,
    }


def _interpretation(frame: pd.DataFrame, y: np.ndarray) -> dict[str, object]:
    limit = (frame[LIMIT].to_numpy(dtype=float) / 100_000.0).reshape(-1, 1)
    saturated_x, saturated_names = _saturated_design(frame)
    reduced_x, reduced_names = _reduced_design(frame)
    exploratory_x, exploratory_names = _exploratory_design(frame)
    return {
        "limit_only": fit_unpenalized_logit(("LIMIT_BAL per NT$100,000",), limit, y),
        "saturated_expanded": fit_unpenalized_logit(saturated_names, saturated_x, y),
        "reduced_financial": fit_unpenalized_logit(reduced_names, reduced_x, y),
        "exploratory_financial": fit_unpenalized_logit(exploratory_names, exploratory_x, y),
        "reduced_definition": (
            "Credit limit per NT$100,000, six-month mean statement and mean payment per NT$10,000, "
            "and September repayment-status indicators against pay duly. "
            "This specification is an interpretation aid. It is not the H2 feature set."
        ),
        "exploratory_definition": (
            "Credit limit per NT$100,000, documented delay months, average utilization per 10 "
            "percentage points, and statement and payment slopes per NT$1,000 per month. "
            "The prior-statement ratio is omitted here because some denominators are not positive. "
            "The predictive exploratory specification handles that ratio inside each training fold."
        ),
    }


def _saturated_design(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    parts = [(frame[LIMIT].to_numpy(dtype=float) / 100_000.0)]
    names = ["LIMIT_BAL per NT$100,000"]
    for column in (*BILL_AMOUNTS, *PAYMENT_AMOUNTS):
        parts.append(frame[column].to_numpy(dtype=float) / 10_000.0)
        names.append(f"{column} per NT$10,000")
    dummies, dummy_names = _status_dummies(frame, REPAYMENT_STATUS)
    parts.extend(dummies)
    names.extend(dummy_names)
    return np.column_stack(parts), names


def _reduced_design(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    bills = frame.loc[:, list(BILL_AMOUNTS)].to_numpy(dtype=float).mean(axis=1)
    payments = frame.loc[:, list(PAYMENT_AMOUNTS)].to_numpy(dtype=float).mean(axis=1)
    parts = [
        frame[LIMIT].to_numpy(dtype=float) / 100_000.0,
        bills / 10_000.0,
        payments / 10_000.0,
    ]
    names = [
        "LIMIT_BAL per NT$100,000",
        "mean statement per NT$10,000",
        "mean payment per NT$10,000",
    ]
    dummies, dummy_names = _status_dummies(frame, ("PAY_0",))
    parts.extend(dummies)
    names.extend(dummy_names)
    return np.column_stack(parts), names


def _exploratory_design(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    parts = [
        frame[LIMIT].to_numpy(dtype=float) / 100_000.0,
        frame["delinquency_months"].to_numpy(dtype=float),
        frame["utilization_mean"].to_numpy(dtype=float) / 0.10,
        frame["bill_slope_ntd_per_month"].to_numpy(dtype=float) / 1_000.0,
        frame["payment_slope_ntd_per_month"].to_numpy(dtype=float) / 1_000.0,
    ]
    names = [
        "LIMIT_BAL per NT$100,000",
        "documented delay months",
        "average utilization per 10 percentage points",
        "statement slope per NT$1,000 per month",
        "payment slope per NT$1,000 per month",
    ]
    return np.column_stack(parts), names


def _status_dummies(
    frame: pd.DataFrame, columns: tuple[str, ...]
) -> tuple[list[np.ndarray], list[str]]:
    parts: list[np.ndarray] = []
    names: list[str] = []
    for column in columns:
        codes = frame[column].to_numpy(dtype=int)
        levels = sorted(set(codes.tolist()))
        reference = PAY_REFERENCE if PAY_REFERENCE in levels else levels[0]
        for level in levels:
            if level == reference:
                continue
            parts.append((codes == level).astype(float))
            names.append(f"{column}={level} versus {reference}")
    return parts, names


def _importance(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    folds: list[tuple[np.ndarray, np.ndarray]],
    choices: list[dict[str, object]],
    n_repeats: int,
    seed: int,
) -> list[dict[str, object]]:
    print("permutation importance", flush=True)
    return permutation_importance(
        frame,
        y,
        source_index,
        split,
        folds,
        EXPANDED_SPEC,
        choices,
        n_repeats=n_repeats,
        seed=seed + 41,
        fit_seed=seed,
    )


def _sensitivity(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    folds: list[tuple[np.ndarray, np.ndarray]],
    spec: DesignSpec,
    choices: list[dict[str, object]],
    logit_strengths: tuple[float, ...],
    forest_grid: tuple[dict[str, object], ...],
    boosting_grid: tuple[dict[str, object], ...],
    seed: int,
    n_inner: int,
    label: str,
) -> dict[str, object]:
    print(f"sensitivity: {label}", flush=True)
    families = [str(choice["kind"]) for choice in choices]
    logit, logit_rows = tune_logistic(
        frame,
        y,
        source_index,
        split,
        folds,
        spec,
        logit_strengths,
        seed=seed,
        n_inner=n_inner,
    )
    forest, _forest_rows = tune_trees(
        frame,
        y,
        source_index,
        split,
        folds,
        spec,
        forest_grid,
        kind="random_forest",
        seed=seed,
        n_inner=n_inner,
        family_by_fold=families,
    )
    boosting, _boosting_rows = tune_trees(
        frame,
        y,
        source_index,
        split,
        folds,
        spec,
        boosting_grid,
        kind="gradient_boosting",
        seed=seed,
        n_inner=n_inner,
        family_by_fold=families,
    )
    stitched = np.where(np.isnan(forest), boosting, forest)
    return {
        "specification": spec.name,
        "family_frozen_from_primary_inner_selection": True,
        "logistic": _model_block(f"{label}_logistic", y, logit, logit_rows),
        "selected_nonlinear": _model_block(
            f"{label}_nonlinear",
            y,
            stitched,
            _rows_from_predictions(y, folds, stitched, choices),
        ),
    }


def _rows_from_predictions(
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    probability: np.ndarray,
    choices: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows = []
    for fold_id, (train, test) in enumerate(folds):
        bundle = score_bundle(y[test], probability[test])
        bundle["fold"] = fold_id
        bundle["n_train"] = int(train.size)
        bundle["n_test"] = int(test.size)
        bundle["parameters"] = {"kind": choices[fold_id]["kind"]}
        rows.append(bundle)
    return rows


def _handoff(
    frame: pd.DataFrame,
    y: np.ndarray,
    source_index: np.ndarray,
    split: IndexSplit,
    probabilities: dict[str, np.ndarray],
    selected: str,
    logit_strengths: tuple[float, ...],
    forest_grid: tuple[dict[str, object], ...],
    boosting_grid: tuple[dict[str, object], ...],
    seed: int,
    n_inner: int,
    fold_families: list[str],
) -> dict[str, object]:
    rows = np.arange(y.size)
    logit_grid = [{"C": float(value)} for value in logit_strengths]
    if selected == "expanded_logit":
        params, inner_loss = select_grid(
            frame,
            y,
            source_index,
            split,
            rows,
            EXPANDED_SPEC,
            logit_grid,
            kind="logistic",
            seed=seed + 500,
            n_inner=n_inner,
        )
        kind = "logistic"
        spec = EXPANDED_SPEC
    else:
        forest_params, forest_loss = select_grid(
            frame,
            y,
            source_index,
            split,
            rows,
            EXPANDED_SPEC,
            forest_grid,
            kind="random_forest",
            seed=seed + 500,
            n_inner=n_inner,
        )
        boosting_params, boosting_loss = select_grid(
            frame,
            y,
            source_index,
            split,
            rows,
            EXPANDED_SPEC,
            boosting_grid,
            kind="gradient_boosting",
            seed=seed + 500,
            n_inner=n_inner,
        )
        if forest_loss <= boosting_loss:
            kind, params, inner_loss = "random_forest", forest_params, forest_loss
        else:
            kind, params, inner_loss = "gradient_boosting", boosting_params, boosting_loss
        spec = EXPANDED_SPEC
    _design, _model, insample = refit_predict(
        frame,
        y,
        source_index,
        split,
        rows,
        rows,
        spec,
        kind,
        params,
        seed=seed + 500,
        allow_insample=True,
    )
    oof = probabilities[selected]
    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)
    return {
        "selected_procedure": selected,
        "full_sample_estimator": kind,
        "full_sample_parameters": params,
        "full_sample_inner_logarithmic_loss": inner_loss,
        "apparent_insample_logarithmic_loss": logarithmic_loss(y, insample),
        "oof_logarithmic_loss": logarithmic_loss(y, oof),
        "oof_probability_deciles": _quantiles(oof, quantiles),
        "insample_probability_deciles": _quantiles(insample, quantiles),
        **handoff_selection_fields(selected, fold_families, kind),
        "note": (
            "The apparent in-sample loss is the fit of the development refit to the same rows. "
            "It is not a selection score. Candidate calibrators use the out-of-fold probabilities. "
            "Validation scores, when they are produced, come from this development refit."
        ),
    }


def handoff_selection_fields(
    selected: str, fold_families: list[str], refit_family: str
) -> dict[str, object]:
    """Record how the calibration candidate was produced.

    The out-of-fold probabilities of the nested procedure come from the family
    that each outer training fold selected. The development refit selects one
    family once. Those two need not agree, and a calibrator fit on the
    former is applied to the latter.
    """
    secondary = "expanded_logit" if selected != "expanded_logit" else "nested_nonlinear"
    return {
        "primary_candidate": selected,
        "secondary_benchmark": secondary,
        "oof_family_by_fold": list(fold_families),
        "refit_family": refit_family,
        "refit_family_matches_every_fold": all(family == refit_family for family in fold_families),
    }


def grid_boundary_report(
    grids: dict[str, list[dict[str, object]]], models: dict[str, dict[str, object]]
) -> list[dict[str, object]]:
    """List numeric hyperparameters that every outer fold chose at one grid extreme.

    A grid entry that is always an extreme value means the search may have
    wanted a more extreme setting that the grid did not offer. The grids are
    partial designs, not full factorials, so this describes the entries that
    were offered. ``None`` for a depth is treated as the largest value.
    """
    findings: list[dict[str, object]] = []
    for family, grid in grids.items():
        folds = models[family]["folds"]
        for parameter in sorted({key for entry in grid for key in entry}):
            offered = [entry[parameter] for entry in grid if parameter in entry]
            if not all(value is None or isinstance(value, (int, float)) for value in offered):
                continue
            ranked = sorted(
                {_rank(value) for value in offered},
            )
            if len(ranked) < 2:
                continue
            chosen = [_rank(row["parameters"][parameter]) for row in folds]
            if len(set(chosen)) != 1:
                continue
            if chosen[0] == ranked[-1]:
                edge = "largest"
            elif chosen[0] == ranked[0]:
                edge = "smallest"
            else:
                continue
            value = folds[0]["parameters"][parameter]
            findings.append(
                {
                    "family": family,
                    "parameter": parameter,
                    "value": value,
                    "edge": edge,
                    "n_folds": len(folds),
                    "offered": sorted({str(item) for item in offered}),
                }
            )
    return findings


def _rank(value: object) -> float:
    return float("inf") if value is None else float(value)


def _quantiles(values: np.ndarray, probabilities: tuple[float, ...]) -> dict[str, float]:
    computed = np.quantile(values, probabilities)
    return {
        f"q{int(100 * probability)}": float(value)
        for probability, value in zip(probabilities, computed, strict=True)
    }


def _fold_ids(folds: list[tuple[np.ndarray, np.ndarray]], n_rows: int) -> np.ndarray:
    identifiers = np.empty(n_rows, dtype=int)
    for fold_id, (_train, test) in enumerate(folds):
        identifiers[test] = fold_id
    return identifiers
