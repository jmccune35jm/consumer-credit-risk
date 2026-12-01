"""Closeout checks for Phase 4.

Arrays are constructed. They are labeled as constructed and are not account data.
The partition test reads only the workbook identifier column and the stored
membership file, and it is skipped when the untracked workbook is absent.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from credit_risk.data.credit_cards import PARTITION_ARTIFACT, WORKBOOK_NAME
from credit_risk.evaluation.metrics import average_precision, roc_auc
from credit_risk.models.cross_validation import predict_intercept
from credit_risk.models.estimators import fit_forest
from credit_risk.models.interpretation import fit_unpenalized_logit
from credit_risk.models.report import partition_integrity
from credit_risk.models.study import grid_boundary_report, handoff_selection_fields
from credit_risk.paths import artifacts_dir, data_raw_dir
from credit_risk.resources import (
    DEFAULT_MAX_WORKERS,
    WORKER_ENVIRONMENT_VARIABLE,
    bounded_threads,
    worker_limit,
)

PARTITION_SHA256 = "9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8"


def test_constant_predictions_have_average_precision_equal_to_prevalence() -> None:
    outcome = np.array([0, 1, 0, 1, 0, 0])
    constant = np.full(6, 0.3)
    assert average_precision(outcome, constant) == pytest.approx(outcome.mean())
    assert average_precision(outcome, constant) == pytest.approx(
        average_precision_score(outcome, constant)
    )


def test_tied_scores_do_not_depend_on_row_order() -> None:
    outcome = np.array([1, 0, 0, 1])
    score = np.array([0.5, 0.5, 0.2, 0.2])
    expected = 0.5
    assert average_precision(outcome, score) == pytest.approx(expected)
    permutation = np.array([3, 1, 0, 2])
    assert average_precision(outcome[permutation], score[permutation]) == pytest.approx(expected)


def test_perfect_ranking_has_average_precision_one() -> None:
    outcome = np.array([0, 0, 1, 1, 0, 1])
    score = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
    assert average_precision(outcome, score) == pytest.approx(1.0)


def test_average_precision_agrees_with_scikit_learn_with_and_without_ties() -> None:
    rng = np.random.default_rng(12)
    for _ in range(200):
        n_rows = int(rng.integers(2, 80))
        outcome = rng.integers(0, 2, n_rows)
        if outcome.sum() == 0:
            continue
        tied = rng.integers(0, 6, n_rows) / 5.0
        continuous = rng.random(n_rows)
        for score in (tied, continuous):
            assert average_precision(outcome, score) == pytest.approx(
                average_precision_score(outcome, score), abs=1e-12
            )


def test_pooled_intercept_auc_departs_from_one_half_only_through_fold_prevalence() -> None:
    # Constructed outcomes: the two folds have different training prevalences.
    outcome = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 0])
    folds = [
        (np.array([0, 1, 2, 3, 4]), np.array([5, 6, 7, 8, 9])),
        (np.array([5, 6, 7, 8, 9]), np.array([0, 1, 2, 3, 4])),
    ]
    predicted, _rows = predict_intercept(outcome, folds)
    for _train, test in folds:
        assert roc_auc(outcome[test], predicted[test]) == pytest.approx(0.5)
    assert predicted[folds[0][1]][0] != predicted[folds[1][1]][0]
    assert roc_auc(outcome, predicted) != pytest.approx(0.5)


def test_rank_deficient_design_is_a_rank_finding_not_a_separation_finding() -> None:
    rng = np.random.default_rng(3)
    first = rng.normal(size=300)
    outcome = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.4 * first)))
    duplicated = np.column_stack([first, first])
    fit = fit_unpenalized_logit(("first", "copy"), duplicated, outcome)
    assert fit["rank_deficient"] is True
    assert fit["design_rank"] == 2
    assert fit["n_columns"] == 3
    assert fit["wald_intervals_reported"] is False
    assert fit["separation_established"] is False
    assert "separated" not in fit


def test_full_rank_design_records_rank_and_no_separation_claim() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(400, 2))
    outcome = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.3 * x[:, 0] - 0.2 * x[:, 1]))))
    fit = fit_unpenalized_logit(("a", "b"), x, outcome)
    assert fit["rank_deficient"] is False
    assert fit["design_rank"] == fit["n_columns"] == 3
    assert fit["separation_established"] is False
    assert fit["wald_intervals_reported"] is True


def test_worker_limit_defaults_to_two_and_reads_the_override(monkeypatch) -> None:
    monkeypatch.delenv(WORKER_ENVIRONMENT_VARIABLE, raising=False)
    assert worker_limit() == DEFAULT_MAX_WORKERS == 2
    monkeypatch.setenv(WORKER_ENVIRONMENT_VARIABLE, "1")
    assert worker_limit() == 1
    for bad in ("0", "-3", "many"):
        monkeypatch.setenv(WORKER_ENVIRONMENT_VARIABLE, bad)
        with pytest.raises(ValueError, match="positive integer"):
            worker_limit()


def test_tree_estimators_use_the_configured_worker_limit(monkeypatch) -> None:
    monkeypatch.delenv(WORKER_ENVIRONMENT_VARIABLE, raising=False)
    rng = np.random.default_rng(8)
    x = rng.normal(size=(60, 3))
    y = np.array([0, 1] * 30)
    forest = fit_forest(
        x,
        y,
        params={"n_estimators": 3, "max_depth": 2, "min_samples_leaf": 5, "max_features": "sqrt"},
        seed=1,
    )
    assert forest.n_jobs == 2
    monkeypatch.setenv(WORKER_ENVIRONMENT_VARIABLE, "1")
    single = fit_forest(
        x,
        y,
        params={"n_estimators": 3, "max_depth": 2, "min_samples_leaf": 5, "max_features": "sqrt"},
        seed=1,
    )
    assert single.n_jobs == 1


def test_bounded_threads_rejects_a_nonpositive_limit() -> None:
    with pytest.raises(ValueError, match="positive integer"), bounded_threads(0):
        pass
    with bounded_threads(1) as count:
        assert count == 1


def test_grid_boundary_reports_only_an_extreme_chosen_in_every_fold() -> None:
    grids = {
        "gradient_boosting": [
            {"l2": 1.0, "depth": 3},
            {"l2": 10.0, "depth": 5},
        ]
    }
    always_edge = {
        "gradient_boosting": {
            "folds": [
                {"parameters": {"l2": 10.0, "depth": 3}},
                {"parameters": {"l2": 10.0, "depth": 5}},
            ]
        }
    }
    found = grid_boundary_report(grids, always_edge)
    assert [(row["parameter"], row["edge"]) for row in found] == [("l2", "largest")]
    mixed = {
        "gradient_boosting": {
            "folds": [
                {"parameters": {"l2": 10.0, "depth": 3}},
                {"parameters": {"l2": 1.0, "depth": 5}},
            ]
        }
    }
    assert grid_boundary_report(grids, mixed) == []


def test_handoff_records_fold_specific_family_against_the_refit_family() -> None:
    fields = handoff_selection_fields(
        "nested_nonlinear",
        ["random_forest", "gradient_boosting", "random_forest"],
        "random_forest",
    )
    assert fields["primary_candidate"] == "nested_nonlinear"
    assert fields["secondary_benchmark"] == "expanded_logit"
    assert fields["refit_family_matches_every_fold"] is False
    agree = handoff_selection_fields("nested_nonlinear", ["random_forest"] * 3, "random_forest")
    assert agree["refit_family_matches_every_fold"] is True


def test_stored_partition_matches_the_phase2_assignment_and_digest() -> None:
    workbook = data_raw_dir() / WORKBOOK_NAME
    partition = artifacts_dir() / PARTITION_ARTIFACT
    if not workbook.is_file() or not partition.is_file():
        pytest.skip("untracked workbook or partition file is not in this checkout")
    record = partition_integrity(partition)
    assert record["matches_phase2_assignment"] is True
    assert record["workbook_matches_record"] is True
    assert record["partition_embeds_workbook_sha256"] is True
    assert record["partition_sha256"] == PARTITION_SHA256
