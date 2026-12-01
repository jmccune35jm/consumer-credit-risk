"""Mathematical checks for the development-sample model comparison.

The tests use constructed rows. They do not read the credit-card workbook
and they do not score the calibration or holdout partitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk.data.credit_cards import DEMOGRAPHIC_FEATURES, ID_COLUMN, TARGET_COLUMN
from credit_risk.evaluation.metrics import (
    average_precision,
    brier_score,
    classification_at_cutoff,
    clip_probability,
    logarithmic_loss,
    roc_auc,
)
from credit_risk.models.cross_validation import outer_folds, predict_intercept
from credit_risk.models.estimators import intercept_probability
from credit_risk.models.interpretation import fit_unpenalized_logit, paired_bootstrap
from credit_risk.models.study import EXPANDED_SPEC, run_development_study
from credit_risk.preprocessing.design import PAY_REFERENCE, DesignSpec, FoldDesign
from credit_risk.splits import IndexSplit


def test_intercept_score_equation_is_zero_at_the_sample_mean() -> None:
    outcome = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    probability = float(outcome.mean())
    score = outcome.sum() / probability - (outcome.size - outcome.sum()) / (1.0 - probability)
    assert score == pytest.approx(0.0)
    assert intercept_probability(outcome, 3) == pytest.approx(np.full(3, probability))


def test_logarithmic_loss_matches_the_bernoulli_contribution() -> None:
    outcome = np.array([0, 1, 1, 0])
    probability = np.array([0.2, 0.8, 0.4, 0.1])
    expected = -np.mean(outcome * np.log(probability) + (1 - outcome) * np.log(1 - probability))
    assert logarithmic_loss(outcome, probability) == pytest.approx(expected)
    assert brier_score(outcome, probability) == pytest.approx(np.mean((probability - outcome) ** 2))


def test_clip_keeps_a_zero_probability_finite() -> None:
    clipped = clip_probability(np.array([0.0, 1.0]))
    assert np.isfinite(logarithmic_loss(np.array([1, 0]), clipped))
    assert clipped[0] > 0.0
    assert clipped[1] < 1.0


def test_rank_metrics_on_a_perfect_ordering() -> None:
    outcome = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc(outcome, score) == pytest.approx(1.0)
    assert average_precision(outcome, score) == pytest.approx(1.0)
    tied = roc_auc(np.array([0, 1]), np.array([0.5, 0.5]))
    assert tied == pytest.approx(0.5)


def test_cutoff_counts_are_descriptive_arithmetic() -> None:
    outcome = np.array([0, 0, 1, 1])
    probability = np.array([0.2, 0.6, 0.4, 0.9])
    counts = classification_at_cutoff(outcome, probability, cutoff=0.5)
    assert counts["predicted_defaults"] == 2
    assert counts["true_positive"] == 1
    assert counts["false_positive"] == 1
    assert counts["accuracy"] == pytest.approx(0.5)
    assert counts["precision"] == pytest.approx(0.5)


def test_design_uses_training_moments_and_reference_codes() -> None:
    frame = pd.DataFrame(
        {
            "LIMIT_BAL": [0.0, 0.0, 100.0, 10.0],
            "PAY_0": [-1, -1, 2, 8],
        }
    )
    split = IndexSplit((0, 1, 2), (3,), (4,))
    design = FoldDesign(DesignSpec("toy", continuous=("LIMIT_BAL",), categorical=("PAY_0",)))
    design.fit(frame.iloc[:3], [0, 1, 2], split)
    transformed = design.transform(frame)
    training = np.array([0.0, 0.0, 100.0])
    scale = float(training.std(ddof=0))
    assert transformed[0, 0] == pytest.approx((0.0 - training.mean()) / scale)
    assert transformed[3, 0] == pytest.approx((10.0 - training.mean()) / scale)
    assert design.references["PAY_0"] == PAY_REFERENCE
    assert transformed[2, 1] == 1.0
    assert transformed[3, 1] == 0.0
    assert design.unseen_category_rows(frame.iloc[3:])["PAY_0"] == 1


def test_design_rejects_demographic_columns() -> None:
    with pytest.raises(ValueError, match="excluded"):
        DesignSpec("blocked", continuous=(ID_COLUMN,))
    with pytest.raises(ValueError, match="excluded"):
        DesignSpec("blocked", categorical=DEMOGRAPHIC_FEATURES[:1])


def test_median_imputation_is_fit_on_the_training_rows_only() -> None:
    frame = pd.DataFrame({"ratio": [1.0, 3.0, np.nan, 100.0]})
    split = IndexSplit((0, 1, 2), (3,), (4,))
    design = FoldDesign(DesignSpec("ratio", median_impute=("ratio",)))
    design.fit(frame.iloc[:3], [0, 1, 2], split)
    transformed = design.transform(frame.iloc[:3])
    assert transformed[2, 1] == 1.0
    held_out = design.transform(frame.iloc[3:])
    training_median = 2.0
    training_filled = np.array([1.0, 3.0, training_median])
    scale = float(training_filled.std(ddof=0))
    expected = (100.0 - training_filled.mean()) / scale
    assert held_out[0, 0] == pytest.approx(expected)
    assert held_out[0, 1] == 0.0


def test_outer_folds_are_shared_and_stratified() -> None:
    outcome = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    first = outer_folds(outcome, n_splits=2, seed=11)
    second = outer_folds(outcome, n_splits=2, seed=11)
    assert first[0][1].tolist() == second[0][1].tolist()
    covered = np.sort(np.concatenate([test for _train, test in first]))
    assert covered.tolist() == list(range(outcome.size))
    for train, test in first:
        assert set(train).isdisjoint(test)
        assert outcome[test].sum() > 0
        assert (1 - outcome[test]).sum() > 0


def test_intercept_predictions_use_the_training_fold_prevalence() -> None:
    outcome = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    folds = [
        (np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])),
        (np.array([4, 5, 6, 7]), np.array([0, 1, 2, 3])),
    ]
    predicted, _rows = predict_intercept(outcome, folds)
    assert predicted[4] == pytest.approx(0.25)
    assert predicted[0] == pytest.approx(0.75)


def test_unpenalized_logit_odds_ratio_on_a_simple_slope() -> None:
    rng = np.random.default_rng(5)
    limit = rng.normal(size=400)
    probability = 1.0 / (1.0 + np.exp(-(-0.2 + 0.5 * limit)))
    outcome = rng.binomial(1, probability)
    fit = fit_unpenalized_logit(("limit",), limit.reshape(-1, 1), outcome)
    assert fit["wald_intervals_reported"] is True
    slope = fit["coefficients"][1]
    assert slope["coefficient"] == pytest.approx(0.5, abs=0.35)
    assert slope["odds_ratio"] == pytest.approx(np.exp(slope["coefficient"]))


def test_paired_difference_matches_the_score_gap() -> None:
    outcome = np.array([0, 0, 1, 1, 0, 1])
    left = np.array([0.2, 0.3, 0.7, 0.8, 0.4, 0.6])
    right = np.array([0.3, 0.3, 0.6, 0.6, 0.4, 0.5])
    block = paired_bootstrap(outcome, left, right, n_bootstrap=200, seed=9)
    gap = logarithmic_loss(outcome, left) - logarithmic_loss(outcome, right)
    assert block["logarithmic_loss"]["difference"] == pytest.approx(gap)
    assert block["logarithmic_loss"]["low"] <= gap <= block["logarithmic_loss"]["high"]


def test_nested_study_keeps_outer_rows_out_of_their_prevalence() -> None:
    rng = np.random.default_rng(4)
    n_rows = 80
    outcome = np.array([0] * 60 + [1] * 20)
    rng.shuffle(outcome)
    frame = pd.DataFrame(
        {
            ID_COLUMN: np.arange(n_rows),
            "LIMIT_BAL": rng.normal(size=n_rows) * 10_000 + 50_000,
            "PAY_0": rng.choice([-2, -1, 0, 1, 2], size=n_rows),
            TARGET_COLUMN: outcome,
        }
    )
    for column in ("PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        frame[column] = rng.choice([-2, -1, 0, 1, 2], size=n_rows)
    for column in (
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "AGE",
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6",
    ):
        frame[column] = rng.normal(size=n_rows)
    frame.index = pd.Index(np.arange(n_rows))
    split = IndexSplit(tuple(range(n_rows)), (n_rows,), (n_rows + 1,))
    result, probabilities = run_development_study(
        frame,
        split,
        seed=4,
        n_outer=2,
        n_inner=2,
        n_bootstrap=20,
        n_permutations=1,
        logit_strengths=(1.0,),
        forest_grid=(
            {"n_estimators": 4, "max_depth": 2, "min_samples_leaf": 5, "max_features": "sqrt"},
        ),
        boosting_grid=(
            {
                "max_depth": 2,
                "learning_rate": 0.1,
                "max_iter": 3,
                "l2_regularization": 1.0,
                "max_features": 1.0,
            },
        ),
        run_sensitivity=False,
        run_importance=True,
        run_interpretation=False,
    )
    folds = outer_folds(outcome, n_splits=2, seed=4)
    for train, test in folds:
        train_prevalence = float(outcome[train].mean())
        assert probabilities["intercept"][test] == pytest.approx(train_prevalence)
        assert not np.isin(test, train).any()
    for name, values in probabilities.items():
        if name == "fold_id":
            continue
        assert np.isfinite(values).all()
        assert np.all(values > 0.0) and np.all(values < 1.0)
    assert set(EXPANDED_SPEC.continuous).isdisjoint(DEMOGRAPHIC_FEATURES)
    assert ID_COLUMN not in EXPANDED_SPEC.categorical
    assert result["selected_procedure"] in {"expanded_logit", "nested_nonlinear"}
    assert "outcome" not in result
