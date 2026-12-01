"""Targeted checks for the Phase 5 calibration study.

Arrays are constructed and are labeled as constructed. They are not account data.
Tests that compare a report with the saved validation predictions read gitignored
artifacts and are skipped when those are absent.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from credit_risk.calibration.calibrators import (
    IDENTITY_CLIP,
    ISOTONIC_OUTPUT_CLIP,
    OUTPUT_CLIP,
    BetaCalibrator,
    IdentityCalibrator,
    IsotonicCalibrator,
    LogisticCalibrator,
    fit_calibrator,
    logit,
)
from credit_risk.calibration.decisions import (
    COST_SCENARIOS,
    accept_threshold,
    decision_costs,
    scenario_summary,
)
from credit_risk.calibration.diagnostics import (
    calibration_intercept,
    calibration_line,
    expected_calibration_error,
    reliability_table,
    tie_summary,
)
from credit_risk.calibration.study import (
    SELECTION_TOLERANCE,
    bootstrap_replicates,
    build_protocol,
    freeze_protocol,
    protocol_digest,
    restrict_to_authorized,
    select_candidate,
)
from credit_risk.evaluation.metrics import average_precision, brier_score, logarithmic_loss, roc_auc
from credit_risk.exceptions import LeakageError
from credit_risk.paths import artifacts_dir, project_root

METHODS = ("logistic", "beta", "isotonic")


def constructed(n: int = 4000, seed: int = 7, slope: float = 0.8, shift: float = 0.3):
    """Scores whose true default log odds are ``shift + slope * logit(score)``."""
    rng = np.random.default_rng(seed)
    score = np.clip(rng.beta(1.2, 4.0, size=n), 1e-4, 1 - 1e-4)
    truth = expit(shift + slope * logit(score))
    return score, rng.binomial(1, truth), truth


# ----------------------------------------------------------- calibration mathematics


def test_logistic_calibration_recovers_constructed_parameters_and_score_equations() -> None:
    score, y, _ = constructed(n=40_000)
    calibrator = LogisticCalibrator().fit(score, y)
    assert calibrator.intercept == pytest.approx(0.3, abs=0.06)
    assert calibrator.slope == pytest.approx(0.8, abs=0.04)
    # Maximum likelihood score equations hold at an interior optimum.
    residual = expit(calibrator.intercept + calibrator.slope * logit(score)) - y
    assert abs(residual.mean()) < 1e-6
    assert abs((residual * logit(score)).mean()) < 1e-6


def test_logistic_calibration_agrees_with_an_independent_glm() -> None:
    score, y, _ = constructed(n=6000, seed=3)
    calibrator = LogisticCalibrator().fit(score, y)
    glm = sm.GLM(y, sm.add_constant(logit(score)), family=sm.families.Binomial()).fit()
    assert calibrator.intercept == pytest.approx(glm.params[0], abs=1e-5)
    assert calibrator.slope == pytest.approx(glm.params[1], abs=1e-5)
    line = calibration_line(y, score)
    assert line["intercept"] == pytest.approx(glm.params[0], abs=1e-6)
    assert line["slope"] == pytest.approx(glm.params[1], abs=1e-6)
    assert line["slope_se"] == pytest.approx(glm.bse[1], rel=1e-4)


def test_beta_calibration_solves_its_score_equations_and_nests_the_identity() -> None:
    score, y, _ = constructed(n=30_000, seed=11)
    calibrator = BetaCalibrator().fit(score, y)
    design = BetaCalibrator._design(score)
    residual = expit(design @ np.array([calibrator.c, calibrator.a, calibrator.b])) - y
    assert np.abs(design.T @ residual / y.size).max() < 1e-5
    # When the scores are calibrated by construction the fit is close to (0, 1, 1).
    rng = np.random.default_rng(5)
    calibrated = np.clip(rng.beta(1.2, 4.0, size=60_000), 1e-4, 1 - 1e-4)
    outcome = rng.binomial(1, calibrated)
    near_identity = BetaCalibrator().fit(calibrated, outcome)
    assert near_identity.c == pytest.approx(0.0, abs=0.08)
    assert near_identity.a == pytest.approx(1.0, abs=0.06)
    assert near_identity.b == pytest.approx(1.0, abs=0.06)


def test_monotone_constraints_prevent_a_reversed_map() -> None:
    rng = np.random.default_rng(2)
    score = np.clip(rng.uniform(0.02, 0.98, size=5000), 1e-4, 1 - 1e-4)
    outcome = rng.binomial(1, 1.0 - score)  # the relation is decreasing
    beta = BetaCalibrator().fit(score, outcome)
    logistic = LogisticCalibrator().fit(score, outcome)
    assert beta.a >= 0.0 and beta.b >= 0.0
    assert logistic.slope >= 0.0
    assert beta.fit_report["on_bound"][1] or beta.fit_report["on_bound"][2]
    assert logistic.fit_report["on_bound"][1]
    grid = np.linspace(0.01, 0.99, 200)
    assert np.all(np.diff(beta.predict(grid)) >= -1e-12)
    assert np.all(np.diff(logistic.predict(grid)) >= -1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_every_calibrator_is_nondecreasing_and_probability_valued(method: str) -> None:
    score, y, _ = constructed(n=3000, seed=4)
    calibrator = fit_calibrator(method, score, y)
    grid = np.concatenate(([0.0], np.sort(score), [1.0]))
    output = calibrator.predict(grid)
    assert np.all(np.diff(output) >= -1e-12)
    assert output.min() > 0.0 and output.max() < 1.0
    lower = ISOTONIC_OUTPUT_CLIP if method == "isotonic" else OUTPUT_CLIP
    assert output.min() >= lower - 1e-15
    assert output.max() <= 1 - lower + 1e-15


@pytest.mark.parametrize("method", ("identity", *METHODS))
def test_extreme_and_constant_scores_stay_finite(method: str) -> None:
    extremes = np.array([0.0, 1e-12, 0.5, 1.0 - 1e-12, 1.0])
    rng = np.random.default_rng(9)
    score, y, _ = constructed(n=500, seed=9)
    fitted = fit_calibrator(method, score, y)
    out = fitted.predict(extremes)
    assert np.isfinite(out).all() and (out > 0).all() and (out < 1).all()
    if method != "identity":
        constant = np.full(200, 0.3)
        outcome = rng.binomial(1, 0.3, size=200)
        flat = fit_calibrator(method, constant, outcome).predict(constant)
        assert np.isfinite(flat).all()
        assert flat.mean() == pytest.approx(outcome.mean(), abs=1e-3)


def test_one_class_fitting_samples_are_rejected() -> None:
    score = np.linspace(0.1, 0.9, 20)
    for method in METHODS:
        with pytest.raises(ValueError):
            fit_calibrator(method, score, np.zeros(20, dtype=int))


def test_identity_returns_the_raw_probability_and_estimates_nothing() -> None:
    score = np.array([1e-9, 0.01, 0.2, 0.5, 0.99])
    calibrator = IdentityCalibrator().fit(score, np.array([0, 0, 1, 1, 1]))
    assert np.array_equal(calibrator.predict(score), score)
    assert calibrator.parameters() == {"method": "identity"}
    assert IDENTITY_CLIP == 1e-15


def test_isotonic_flat_extrapolation_ties_and_clipping() -> None:
    score, y, _ = constructed(n=3000, seed=6)
    calibrator = IsotonicCalibrator().fit(score, y)
    low, high = calibrator.predict(np.array([0.0, 1.0]))
    inside = calibrator.predict(np.array([score.min(), score.max()]))
    assert low == pytest.approx(inside[0]) and high == pytest.approx(inside[1])
    mapped = calibrator.predict(score)
    assert tie_summary(mapped)["n_distinct"] < np.unique(score).size
    assert mapped.min() >= ISOTONIC_OUTPUT_CLIP and mapped.max() <= 1 - ISOTONIC_OUTPUT_CLIP
    # A separated sample would otherwise produce exact zeros and ones.
    separated = IsotonicCalibrator().fit(
        np.linspace(0.01, 0.99, 50), (np.arange(50) >= 25).astype(int)
    )
    pooled = separated.predict(np.linspace(0.0, 1.0, 11))
    assert pooled.min() == ISOTONIC_OUTPUT_CLIP and pooled.max() == 1 - ISOTONIC_OUTPUT_CLIP


# ------------------------------------------------------------------ metric correctness


def test_project_metrics_agree_with_scikit_learn_on_constructed_predictions() -> None:
    score, y, _ = constructed(n=2500, seed=8)
    tied = np.round(score, 2)
    for p in (score, tied):
        assert logarithmic_loss(y, p) == pytest.approx(log_loss(y, p), abs=1e-12)
        assert brier_score(y, p) == pytest.approx(brier_score_loss(y, p), abs=1e-12)
        assert roc_auc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
        assert average_precision(y, p) == pytest.approx(average_precision_score(y, p), abs=1e-12)


def test_fixed_offset_intercept_solves_its_estimating_equation() -> None:
    score, y, _ = constructed(n=3000, seed=12)
    shift = calibration_intercept(y, score)
    assert expit(shift + logit(score)).sum() == pytest.approx(y.sum(), abs=1e-6)
    # It is not the joint intercept unless the joint slope is one.
    line = calibration_line(y, score)
    assert abs(shift - line["intercept"]) > 1e-3 or abs(line["slope"] - 1.0) < 1e-3
    assert np.isnan(calibration_intercept(np.zeros(5), np.full(5, 0.2)))


def test_expected_calibration_error_on_a_hand_computed_example() -> None:
    p = np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    # Two bins: observed 0.25 vs 0.1 and 0.75 vs 0.9. Each has weight one half.
    assert expected_calibration_error(y, p, n_bins=2) == pytest.approx(0.5 * 0.15 + 0.5 * 0.15)
    assert expected_calibration_error(y, np.where(y == 1, 1.0, 0.0)) == 0.0
    rows = reliability_table(y, p, n_bins=2)
    assert [r["n"] for r in rows] == [4, 4]
    assert (
        rows[0]["observed_rate"] == 0.25
        and rows[0]["observed_low"] < 0.25 < rows[0]["observed_high"]
    )


def test_tied_predictions_stay_in_one_ece_bin() -> None:
    p = np.array([0.2] * 10 + [0.8] * 10)
    y = np.array([0] * 8 + [1] * 2 + [1] * 8 + [0] * 2)
    assert [r["n"] for r in reliability_table(y, p, n_bins=10)] == [10, 10]
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(0.0)


def test_decision_rule_costs_and_counts_on_a_small_example() -> None:
    assert accept_threshold(1.0, 1.0) == 0.5
    assert accept_threshold(10.0, 1.0) == pytest.approx(1 / 11)
    with pytest.raises(ValueError):
        accept_threshold(0.0, 1.0)
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.4, 0.3, 0.9])
    summary = scenario_summary(y, p, 2.0, 1.0)  # threshold 1/3
    assert summary["n_accepted"] == 2
    assert summary["false_accept"] == 1 and summary["false_reject"] == 1
    assert summary["realized_cost_per_account"] == pytest.approx((2.0 * 1 + 1.0 * 1) / 4)
    expected = (0.05 * 2 + 0.3 * 2 + 0.6 * 1 + 0.1 * 1) / 4
    assert summary["expected_cost_per_account"] == pytest.approx(expected)
    parts = decision_costs(y, p, 2.0, 1.0)
    assert parts["accept"].tolist() == [True, False, True, False]
    assert [s for s in COST_SCENARIOS[:2]] == [(1.0, 1.0), (2.0, 1.0)]


def test_selection_rule_prefers_the_simplest_eligible_method_and_source() -> None:
    rows = [
        {"id": "raw", "method": "identity", "source": "none", "loss": 0.4300},
        {"id": "iso", "method": "isotonic", "source": "mixed_nested", "loss": 0.4296},
        {"id": "beta_rf", "method": "beta", "source": "rf_specific", "loss": 0.4297},
        {"id": "beta_mixed", "method": "beta", "source": "mixed_nested", "loss": 0.4298},
    ]
    assert select_candidate(rows, SELECTION_TOLERANCE)["selected"] == "raw"
    assert select_candidate(rows, 0.00025)["selected"] == "beta_mixed"
    assert select_candidate(rows, 0.0)["selected"] == "iso"
    assert select_candidate(rows, 0.00041)["selected"] == "raw"
    assert select_candidate(rows[1:], 0.0003)["selected"] == "beta_mixed"
    with pytest.raises(ValueError):
        select_candidate([], 0.0)


# -------------------------------------------------------- isolation and reproducibility


def synthetic_table(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame({"ID": np.arange(n), "x": np.arange(n, dtype=float), "y": np.arange(n) % 2})


def test_holdout_rows_never_reach_an_analytical_frame() -> None:
    table = synthetic_table()
    development, validation, holdout = range(0, 18), range(18, 24), range(24, 30)
    poisoned = table.copy()
    poisoned.loc[list(holdout), "y"] = 99  # an impossible outcome that must never be read
    dev_frame, val_frame = restrict_to_authorized(poisoned, development, validation, holdout)
    assert set(dev_frame.index) == set(development) and set(val_frame.index) == set(validation)
    assert not (set(dev_frame.index) | set(val_frame.index)) & set(holdout)
    assert (dev_frame["y"] <= 1).all() and (val_frame["y"] <= 1).all()


def test_overlapping_or_incomplete_partitions_are_rejected() -> None:
    table = synthetic_table()
    with pytest.raises(LeakageError):
        restrict_to_authorized(table, range(0, 18), range(17, 24), range(24, 30))
    with pytest.raises(LeakageError):
        restrict_to_authorized(table, range(0, 18), range(18, 24), range(24, 29))
    with pytest.raises(LeakageError):
        restrict_to_authorized(table, [0, 0, 1], range(18, 24), range(24, 30))


def test_calibrator_fits_are_reproducible() -> None:
    score, y, _ = constructed(n=2000, seed=14)
    for method in METHODS:
        first = fit_calibrator(method, score, y).predict(score)
        second = fit_calibrator(method, score, y).predict(score)
        assert np.array_equal(first, second)


def test_bootstrap_is_reproducible_paired_and_zero_for_identical_candidates() -> None:
    score, y, _ = constructed(n=800, seed=15)
    predictions = {"a": score, "b": score.copy(), "c": np.clip(score * 1.1, 0, 1)}
    first = bootstrap_replicates(y, predictions, n_boot=25, seed=3)
    second = bootstrap_replicates(y, predictions, n_boot=25, seed=3)
    other = bootstrap_replicates(y, predictions, n_boot=25, seed=4)
    for key in first["a"]:
        assert np.array_equal(first["a"][key], second["a"][key], equal_nan=True)
        assert np.array_equal(first["a"][key], first["b"][key], equal_nan=True)
    assert not np.array_equal(first["a"]["logarithmic_loss"], other["a"]["logarithmic_loss"])
    assert not np.array_equal(first["a"]["brier_score"], first["c"]["brier_score"])
    assert first["a"]["roc_auc"].mean() == pytest.approx(roc_auc_score(y, score), abs=0.02)


def test_frozen_protocol_digest_is_stable_and_a_change_is_refused(tmp_path) -> None:
    assert protocol_digest(build_protocol()) == protocol_digest(build_protocol())
    target = tmp_path / "protocol.json"
    record = freeze_protocol(target)
    assert freeze_protocol(target)["sha256"] == record["sha256"]
    stored = json.loads(target.read_text())
    stored["sha256"] = "0" * 64
    target.write_text(json.dumps(stored))
    with pytest.raises(RuntimeError):
        freeze_protocol(target)
    protocol = build_protocol()
    assert protocol["selection"]["tolerance_nats"] == SELECTION_TOLERANCE
    assert [s["label"] for s in protocol["h3"]["scenarios"]] == ["1:1", "2:1", "5:1", "10:1"]


def test_stored_protocol_matches_the_code_when_present() -> None:
    path = project_root() / "reports" / "calibration_protocol.json"
    if not path.exists():
        pytest.skip("the calibration protocol has not been written")
    assert json.loads(path.read_text())["sha256"] == protocol_digest(build_protocol())


def test_report_values_match_the_saved_validation_predictions() -> None:
    saved_path = artifacts_dir() / "validation_predictions.npz"
    report_path = project_root() / "reports" / "calibration_comparison.json"
    if not saved_path.exists() or not report_path.exists():
        pytest.skip("validation artifacts are not present in this checkout")
    saved = np.load(saved_path)
    outcome = saved["outcome"]
    report = json.loads(report_path.read_text())["validation"]["candidates"]
    for key, block in report.items():
        p = saved[f"cand__{key}"]
        assert block["logarithmic_loss"] == pytest.approx(log_loss(outcome, p), abs=1e-9)
        assert block["brier_score"] == pytest.approx(brier_score_loss(outcome, p), abs=1e-12)
        assert block["roc_auc"] == pytest.approx(roc_auc_score(outcome, p), abs=1e-12)
        assert block["average_precision"] == pytest.approx(
            average_precision_score(outcome, p), abs=1e-12
        )
        assert block["mean_predicted"] == pytest.approx(p.mean(), abs=1e-12)
