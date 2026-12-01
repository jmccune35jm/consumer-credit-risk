"""Targeted checks for the Phase 6 economic decision study.

Arrays are constructed and are labeled as constructed. They are not account data. Tests that
compare the reports with the saved validation predictions read gitignored artifacts and are
skipped when those are absent. Where possible the oracle is independent of the code under test
(a brute-force enumeration, scikit-learn, or hand arithmetic).
"""

from __future__ import annotations

import ast
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.calibration.decisions import accept_threshold
from credit_risk.calibration.study import restrict_to_authorized
from credit_risk.economics import fairness as fair
from credit_risk.economics import output as economics_output
from credit_risk.economics import protocol as proto
from credit_risk.economics import study
from credit_risk.economics.decisions import (
    accept_set,
    ascending_order,
    capacity_count,
    capacity_policy,
    constant_policy,
    constant_policy_risk,
    cost_matrix,
    expected_action_costs,
    information_value,
    log_odds_shift,
    policy_cost_vectors,
    policy_disagreement,
    policy_summary,
    rate,
    relative_reduction,
    threshold_sweep,
    tie_neutral_cost,
)
from credit_risk.economics.fairness_report import build_fairness_report
from credit_risk.economics.report import build_report
from credit_risk.economics.report_format import est, rate_cell
from credit_risk.exceptions import LeakageError
from credit_risk.paths import artifacts_dir, project_root

RATIOS = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0)


def constructed_scores(n: int = 3000, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Constructed probabilities and outcomes drawn from them (a calibrated scorer)."""
    rng = np.random.default_rng(seed)
    p = np.clip(rng.beta(0.8, 2.6, size=n), 1e-4, 1 - 1e-4)
    y = (rng.uniform(size=n) < p).astype(int)
    return p, y


# ---------------------------------------------------------------- decision mathematics


@pytest.mark.parametrize("ratio", RATIOS)
def test_threshold_is_the_ratio_c_over_l_plus_c_and_is_the_indifference_point(ratio: float) -> None:
    threshold = accept_threshold(ratio, 1.0)
    assert threshold == pytest.approx(1.0 / (ratio + 1.0), abs=1e-15)
    accept_cost, reject_cost = expected_action_costs([threshold], ratio, 1.0)
    assert accept_cost[0] == pytest.approx(reject_cost[0], abs=1e-12)
    # incremental cost of accepting, p (L + C) - C, is increasing in p and zero at the threshold
    grid = np.linspace(0.0, 1.0, 11)
    incremental = grid * (ratio + 1.0) - 1.0
    assert (np.diff(incremental) > 0).all()


def test_cost_matrix_and_input_validation() -> None:
    matrix = cost_matrix(3.0, 1.0)
    assert matrix.tolist() == [[0.0, 3.0], [1.0, 0.0]]  # rows accept, reject; columns Y=0, Y=1
    with pytest.raises(ValueError):
        cost_matrix(0.0, 1.0)
    with pytest.raises(ValueError):
        cost_matrix(1.0, -1.0)


@pytest.mark.parametrize("ratio", (0.5, 2.0, 7.5, 20.0))
def test_bayes_rule_picks_the_cheaper_action_for_every_account(ratio: float) -> None:
    p, _ = constructed_scores(500, seed=2)
    accept_cost, reject_cost = expected_action_costs(p, ratio, 1.0)
    chosen = accept_set(p, accept_threshold(ratio, 1.0))
    assert np.array_equal(chosen, accept_cost <= reject_cost)


def test_ties_at_the_threshold_are_accepted() -> None:
    threshold = accept_threshold(3.0, 1.0)
    mask = accept_set([threshold - 1e-9, threshold, threshold + 1e-9], threshold)
    assert mask.tolist() == [True, True, False]


def test_realized_and_expected_cost_by_hand() -> None:
    # constructed example: 4 accounts, L = 2, C = 1
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.6, 0.8])
    accept = np.array([True, True, False, False])
    parts = policy_cost_vectors(y, p, accept, 2.0, 1.0)
    # realized: accept y=0 -> 0; accept y=1 -> L=2; reject y=0 -> C=1; reject y=1 -> 0
    assert parts["realized"].tolist() == [0.0, 2.0, 1.0, 0.0]
    # expected: accept -> p L; reject -> (1 - p) C
    assert parts["expected"] == pytest.approx([0.2, 0.8, 0.4, 0.2])
    summary = policy_summary(y, p, accept, 2.0, 1.0)
    assert summary["realized_cost_per_account"] == pytest.approx(0.75)
    assert summary["expected_cost_per_account"] == pytest.approx(0.4)
    assert summary["expected_minus_realized"] == pytest.approx(0.4 - 0.75)
    assert summary["false_accept"] == 1 and summary["false_reject"] == 1
    assert summary["default_rate_among_accepted"] == pytest.approx(0.5)
    assert summary["default_rate_among_rejected"] == pytest.approx(0.5)


def test_expected_cost_can_use_different_probabilities_from_the_ones_that_set_the_policy() -> None:
    y = np.array([0, 1])
    accept = np.array([True, False])
    own = policy_cost_vectors(y, [0.2, 0.9], accept, 2.0, 1.0)
    other = policy_cost_vectors(y, [0.5, 0.5], accept, 2.0, 1.0)
    assert own["realized"].tolist() == other["realized"].tolist()
    assert own["expected"].tolist() != other["expected"].tolist()


def test_equal_costs_reproduce_the_conventional_cutoff_exactly() -> None:
    p, y = constructed_scores(2000, seed=3)
    economic = accept_set(p, accept_threshold(1.0, 1.0))
    conventional = accept_set(p, 0.5)
    assert np.array_equal(economic, conventional)
    change = policy_disagreement(conventional, economic)
    assert change["n_changed"] == 0
    assert (
        policy_summary(y, p, economic, 1.0, 1.0)["realized_cost_per_account"]
        == policy_summary(y, p, conventional, 1.0, 1.0)["realized_cost_per_account"]
    )
    assert accept_threshold(1.0, 1.0) == 0.5


def test_disagreement_count_is_the_mass_between_the_thresholds_and_has_a_direction() -> None:
    p = np.array([0.05, 0.2, 0.3, 0.45, 0.5, 0.55, 0.7])
    # L = 3: t = 0.25. Conventional accepts p <= 0.5, economic accepts p <= 0.25
    conventional, economic = accept_set(p, 0.5), accept_set(p, 0.25)
    change = policy_disagreement(conventional, economic)
    assert change["n_changed"] == int(((p > 0.25) & (p <= 0.5)).sum()) == 3
    assert change["first_accept_second_reject"] == 3
    assert change["first_reject_second_accept"] == 0
    # L = 0.5: t = 2/3. The direction reverses
    reverse = policy_disagreement(accept_set(p, 0.5), accept_set(p, 2 / 3))
    assert reverse["first_accept_second_reject"] == 0
    # only 0.55 lies in (0.5, 2/3]; 0.7 is above 2/3
    assert reverse["first_reject_second_accept"] == int(((p > 0.5) & (p <= 2 / 3)).sum()) == 1
    with pytest.raises(ValueError):
        policy_disagreement([True, False], [True])


@pytest.mark.parametrize("ratio", (2.0, 5.0, 10.0))
def test_moving_accounts_pays_exactly_when_their_default_rate_exceeds_the_break_even_rate(
    ratio: float,
) -> None:
    p, y = constructed_scores(4000, seed=4)
    threshold = accept_threshold(ratio, 1.0)
    conventional, economic = accept_set(p, 0.5), accept_set(p, threshold)
    moved = conventional != economic
    saving = (
        policy_summary(y, p, conventional, ratio, 1.0)["realized_cost_per_account"]
        - policy_summary(y, p, economic, ratio, 1.0)["realized_cost_per_account"]
    )
    default_rate = y[moved].mean()
    assert (saving > 0) == (default_rate > threshold)


# ----------------------------------------------------------------- undefined quantities


def test_undefined_rates_are_none_not_zero() -> None:
    assert rate(0, 0) is None
    assert rate(0, 5) == 0.0
    assert relative_reduction(0.0, 0.0) is None
    assert relative_reduction(0.0, 0.3) is None
    assert relative_reduction(2.0, 1.5) == pytest.approx(0.25)
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4])
    everyone = policy_summary(y, p, np.ones(4, dtype=bool), 1.0, 1.0)
    assert everyone["default_rate_among_rejected"] is None
    assert everyone["mean_predicted_among_rejected"] is None
    assert "default_rate_among_rejected" in everyone["undefined"]
    assert everyone["default_rate_among_accepted"] == pytest.approx(0.5)
    nobody = policy_summary(y, p, np.zeros(4, dtype=bool), 1.0, 1.0)
    assert nobody["default_rate_among_accepted"] is None
    assert nobody["acceptance_rate"] == 0.0
    assert "default_rate_among_accepted" in nobody["undefined"]


def test_reduction_record_withholds_relative_reduction_for_a_zero_benchmark() -> None:
    zeros = np.zeros(20)
    record = study.reduction_record(0.0, 0.0, zeros, zeros)
    assert record["relative_reduction"] is None
    assert record["absolute_reduction"]["estimate"] == 0.0
    mixed = study.reduction_record(
        0.5, 0.25, np.array([0.5] * 10 + [0.0] * 10), np.array([0.25] * 10 + [0.0] * 10)
    )
    assert mixed["relative_replicates_excluded"] == 10
    assert mixed["relative_reduction"]["estimate"] == pytest.approx(0.5)


# ----------------------------------------------------------- value of information


@pytest.mark.parametrize("ratio", RATIOS)
def test_model_implied_value_is_nonnegative_and_bounded_by_the_constant_policy_cost(
    ratio: float,
) -> None:
    for seed in range(5):
        p, _ = constructed_scores(1500, seed=10 + seed)
        value = information_value(p, ratio, 1.0)
        assert value["value"] >= -1e-12  # Jensen: E[p] is the implied prevalence
        assert value["value"] <= value["r0"] + 1e-12
        assert value["r0"] == pytest.approx(
            constant_policy_risk(float(p.mean()), ratio, 1.0), abs=1e-15
        )


def test_value_is_zero_when_every_probability_is_the_same_and_matches_hand_arithmetic() -> None:
    assert information_value(np.full(50, 0.3), 3.0, 1.0)["value"] == pytest.approx(0.0, abs=1e-15)
    # p in {0.1, 0.5}: L = 2, C = 1. pi = 0.3, R0 = min(0.6, 0.7) = 0.6,
    # R1 = mean(min(0.2, 0.9), min(1.0, 0.5)) = mean(0.2, 0.5) = 0.35, V = 0.25
    value = information_value(np.array([0.1, 0.5]), 2.0, 1.0)
    assert value["r0"] == pytest.approx(0.6) and value["r1"] == pytest.approx(0.35)
    assert value["value"] == pytest.approx(0.25)
    assert value["share_of_perfect_information_value"] == pytest.approx(0.25 / 0.6)


def test_constant_policy_rule_follows_the_development_prevalence() -> None:
    assert constant_policy(0.2, 1.0, 1.0) == "accept_all"  # pi L = 0.2 <= 0.8
    assert constant_policy(0.6, 1.0, 1.0) == "reject_all"
    assert constant_policy(0.2, 3.0, 1.0) == "accept_all"  # pi L = 0.6 <= 0.8
    assert constant_policy(0.2, 5.0, 1.0) == "reject_all"  # pi L = 1.0 > 0.8
    # equality resolves toward accepting: pi L = (1 - pi) C at pi = 0.25, L = 3, C = 1
    assert constant_policy(0.25, 3.0, 1.0) == "accept_all"
    assert constant_policy(0.26, 3.0, 1.0) == "reject_all"
    with pytest.raises(ValueError):
        constant_policy(1.2, 1.0, 1.0)


# ---------------------------------------------------------------- capacity and ties


def brute_force_best(delta: np.ndarray, limit: int) -> float:
    """Minimum of sum of delta over all subsets of size at most ``limit`` (an oracle)."""
    n = delta.size
    best = 0.0
    for size in range(1, min(limit, n) + 1):
        for subset in itertools.combinations(range(n), size):
            best = min(best, float(delta[list(subset)].sum()))
    return best


@pytest.mark.parametrize("ratio", (0.5, 2.0, 5.0))
@pytest.mark.parametrize("fraction", (0.25, 0.5, 0.75))
def test_maximum_capacity_is_the_optimal_subset_and_never_forces_positive_cost_accounts(
    ratio: float, fraction: float
) -> None:
    rng = np.random.default_rng(int(ratio * 10 + fraction * 100))
    p = np.round(rng.uniform(0.01, 0.9, size=12), 3)
    delta = p * (ratio + 1.0) - 1.0
    result = capacity_policy(p, fraction, ratio, 1.0)
    limit = capacity_count(p.size, fraction)
    achieved = float(delta[result["mask"]].sum())
    assert achieved == pytest.approx(brute_force_best(delta, limit), abs=1e-12)
    assert (delta[result["mask"]] <= 1e-12).all()
    assert result["n_forced_above_threshold"] == 0
    assert result["n_accepted"] == min(limit, int((p <= accept_threshold(ratio, 1.0)).sum()))
    assert result["binding"] == (limit < result["economic_set_size"])


def test_mandatory_quota_fills_exactly_k_and_forces_positive_cost_accounts() -> None:
    p = np.array([0.05, 0.1, 0.4, 0.6, 0.8, 0.95])
    ratio = 3.0  # t = 0.25, so two accounts are below the threshold
    maximum = capacity_policy(p, 0.5, ratio, 1.0)
    quota = capacity_policy(p, 0.5, ratio, 1.0, mandatory=True)
    assert maximum["n_accepted"] == 2 and not maximum["mandatory"]
    assert quota["n_accepted"] == 3 and quota["mandatory"]
    assert quota["n_forced_above_threshold"] == 1
    assert quota["mask"].tolist() == [True, True, True, False, False, False]
    expected_extra = 0.4 * (ratio + 1.0) - 1.0
    delta = p * (ratio + 1.0) - 1.0
    assert delta[quota["mask"]].sum() - delta[maximum["mask"]].sum() == pytest.approx(
        expected_extra
    )
    assert expected_extra > 0


def test_capacity_shadow_price_and_marginal_account() -> None:
    p = np.array([0.02, 0.05, 0.08, 0.12, 0.2, 0.4])
    ratio = 9.0  # t = 0.1, three accounts qualify
    slack = capacity_policy(p, 1.0, ratio, 1.0)
    assert slack["shadow_price"] == 0.0 and not slack["binding"]
    tight = capacity_policy(p, 0.5, ratio, 1.0)  # K = 3 equals the economic set, still slack
    assert not tight["binding"]
    binding = capacity_policy(p, 0.34, ratio, 1.0)  # K = 2 < 3
    assert binding["binding"] and binding["n_accepted"] == 2
    assert binding["marginal_probability"] == pytest.approx(0.05)
    assert binding["shadow_price"] == pytest.approx(1.0 - 0.05 * (ratio + 1.0))  # C - p (L + C)


def test_capacity_count_floors_without_floating_point_error() -> None:
    assert capacity_count(100, 0.07) == 7
    assert capacity_count(6000, 0.25) == 1500
    assert capacity_count(6000, 0.75) == 4500
    assert capacity_count(3, 0.5) == 1
    with pytest.raises(ValueError):
        capacity_count(10, 1.5)


def test_ties_are_ordered_deterministically_by_row_position() -> None:
    p = np.array([0.3, 0.1, 0.3, 0.1, 0.3, 0.2])
    order = ascending_order(p)
    assert order.tolist() == [1, 3, 5, 0, 2, 4]
    assert np.array_equal(order, ascending_order(p.copy()))
    # K = 4: the two 0.1s (rows 1, 3), the 0.2 (row 5), then the first 0.3 by row position (row 0)
    chosen = capacity_policy(p, 4 / 6, 3.0, 1.0, mandatory=True)
    assert chosen["mask"].tolist() == [True, True, False, True, False, True]


def test_split_boundary_tie_is_flagged_and_the_tie_neutral_cost_is_the_expectation() -> None:
    p = np.array([0.1, 0.2, 0.2, 0.2, 0.2, 0.9])
    y = np.array([0, 1, 0, 0, 1, 1])
    result = capacity_policy(p, 0.5, 9.0, 1.0, mandatory=True)  # K = 3: 0.1 and two of the four 0.2
    assert result["boundary_tie_size"] == 4 and result["boundary_tie_selected"] == 2
    assert result["boundary_tie_split"]
    neutral = tie_neutral_cost(y, p, result["mask"], 9.0, 1.0)
    # all C(4,2) = 6 equally likely choices of two of the four tied accounts
    costs = []
    tied = [1, 2, 3, 4]
    for pick in itertools.combinations(tied, 2):
        mask = np.zeros(6, dtype=bool)
        mask[[0, *pick]] = True
        costs.append(policy_cost_vectors(y, p, mask, 9.0, 1.0)["realized"].mean())
    assert neutral == pytest.approx(float(np.mean(costs)), abs=1e-12)
    # an unsplit boundary has no ambiguity
    whole = capacity_policy(p, 5 / 6, 9.0, 1.0, mandatory=True)
    assert not whole["boundary_tie_split"]
    assert tie_neutral_cost(y, p, whole["mask"], 9.0, 1.0) == pytest.approx(
        policy_cost_vectors(y, p, whole["mask"], 9.0, 1.0)["realized"].mean()
    )


def test_threshold_sweep_matches_direct_evaluation() -> None:
    p, y = constructed_scores(1200, seed=5)
    grid = [0.02, 0.1, 0.25, 0.5, 0.8]
    sweep = threshold_sweep(y, p, grid, 3.0, 1.0)
    for index, t in enumerate(grid):
        mask = accept_set(p, t)
        direct = policy_summary(y, p, mask, 3.0, 1.0)
        assert sweep["n_accepted"][index] == direct["n_accepted"]
        assert sweep["realized_cost_per_account"][index] == pytest.approx(
            direct["realized_cost_per_account"], abs=1e-12
        )
        assert sweep["expected_cost_per_account"][index] == pytest.approx(
            direct["expected_cost_per_account"], abs=1e-12
        )
        observed = sweep["observed_default_rate_accepted"][index]
        assert (observed is None) == (direct["n_accepted"] == 0)
        if observed is not None:
            assert observed == pytest.approx(direct["default_rate_among_accepted"], abs=1e-12)
    assert threshold_sweep(y, p, [0.0], 3.0, 1.0)["observed_default_rate_accepted"] == [None]


@pytest.mark.parametrize("delta", (-0.25, -0.1, 0.1, 0.25))
@pytest.mark.parametrize("ratio", (0.5, 3.0, 10.0))
def test_log_odds_shift_is_exactly_a_rescaling_of_the_cost_ratio(
    delta: float, ratio: float
) -> None:
    p, _ = constructed_scores(20000, seed=6)
    shifted = accept_set(log_odds_shift(p, delta), accept_threshold(ratio, 1.0))
    rescaled = accept_set(p, accept_threshold(ratio * math.exp(delta), 1.0))
    assert np.array_equal(shifted, rescaled)
    assert log_odds_shift(np.array([0.5]), delta)[0] == pytest.approx(1 / (1 + math.exp(-delta)))
    # a positive shift raises the probabilities and so cannot enlarge the accept set
    base = int(accept_set(p, accept_threshold(ratio, 1.0)).sum())
    assert int(shifted.sum()) <= base if delta > 0 else int(shifted.sum()) >= base


# ----------------------------------------------------------------------- bootstrap


def test_bootstrap_is_reproducible_paired_and_matches_explicit_resampling() -> None:
    first = study.PairedBootstrap(200, n_boot=30, seed=11)
    second = study.PairedBootstrap(200, n_boot=30, seed=11)
    other = study.PairedBootstrap(200, n_boot=30, seed=12)
    assert np.array_equal(first.counts, second.counts)
    assert not np.array_equal(first.counts, other.counts)
    assert (first.counts.sum(axis=1) == 200).all()
    rng = np.random.default_rng(11)
    indices = rng.integers(0, 200, size=200)
    values = np.random.default_rng(0).uniform(size=200)
    assert first.means(values)[0] == pytest.approx(values[indices].mean(), abs=1e-12)
    # pairing: identical policies have identical replicate costs, so the difference is exactly zero
    stacked = np.column_stack([values, values])
    means = first.means(stacked)
    assert np.array_equal(means[:, 0], means[:, 1])
    record = study.difference_record(0.0, means[:, 0] - means[:, 1])
    assert record["low"] == 0.0 and record["high"] == 0.0


def test_bootstrap_interval_brackets_the_point_estimate_and_scales_with_the_sample() -> None:
    values = np.random.default_rng(3).uniform(size=2000)
    boot = study.PairedBootstrap(2000, n_boot=400, seed=5)
    replicate = boot.means(values)
    record = study.difference_record(float(values.mean()), replicate)
    assert record["low"] < values.mean() < record["high"]
    assert record["se"] == pytest.approx(values.std(ddof=1) / math.sqrt(2000), rel=0.15)


def constructed_inputs(n: int = 1500, seed: int = 21) -> dict[str, object]:
    """Constructed inputs with the keys the study reads. Not account data."""
    p, y = constructed_scores(n, seed)
    rng = np.random.default_rng(seed + 1)
    keys = [
        proto.PRIMARY,
        proto.BENCHMARK,
        proto.BENCHMARK_RAW,
        *proto.RF_SENSITIVITY,
        *proto.LOGIT_SENSITIVITY,
    ]
    predictions = {
        key: np.clip(p * np.exp(rng.normal(0, 0.05, size=n)), 1e-4, 1 - 1e-4) for key in keys
    }
    predictions[proto.PRIMARY] = p
    return {"y": y, "p": predictions, "development_prevalence": float(y.mean())}


def test_study_blocks_are_reproducible_and_internally_consistent() -> None:
    inputs = constructed_inputs()
    boot = study.PairedBootstrap(inputs["y"].size, n_boot=40, seed=7)
    ratios = (1.0, 2.0, 5.0)
    store = study.evaluate_grid(inputs, boot, ratios, include_sensitivity=False)
    again = study.evaluate_grid(inputs, boot, ratios, include_sensitivity=False)
    scenarios = study.scenario_block(inputs, store, ratios)
    assert json.dumps(scenarios, sort_keys=True, default=float) == json.dumps(
        study.scenario_block(inputs, again, ratios), sort_keys=True, default=float
    )
    h4 = study.h4_block(inputs, store, ratios)
    one_to_one = next(r for r in h4["rows"] if r["ratio"] == 1.0)
    assert one_to_one["n_changed"] == 0
    assert one_to_one["realized_cost_difference"]["estimate"] == 0.0
    for row in h4["rows"]:
        if row["ratio"] > 1.0:
            assert row["conventional_reject_economic_accept"] == 0
            assert row["n_changed"] == row["conventional_accept_economic_reject"]
    # the expected-cost difference is nonpositive under the primary probabilities by construction
    for row in h4["rows"]:
        assert row["expected_cost_difference"]["estimate"] <= 1e-12
    for scenario in scenarios:
        economic = scenario["policies"]["rf_economic"]
        for name in ("accept_all", "reject_all", "rf_conventional"):
            other = scenario["policies"][name]["expected_cost_under_primary_probabilities"]
            assert economic["expected_cost_under_primary_probabilities"] <= other + 1e-12


# ---------------------------------------------------------------------------- fairness


def test_small_groups_and_denominators_are_suppressed_or_flagged_not_reported_as_zero() -> None:
    empty = fair.rate_estimate(0, 0)
    assert empty["value"] is None and empty["status"] == "suppressed"
    tiny = fair.rate_estimate(3, fair.SUPPRESS_RATE_BELOW - 1)
    assert tiny["value"] is None and tiny["low"] is None
    low = fair.rate_estimate(10, fair.FLAG_RATE_BELOW - 1)
    assert low["status"] == "low_precision" and low["value"] == pytest.approx(10 / 99)
    solid = fair.rate_estimate(40, 200)
    assert solid["status"] == "ok" and solid["low"] < 0.2 < solid["high"]
    assert rate_cell(empty).startswith("suppressed") and "0.0%" not in rate_cell(empty)
    assert rate_cell(low).endswith("†")


def test_wilson_interval_matches_the_closed_form_and_stays_inside_the_unit_interval() -> None:
    low, high = fair.wilson_interval(30, 100)
    z, p_hat, n = fair.Z95, 0.3, 100
    centre = (p_hat + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    assert (low, high) == pytest.approx((centre - half, centre + half), abs=1e-12)
    zero_low, zero_high = fair.wilson_interval(0, 50)
    assert zero_low == pytest.approx(0.0, abs=1e-12) and 0 < zero_high < 0.2


def test_fairness_denominators_by_group_are_the_stated_counts() -> None:
    # constructed: 10 accounts in one group
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    accept = np.array([True, False, False, True, True, False, False, False, False, False])
    p = np.linspace(0.05, 0.95, 10)
    metrics = fair.group_scenario_metrics(y, p, accept)
    assert (
        metrics["acceptance_rate"]["numerator"] == 3
        and metrics["acceptance_rate"]["denominator"] == 10
    )
    assert metrics["false_acceptance_rate"]["numerator"] == 1  # accepted defaults
    assert metrics["false_acceptance_rate"]["denominator"] == 3  # all defaults
    assert (
        metrics["false_rejection_rate"]["numerator"] == 5
    )  # rejected non-defaults (7 - 2 accepted)
    assert metrics["false_rejection_rate"]["denominator"] == 7  # all non-defaults
    assert metrics["default_rate_among_accepted"]["numerator"] == 1
    assert metrics["default_rate_among_accepted"]["denominator"] == 3  # accepted accounts
    assert metrics["n_accepted"] == 3 and metrics["accepted_defaults"] == 1


def test_group_calibration_discrepancy_is_mean_predicted_minus_observed() -> None:
    rng = np.random.default_rng(8)
    p = rng.uniform(0.05, 0.6, size=400)
    y = (rng.uniform(size=400) < p).astype(int)
    record = fair.group_calibration(y, p)
    assert record["calibration_discrepancy"] == pytest.approx(p.mean() - y.mean(), abs=1e-12)
    assert record["observed_to_expected"] == pytest.approx(y.sum() / p.sum(), abs=1e-12)
    assert record["calibration_discrepancy_low"] < record["calibration_discrepancy"]
    assert record["prevalence"]["value"] == pytest.approx(y.mean())
    suppressed = fair.group_calibration(y[:10], p[:10])
    assert suppressed["calibration_discrepancy"] is None


def test_delong_auc_agrees_with_scikit_learn_and_a_bootstrap_standard_error() -> None:
    rng = np.random.default_rng(9)
    n = 1200
    y = (rng.uniform(size=n) < 0.3).astype(int)
    score = np.round(rng.normal(loc=y * 1.0, scale=1.0), 1)  # includes ties
    record = fair.delong_auc(y, score)
    assert record["auc"] == pytest.approx(roc_auc_score(y, score), abs=1e-12)
    boot = []
    for _ in range(300):
        index = rng.integers(0, n, size=n)
        boot.append(roc_auc_score(y[index], score[index]))
    assert record["se"] == pytest.approx(float(np.std(boot, ddof=1)), rel=0.2)
    assert record["low"] < record["auc"] < record["high"]
    small = fair.delong_auc(np.array([1] * 5 + [0] * 100), np.arange(105, dtype=float))
    assert small["auc"] is None and small["n_default"] == 5


def test_newcombe_difference_interval_and_withheld_differences() -> None:
    a, b = fair.rate_estimate(60, 200), fair.rate_estimate(40, 200)
    record = fair.difference_interval(a, b)
    assert record["difference"] == pytest.approx(0.1)
    assert record["low"] < 0.1 < record["high"]
    flipped = fair.difference_interval(b, a)
    assert flipped["difference"] == pytest.approx(-0.1)
    assert (flipped["low"], flipped["high"]) == pytest.approx(
        (-record["high"], -record["low"]), abs=1e-12
    )
    withheld = fair.difference_interval(a, fair.rate_estimate(3, 10))
    assert withheld["difference"] is None


def test_age_bands_cover_the_boundaries_and_keep_ages_below_the_first_band() -> None:
    ages = np.array([20, 21, 29, 30, 39, 40, 49, 50, 79])
    labels = fair.age_band(ages).tolist()
    assert labels == [
        "under 21",
        "21-29",
        "21-29",
        "30-39",
        "30-39",
        "40-49",
        "40-49",
        "50+",
        "50+",
    ]
    with pytest.raises(ValueError):
        fair.age_band(np.array([30.0, np.nan]))


def test_undocumented_codes_stay_separate_and_are_also_pooled_never_merged_into_others() -> None:
    codes = np.array([1, 2, 3, 4, 0, 5, 6, 5, 2, 1])
    groups = fair.demographic_groups("EDUCATION", codes)
    by_kind: dict[str, list[dict[str, object]]] = {}
    for group in groups:
        by_kind.setdefault(group["kind"], []).append(group)
    assert {g["label"] for g in by_kind["undocumented_code"]} >= {
        f"{code} ({fair.UNDOCUMENTED_NOTE})" for code in (0, 5, 6)
    }
    pooled = by_kind["undocumented_pooled"][0]
    assert pooled["mask"].sum() == 4  # codes 0, 5, 6, 5
    assert not pooled["documented"]
    documented = {g["label"]: int(g["mask"].sum()) for g in by_kind["documented"]}
    others = next(count for label, count in documented.items() if label.startswith("4"))
    assert others == 1  # the documented code 4 only; undocumented codes are not folded in
    sex = fair.demographic_groups("SEX", np.array([1, 2, 2, 1, 2]))
    assert [int(g["mask"].sum()) for g in sex] == [2, 3]
    with pytest.raises(ValueError):
        fair.demographic_groups("RACE", codes)


def test_score_association_diagnostics_have_the_stated_orientation() -> None:
    rng = np.random.default_rng(12)
    n = 3000
    sex = rng.integers(1, 3, size=n)
    p = np.clip(0.2 + 0.05 * (sex == 1) + rng.normal(0, 0.03, size=n), 0.01, 0.99)
    record = fair.score_association("SEX", p, sex)
    assert record["auc"] < 0.5  # females (code 2) score lower in this construction
    assert record["n_female"] + record["n_male"] == n
    age = rng.integers(21, 70, size=n)
    assert fair.score_association("AGE", p + 0.002 * age, age)["rho"] > 0.3
    education = rng.integers(1, 4, size=n)
    assert fair.score_association("EDUCATION", p, education)["eta_squared"] < 0.01
    grouped = fair.eta_squared(np.array([0.0, 0.0, 1.0, 1.0]), np.array([1, 1, 2, 2]))
    assert grouped == pytest.approx(1.0)
    assert fair.eta_squared(np.ones(4), np.array([1, 1, 2, 2])) is None


# ------------------------------------------------------------- isolation and protocol


def test_holdout_rows_never_reach_the_economic_analysis_frames() -> None:
    table = pd.DataFrame({"ID": np.arange(30), "x": np.arange(30.0), "y": np.arange(30) % 2})
    development, validation, holdout = range(0, 18), range(18, 24), range(24, 30)
    poisoned = table.copy()
    poisoned.loc[list(holdout), "y"] = 99
    dev_frame, val_frame = restrict_to_authorized(poisoned, development, validation, holdout)
    assert not (set(dev_frame.index) | set(val_frame.index)) & set(holdout)
    assert (dev_frame["y"] <= 1).all() and (val_frame["y"] <= 1).all()
    with pytest.raises(LeakageError):
        restrict_to_authorized(table, range(0, 18), range(17, 24), range(24, 30))


def test_phase6_code_loads_only_authorized_frames_and_never_names_the_holdout_partition() -> None:
    package = project_root() / "src" / "credit_risk" / "economics"
    loader = (package / "study.py").read_text()
    assert "load_authorized_frames" in loader
    for path in package.glob("*.py"):
        tree = ast.parse(path.read_text())
        calls = {
            node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
        }
        assert not {name for name in calls if "holdout" in name.lower()}, path.name


def test_protocol_digest_is_stable_and_a_change_is_refused(tmp_path: Path) -> None:
    assert proto.protocol_digest(proto.build_protocol()) == proto.protocol_digest(
        proto.build_protocol()
    )
    target = tmp_path / "final_evaluation_protocol.json"
    record = proto.freeze_protocol(target)
    assert record["economic_results_computed_before_freeze"] is False
    assert proto.freeze_protocol(target)["sha256"] == record["sha256"]
    stored = json.loads(target.read_text())
    stored["sha256"] = "0" * 64
    target.write_text(json.dumps(stored))
    with pytest.raises(RuntimeError):
        proto.freeze_protocol(target)


def test_protocol_records_the_analytic_thresholds_the_original_h4_and_no_holdout_scoring() -> None:
    protocol = proto.build_protocol()
    assert protocol["approved_checkpoint"] == proto.APPROVED_CHECKPOINT
    assert protocol["holdout_plan"]["scenario_grid"] == list(proto.RATIO_GRID)
    assert "analytic" in protocol["holdout_plan"]["thresholds"]
    assert "not executed" in protocol["holdout_plan"]["status"]
    assert protocol["h4"]["set_comparison"].startswith("symmetric difference")
    assert protocol["status_of_evidence"]["original_h4_text"] == proto.ORIGINAL_H4
    assert "demographic-specific thresholds" in protocol["holdout_plan"]["prohibited"]
    assert (
        len(protocol["holdout_plan"]["confirmatory_family"]["comparators"])
        * len(proto.HOLDOUT_FAMILY_RATIOS)
        == protocol["holdout_plan"]["confirmatory_family"]["family_size"]
    )
    ratios = proto.dense_ratios()
    assert (
        len(ratios) == 81 and ratios[0] == pytest.approx(0.5) and ratios[-1] == pytest.approx(20.0)
    )


def test_stored_final_protocol_matches_the_code_when_present() -> None:
    path = project_root() / "reports" / proto.PROTOCOL_FILE
    if not path.exists():
        pytest.skip("the final evaluation protocol has not been written")
    stored = json.loads(path.read_text())
    assert stored["sha256"] == proto.protocol_digest(proto.build_protocol())
    assert stored["protocol"] == json.loads(json.dumps(proto.build_protocol()))


# ------------------------------------------------- reports against the saved artifacts


def _artifacts():
    saved_path = artifacts_dir() / "validation_predictions.npz"
    result_path = project_root() / "reports" / "economic_decisions.json"
    if not saved_path.exists() or not result_path.exists():
        pytest.skip("validation artifacts are not present in this checkout")
    return np.load(saved_path), json.loads(result_path.read_text())


def test_reported_cost_counts_and_h4_match_an_independent_recomputation() -> None:
    saved, result = _artifacts()
    y = saved["outcome"].astype(int)
    p = saved[f"cand__{proto.PRIMARY}"].astype(float)
    assert result["inputs"]["n_validation"] == y.size
    for scenario in result["scenarios"]:
        ratio, threshold = scenario["ratio"], 1.0 / (scenario["ratio"] + 1.0)
        assert scenario["threshold"] == pytest.approx(threshold, abs=1e-15)
        accepted = p <= threshold
        record = scenario["policies"]["rf_economic"]
        assert record["n_accepted"] == int(accepted.sum())
        false_accept = int((accepted & (y == 1)).sum())
        false_reject = int((~accepted & (y == 0)).sum())
        assert record["false_accept"] == false_accept and record["false_reject"] == false_reject
        realized = (ratio * false_accept + false_reject) / y.size
        assert record["realized_cost_per_account"] == pytest.approx(realized, abs=1e-12)
        expected = (np.where(accepted, ratio * p, 1.0 - p)).mean()
        assert record["expected_cost_per_account"] == pytest.approx(float(expected), abs=1e-12)
        lower = record["realized_cost_interval"]
        assert lower["low"] <= realized <= lower["high"]
    for row in result["h4"]["rows"]:
        changed = (p <= 0.5) != (p <= 1.0 / (row["ratio"] + 1.0))
        assert row["n_changed"] == int(changed.sum())
        if changed.any():
            assert row["changed_accounts_default_rate"] == pytest.approx(float(y[changed].mean()))
    assert result["h4"]["equal_cost_check"]["accounts_whose_decision_changes"] == 0


def test_reported_value_of_information_and_capacity_match_an_independent_recomputation() -> None:
    saved, result = _artifacts()
    y = saved["outcome"].astype(int)
    p = saved[f"cand__{proto.PRIMARY}"].astype(float)
    pi_dev = result["inputs"]["development_prevalence"]
    for row in result["value_of_information"]["rows"]:
        ratio = row["ratio"]
        r0 = min(p.mean() * ratio, 1.0 - p.mean())
        r1 = float(np.minimum(p * ratio, 1.0 - p).mean())
        implied = row["model_implied"]["random_forest"]
        assert implied["r0"] == pytest.approx(r0, abs=1e-12)
        assert implied["r1"] == pytest.approx(r1, abs=1e-12)
        assert implied["value"] >= -1e-12
        action = "accept_all" if pi_dev * ratio <= (1.0 - pi_dev) else "reject_all"
        assert row["development_constant_action"] == action
        constant_cost = y.mean() * ratio if action == "accept_all" else 1.0 - y.mean()
        assert row["constant_policy_realized_cost"] == pytest.approx(
            float(constant_cost), abs=1e-12
        )
    order = np.argsort(p, kind="stable")
    for row in result["capacity"]["rows"]:
        if row["model"] != "random_forest" or row["mandatory_quota"]:
            continue
        ratio = row["ratio"]
        economic = int((p <= 1.0 / (ratio + 1.0)).sum())
        limit = int(np.floor(row["capacity_fraction"] * y.size + 1e-9))
        n_accept = min(limit, economic)
        assert row["n_accepted"] == n_accept and row["binding"] == (limit < economic)
        mask = np.zeros(y.size, dtype=bool)
        mask[order[:n_accept]] = True
        cost = (ratio * (mask & (y == 1)).sum() + (~mask & (y == 0)).sum()) / y.size
        assert row["realized_cost_per_account"] == pytest.approx(float(cost), abs=1e-12)


def test_reported_log_odds_shift_equivalence_is_an_independent_rescaling_of_the_ratio() -> None:
    saved, result = _artifacts()
    p = saved[f"cand__{proto.PRIMARY}"].astype(float)
    for row in result["calibration_sensitivity"]["rows"]:
        for delta in proto.LOG_ODDS_SHIFTS:
            record = row["alternatives"][f"shift::{delta:+.2f}"]
            equivalent = row["ratio"] * math.exp(delta)  # a shift of delta scales L by exp(+delta)
            assert record["equivalent_cost_ratio"] == pytest.approx(equivalent, rel=1e-12)
            accepted = p <= 1.0 / (equivalent + 1.0)
            assert record["acceptance_rate"] == pytest.approx(float(accepted.mean()), abs=1e-12)
            primary = p <= 1.0 / (row["ratio"] + 1.0)
            assert record["n_decisions_changed"] == int((accepted != primary).sum())


def test_generated_reports_agree_with_the_json_and_are_deterministic() -> None:
    result_path = project_root() / "reports" / "economic_decisions.json"
    if not result_path.exists():
        pytest.skip("the economic results have not been written")
    result = json.loads(result_path.read_text())
    report = build_report(result)
    fairness = build_fairness_report(result)
    assert report == build_report(result) and fairness == build_fairness_report(result)
    for name, text in (("economic_decisions.md", report), ("fairness_assessment.md", fairness)):
        stored = project_root() / "reports" / name
        if stored.exists():
            assert stored.read_text(encoding="utf-8") == text
    assert result["protocol"]["sha256"] in report
    first = result["scenarios"][0]["policies"]["rf_economic"]
    assert f"{first['realized_cost_per_account']:.4f}" in report
    for group in result["fairness"]["attributes"]["SEX"]["groups"]:
        assert f"{group['n']:,}" in fairness
    assert "holdout" in report.lower() and "not evaluated" in report.lower()


def test_notebook_is_valid_and_its_embedded_output_matches_the_results() -> None:
    notebook_path = project_root() / "notebooks" / economics_output.NOTEBOOK_FILE
    result_path = project_root() / "reports" / "economic_decisions.json"
    if not notebook_path.exists() or not result_path.exists():
        pytest.skip("the notebook has not been written")
    notebook = json.loads(notebook_path.read_text())
    assert notebook["nbformat"] == 4
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code) == 1
    result = json.loads(result_path.read_text())
    assert code[0]["outputs"][0]["text"] == economics_output._notebook_summary(result)


def test_formatting_helpers_never_turn_missing_values_into_numbers() -> None:
    assert est(None) == "n/a" and est({"estimate": None}) == "n/a"
    assert est({"estimate": 0.5, "low": 0.25, "high": 0.75}, 2) == "0.50 [0.25, 0.75]"
    assert (
        est({"estimate": 0.5, "low": 0.25, "high": 0.75}, 2, signed=True) == "+0.50 [+0.25, +0.75]"
    )
    assert rate_cell(None) == "n/a"
