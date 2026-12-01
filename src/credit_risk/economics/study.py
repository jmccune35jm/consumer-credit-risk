"""Phase 6 analyses on the saved validation predictions.

Data authorization
    The study reuses ``artifacts/validation_predictions.npz`` and refits no
    model or calibrator. Development outcomes enter only through the digest-
    verified out-of-fold artifact, for the development prevalence that chooses
    the constant benchmark policy. Validation outcomes and validation
    demographics are read for evaluation after the protocol was frozen. The
    holdout is dropped at load time by ``load_authorized_frames`` and no
    holdout row, outcome or probability is read.

Every function takes explicit arrays so that it can be tested on synthetic
data. Intervals are percentile intervals from one paired account bootstrap
whose draw is shared by every policy. They are conditional on fixed
predictions and thresholds.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from credit_risk.calibration.study import git_checkpoint, interval
from credit_risk.data.credit_cards import (
    DEMOGRAPHIC_FEATURES,
    PARTITION_ARTIFACT,
    TARGET_COLUMN,
    WORKBOOK_SHA256,
    acquire_raw_files,
    sha256_file,
)
from credit_risk.economics.decisions import (
    accept_set,
    accept_threshold,
    capacity_policy,
    constant_policy,
    constant_policy_risk,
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
from credit_risk.economics.fairness import (
    FLAG_GROUP_BELOW,
    SUPPRESS_GROUP_BELOW,
    SUPPRESS_RATE_BELOW,
    delong_auc,
    demographic_groups,
    difference_interval,
    group_calibration,
    group_scenario_metrics,
    score_association,
    wilson_interval,
)
from credit_risk.economics.protocol import (
    APPROVED_CHECKPOINT,
    BENCHMARK,
    BENCHMARK_RAW,
    BOOTSTRAP_SEED,
    CALIBRATION_PROTOCOL_FILE_SHA256,
    CALIBRATION_RESULTS_SHA256,
    CAPACITY_FRACTIONS,
    FAIRNESS_RATIOS,
    ISOTONIC_KNOTS_SHA256,
    LOG_ODDS_SHIFTS,
    LOGIT_SENSITIVITY,
    N_BOOTSTRAP,
    NEAR_THRESHOLD_BANDS,
    PRIMARY,
    RATIO_GRID,
    RF_SENSITIVITY,
    THRESHOLD_GRID,
    VALIDATION_PREDICTIONS_SHA256,
    dense_ratios,
)
from credit_risk.paths import artifacts_dir, project_root

__all__ = [
    "PairedBootstrap",
    "calibration_sensitivity_block",
    "capacity_block",
    "difference_record",
    "evaluate_grid",
    "fairness_block",
    "frontier_block",
    "load_validation_inputs",
    "reduction_record",
    "tail_calibration_block",
    "value_block",
    "verify_inputs",
]

COST = 1.0  # C, the normalization of the hypothetical cost unit
CONVENTIONAL_CUTOFF = 0.5
VALIDATION_ARTIFACT = "validation_predictions.npz"
KNOT_ARTIFACT = "calibration_isotonic_knots.npz"
OOF_ARTIFACT = "development_oof_predictions.npz"
DEVELOPMENT_OOF_SHA256 = "f56b8d99c714dbf637effac6727a36f580151c7c077be220fef4215fc638b106"
PARTITION_SHA256 = "9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8"
MIN_ALIGNMENT_SPEARMAN = 0.3


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- integrity


def verify_inputs() -> dict[str, object]:
    """Check every digest the frozen protocol pins and the approved checkpoint."""
    _zip, workbook = acquire_raw_files()
    root = project_root()
    record = {
        "workbook_sha256": sha256_file(workbook),
        "partition_sha256": sha256_file(artifacts_dir() / PARTITION_ARTIFACT),
        "development_oof_sha256": sha256_file(artifacts_dir() / OOF_ARTIFACT),
        "validation_predictions_sha256": _sha256(artifacts_dir() / VALIDATION_ARTIFACT),
        "isotonic_knots_sha256": _sha256(artifacts_dir() / KNOT_ARTIFACT),
        "calibration_results_sha256": _sha256(root / "reports" / "calibration_comparison.json"),
        "calibration_protocol_file_sha256": _sha256(root / "reports" / "calibration_protocol.json"),
    }
    expected = {
        "workbook_sha256": WORKBOOK_SHA256,
        "partition_sha256": PARTITION_SHA256,
        "development_oof_sha256": DEVELOPMENT_OOF_SHA256,
        "validation_predictions_sha256": VALIDATION_PREDICTIONS_SHA256,
        "isotonic_knots_sha256": ISOTONIC_KNOTS_SHA256,
        "calibration_results_sha256": CALIBRATION_RESULTS_SHA256,
        "calibration_protocol_file_sha256": CALIBRATION_PROTOCOL_FILE_SHA256,
    }
    for key, value in expected.items():
        if record[key] != value:
            raise RuntimeError(f"{key} does not match the frozen Phase 6 protocol")
    git = git_checkpoint(APPROVED_CHECKPOINT)
    if not git["checkpoint_is_ancestor_of_head"]:
        raise RuntimeError("the approved checkpoint is not an ancestor of HEAD")
    return {**record, "all_match": True, "git": git}


def load_validation_inputs() -> dict[str, object]:
    """Saved validation predictions, development prevalence and validation demographics.

    The demographic columns are read from the validation rows only. The row
    order of the saved predictions is checked against the validation frame by
    exact equality of the outcome vector and by the rank association between the
    September repayment status and the probability, which a misaligned order
    would destroy.
    """
    from credit_risk.calibration.study import load_authorized_frames

    saved = np.load(artifacts_dir() / VALIDATION_ARTIFACT)
    y = saved["outcome"].astype(int)
    keys = [PRIMARY, BENCHMARK, BENCHMARK_RAW, *RF_SENSITIVITY, *LOGIT_SENSITIVITY]
    predictions = {key: saved[f"cand__{key}"].astype(float) for key in keys}
    development = np.load(artifacts_dir() / OOF_ARTIFACT)["outcome"].astype(int)
    development_frame, validation_frame, _split = load_authorized_frames()
    del development_frame
    frame_outcome = validation_frame[TARGET_COLUMN].to_numpy(dtype=int)
    if frame_outcome.shape != y.shape or not np.array_equal(frame_outcome, y):
        raise RuntimeError("saved validation outcomes do not match the validation frame order")
    association = float(
        spearmanr(validation_frame["PAY_0"].to_numpy(dtype=float), predictions[PRIMARY]).statistic
    )
    if association < MIN_ALIGNMENT_SPEARMAN:
        raise RuntimeError("the validation frame order does not align with the saved probabilities")
    demographics = {name: validation_frame[name].to_numpy() for name in DEMOGRAPHIC_FEATURES}
    return {
        "y": y,
        "p": predictions,
        "development_prevalence": float(development.mean()),
        "n_development": int(development.size),
        "demographics": demographics,
        "alignment": {
            "outcome_vector_identical": True,
            "spearman_pay0_vs_primary_probability": association,
        },
    }


# --------------------------------------------------------------------------- bootstrap


class PairedBootstrap:
    """One set of account resamples, expressed as a count matrix, shared by every policy.

    Row ``b`` of ``counts`` holds how many times each account appears in
    replicate ``b``. The mean of any per-account quantity over replicate ``b``
    is ``counts[b] @ values / n``, so many policies are scored with one matrix
    product. Drawing indices with replacement and counting them is the same
    sampling as the account resample used in Phase 5.
    """

    def __init__(self, n: int, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> None:
        self.n = int(n)
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        counts = np.zeros((self.n_boot, self.n), dtype=np.float64)
        for b in range(self.n_boot):
            counts[b] = np.bincount(rng.integers(0, self.n, size=self.n), minlength=self.n)
        self.counts = counts

    def means(self, values: np.ndarray) -> np.ndarray:
        """Replicate means of the columns of ``values`` (``n`` by ``k``) or of a vector."""
        return self.counts @ values / self.n


def difference_record(point: float, replicates: np.ndarray) -> dict[str, float | None]:
    """A point estimate with the percentile interval of its replicates."""
    band = interval(replicates)
    return {
        "estimate": float(point),
        "low": None if math.isnan(band["low"]) else band["low"],
        "high": None if math.isnan(band["high"]) else band["high"],
        "se": None if math.isnan(band["se"]) else band["se"],
    }


def reduction_record(
    benchmark_point: float,
    policy_point: float,
    benchmark_replicates: np.ndarray,
    policy_replicates: np.ndarray,
) -> dict[str, object]:
    """Absolute and relative reduction of ``policy`` against ``benchmark``.

    The relative reduction is withheld when the benchmark cost is zero. In
    the replicates, those whose benchmark cost is zero are excluded and
    counted.
    """
    absolute = benchmark_replicates - policy_replicates
    record: dict[str, object] = {
        "benchmark_cost": float(benchmark_point),
        "policy_cost": float(policy_point),
        "absolute_reduction": difference_record(benchmark_point - policy_point, absolute),
    }
    relative = relative_reduction(benchmark_point, policy_point)
    if relative is None:
        record["relative_reduction"] = None
        record["relative_reduction_note"] = "benchmark cost is zero; relative reduction undefined"
        record["relative_replicates_excluded"] = int(benchmark_replicates.size)
        return record
    valid = benchmark_replicates > 0
    ratio = np.full(benchmark_replicates.shape, np.nan)
    ratio[valid] = absolute[valid] / benchmark_replicates[valid]
    record["relative_reduction"] = difference_record(relative, ratio)
    record["relative_replicates_excluded"] = int((~valid).sum())
    return record


# --------------------------------------------------------------------------- policy grid


def _label(ratio: float) -> str:
    return f"{ratio:g}:1"


def _policies_for_ratio(
    inputs: dict[str, object], ratio: float, *, include_sensitivity: bool
) -> dict[str, dict[str, object]]:
    """Accept masks and the probabilities that define each policy at one ratio."""
    p = inputs["p"]
    n = int(inputs["y"].size)
    pi_dev = float(inputs["development_prevalence"])
    threshold = accept_threshold(ratio, COST)
    primary = p[PRIMARY]
    constant = constant_policy(pi_dev, ratio, COST)
    policies: dict[str, dict[str, object]] = {
        "rf_economic": {"mask": accept_set(primary, threshold), "p_own": primary},
        "rf_conventional": {"mask": accept_set(primary, CONVENTIONAL_CUTOFF), "p_own": primary},
        "accept_all": {"mask": np.ones(n, dtype=bool), "p_own": primary},
        "reject_all": {"mask": np.zeros(n, dtype=bool), "p_own": primary},
        "dev_constant": {
            "mask": np.ones(n, dtype=bool) if constant == "accept_all" else np.zeros(n, dtype=bool),
            "p_own": primary,
        },
        "logit_economic": {"mask": accept_set(p[BENCHMARK], threshold), "p_own": p[BENCHMARK]},
        "logit_raw_economic": {
            "mask": accept_set(p[BENCHMARK_RAW], threshold),
            "p_own": p[BENCHMARK_RAW],
        },
    }
    if include_sensitivity:
        for key in (*RF_SENSITIVITY, *LOGIT_SENSITIVITY):
            policies[f"alt::{key}"] = {"mask": accept_set(p[key], threshold), "p_own": p[key]}
        for delta in LOG_ODDS_SHIFTS:
            shifted = log_odds_shift(primary, delta)
            policies[f"shift::{delta:+.2f}"] = {
                "mask": accept_set(shifted, threshold),
                "p_own": shifted,
            }
    return policies


def evaluate_grid(
    inputs: dict[str, object],
    boot: PairedBootstrap,
    ratios: Sequence[float] = RATIO_GRID,
    *,
    include_sensitivity: bool = True,
) -> dict[tuple[str, float], dict[str, object]]:
    """Point summaries and paired replicate costs for every policy at every ratio.

    ``realized`` replicates are shared by definition. ``expected_own`` uses the
    policy's own probabilities. ``expected_primary`` evaluates every policy under
    the primary probabilities so that policies share one reference measure.
    """
    y = inputs["y"]
    primary = inputs["p"][PRIMARY]
    store: dict[tuple[str, float], dict[str, object]] = {}
    realized_columns: list[np.ndarray] = []
    own_columns: list[np.ndarray] = []
    primary_columns: list[np.ndarray] = []
    for ratio in ratios:
        for name, spec in _policies_for_ratio(
            inputs, float(ratio), include_sensitivity=include_sensitivity
        ).items():
            own = policy_cost_vectors(y, spec["p_own"], spec["mask"], ratio, COST)
            ref = policy_cost_vectors(y, primary, spec["mask"], ratio, COST)
            summary = policy_summary(y, spec["p_own"], spec["mask"], ratio, COST)
            store[(name, float(ratio))] = {
                "mask": spec["mask"],
                "p_own": spec["p_own"],
                "summary": summary,
                "expected_primary_point": float(ref["expected"].mean()),
                "column": len(realized_columns),
            }
            realized_columns.append(own["realized"])
            own_columns.append(own["expected"])
            primary_columns.append(ref["expected"])
    realized = boot.means(np.column_stack(realized_columns))
    expected_own = boot.means(np.column_stack(own_columns))
    expected_primary = boot.means(np.column_stack(primary_columns))
    for record in store.values():
        c = int(record["column"])
        record["realized_replicates"] = realized[:, c]
        record["expected_own_replicates"] = expected_own[:, c]
        record["expected_primary_replicates"] = expected_primary[:, c]
    return store


def _cost_interval(record: dict[str, object], key: str, point: float) -> dict[str, float | None]:
    return difference_record(point, record[f"{key}_replicates"])


def _policy_block(record: dict[str, object]) -> dict[str, object]:
    summary = dict(record["summary"])
    accepted = summary["n_accepted"]
    if accepted:
        low, high = wilson_interval(summary["false_accept"], accepted)
        summary["default_rate_among_accepted_interval"] = {"low": low, "high": high}
    rejected = summary["n_rejected"]
    if rejected:
        low, high = wilson_interval(
            round(summary["default_rate_among_rejected"] * rejected), rejected
        )
        summary["default_rate_among_rejected_interval"] = {"low": low, "high": high}
    summary["realized_cost_interval"] = _cost_interval(
        record, "realized", summary["realized_cost_per_account"]
    )
    summary["expected_cost_interval"] = _cost_interval(
        record, "expected_own", summary["expected_cost_per_account"]
    )
    summary["expected_cost_under_primary_probabilities"] = record["expected_primary_point"]
    return summary


def scenario_block(
    inputs: dict[str, object],
    store: dict[tuple[str, float], dict[str, object]],
    ratios: Sequence[float] = RATIO_GRID,
) -> list[dict[str, object]]:
    """Per-ratio policy summaries and the comparisons of the primary policy against benchmarks."""
    pi_dev = float(inputs["development_prevalence"])
    benchmarks = (
        "accept_all",
        "reject_all",
        "rf_conventional",
        "dev_constant",
        "logit_economic",
        "logit_raw_economic",
    )
    out = []
    for ratio in ratios:
        ratio = float(ratio)
        primary = store[("rf_economic", ratio)]
        point = primary["summary"]["realized_cost_per_account"]
        comparisons = {}
        for name in benchmarks:
            other = store[(name, ratio)]
            comparisons[name] = {
                "realized": reduction_record(
                    other["summary"]["realized_cost_per_account"],
                    point,
                    other["realized_replicates"],
                    primary["realized_replicates"],
                ),
                "expected_under_primary_probabilities": reduction_record(
                    other["expected_primary_point"],
                    primary["expected_primary_point"],
                    other["expected_primary_replicates"],
                    primary["expected_primary_replicates"],
                ),
            }
        out.append(
            {
                "ratio": ratio,
                "label": _label(ratio),
                "loss_if_default": ratio,
                "cost_if_rejected": COST,
                "threshold": accept_threshold(ratio, COST),
                "development_constant_action": constant_policy(pi_dev, ratio, COST),
                "policies": {
                    name: _policy_block(store[(name, ratio)])
                    for name in (
                        "rf_economic",
                        "rf_conventional",
                        "accept_all",
                        "reject_all",
                        "dev_constant",
                        "logit_economic",
                        "logit_raw_economic",
                    )
                },
                "primary_vs_benchmarks": comparisons,
            }
        )
    return out


def h4_block(
    inputs: dict[str, object],
    store: dict[tuple[str, float], dict[str, object]],
    ratios: Sequence[float] = RATIO_GRID,
) -> dict[str, object]:
    """Policy disagreement between the 0.5 rule and the economic rule, per ratio."""
    n = int(inputs["y"].size)
    rows = []
    for ratio in ratios:
        ratio = float(ratio)
        conventional = store[("rf_conventional", ratio)]
        economic = store[("rf_economic", ratio)]
        disagreement = policy_disagreement(conventional["mask"], economic["mask"])
        moved = conventional["mask"] != economic["mask"]
        moved_defaults = int(inputs["y"][moved].sum())
        realized_diff = (
            economic["summary"]["realized_cost_per_account"]
            - conventional["summary"]["realized_cost_per_account"]
        )
        expected_diff = (
            economic["summary"]["expected_cost_per_account"]
            - conventional["summary"]["expected_cost_per_account"]
        )
        rows.append(
            {
                "ratio": ratio,
                "label": _label(ratio),
                "threshold": accept_threshold(ratio, COST),
                "n_accounts": n,
                "n_changed": disagreement["n_changed"],
                "share_changed": disagreement["share_changed"],
                "conventional_accept_economic_reject": disagreement["first_accept_second_reject"],
                "conventional_reject_economic_accept": disagreement["first_reject_second_accept"],
                "changed_accounts_default_rate": rate(moved_defaults, disagreement["n_changed"]),
                "changed_accounts_mean_predicted": float(inputs["p"][PRIMARY][moved].mean())
                if moved.any()
                else None,
                "changed_accounts_defaults": moved_defaults,
                "realized_cost_difference": difference_record(
                    realized_diff,
                    economic["realized_replicates"] - conventional["realized_replicates"],
                ),
                "expected_cost_difference": difference_record(
                    expected_diff,
                    economic["expected_own_replicates"] - conventional["expected_own_replicates"],
                ),
                "realized_difference_per_1000_accounts": 1000.0 * realized_diff,
                "expected_difference_per_1000_accounts": 1000.0 * expected_diff,
            }
        )
    equal = next(r for r in rows if r["ratio"] == 1.0)
    return {
        "rows": rows,
        "equal_cost_check": {
            "threshold_at_1_to_1": accept_threshold(1.0, COST),
            "threshold_equals_conventional_cutoff": accept_threshold(1.0, COST)
            == CONVENTIONAL_CUTOFF,
            "accounts_whose_decision_changes": equal["n_changed"],
            "realized_cost_difference": equal["realized_cost_difference"]["estimate"],
            "expected_cost_difference": equal["expected_cost_difference"]["estimate"],
            "policies_coincide": equal["n_changed"] == 0,
        },
    }


# --------------------------------------------------------------------------- value of information


def _model_implied_replicates(
    boot: PairedBootstrap, p: np.ndarray, ratios: Sequence[float]
) -> dict[float, dict[str, np.ndarray]]:
    pi = boot.means(p)
    columns = np.column_stack([np.minimum(p * r, (1.0 - p) * COST) for r in ratios])
    r1 = boot.means(columns)
    out: dict[float, dict[str, np.ndarray]] = {}
    for j, ratio in enumerate(ratios):
        r0 = np.minimum(pi * ratio, (1.0 - pi) * COST)
        out[float(ratio)] = {"r0": r0, "r1": r1[:, j], "v": r0 - r1[:, j]}
    return out


def value_block(
    inputs: dict[str, object],
    boot: PairedBootstrap,
    store: dict[tuple[str, float], dict[str, object]],
    ratios: Sequence[float] = RATIO_GRID,
) -> dict[str, object]:
    """Model-implied and realized value of predictive information, per ratio."""
    y = inputs["y"]
    p_rf = inputs["p"][PRIMARY]
    p_logit = inputs["p"][BENCHMARK]
    pi_dev = float(inputs["development_prevalence"])
    pi_val = float(y.mean())
    implied_rf = _model_implied_replicates(boot, p_rf, ratios)
    implied_logit = _model_implied_replicates(boot, p_logit, ratios)
    rows = []
    for ratio in ratios:
        ratio = float(ratio)
        rf = information_value(p_rf, ratio, COST)
        lg = information_value(p_logit, ratio, COST)
        rf_policy = store[("rf_economic", ratio)]
        lg_policy = store[("logit_economic", ratio)]
        constant = store[("dev_constant", ratio)]
        c_point = constant["summary"]["realized_cost_per_account"]
        rf_point = rf_policy["summary"]["realized_cost_per_account"]
        lg_point = lg_policy["summary"]["realized_cost_per_account"]
        rf_real = c_point - rf_point
        lg_real = c_point - lg_point
        rf_real_boot = constant["realized_replicates"] - rf_policy["realized_replicates"]
        lg_real_boot = constant["realized_replicates"] - lg_policy["realized_replicates"]
        r0_val = constant_policy_risk(pi_val, ratio, COST)
        rows.append(
            {
                "ratio": ratio,
                "label": _label(ratio),
                "model_implied": {
                    "random_forest": {
                        **rf,
                        "value_interval": difference_record(rf["value"], implied_rf[ratio]["v"]),
                    },
                    "logistic_benchmark": {
                        **lg,
                        "value_interval": difference_record(lg["value"], implied_logit[ratio]["v"]),
                    },
                    "difference_random_forest_minus_logistic": difference_record(
                        rf["value"] - lg["value"],
                        implied_rf[ratio]["v"] - implied_logit[ratio]["v"],
                    ),
                },
                "development_constant_action": constant_policy(pi_dev, ratio, COST),
                "constant_policy_realized_cost": c_point,
                "constant_policy_cost_at_validation_prevalence_descriptor": r0_val,
                "realized": {
                    "random_forest_value": difference_record(rf_real, rf_real_boot),
                    "logistic_benchmark_value": difference_record(lg_real, lg_real_boot),
                    "random_forest_minus_logistic": difference_record(
                        rf_real - lg_real, rf_real_boot - lg_real_boot
                    ),
                    "random_forest_minus_logistic_per_1000_accounts": 1000.0 * (rf_real - lg_real),
                    "difference_as_share_of_random_forest_value": rate(rf_real - lg_real, rf_real)
                    if rf_real > 0
                    else None,
                    "difference_as_share_of_constant_policy_cost": rate(rf_real - lg_real, c_point),
                    "share_of_perfect_information_value_random_forest": rate(rf_real, c_point),
                },
            }
        )
    return {"rows": rows}


def dense_block(
    inputs: dict[str, object], boot: PairedBootstrap, ratios: Sequence[float] | None = None
) -> dict[str, object]:
    """Realized and model-implied curves over the predetermined dense ratio grid."""
    ratios = list(dense_ratios() if ratios is None else ratios)
    store = evaluate_grid(inputs, boot, ratios, include_sensitivity=False)
    implied_rf = _model_implied_replicates(boot, inputs["p"][PRIMARY], ratios)
    implied_logit = _model_implied_replicates(boot, inputs["p"][BENCHMARK], ratios)
    names = (
        "rf_economic",
        "rf_conventional",
        "accept_all",
        "reject_all",
        "dev_constant",
        "logit_economic",
    )
    curves: dict[str, list[dict[str, float | None]]] = {name: [] for name in names}
    savings: dict[str, list[dict[str, float | None]]] = {"rf_economic": [], "logit_economic": []}
    versus_conventional: list[dict[str, float | None]] = []
    implied: dict[str, list[dict[str, float | None]]] = {
        "random_forest": [],
        "logistic_benchmark": [],
    }
    for ratio in ratios:
        ratio = float(ratio)
        constant = store[("dev_constant", ratio)]
        for name in names:
            rec = store[(name, ratio)]
            curves[name].append(
                {
                    "ratio": ratio,
                    **difference_record(
                        rec["summary"]["realized_cost_per_account"], rec["realized_replicates"]
                    ),
                }
            )
        conventional = store[("rf_conventional", ratio)]
        economic = store[("rf_economic", ratio)]
        versus_conventional.append(
            {
                "ratio": ratio,
                **difference_record(
                    conventional["summary"]["realized_cost_per_account"]
                    - economic["summary"]["realized_cost_per_account"],
                    conventional["realized_replicates"] - economic["realized_replicates"],
                ),
            }
        )
        for name in savings:
            rec = store[(name, ratio)]
            savings[name].append(
                {
                    "ratio": ratio,
                    **difference_record(
                        constant["summary"]["realized_cost_per_account"]
                        - rec["summary"]["realized_cost_per_account"],
                        constant["realized_replicates"] - rec["realized_replicates"],
                    ),
                }
            )
        for key, source, p in (
            ("random_forest", implied_rf, inputs["p"][PRIMARY]),
            ("logistic_benchmark", implied_logit, inputs["p"][BENCHMARK]),
        ):
            implied[key].append(
                {
                    "ratio": ratio,
                    **difference_record(
                        information_value(p, ratio, COST)["value"], source[ratio]["v"]
                    ),
                }
            )
    return {
        "ratios": [float(r) for r in ratios],
        "realized_cost": curves,
        "realized_saving_vs_development_constant": savings,
        "realized_saving_of_rf_economic_vs_conventional_cutoff": versus_conventional,
        "model_implied_value": implied,
        "analytic_threshold": [accept_threshold(float(r), COST) for r in ratios],
    }


# --------------------------------------------------------------------------- frontier


def frontier_block(
    inputs: dict[str, object], ratios: Sequence[float] = RATIO_GRID
) -> dict[str, object]:
    """Threshold-grid policy curves and the exploratory in-sample hindsight comparison."""
    y = inputs["y"]
    grids = {}
    for key, label in ((PRIMARY, "random_forest"), (BENCHMARK, "logistic_benchmark")):
        p = inputs["p"][key]
        base = threshold_sweep(y, p, THRESHOLD_GRID, 1.0, COST)
        per_ratio = {}
        for ratio in ratios:
            sweep = threshold_sweep(y, p, THRESHOLD_GRID, float(ratio), COST)
            per_ratio[_label(float(ratio))] = {
                "realized_cost_per_account": sweep["realized_cost_per_account"],
                "expected_cost_per_account": sweep["expected_cost_per_account"],
            }
        grids[label] = {
            "threshold": base["threshold"],
            "n_accepted": base["n_accepted"],
            "acceptance_rate": base["acceptance_rate"],
            "observed_default_rate_accepted": base["observed_default_rate_accepted"],
            "expected_default_rate_accepted": base["expected_default_rate_accepted"],
            "by_ratio": per_ratio,
        }
    hindsight = []
    p_rf = inputs["p"][PRIMARY]
    order = np.argsort(p_rf, kind="stable")
    sorted_p = p_rf[order]
    sorted_y = inputs["y"][order].astype(float)
    n = y.size
    cum_y = np.concatenate([[0.0], np.cumsum(sorted_y)])
    total_y = cum_y[-1]
    for ratio in ratios:
        ratio = float(ratio)
        threshold = accept_threshold(ratio, COST)
        k = np.arange(0, n + 1)
        cost_by_k = (ratio * cum_y + COST * ((n - k) - (total_y - cum_y))) / n
        best_k = int(np.argmin(cost_by_k))
        analytic_k = int(np.searchsorted(sorted_p, threshold, side="right"))
        hindsight.append(
            {
                "ratio": ratio,
                "label": _label(ratio),
                "analytic_threshold": threshold,
                "analytic_acceptance_rate": analytic_k / n,
                "analytic_realized_cost": float(cost_by_k[analytic_k]),
                "hindsight_acceptance_rate": best_k / n,
                "hindsight_realized_cost": float(cost_by_k[best_k]),
                "hindsight_probability_at_cutoff": float(sorted_p[best_k - 1])
                if best_k > 0
                else None,
                "in_sample_gap_analytic_minus_hindsight": float(
                    cost_by_k[analytic_k] - cost_by_k[best_k]
                ),
                "label_note": "exploratory, in-sample on validation outcomes, optimistic; not "
                "used to set any holdout threshold",
            }
        )
    return {
        "threshold_grid": [float(t) for t in THRESHOLD_GRID],
        "curves": grids,
        "analytic_thresholds": [
            {
                "ratio": float(r),
                "label": _label(float(r)),
                "threshold": accept_threshold(float(r), COST),
            }
            for r in ratios
        ],
        "hindsight_exploratory": hindsight,
    }


def rank_curve(y: np.ndarray, p: np.ndarray, ratios: Sequence[float]) -> dict[str, np.ndarray]:
    """Realized cost for accepting the ``k`` smallest probabilities, ``k = 0..n`` (for figures)."""
    order = np.argsort(p, kind="stable")
    cum_y = np.concatenate([[0.0], np.cumsum(y[order].astype(float))])
    n = y.size
    k = np.arange(0, n + 1)
    out = {
        "acceptance_rate": k / n,
        "observed_default_rate": np.where(k > 0, cum_y / np.maximum(k, 1), np.nan),
    }
    out["expected_default_rate"] = np.where(
        k > 0, np.concatenate([[0.0], np.cumsum(p[order])]) / np.maximum(k, 1), np.nan
    )
    for ratio in ratios:
        out[f"cost_{ratio:g}"] = (ratio * cum_y + COST * ((n - k) - (cum_y[-1] - cum_y))) / n
    return out


# --------------------------------------------------------------------------- capacity


def capacity_block(
    inputs: dict[str, object],
    boot: PairedBootstrap,
    ratios: Sequence[float] = RATIO_GRID,
    fractions: Sequence[float] = CAPACITY_FRACTIONS,
) -> dict[str, object]:
    """Capacity-constrained policies for the primary model and the isotonic benchmark."""
    y = inputs["y"]
    primary = inputs["p"][PRIMARY]
    specs: list[tuple[str, float, float, bool, dict[str, object]]] = []
    for model, p in (("random_forest", primary), ("logistic_benchmark", inputs["p"][BENCHMARK])):
        for ratio in ratios:
            for fraction in fractions:
                for mandatory in (False, True):
                    specs.append(
                        (
                            model,
                            float(ratio),
                            float(fraction),
                            mandatory,
                            capacity_policy(p, fraction, float(ratio), COST, mandatory=mandatory),
                        )
                    )
    columns = []
    for model, ratio, _fraction, _mandatory, policy in specs:
        p = primary if model == "random_forest" else inputs["p"][BENCHMARK]
        columns.append(policy_cost_vectors(y, p, policy["mask"], ratio, COST)["realized"])
    replicates = boot.means(np.column_stack(columns))
    rows = []
    for column, (model, ratio, fraction, mandatory, policy) in enumerate(specs):
        p = primary if model == "random_forest" else inputs["p"][BENCHMARK]
        mask = policy["mask"]
        summary = policy_summary(y, p, mask, ratio, COST)
        uncapped = accept_set(p, accept_threshold(ratio, COST))
        base = policy_summary(y, p, uncapped, ratio, COST)
        marginal = policy["marginal_probability"]
        rows.append(
            {
                "model": model,
                "ratio": ratio,
                "label": _label(ratio),
                "capacity_fraction": fraction,
                "mandatory_quota": mandatory,
                "capacity_limit": policy["capacity_limit"],
                "economic_set_size": policy["economic_set_size"],
                "n_accepted": policy["n_accepted"],
                "binding": policy["binding"],
                "n_forced_above_threshold": policy["n_forced_above_threshold"],
                "marginal_probability": marginal,
                "shadow_price": policy["shadow_price"],
                "expansion_value": policy["expansion_value"],
                "next_eligible_probability": policy["next_eligible_probability"],
                "implied_cost_ratio_of_marginal_account": (
                    (1.0 - marginal) / marginal if marginal not in (None, 0.0) else None
                ),
                "acceptance_rate": summary["acceptance_rate"],
                "default_rate_among_accepted": summary["default_rate_among_accepted"],
                "mean_predicted_among_accepted": summary["mean_predicted_among_accepted"],
                "realized_cost_per_account": summary["realized_cost_per_account"],
                "realized_cost_interval": difference_record(
                    summary["realized_cost_per_account"], replicates[:, column]
                ),
                "expected_cost_per_account": summary["expected_cost_per_account"],
                "realized_cost_minus_unconstrained": summary["realized_cost_per_account"]
                - base["realized_cost_per_account"],
                "expected_cost_minus_unconstrained": summary["expected_cost_per_account"]
                - base["expected_cost_per_account"],
                "boundary_tie_size": policy["boundary_tie_size"],
                "boundary_tie_selected": policy["boundary_tie_selected"],
                "boundary_tie_split": policy["boundary_tie_split"],
                "tie_neutral_realized_cost_per_account": tie_neutral_cost(y, p, mask, ratio, COST),
            }
        )
    return {"rows": rows}


# --------------------------------------------------------------------------- calibration


def _near_band(p: np.ndarray, threshold: float, width: float) -> int:
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    log_odds = np.log(clipped / (1 - clipped))
    centre = math.log(threshold / (1 - threshold))
    return int(np.count_nonzero(np.abs(log_odds - centre) <= width))


def calibration_sensitivity_block(
    inputs: dict[str, object],
    store: dict[tuple[str, float], dict[str, object]],
    ratios: Sequence[float] = RATIO_GRID,
) -> dict[str, object]:
    """Descriptive comparison of alternative probabilities with the primary ones, per ratio."""
    y = inputs["y"]
    primary = inputs["p"][PRIMARY]
    n = int(y.size)
    alternatives = [f"alt::{key}" for key in (*RF_SENSITIVITY, *LOGIT_SENSITIVITY)]
    alternatives += [f"shift::{d:+.2f}" for d in LOG_ODDS_SHIFTS]
    alternatives += ["logit_raw_economic", "logit_economic"]
    rows = []
    for ratio in ratios:
        ratio = float(ratio)
        base = store[("rf_economic", ratio)]
        threshold = accept_threshold(ratio, COST)
        entry: dict[str, object] = {
            "ratio": ratio,
            "label": _label(ratio),
            "threshold": threshold,
            "primary_acceptance_rate": base["summary"]["acceptance_rate"],
            "near_threshold": {
                f"within_{width:g}_log_odds": {
                    "n": _near_band(primary, threshold, width),
                    "share": _near_band(primary, threshold, width) / n,
                }
                for width in NEAR_THRESHOLD_BANDS
            },
            "alternatives": {},
        }
        for name in alternatives:
            other = store[(name, ratio)]
            change = policy_disagreement(base["mask"], other["mask"])
            diff = other["realized_replicates"] - base["realized_replicates"]
            point = (
                other["summary"]["realized_cost_per_account"]
                - base["summary"]["realized_cost_per_account"]
            )
            record: dict[str, object] = {
                "acceptance_rate": other["summary"]["acceptance_rate"],
                "acceptance_rate_minus_primary": other["summary"]["acceptance_rate"]
                - base["summary"]["acceptance_rate"],
                "n_decisions_changed": change["n_changed"],
                "share_decisions_changed": change["share_changed"],
                "primary_accept_alternative_reject": change["first_accept_second_reject"],
                "primary_reject_alternative_accept": change["first_reject_second_accept"],
                "realized_cost_per_account": other["summary"]["realized_cost_per_account"],
                "expected_cost_per_account_own_probabilities": other["summary"][
                    "expected_cost_per_account"
                ],
                "expected_minus_realized_own": other["summary"]["expected_minus_realized"],
                "realized_cost_minus_primary": difference_record(point, diff),
                "realized_cost_minus_primary_relative": rate(
                    point, base["summary"]["realized_cost_per_account"]
                ),
            }
            if name.startswith("alt::random_forest") or name.startswith("shift::"):
                # accept set of a strictly increasing map of the primary score: a cutoff on it
                accepted = other["mask"]
                if accepted.any() and (~accepted).any():
                    record["implied_primary_score_cutoff"] = {
                        "largest_accepted": float(primary[accepted].max()),
                        "smallest_rejected": float(primary[~accepted].min()),
                        "is_clean_cutoff": bool(primary[accepted].max() < primary[~accepted].min()),
                    }
            if name.startswith("shift::"):
                delta = float(name.split("::")[1])
                record["log_odds_shift"] = delta
                record["equivalent_cost_ratio"] = ratio * math.exp(delta)
            entry["alternatives"][name] = record
        rows.append(entry)
    return {"alternatives": alternatives, "rows": rows}


def tie_block(inputs: dict[str, object], ratios: Sequence[float] = RATIO_GRID) -> dict[str, object]:
    """Score ties of the isotonic benchmark and how they sit around each threshold."""
    p = inputs["p"][BENCHMARK]
    values, counts = np.unique(p, return_counts=True)
    largest = np.argsort(counts)[::-1][:5]
    per_ratio = []
    for ratio in ratios:
        threshold = accept_threshold(float(ratio), COST)
        below = values[values <= threshold]
        above = values[values > threshold]
        record: dict[str, object] = {
            "ratio": float(ratio),
            "label": _label(float(ratio)),
            "threshold": threshold,
        }
        record["largest_accepted_value"] = float(below.max()) if below.size else None
        record["accounts_at_largest_accepted_value"] = (
            int(counts[values == below.max()][0]) if below.size else None
        )
        record["smallest_rejected_value"] = float(above.min()) if above.size else None
        record["accounts_at_smallest_rejected_value"] = (
            int(counts[values == above.min()][0]) if above.size else None
        )
        per_ratio.append(record)
    return {
        "n_distinct": int(values.size),
        "n_accounts": int(p.size),
        "largest_groups": [
            {"value": float(values[i]), "n": int(counts[i]), "share": float(counts[i] / p.size)}
            for i in largest
        ],
        "share_in_groups_larger_than_one": float(counts[counts > 1].sum() / p.size),
        "around_threshold": per_ratio,
    }


def tail_calibration_block(
    inputs: dict[str, object],
    store: dict[tuple[str, float], dict[str, object]],
    ratios: Sequence[float] = RATIO_GRID,
) -> dict[str, object]:
    """Calibration inside each accepted set: where high ratios make decisions depend on a tail."""
    y = inputs["y"]
    rows = []
    for name, label in (("rf_economic", "random_forest"), ("logit_economic", "logistic_benchmark")):
        for ratio in ratios:
            record = store[(name, float(ratio))]
            mask = record["mask"]
            p = record["p_own"]
            accepted = int(mask.sum())
            row: dict[str, object] = {
                "model": label,
                "ratio": float(ratio),
                "label": _label(float(ratio)),
                "n_accepted": accepted,
            }
            if accepted == 0:
                row["undefined"] = "no accepted accounts"
                rows.append(row)
                continue
            expected = float(p[mask].sum())
            observed = int(y[mask].sum())
            variance = float((p[mask] * (1.0 - p[mask])).sum())
            low, high = wilson_interval(observed, accepted)
            row.update(
                {
                    "mean_predicted": expected / accepted,
                    "observed_default_rate": observed / accepted,
                    "observed_default_rate_interval": {"low": low, "high": high},
                    "expected_defaults": expected,
                    "observed_defaults": observed,
                    "observed_minus_expected_defaults": observed - expected,
                    "poisson_binomial_sd": math.sqrt(variance),
                    "z_observed_minus_expected": (observed - expected) / math.sqrt(variance)
                    if variance > 0
                    else None,
                    "observed_to_expected": observed / expected if expected > 0 else None,
                }
            )
            rows.append(row)
    return {"rows": rows}


# --------------------------------------------------------------------------- fairness


def _scenario_masks(
    store: dict[tuple[str, float], dict[str, object]], ratios: Sequence[float]
) -> dict[str, np.ndarray]:
    return {_label(float(r)): store[("rf_economic", float(r))]["mask"] for r in ratios}


def _reliable_range(values: list[float]) -> dict[str, float | None]:
    if len(values) < 2:
        return {"min": None, "max": None, "range": None, "min_over_max": None}
    low, high = min(values), max(values)
    return {
        "min": low,
        "max": high,
        "range": high - low,
        "min_over_max": (low / high) if high > 0 else None,
    }


def fairness_block(
    inputs: dict[str, object],
    store: dict[tuple[str, float], dict[str, object]],
    ratios: Sequence[float] = FAIRNESS_RATIOS,
    reference_labels: dict[str, str] | None = None,
) -> dict[str, object]:
    """Descriptive group audit of the primary model under the economic rule.

    By default the reference group of an attribute is its largest documented group in the
    evaluated sample. ``reference_labels`` fixes the reference groups from outside, which is how
    the final holdout audit applies the frozen rule (largest documented group by *validation*
    count) without using any holdout count or outcome to choose it.
    """
    y = inputs["y"]
    p = inputs["p"][PRIMARY]
    masks = _scenario_masks(store, ratios)
    labels = list(masks)
    metrics = (
        "acceptance_rate",
        "false_acceptance_rate",
        "false_rejection_rate",
        "default_rate_among_accepted",
    )
    attributes: dict[str, object] = {}
    for attribute in ("SEX", "AGE", "EDUCATION", "MARRIAGE"):
        values = inputs["demographics"][attribute]
        groups = demographic_groups(attribute, values)
        records = []
        for group in groups:
            member = group["mask"]
            n = int(member.sum())
            status = (
                "suppressed"
                if n < SUPPRESS_GROUP_BELOW
                else ("small" if n < FLAG_GROUP_BELOW else "ok")
            )
            record: dict[str, object] = {
                "label": group["label"],
                "kind": group["kind"],
                "documented": group["documented"],
                "n": n,
                "status": status,
            }
            if status != "suppressed":
                record["calibration"] = group_calibration(y[member], p[member])
                record["roc_auc"] = delong_auc(y[member], p[member])
                record["scenarios"] = {
                    label: group_scenario_metrics(y[member], p[member], masks[label][member])
                    for label in labels
                }
            records.append(record)
        eligible = [r for r in records if r["documented"] and r["status"] != "suppressed"]
        if reference_labels is None:
            reference = max(eligible, key=lambda r: int(r["n"]))
        else:
            matches = [r for r in eligible if r["label"] == reference_labels[attribute]]
            if len(matches) != 1:
                raise ValueError(f"the fixed reference group of {attribute} is not reportable")
            reference = matches[0]
        for record in records:
            if record["status"] == "suppressed" or record is reference:
                continue
            differences: dict[str, object] = {}
            for label in labels:
                differences[label] = {
                    metric: difference_interval(
                        record["scenarios"][label][metric], reference["scenarios"][label][metric]
                    )
                    for metric in metrics
                }
            a, b = record["calibration"], reference["calibration"]
            record["difference_vs_reference"] = {
                "scenarios": differences,
                "prevalence": difference_interval(a["prevalence"], b["prevalence"]),
                "calibration_discrepancy": {
                    "difference": a["calibration_discrepancy"] - b["calibration_discrepancy"]
                    if a["calibration_discrepancy"] is not None
                    and b["calibration_discrepancy"] is not None
                    else None
                },
            }
        summary: dict[str, object] = {}
        reliable = [r for r in eligible if r["kind"] in ("documented", "age_band")]
        for label in labels:
            block = {}
            for metric in metrics:
                vals = [
                    r["scenarios"][label][metric]["value"]
                    for r in reliable
                    if r["scenarios"][label][metric]["value"] is not None
                ]
                block[metric] = _reliable_range(vals)
            summary[label] = block
        summary["prevalence"] = _reliable_range(
            [
                r["calibration"]["prevalence"]["value"]
                for r in reliable
                if r["calibration"]["prevalence"]["value"] is not None
            ]
        )
        summary["calibration_discrepancy"] = _reliable_range(
            [
                r["calibration"]["calibration_discrepancy"]
                for r in reliable
                if r["calibration"]["calibration_discrepancy"] is not None
            ]
        )
        attributes[attribute] = {
            "reference_group": reference["label"],
            "groups": records,
            "comparison_summary_over_reliable_documented_groups": summary,
            "score_association": score_association(attribute, p, values),
        }
    return {"scenarios": labels, "attributes": attributes}


# --------------------------------------------------------------------------- consistency


def phase5_consistency(
    store: dict[tuple[str, float], dict[str, object]], phase5_results: dict[str, object]
) -> dict[str, object]:
    """Phase 6 costs at the four Phase 5 scenarios must equal the stored Phase 5 values."""
    stored = phase5_results["validation"]["candidates"][PRIMARY]["scenarios"]
    worst = 0.0
    for scenario in stored:
        ratio = float(scenario["loss_if_default"]) / float(scenario["cost_if_rejected"])
        mine = store[("rf_economic", ratio)]["summary"]
        for key_new, key_old in (
            ("realized_cost_per_account", "realized_cost_per_account"),
            ("expected_cost_per_account", "expected_cost_per_account"),
        ):
            worst = max(worst, abs(mine[key_new] - scenario[key_old]))
        if (
            mine["n_accepted"] != scenario["n_accepted"]
            or mine["false_accept"] != scenario["false_accept"]
        ):
            raise RuntimeError("Phase 6 counts do not match the stored Phase 5 scenario counts")
    if worst > 1e-12:
        raise RuntimeError("Phase 6 costs do not match the stored Phase 5 scenario costs")
    return {"scenarios_checked": len(stored), "max_absolute_difference": worst}


def undefined_handling_demo() -> dict[str, object]:
    """Documented behaviour of empty groups, shown on a three-account example."""
    y = np.array([0, 1, 0])
    p = np.array([0.1, 0.9, 0.2])
    none_accepted = policy_summary(y, p, np.zeros(3, dtype=bool), 2.0, 1.0)
    none_rejected = policy_summary(y, p, np.ones(3, dtype=bool), 2.0, 1.0)
    return {
        "no_accepted_default_rate_among_accepted": none_accepted["default_rate_among_accepted"],
        "no_accepted_reason": none_accepted["undefined"],
        "no_rejected_default_rate_among_rejected": none_rejected["default_rate_among_rejected"],
        "no_rejected_reason": none_rejected["undefined"],
        "suppression_thresholds": {
            "rate_denominator": SUPPRESS_RATE_BELOW,
            "group_size": SUPPRESS_GROUP_BELOW,
        },
    }


def timed(name: str, stages: dict[str, float], func: Callable[[], object]) -> object:
    import time

    start = time.perf_counter()
    result = func()
    stages[name] = time.perf_counter() - start
    return result


def dump(record: object, path: Path) -> None:
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
