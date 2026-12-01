"""Analyses of the final holdout evaluation.

Every function takes explicit arrays so that it can be tested on synthetic data and rehearsed on
the validation sample. ``analyze`` is a pure function of the frozen artifacts: it reads no
workbook, fits nothing and selects nothing, which is what lets the stored result be recomputed
and compared byte for byte.

Evidence classes
    *Confirmatory*: only the six comparisons of ``confirmatory_family``, defined in the frozen
    manifest and amended only in the number of replicates.
    *Descriptive*: everything else. The descriptive economic analyses are exactly the Phase 6
    analyses, run unchanged on the holdout predictions.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from credit_risk.calibration.diagnostics import calibration_summary, expected_calibration_error
from credit_risk.calibration.study import (
    CANDIDATES,
    SELECTION_TOLERANCE,
    bootstrap_replicates,
    candidate_metrics,
    ece_if_calibrated,
    interval,
    select_candidate,
)
from credit_risk.data.credit_cards import DEMOGRAPHIC_FEATURES, TARGET_COLUMN
from credit_risk.economics.decisions import (
    accept_set,
    accept_threshold,
    constant_policy,
    policy_cost_vectors,
    policy_disagreement,
)
from credit_risk.economics.fairness import difference_interval, rate_estimate, wilson_interval
from credit_risk.economics.protocol import (
    BENCHMARK,
    BENCHMARK_RAW,
    HOLDOUT_FAMILY_COMPARATORS,
    HOLDOUT_FAMILY_RATIOS,
    HOLDOUT_N_BOOTSTRAP,
    LOGIT_SENSITIVITY,
    PRIMARY,
    RATIO_GRID,
    RF_SENSITIVITY,
)
from credit_risk.economics.study import (
    CONVENTIONAL_CUTOFF,
    COST,
    PairedBootstrap,
    calibration_sensitivity_block,
    capacity_block,
    dense_block,
    evaluate_grid,
    fairness_block,
    frontier_block,
    h4_block,
    scenario_block,
    tail_calibration_block,
    tie_block,
    value_block,
)
from credit_risk.evaluation.metrics import classification_at_cutoff, score_bundle
from credit_risk.holdout.protocol import (
    BOOTSTRAP_BATCH,
    CONFIRMATORY_REPLICATES,
    CONFIRMATORY_SEED,
    DESCRIPTIVE_POLICY_REPLICATES,
    DESCRIPTIVE_POLICY_SEED,
    DESCRIPTIVE_PREDICTIVE_REPLICATES,
    DESCRIPTIVE_PREDICTIVE_SEED,
    FAMILY_ALPHA,
)
from credit_risk.paths import artifacts_dir, project_root
from credit_risk.resources import bounded_threads

__all__ = [
    "MODELS",
    "analyze",
    "batched_replicate_means",
    "classification_replicates",
    "composition_summary",
    "confirmatory_family",
    "descriptive_economics",
    "fairness_comparison",
    "predictive_block",
    "reference_context",
    "skill_measures",
]

MODELS = {
    "random_forest": PRIMARY,
    "logistic_benchmark": BENCHMARK,
    "logit_uncalibrated": BENCHMARK_RAW,
}
CLASSIFICATION_KEYS = ("accuracy", "sensitivity", "specificity", "precision", "f1")
PREDICTIVE_KEYS = ("logarithmic_loss", "brier_score", "roc_auc", "average_precision")
CALIBRATION_KEYS = (
    "mean_predicted",
    "observed_to_expected",
    "intercept_fixed_offset",
    "intercept_joint",
    "slope_joint",
    "ece_10_quantile",
)
RF_CANDIDATES = tuple(c for c in CANDIDATES if c.model == "random_forest")


# --------------------------------------------------------------------------- bootstrap


def batched_replicate_means(
    values: np.ndarray, n_boot: int, seed: int, batch_size: int = BOOTSTRAP_BATCH
) -> np.ndarray:
    """Replicate means of the columns of ``values`` (``n`` by ``k``) from one account resample.

    The draw of replicate ``b`` is ``rng.integers(0, n, size=n)`` from a single stream, so the
    result is the same for every batch size and the first ``m`` replicates equal a bootstrap run
    with ``m`` replicates and the same seed. Only a ``batch_size`` by ``n`` count matrix is held
    in memory.
    """
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    n, k = matrix.shape
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, k), dtype=float)
    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        counts = np.zeros((size, n), dtype=np.float64)
        for b in range(size):
            counts[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
        out[start : start + size] = counts @ matrix / n
    return out


def _percentile_interval(values: np.ndarray, level: float) -> dict[str, float]:
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return {"level": float(level), "low": float(low), "high": float(high)}


# --------------------------------------------------------------------------- confirmatory


def _policy_vectors(
    y: np.ndarray, p: np.ndarray, development_prevalence: float, ratio: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Accept mask and per-account realized cost of the policy and each comparator."""
    n = y.size
    masks = {
        "economic": accept_set(p, accept_threshold(ratio, COST)),
        "conventional_0.5_cutoff": accept_set(p, CONVENTIONAL_CUTOFF),
    }
    action = constant_policy(development_prevalence, ratio, COST)
    masks["development_constant_policy"] = (
        np.ones(n, dtype=bool) if action == "accept_all" else np.zeros(n, dtype=bool)
    )
    return {
        name: (mask, policy_cost_vectors(y, p, mask, ratio, COST)["realized"])
        for name, mask in masks.items()
    }


def confirmatory_family(
    y: np.ndarray,
    p: np.ndarray,
    development_prevalence: float,
    *,
    n_boot: int = CONFIRMATORY_REPLICATES,
    seed: int = CONFIRMATORY_SEED,
    batch_size: int = BOOTSTRAP_BATCH,
    ratios: Sequence[float] = HOLDOUT_FAMILY_RATIOS,
    comparators: Sequence[str] = HOLDOUT_FAMILY_COMPARATORS,
    alpha: float = FAMILY_ALPHA,
    original_replicates: int = HOLDOUT_N_BOOTSTRAP,
) -> dict[str, object]:
    """The six frozen comparisons: economic policy minus comparator, realized cost per account.

    Each comparison is the mean over accounts of the per-account cost difference. One resample
    per replicate is shared by all comparisons. Intervals are percentile intervals at the
    Bonferroni level ``1 - alpha / m`` where ``m`` is the family size. A comparison is
    *supported* if its adjusted interval lies entirely below zero (the economic policy is
    cheaper), *contradicted* if entirely above zero, and *inconclusive* otherwise.
    """
    family_size = len(ratios) * len(comparators)
    level = 1.0 - alpha / family_size
    columns: list[np.ndarray] = []
    meta: list[dict[str, object]] = []
    for ratio in ratios:
        vectors = _policy_vectors(y, p, development_prevalence, float(ratio))
        econ_mask, econ_cost = vectors["economic"]
        for comparator in comparators:
            comp_mask, comp_cost = vectors[comparator]
            columns.append(econ_cost - comp_cost)
            changed = policy_disagreement(comp_mask, econ_mask)
            meta.append(
                {
                    "comparator": comparator,
                    "ratio": float(ratio),
                    "label": f"{ratio:g}:1",
                    "threshold": accept_threshold(float(ratio), COST),
                    "economic_cost_per_account": float(econ_cost.mean()),
                    "comparator_cost_per_account": float(comp_cost.mean()),
                    "n_changed_decisions": int(changed["n_changed"]),
                    "economic_accepts": int(econ_mask.sum()),
                    "comparator_accepts": int(comp_mask.sum()),
                }
            )
    values = np.column_stack(columns)
    reps = batched_replicate_means(values, n_boot, seed, batch_size)
    points = values.mean(axis=0)
    rows = []
    half = n_boot // 2
    for j, record in enumerate(meta):
        r = reps[:, j]
        adjusted = _percentile_interval(r, level)
        first = reps[: min(original_replicates, n_boot), j]
        first_half = _percentile_interval(reps[:half, j], level)
        second_half = _percentile_interval(reps[half:, j], level)
        if adjusted["high"] < 0.0:
            verdict = "supported"
        elif adjusted["low"] > 0.0:
            verdict = "contradicted"
        else:
            verdict = "inconclusive"
        rows.append(
            {
                **record,
                "id": f"{record['comparator']}@{record['label']}",
                "difference": float(points[j]),
                "direction": (
                    "economic policy cheaper"
                    if points[j] < 0
                    else ("economic policy costlier" if points[j] > 0 else "no difference")
                ),
                "adjusted_interval": adjusted,
                "unadjusted_95_interval": _percentile_interval(r, 0.95),
                "original_replicate_count_interval": {
                    "replicates": int(first.size),
                    **_percentile_interval(first, level),
                },
                "numerical_stability_halves": {
                    "first_half": first_half,
                    "second_half": second_half,
                    "max_endpoint_gap": float(
                        max(
                            abs(first_half["low"] - second_half["low"]),
                            abs(first_half["high"] - second_half["high"]),
                        )
                    ),
                },
                "bootstrap_se": float(r.std(ddof=1)),
                "fraction_of_replicates_below_zero": float(np.mean(r < 0.0)),
                "excludes_zero": bool(adjusted["high"] < 0.0 or adjusted["low"] > 0.0),
                "verdict": verdict,
                "verdict_matches_original_replicate_count": (
                    _verdict(_percentile_interval(first, level)) == verdict
                ),
            }
        )
    return {
        "family_size": family_size,
        "family_wise_level": 1.0 - alpha,
        "individual_level": level,
        "quantile_levels": [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0],
        "replicates": int(n_boot),
        "original_specification_replicates": int(original_replicates),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "unit": "holdout account",
        "n": int(y.size),
        "comparators": list(comparators),
        "ratios": [f"{r:g}:1" for r in ratios],
        "development_prevalence": float(development_prevalence),
        "comparisons": rows,
        "n_supported": sum(r["verdict"] == "supported" for r in rows),
        "n_contradicted": sum(r["verdict"] == "contradicted" for r in rows),
        "n_inconclusive": sum(r["verdict"] == "inconclusive" for r in rows),
        "conditional_on": "fixed predictions, calibrators, thresholds and comparator definitions",
    }


def _verdict(adjusted: dict[str, float]) -> str:
    if adjusted["high"] < 0.0:
        return "supported"
    if adjusted["low"] > 0.0:
        return "contradicted"
    return "inconclusive"


# --------------------------------------------------------------------------- predictive


def classification_replicates(
    y: np.ndarray, p: np.ndarray, boot: PairedBootstrap
) -> dict[str, np.ndarray]:
    """Replicates of the 0.5-cutoff metrics from the count matrix of ``boot``."""
    predicted = p >= CONVENTIONAL_CUTOFF
    actual = y == 1
    columns = np.column_stack(
        [
            predicted & actual,
            predicted & ~actual,
            ~predicted & ~actual,
            ~predicted & actual,
        ]
    ).astype(float)
    tp, fp, tn, fn = (boot.counts @ columns).T
    n = float(boot.n)
    with np.errstate(divide="ignore", invalid="ignore"):
        sensitivity = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        specificity = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return {
        "accuracy": (tp + tn) / n,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
    }


def _point_and_interval(point: float | None, values: np.ndarray) -> dict[str, object]:
    band = interval(values)
    return {
        "estimate": None if point is None else float(point),
        "low": None if math.isnan(band["low"]) else band["low"],
        "high": None if math.isnan(band["high"]) else band["high"],
        "se": None if math.isnan(band["se"]) else band["se"],
        "n_replicates": band["n"],
    }


def _difference(a: np.ndarray, b: np.ndarray, point: float) -> dict[str, object]:
    return _point_and_interval(point, a - b)


def predictive_block(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    n_boot: int = DESCRIPTIVE_PREDICTIVE_REPLICATES,
    seed: int = DESCRIPTIVE_PREDICTIVE_SEED,
    keys: Sequence[str] | None = None,
) -> dict[str, object]:
    """Point metrics, bootstrap intervals and paired contrasts for the three models.

    ``keys`` lists the candidate probabilities to bootstrap. It always includes the three models.
    The classification metrics at 0.5 are descriptive and threshold dependent.
    """
    wanted = list(dict.fromkeys([*MODELS.values(), *(keys or [])]))
    store = bootstrap_replicates(y, {k: predictions[k] for k in wanted}, n_boot=n_boot, seed=seed)
    boot = PairedBootstrap(y.size, n_boot, seed)
    models: dict[str, object] = {}
    class_reps: dict[str, dict[str, np.ndarray]] = {}
    for name, key in MODELS.items():
        p = predictions[key]
        metrics = candidate_metrics(y, p)
        at_half = classification_at_cutoff(y, p, cutoff=CONVENTIONAL_CUTOFF)
        class_reps[name] = classification_replicates(y, p, boot)
        record: dict[str, object] = {
            "key": key,
            "intervals": {
                k: _point_and_interval(metrics[k], store[key][k]) for k in PREDICTIVE_KEYS
            },
            "classification_at_0.5": {
                "descriptive": "threshold dependent; not a model-selection quantity",
                "cutoff": CONVENTIONAL_CUTOFF,
                "predicted_default_rule": "p >= 0.5",
                **{
                    k: _point_and_interval(at_half[k], class_reps[name][k])
                    for k in CLASSIFICATION_KEYS
                },
                "confusion_matrix": {
                    "true_positive": at_half["true_positive"],
                    "false_positive": at_half["false_positive"],
                    "true_negative": at_half["true_negative"],
                    "false_negative": at_half["false_negative"],
                    "predicted_defaults": at_half["predicted_defaults"],
                },
            },
            "n_distinct_probabilities": int(np.unique(p).size),
            "probability_quantiles": metrics["probability_quantiles"],
        }
        models[name] = record
    primary_store, bench_store = store[PRIMARY], store[BENCHMARK]
    contrasts: dict[str, object] = {}
    for other_name, other_key in (
        ("logistic_benchmark", BENCHMARK),
        ("logit_uncalibrated", BENCHMARK_RAW),
    ):
        block = {}
        for metric in PREDICTIVE_KEYS:
            point = (
                models["random_forest"]["intervals"][metric]["estimate"]
                - models[other_name]["intervals"][metric]["estimate"]
            )
            block[metric] = _difference(primary_store[metric], store[other_key][metric], point)
        contrasts[f"random_forest_minus_{other_name}"] = block
    del bench_store
    return {
        "n": int(y.size),
        "n_default": int(y.sum()),
        "prevalence": float(y.mean()),
        "models": models,
        "contrasts": contrasts,
        "bootstrap": {
            "replicates": n_boot,
            "seed": seed,
            "unit": "holdout account",
            "interval": "percentile 95%",
            "conditional_on": "fixed predictions",
        },
        "_store": store,
        "_class_reps": class_reps,
    }


def calibration_block(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    store: dict[str, dict[str, np.ndarray]],
) -> dict[str, object]:
    """Calibration of the three models, and the identity-retention diagnostic."""
    models: dict[str, object] = {}
    for name, key in MODELS.items():
        p = predictions[key]
        summary = calibration_summary(y, p)
        metrics = candidate_metrics(y, p)
        events = int(y.sum())
        low, high = wilson_interval(events, int(y.size))
        models[name] = {
            "key": key,
            "mean_predicted": summary["mean_predicted"],
            "observed_prevalence": summary["observed_prevalence"],
            "observed_prevalence_interval": {"low": low, "high": high},
            "intervals": {
                k: _point_and_interval(summary[k], store[key][k]) for k in CALIBRATION_KEYS
            },
            "intercept_joint_se": summary["intercept_joint_se"],
            "slope_joint_se": summary["slope_joint_se"],
            "ece_sensitivity": metrics["ece_sensitivity"],
            "ece_if_calibrated": ece_if_calibrated(p),
            "reliability": metrics["reliability"],
        }
    identity = PRIMARY
    rows = [
        {
            "id": c.identifier,
            "method": c.method,
            "source": c.source,
            "loss": _loss(y, predictions[c.identifier]),
        }
        for c in RF_CANDIDATES
    ]
    retention = {
        "diagnostic_only": "applies the Phase 5 selection rule descriptively to the holdout. The "
        "selected calibrator is not changed and nothing is refit.",
        "tolerance_nats": SELECTION_TOLERANCE,
        "candidates": [],
        "selection_rule_would_choose": select_candidate(rows, SELECTION_TOLERANCE),
    }
    base_loss = next(r["loss"] for r in rows if r["id"] == identity)
    for candidate, row in zip(RF_CANDIDATES, rows, strict=True):
        key = candidate.identifier
        p = predictions[key]
        entry: dict[str, object] = {
            "id": key,
            "method": candidate.method,
            "source": candidate.source,
            "logarithmic_loss": row["loss"],
            "brier_score": float(np.mean((p - y) ** 2)),
            "ece_10_quantile": expected_calibration_error(y, p),
            "mean_predicted": float(p.mean()),
            "within_tolerance_of_identity": bool(row["loss"] <= base_loss + SELECTION_TOLERANCE),
        }
        if key != identity:
            for metric in ("logarithmic_loss", "brier_score", "ece_10_quantile"):
                point = entry[metric] - _identity_value(y, predictions[identity], metric)
                entry[f"{metric}_minus_identity"] = _difference(
                    store[key][metric], store[identity][metric], point
                )
        retention["candidates"].append(entry)
    return {"models": models, "identity_retention": retention}


def _loss(y: np.ndarray, p: np.ndarray) -> float:
    from credit_risk.evaluation.metrics import logarithmic_loss

    return float(logarithmic_loss(y, p))


def _identity_value(y: np.ndarray, p: np.ndarray, metric: str) -> float:
    if metric == "logarithmic_loss":
        return _loss(y, p)
    if metric == "brier_score":
        return float(np.mean((p - y) ** 2))
    return float(expected_calibration_error(y, p))


# --------------------------------------------------------------------------- composition


def composition_summary(
    covariates: dict[str, np.ndarray],
    y: np.ndarray,
    predicted: np.ndarray | None,
) -> dict[str, object]:
    """Outcome prevalence, mean predicted probability and fixed non-outcome covariates."""
    pay0 = covariates["PAY_0"].astype(float)
    limit = covariates["LIMIT_BAL"].astype(float)
    age = covariates["AGE"].astype(float)
    sex = covariates["SEX"].astype(float)
    n = int(y.size)
    events = int(y.sum())
    low, high = wilson_interval(events, n)
    return {
        "n": n,
        "n_default": events,
        "prevalence": events / n,
        "prevalence_interval": {"low": low, "high": high},
        "mean_predicted": None if predicted is None else float(np.mean(predicted)),
        "limit_bal_mean": float(limit.mean()),
        "limit_bal_sd": float(limit.std(ddof=1)),
        "limit_bal_median": float(np.median(limit)),
        "september_delinquent_share": float(np.mean(pay0 >= 1)),
        "september_current_or_revolving_share": float(np.mean((pay0 == 0) | (pay0 == -2))),
        "september_paid_duly_share": float(np.mean(pay0 == -1)),
        "age_mean": float(age.mean()),
        "age_sd": float(age.std(ddof=1)),
        "female_share": float(np.mean(sex == 2)),
    }


def _smd_continuous(a: dict[str, object], b: dict[str, object], key: str, sd: str) -> float:
    pooled = math.sqrt((float(a[sd]) ** 2 + float(b[sd]) ** 2) / 2.0)
    return (float(a[key]) - float(b[key])) / pooled if pooled > 0 else 0.0


def _smd_binary(a: float, b: float) -> float:
    pooled = math.sqrt((a * (1 - a) + b * (1 - b)) / 2.0)
    return (a - b) / pooled if pooled > 0 else 0.0


def standardized_differences(a: dict[str, object], b: dict[str, object]) -> dict[str, float]:
    """Standardized mean differences ``a - b``. Magnitudes below about 0.1 are conventionally small."""
    return {
        "prevalence": _smd_binary(float(a["prevalence"]), float(b["prevalence"])),
        "limit_bal": _smd_continuous(a, b, "limit_bal_mean", "limit_bal_sd"),
        "age": _smd_continuous(a, b, "age_mean", "age_sd"),
        "september_delinquent_share": _smd_binary(
            float(a["september_delinquent_share"]), float(b["september_delinquent_share"])
        ),
        "female_share": _smd_binary(float(a["female_share"]), float(b["female_share"])),
    }


def skill_measures(y: np.ndarray, p: np.ndarray, reference_prevalence: float) -> dict[str, object]:
    """Prevalence-adjusted skill of ``p`` against constant-prevalence predictors.

    The log loss and Brier score of any model depend on the outcome prevalence of the sample, so
    a raw difference between two samples mixes model performance with sample composition. The
    skill compares the model with the best constant predictor of the same sample (own
    prevalence) and with the constant predictor available at development time.
    """
    pi = float(y.mean())
    loss = _loss(y, p)
    brier = float(np.mean((p - y) ** 2))
    entropy = -(pi * math.log(pi) + (1 - pi) * math.log(1 - pi))
    pd_ = float(reference_prevalence)
    dev_loss = -(pi * math.log(pd_) + (1 - pi) * math.log(1 - pd_))
    return {
        "logarithmic_loss": loss,
        "constant_own_prevalence_log_loss": entropy,
        "constant_development_prevalence_log_loss": dev_loss,
        "log_loss_skill_vs_own_prevalence": 1.0 - loss / entropy,
        "log_loss_skill_vs_development_prevalence": 1.0 - loss / dev_loss,
        "brier_score": brier,
        "constant_own_prevalence_brier": pi * (1 - pi),
        "brier_skill_vs_own_prevalence": 1.0 - brier / (pi * (1 - pi)),
    }


# --------------------------------------------------------------------------- economics


def descriptive_economics(
    inputs: dict[str, object], reference_labels: dict[str, str] | None
) -> dict[str, object]:
    """The Phase 6 analyses, unchanged, on ``inputs`` (the holdout or a rehearsal sample)."""
    y = inputs["y"]
    boot = PairedBootstrap(y.size, DESCRIPTIVE_POLICY_REPLICATES, DESCRIPTIVE_POLICY_SEED)
    store = evaluate_grid(inputs, boot, RATIO_GRID, include_sensitivity=True)
    return {
        "scenarios": scenario_block(inputs, store),
        "h4": h4_block(inputs, store),
        "value_of_information": value_block(inputs, boot, store),
        "dense_grid": dense_block(inputs, boot),
        "frontier": frontier_block(inputs),
        "capacity": capacity_block(inputs, boot),
        "calibration_sensitivity": calibration_sensitivity_block(inputs, store),
        "isotonic_ties": tie_block(inputs),
        "tail_calibration": tail_calibration_block(inputs, store),
        "fairness": fairness_block(inputs, store, reference_labels=reference_labels),
    }


# --------------------------------------------------------------------------- fairness comparison

FAIRNESS_METRICS = ("acceptance_rate", "false_acceptance_rate", "false_rejection_rate")


def _group_index(block: dict[str, object]) -> dict[tuple[str, str], dict[str, object]]:
    out: dict[tuple[str, str], dict[str, object]] = {}
    for attribute, record in block["attributes"].items():  # type: ignore[union-attr]
        for group in record["groups"]:
            out[(attribute, group["label"])] = group
    return out


def _excludes(diff: dict[str, object] | None) -> bool | None:
    if not diff or diff.get("difference") is None:
        return None
    return bool(diff["low"] > 0 or diff["high"] < 0)


def fairness_comparison(
    holdout: dict[str, object], validation: dict[str, object]
) -> dict[str, object]:
    """Side-by-side descriptive comparison of the holdout and validation fairness audits."""
    h_groups, v_groups = _group_index(holdout), _group_index(validation)
    scenarios = list(holdout["scenarios"])
    attributes: dict[str, object] = {}
    consistency = {"compared": 0, "same_direction": 0, "excluded_in_both": 0, "excluded_in_one": 0}
    for attribute in holdout["attributes"]:
        h_attr, v_attr = holdout["attributes"][attribute], validation["attributes"][attribute]
        ranges = {}
        for scenario in scenarios:
            ranges[scenario] = {
                metric: {
                    "holdout": h_attr["comparison_summary_over_reliable_documented_groups"][
                        scenario
                    ][metric],
                    "validation": v_attr["comparison_summary_over_reliable_documented_groups"][
                        scenario
                    ][metric],
                }
                for metric in FAIRNESS_METRICS
            }
        groups = []
        for (attr, label), group in h_groups.items():
            if attr != attribute:
                continue
            other = v_groups.get((attr, label))
            entry: dict[str, object] = {
                "label": label,
                "kind": group["kind"],
                "documented": group["documented"],
                "n_holdout": group["n"],
                "n_validation": None if other is None else other["n"],
                "status_holdout": group["status"],
                "status_validation": None if other is None else other["status"],
            }
            if "calibration" in group and other is not None and "calibration" in other:
                a, b = group["calibration"], other["calibration"]
                entry["prevalence"] = {
                    "holdout": a["prevalence"]["value"],
                    "validation": b["prevalence"]["value"],
                }
                entry["calibration_discrepancy"] = {
                    "holdout": a["calibration_discrepancy"],
                    "validation": b["calibration_discrepancy"],
                }
                entry["calibration_discrepancy_excludes_zero"] = {
                    "holdout": _excludes_zero(a),
                    "validation": _excludes_zero(b),
                }
            if "difference_vs_reference" in group and other and "difference_vs_reference" in other:
                for scenario in scenarios:
                    for metric in FAIRNESS_METRICS:
                        d_h = group["difference_vs_reference"]["scenarios"][scenario][metric]
                        d_v = other["difference_vs_reference"]["scenarios"][scenario][metric]
                        if d_h["difference"] is None or d_v["difference"] is None:
                            continue
                        consistency["compared"] += 1
                        if (d_h["difference"] > 0) == (d_v["difference"] > 0):
                            consistency["same_direction"] += 1
                        ex_h, ex_v = _excludes(d_h), _excludes(d_v)
                        if ex_h and ex_v:
                            consistency["excluded_in_both"] += 1
                        elif ex_h or ex_v:
                            consistency["excluded_in_one"] += 1
            groups.append(entry)
        attributes[attribute] = {
            "reference_group_holdout": h_attr["reference_group"],
            "reference_group_validation": v_attr["reference_group"],
            "reference_groups_identical": h_attr["reference_group"] == v_attr["reference_group"],
            "acceptance_rate_ranges": ranges,
            "groups": groups,
        }
    return {
        "scenarios": scenarios,
        "attributes": attributes,
        "difference_consistency": consistency,
        "note": "descriptive; groups within an attribute partition the same sample and are not "
        "independent, and no difference between samples is tested",
    }


def _excludes_zero(calibration: dict[str, object]) -> bool | None:
    low = calibration.get("calibration_discrepancy_low")
    high = calibration.get("calibration_discrepancy_high")
    if low is None or high is None:
        return None
    return bool(low > 0 or high < 0)


# --------------------------------------------------------------------------- context

COMPOSITION_COLUMNS = (*DEMOGRAPHIC_FEATURES, "LIMIT_BAL", "PAY_0")


def _frame_covariates(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {name: frame[name].to_numpy(dtype=int) for name in COMPOSITION_COLUMNS}


def reference_context(development: pd.DataFrame, validation: pd.DataFrame) -> dict[str, object]:
    """Everything the holdout analyses take from earlier phases, from authorized frames only.

    The development and validation frames come from ``load_authorized_frames``, which drops the
    holdout rows. The stored Phase 5 and Phase 6 results supply the reference intervals, the
    validation fairness audit and the reference groups.
    """
    root = project_root()
    saved = np.load(artifacts_dir() / "validation_predictions.npz")
    y_val = saved["outcome"].astype(int)
    keys = [*MODELS.values(), *RF_SENSITIVITY, *LOGIT_SENSITIVITY]
    p_val = {key: saved[f"cand__{key}"].astype(float) for key in keys}
    oof = np.load(artifacts_dir() / "development_oof_predictions.npz")
    y_dev = oof["outcome"].astype(int)
    phase5 = json.loads((root / "reports" / "calibration_comparison.json").read_text())
    phase6 = json.loads((root / "reports" / "economic_decisions.json").read_text())
    if not np.array_equal(development[TARGET_COLUMN].to_numpy(dtype=int), y_dev):
        raise RuntimeError("the development frame does not match the saved out-of-fold outcomes")
    development_performance = {}
    for label, key, description in (
        (
            "random_forest_oof",
            "random_forest",
            "Phase 4 random forest family, out-of-fold, "
            "hyperparameters tuned inside each outer fold",
        ),
        (
            "expanded_logit_oof",
            "expanded_logit",
            "Phase 4 expanded logit (C tuned per fold), out-of-fold",
        ),
        (
            "nested_nonlinear_oof",
            "nested_nonlinear",
            "Phase 4 carried-forward nested procedure, out-of-fold",
        ),
    ):
        p_dev = oof[key].astype(float)
        bundle = score_bundle(y_dev, p_dev)
        development_performance[label] = {
            "description": description,
            **{k: bundle[k] for k in PREDICTIVE_KEYS},
            "at_one_half": bundle["at_one_half"],
            "calibration": calibration_summary(y_dev, p_dev),
        }
    return {
        "development_prevalence": float(y_dev.mean()),
        "n_development": int(y_dev.size),
        "validation_y": y_val,
        "validation_p": p_val,
        "validation_stored_intervals": {
            key: phase5["validation"]["candidates"][key]["intervals"] for key in MODELS.values()
        },
        "validation_fairness": phase6["fairness"],
        "reference_groups": {
            attribute: record["reference_group"]
            for attribute, record in phase6["fairness"]["attributes"].items()
        },
        "development_composition": composition_summary(
            _frame_covariates(development), y_dev, oof["random_forest"].astype(float)
        ),
        "validation_composition": composition_summary(
            _frame_covariates(validation), y_val, p_val[PRIMARY]
        ),
        "development_performance": development_performance,
    }


# --------------------------------------------------------------------------- orchestration


def analyze(
    arrays: dict[str, object],
    context: dict[str, object],
    *,
    n_confirmatory: int = CONFIRMATORY_REPLICATES,
    stage_seconds: dict[str, float] | None = None,
) -> dict[str, object]:
    """Run ``_analyze`` with BLAS and OpenMP threads bounded (required for stability here)."""
    with bounded_threads():
        return _analyze(arrays, context, n_confirmatory=n_confirmatory, stage_seconds=stage_seconds)


def _analyze(
    arrays: dict[str, object],
    context: dict[str, object],
    *,
    n_confirmatory: int,
    stage_seconds: dict[str, float] | None,
) -> dict[str, object]:
    """Every holdout analysis from the frozen arrays and the reference context.

    ``arrays`` holds the holdout outcome, probabilities, demographics and covariates.
    ``context`` holds everything that comes from earlier phases: the development prevalence, the
    validation predictions and outcomes, the reference groups, and reference composition and
    performance. Nothing here fits a model, a calibrator or a threshold.
    """
    import time

    stages = stage_seconds if stage_seconds is not None else {}

    def timed(name: str, func):
        started = time.perf_counter()
        value = func()
        stages[name] = time.perf_counter() - started
        return value

    y = arrays["y"]
    p = arrays["p"]
    pi_dev = float(context["development_prevalence"])
    inputs = {
        "y": y,
        "p": p,
        "development_prevalence": pi_dev,
        "n_development": context["n_development"],
        "demographics": arrays["demographics"],
    }
    rf_keys = [c.identifier for c in RF_CANDIDATES]
    predictive = timed("predictive_metrics_bootstrap", lambda: predictive_block(y, p, keys=rf_keys))
    store = predictive.pop("_store")
    class_reps = predictive.pop("_class_reps")
    del class_reps
    calibration = timed("calibration", lambda: calibration_block(y, p, store))

    validation_predictive = timed(
        "validation_reference_bootstrap",
        lambda: predictive_block(context["validation_y"], context["validation_p"]),
    )
    validation_store = validation_predictive.pop("_store")
    validation_predictive.pop("_class_reps")
    comparison = _comparison_block(
        y, p, predictive, store, validation_predictive, validation_store, context, arrays
    )
    economics = timed(
        "descriptive_economics",
        lambda: descriptive_economics(inputs, context["reference_groups"]),
    )
    confirmatory = timed(
        "confirmatory_family",
        lambda: confirmatory_family(y, p[PRIMARY], pi_dev, n_boot=n_confirmatory),
    )
    fairness = fairness_comparison(economics["fairness"], context["validation_fairness"])
    return {
        "sample": {
            **composition_summary(arrays["covariates"], y, p[PRIMARY]),
            "identifier_unique": True,
            "development_prevalence": pi_dev,
        },
        "predictive_performance": predictive,
        "calibration": calibration,
        "comparison_with_earlier_samples": comparison,
        "confirmatory_family": confirmatory,
        **economics,
        "fairness_comparison": fairness,
        "stage_seconds": stages,
    }


def _comparison_block(
    y: np.ndarray,
    p: dict[str, np.ndarray],
    predictive: dict[str, object],
    store: dict[str, dict[str, np.ndarray]],
    validation_predictive: dict[str, object],
    validation_store: dict[str, dict[str, np.ndarray]],
    context: dict[str, object],
    arrays: dict[str, object],
) -> dict[str, object]:
    """Holdout against validation and development, with composition and skill."""
    stored_intervals = context["validation_stored_intervals"]
    reproduction = {}
    for name, key in MODELS.items():
        worst = 0.0
        for metric in PREDICTIVE_KEYS:
            mine = validation_predictive["models"][name]["intervals"][metric]
            ref = stored_intervals[key][metric]
            worst = max(worst, abs(mine["low"] - ref["low"]), abs(mine["high"] - ref["high"]))
        reproduction[name] = worst
    differences: dict[str, object] = {}
    for name, key in MODELS.items():
        block = {}
        for metric in PREDICTIVE_KEYS:
            h = predictive["models"][name]["intervals"][metric]["estimate"]
            v = validation_predictive["models"][name]["intervals"][metric]["estimate"]
            block[metric] = {
                "holdout": h,
                "validation": v,
                "holdout_minus_validation": _difference(
                    store[key][metric], validation_store[key][metric], h - v
                ),
            }
        differences[name] = block
    composition = {
        "development": context["development_composition"],
        "validation": context["validation_composition"],
        "holdout": composition_summary(arrays["covariates"], y, p[PRIMARY]),
    }
    smd = {
        "holdout_vs_validation": standardized_differences(
            composition["holdout"], composition["validation"]
        ),
        "holdout_vs_development": standardized_differences(
            composition["holdout"], composition["development"]
        ),
    }
    prevalence_diff = {}
    for other in ("validation", "development"):
        a = rate_estimate(composition["holdout"]["n_default"], composition["holdout"]["n"])
        b = rate_estimate(composition[other]["n_default"], composition[other]["n"])
        prevalence_diff[f"holdout_minus_{other}"] = difference_interval(a, b)
    skill = {
        "holdout": {
            name: skill_measures(y, p[key], context["development_prevalence"])
            for name, key in MODELS.items()
        },
        "validation": {
            name: skill_measures(
                context["validation_y"],
                context["validation_p"][key],
                context["development_prevalence"],
            )
            for name, key in MODELS.items()
        },
    }
    return {
        "development_reference": context["development_performance"],
        "validation_bootstrap_reproduces_phase5_intervals_max_abs_difference": reproduction,
        "holdout_vs_validation": differences,
        "composition": composition,
        "standardized_differences": smd,
        "prevalence_difference": prevalence_diff,
        "skill": skill,
        "interpretation": "Descriptive. The holdout and validation samples are disjoint random "
        "partitions of one 2005 snapshot, so a difference reflects sampling variation and "
        "composition as well as any difference in model performance. Skill measures adjust the "
        "prevalence dependence of log loss and Brier score. A same-period holdout does not "
        "establish future predictive performance.",
    }
