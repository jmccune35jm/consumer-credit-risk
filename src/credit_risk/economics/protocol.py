"""Frozen Phase 6 evaluation protocol and final holdout manifest.

This module is the protocol. ``build_protocol`` serializes the constants
below, ``freeze_protocol`` writes the serialization with its SHA-256 to
``reports/final_evaluation_protocol.json`` before any Phase 6 economic result
is computed, and every later run refuses to continue if the code no longer
reproduces the stored digest. The same file is the manifest that a later
phase must follow when it evaluates the final holdout once.

What has already been seen
    The validation outcomes were used in Phase 5 to evaluate and select a
    calibrator, and four cost scenarios (L:C of 1:1, 2:1, 5:1 and 10:1) were
    examined there for the raw random forest probabilities. Everything in
    Phase 6 that uses the validation sample is therefore exploratory and
    descriptive. None of it is independent confirmatory evidence. The only
    inferential claims that this protocol pre-specifies are the holdout
    comparisons of the holdout plan, which no outcome has informed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from credit_risk.calibration.study import (
    FROZEN_FOREST,
    FROZEN_LOGIT_C,
    OOF_SHA256,
    PARTITION_SHA256,
    REFIT_SEED,
    git_checkpoint,
)
from credit_risk.config import DEFAULT_SEED
from credit_risk.data.credit_cards import WORKBOOK_SHA256
from credit_risk.paths import project_root

__all__ = [
    "APPROVED_CHECKPOINT",
    "BENCHMARK",
    "BENCHMARK_RAW",
    "BOOTSTRAP_SEED",
    "CAPACITY_FRACTIONS",
    "DENSE_GRID",
    "FAIRNESS_RATIOS",
    "HOLDOUT_BOOTSTRAP_SEED",
    "HOLDOUT_FAMILY_COMPARATORS",
    "HOLDOUT_FAMILY_RATIOS",
    "HOLDOUT_N_BOOTSTRAP",
    "LOGIT_SENSITIVITY",
    "LOG_ODDS_SHIFTS",
    "NEAR_THRESHOLD_BANDS",
    "N_BOOTSTRAP",
    "ORIGINAL_H4",
    "PHASE5_SCENARIOS",
    "PRIMARY",
    "PROTOCOL_FILE",
    "RATIO_GRID",
    "RF_SENSITIVITY",
    "THRESHOLD_GRID",
    "VALIDATION_PREDICTIONS_SHA256",
    "build_protocol",
    "dense_ratios",
    "environment_record",
    "freeze_protocol",
    "protocol_digest",
]

APPROVED_CHECKPOINT = "a020008"
PROTOCOL_FILE = "final_evaluation_protocol.json"

# Digests of the Phase 5 artifacts that Phase 6 reuses. A rerun of the Phase 5 study rewrites
# the validation predictions at the level of floating-point rounding and changes this digest;
# Phase 6 then refuses to run rather than silently analyze a different array.
VALIDATION_PREDICTIONS_SHA256 = "c547f65cef903ef94486c8e0fbc05095c38103414c461467f45516e9d406e368"
ISOTONIC_KNOTS_SHA256 = "772200aeba2a226710938118c9575165a43223f02224a152cb4bf6f821d492cc"
CALIBRATION_RESULTS_SHA256 = "7dc78de930360715e7ed7e8734b35eaec667abd057fe4f639669eb1cd9c504b0"
CALIBRATION_PROTOCOL_FILE_SHA256 = (
    "f04e4d3666c01909352377f5a1a56a518a72cae54f45c931b78002197fa54611"
)
PHASE5_CALIBRATION_PROTOCOL_SHA256 = (
    "d79b79b10bee70f0bdfbfec2e18532bdf065c3ff5e7bb8f62f6d18139dbc2c5f"
)

# Candidates in the saved validation predictions.
PRIMARY = "random_forest/identity"
BENCHMARK = "expanded_logit/oof/isotonic"
BENCHMARK_RAW = "expanded_logit/identity"
RF_SENSITIVITY = (
    "random_forest/mixed/logistic",
    "random_forest/mixed/beta",
    "random_forest/rfoof/logistic",
    "random_forest/rfoof/beta",
)
LOGIT_SENSITIVITY = ("expanded_logit/oof/logistic", "expanded_logit/oof/beta")

# Economic scenarios. C = 1 hypothetical cost unit and L = ratio.
RATIO_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0)
PHASE5_SCENARIOS = (1.0, 2.0, 5.0, 10.0)
DENSE_GRID = {"kind": "geometric", "low": 0.5, "high": 20.0, "n": 81}
THRESHOLD_GRID = tuple(round(k / 100.0, 2) for k in range(1, 81))
CAPACITY_FRACTIONS = (0.25, 0.5, 0.75)
LOG_ODDS_SHIFTS = (-0.25, -0.10, 0.10, 0.25)
NEAR_THRESHOLD_BANDS = (0.10, 0.25)
FAIRNESS_RATIOS = PHASE5_SCENARIOS

N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = DEFAULT_SEED + 700
HOLDOUT_N_BOOTSTRAP = 2000
HOLDOUT_BOOTSTRAP_SEED = DEFAULT_SEED + 800
HOLDOUT_FAMILY_RATIOS = (2.0, 5.0, 10.0)
HOLDOUT_FAMILY_COMPARATORS = ("conventional_0.5_cutoff", "development_constant_policy")

ORIGINAL_H4 = (
    "H4. Economic decision thresholds produce different credit decisions than a conventional "
    "classification threshold. Evaluation: on the validation partition, using the selected "
    "calibrated probability, compare the accept set under p(x) <= C / (L + C) with the accept "
    "set under p(x) <= 1/2. The result is the size of the symmetric difference of those sets, "
    "at more than one stated cost ratio. The threshold chosen for the reported decision is "
    "frozen before the holdout. L and C are scenario inputs. They are not estimated "
    "parameters, and they are not a loss given default."
)


def dense_ratios() -> list[float]:
    """The predetermined dense cost-ratio grid used for continuous sensitivity figures."""
    return [float(v) for v in np.geomspace(DENSE_GRID["low"], DENSE_GRID["high"], DENSE_GRID["n"])]


def build_protocol() -> dict[str, object]:
    """The protocol as plain data. Deterministic and independent of the machine."""
    return {
        "name": "Phase 6 economic decision, policy sensitivity and fairness protocol, "
        "and final holdout manifest",
        "version": 1,
        "approved_checkpoint": APPROVED_CHECKPOINT,
        "status_of_evidence": {
            "validation_outcomes_already_examined": True,
            "phase5_scenarios_already_examined": [f"{r:g}:1" for r in PHASE5_SCENARIOS],
            "classification": (
                "Every Phase 6 analysis on the validation sample is exploratory and descriptive. "
                "Newly specified analyses are not independent confirmatory evidence. Intervals "
                "are conditional on fixed predictions and are not adjusted for multiplicity. "
                "The only pre-specified inferential comparisons are the holdout family below."
            ),
            "prospective_hypothesis_carried": "H4 as written in docs/research_protocol.md section 10",
            "original_h4_text": ORIGINAL_H4,
            "phase6_exploratory_analyses": [
                "realized and expected cost across the ten-ratio grid and the dense grid",
                "benchmark policy comparisons and relative reductions",
                "economic cost difference between the economic and the 0.5 rule (separate from H4)",
                "value of predictive information, model-implied and realized",
                "random forest versus logistic benchmark incremental value",
                "policy frontiers, threshold grid, capacity constraints",
                "calibration sensitivity, including log-odds shifts",
                "tail calibration within accepted sets",
                "demographic fairness audit",
            ],
        },
        "integrity": {
            "workbook_sha256": WORKBOOK_SHA256,
            "partition_sha256": PARTITION_SHA256,
            "development_oof_sha256": OOF_SHA256,
            "validation_predictions_sha256": VALIDATION_PREDICTIONS_SHA256,
            "isotonic_knots_sha256": ISOTONIC_KNOTS_SHA256,
            "calibration_results_sha256": CALIBRATION_RESULTS_SHA256,
            "calibration_protocol_file_sha256": CALIBRATION_PROTOCOL_FILE_SHA256,
            "phase5_calibration_protocol_sha256": PHASE5_CALIBRATION_PROTOCOL_SHA256,
            "requirement": (
                "Phase 6 reuses the saved validation predictions and refits nothing. It refuses "
                "to run if any digest above differs from the file on disk."
            ),
        },
        "models": {
            "primary": {
                "estimator": "random forest",
                "hyperparameters": dict(FROZEN_FOREST),
                "class_weighting": "none",
                "feature_design": "expanded_raw (LIMIT_BAL, BILL_AMT1-6, PAY_AMT1-6, dummy-coded "
                "PAY_0/2-6 with reference -1, no demographics), fit on development rows only "
                "(credit_risk.models.study.EXPANDED_SPEC with credit_risk.preprocessing.design."
                "FoldDesign)",
                "refit_seed": REFIT_SEED,
                "refit_seed_rule": "DEFAULT_SEED + 500, DEFAULT_SEED = 20261130",
                "calibrator": "identity (no calibration), selected under the frozen Phase 5 rule",
                "prediction_key": PRIMARY,
                "phase5_apparent_insample_log_loss": 0.3981649325876889,
            },
            "secondary_benchmark": {
                "estimator": f"L2 expanded logit, C = {FROZEN_LOGIT_C:g}",
                "feature_design": "same expanded_raw design",
                "refit_seed": REFIT_SEED,
                "calibrator": "isotonic regression fitted on the logit's development "
                "out-of-fold predictions (Phase 5 benchmark selection)",
                "prediction_key": BENCHMARK,
                "uncalibrated_key_for_sensitivity": BENCHMARK_RAW,
                "known_limitation": "isotonic regression produces few distinct probabilities; "
                "ties are documented where they affect an ordering",
            },
            "calibration_sensitivity_only": {
                "random_forest": list(RF_SENSITIVITY),
                "expanded_logit": list(LOGIT_SENSITIVITY),
                "note": "already fitted in Phase 5 on development out-of-fold predictions. The "
                "primary calibrator is not reselected.",
            },
        },
        "economics": {
            "cost_matrix": {
                "accept_non_default": 0.0,
                "accept_default": "L",
                "reject_non_default": "C",
                "reject_default": 0.0,
            },
            "normalization": "C = 1 hypothetical cost unit; L = the stated ratio L:C",
            "units": "hypothetical cost units per account. Costs are not LGD, EAD, revenue, "
            "profit or realized savings.",
            "ratio_grid": list(RATIO_GRID),
            "phase5_scenarios": list(PHASE5_SCENARIOS),
            "dense_ratio_grid": dict(DENSE_GRID),
            "threshold_formula": "t = C / (L + C)",
            "threshold_convention": "accept if p <= t. Ties at the threshold are accepted. "
            "Probabilities are used unclipped.",
            "conventional_cutoff": 0.5,
            "equal_cost_equivalence": "L = C gives t = 1/2 exactly, so the economic and "
            "conventional accept sets coincide at 1:1",
            "no_single_best_ratio": "No cost ratio is selected from the data. The true business "
            "costs are unknown.",
            "assumptions": [
                "risk-neutral decision-maker",
                "correctly specified conditional probabilities for theoretical optimality",
                "constant costs within each scenario",
                "no portfolio-level dependence or capital constraint in the unconstrained rule",
                "no empirical estimation of LGD, EAD, interest income or profitability",
                "accept and reject are hypothetical account-level policy actions on existing "
                "cardholders; no causal effect of an action on a later default is claimed",
            ],
        },
        "benchmark_policies": {
            "accept_all": "accept every account",
            "reject_all": "reject every account",
            "conventional_0.5_cutoff": "accept if p <= 0.5 using the primary probabilities",
            "development_constant_policy": "accept all if pi_dev * L <= (1 - pi_dev) * C, else "
            "reject all, with pi_dev the development prevalence from the saved development "
            "out-of-fold outcomes. Validation or holdout outcomes never choose it.",
            "logistic_benchmark": "expanded logit with its selected isotonic calibrator under "
            "the same rule p <= C / (L + C)",
            "sensitivity_only": "uncalibrated expanded logit under the same rule",
            "reductions": "absolute reduction = benchmark cost - policy cost. Relative "
            "reduction = absolute / benchmark cost, withheld when the benchmark cost is zero.",
            "expected_cost_measure": "expected cost is evaluated under the primary random forest "
            "probabilities for every policy so that policies share one reference measure. A "
            "model's own expected cost uses that model's probabilities and is labelled.",
        },
        "measures": {
            "primary": [
                "realized hypothetical cost per account",
                "expected hypothetical cost per account",
                "expected minus realized cost per account",
            ],
            "counts_and_rates": [
                "threshold",
                "accepted and rejected counts",
                "acceptance rate",
                "observed default prevalence among accepted",
                "observed default prevalence among rejected",
                "false acceptance count (accepted defaults)",
                "false rejection count (rejected non-defaults)",
            ],
            "undefined_handling": "a rate with an empty denominator is None and carries the reason. "
            "It is not reported as zero.",
            "scale": "per account; per-1000-account figures are reported for readability",
        },
        "h4": {
            "set_comparison": "symmetric difference of {p <= 0.5} and {p <= C/(L+C)}",
            "reported_per_ratio": [
                "number and share of accounts whose decision changes",
                "direction of the changes (conventional accept to economic reject, and the reverse)",
                "difference in realized cost (economic - conventional)",
                "difference in expected cost (economic - conventional)",
                "paired bootstrap intervals for the two differences",
            ],
            "equal_cost_check": "mathematical (t = 1/2 at L = C) and empirical (zero changed "
            "decisions and zero cost difference at 1:1)",
            "note": "H4 concerns policy disagreement. The sign of the expected-cost difference "
            "is nonpositive by construction of the Bayes rule under the model's own "
            "probabilities. The realized-cost difference is a separate empirical question.",
        },
        "value_of_information": {
            "r0": "min(pi L, (1 - pi) C)",
            "r1": "mean(min(p L, (1 - p) C))",
            "v": "R0 - R1",
            "model_implied": "pi is the mean of the model's own probabilities, a coherent "
            "distribution, so V >= 0 by Jensen's inequality",
            "realized": "realized cost of the development constant policy minus realized cost "
            "of the model policy. It is not forced to be nonnegative.",
            "perfect_information_share": "V / R0 (perfect information gives zero cost)",
            "model_comparison": "random forest vs isotonic-calibrated logit, per ratio, realized "
            "and model-implied, with paired bootstrap intervals; reported as cost units per "
            "1000 accounts, as a share of the model value, and as a share of R0. No "
            "materiality threshold is imposed.",
        },
        "frontier": {
            "threshold_grid": {"start": 0.01, "stop": 0.80, "step": 0.01, "n": len(THRESHOLD_GRID)},
            "curves": [
                "acceptance rate vs observed default prevalence among accepted",
                "acceptance rate vs expected (mean predicted) default prevalence among accepted",
                "acceptance rate vs realized cost, at each ratio of the ten-ratio grid",
                "acceptance rate vs expected cost, at each ratio of the ten-ratio grid",
                "cost ratio vs analytic optimal threshold",
            ],
            "exploratory_label": "A threshold or acceptance rate that minimizes realized cost on "
            "the validation sample is exploratory, in-sample, and optimistic. It never sets a "
            "holdout threshold.",
            "capacity": {
                "fractions": list(CAPACITY_FRACTIONS),
                "primary_form": "maximum capacity: accept the min(K, m) smallest probabilities, "
                "K = floor(fraction * n), m = number with p <= C/(L+C). No account with "
                "positive incremental expected cost is added.",
                "contrast_form": "mandatory quota: exactly K accepted, reported separately and "
                "labelled",
                "ordering": "stable ascending sort of the probability. Ties are broken by "
                "ascending row position in the evaluated sample (carries no outcome information)",
                "tie_reporting": "size of any tied group split by the boundary, and the cost that "
                "a uniformly random choice within it would give",
                "holdout_rule": "capacity is applied by rank within the evaluated sample using "
                "probabilities only. No validation-derived probability cutoff is carried over.",
            },
        },
        "calibration_sensitivity": {
            "alternatives": "the already fitted logistic and beta recalibrations of Phase 5",
            "log_odds_shifts": list(LOG_ODDS_SHIFTS),
            "log_odds_shift_equivalence": "a log-odds shift d is exactly a cost ratio scaled by "
            "exp(d) at fixed probabilities",
            "near_threshold_bands_log_odds": list(NEAR_THRESHOLD_BANDS),
            "reported": [
                "acceptance rate",
                "decisions changed relative to the raw probabilities, with direction",
                "share of accounts within each log-odds band of the threshold",
                "implied raw-score cutoff of each strictly increasing recalibration",
                "realized and expected cost, and the paired difference to raw",
            ],
            "tail_calibration": "within the primary accepted set at each ratio of the ten-ratio "
            "grid: count, mean predicted, observed default rate, Wilson interval, expected "
            "defaults and its Poisson-binomial z",
            "caution": "A satisfactory global calibration is not evidence of accurate "
            "calibration in every risk region.",
        },
        "fairness": {
            "attributes": ["SEX", "AGE", "EDUCATION", "MARRIAGE"],
            "role": "audit attributes only; not model inputs, not policy inputs; no "
            "group-specific thresholds",
            "age_bands": ["21-29", "30-39", "40-49", "50+"],
            "age_bands_note": "bands are fixed here, before any group result. Ages below 21 would "
            "receive their own label and would not be dropped.",
            "categorical_handling": "documented legend levels keep their labels. Undocumented "
            "codes (EDUCATION 0, 5, 6; MARRIAGE 0) keep their own raw-code row labelled as "
            "unknown and are also pooled into one labelled undocumented row. They are never "
            "merged into 'others' and their meanings are not guessed.",
            "reference_group": "the largest documented group of each attribute by validation "
            "account count (an outcome-free rule)",
            "scenarios": [f"{r:g}:1" for r in FAIRNESS_RATIOS],
            "policy_audited": "primary random forest, economic rule p <= C/(L+C)",
            "definitions": {
                "prevalence": "defaults / accounts in the group",
                "acceptance_rate": "accepted / accounts in the group",
                "false_acceptance_rate": "accepted defaults / defaults in the group",
                "false_rejection_rate": "rejected non-defaults / non-defaults in the group",
                "default_rate_among_accepted": "accepted defaults / accepted accounts in the group",
                "calibration_discrepancy": "mean(p - y) over the group (mean predicted minus "
                "observed prevalence)",
                "roc_auc": "within-group ROC AUC with DeLong interval, if each class has >= 30 "
                "accounts",
            },
            "reliability_rules": {
                "suppress_group_below": 50,
                "flag_group_below": 200,
                "suppress_rate_below_denominator": 30,
                "flag_low_precision_below_denominator": 100,
            },
            "intervals": "Wilson 95% for proportions; normal approximation for the mean residual; "
            "DeLong for AUC; Newcombe for differences against the reference group. Unadjusted "
            "for multiplicity.",
            "proxy_diagnostics": "association of the score with each attribute (AUC of the score "
            "for female, Spearman with age, eta squared across documented levels)",
            "interpretation_limits": "descriptive, historical Taiwanese accounts; no inference of "
            "intent; no claim of compliance with any lending regulation; the audit does not "
            "choose among competing fairness criteria",
        },
        "bootstrap": {
            "unit": "validation account (row)",
            "replicates": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "seed_rule": "DEFAULT_SEED + 700",
            "draw": "simple random sample of n accounts with replacement, one draw shared by "
            "every policy so that differences are paired",
            "interval": "percentile, 95%",
            "conditional_on": "fixed predictions, fixed calibrators and fixed thresholds",
            "not_captured": [
                "uncertainty in the development fit and the refit",
                "person-level dependence (identifiers are not verified person keys)",
                "hyperparameter and calibrator selection (post-selection)",
            ],
            "relative_reduction": "ratio of replicate means; replicates with a zero benchmark "
            "are excluded and the number excluded is reported",
            "multiplicity": "scenario grids, fairness comparisons and frontier curves are "
            "descriptive. No multiplicity-adjusted inference is claimed on the validation sample.",
        },
        "holdout_plan": {
            "status": "not executed in Phase 6. No holdout probability or outcome is computed "
            "or read.",
            "procedure": [
                "verify checkpoint, workbook, partition and out-of-fold digests and this "
                "manifest's digest",
                "refit the frozen random forest and expanded logit on the development rows with "
                "the seed above and check the Phase 5 apparent log loss to 1e-9",
                "rescore the validation rows and check agreement with the saved validation "
                "predictions to 1e-9 before touching the holdout",
                "refit the isotonic benchmark calibrator on the development out-of-fold "
                "predictions and check the saved knots to 1e-9",
                "score the holdout once with the primary random forest (identity calibration) "
                "and the benchmark",
                "evaluate once, with no revision of any model, threshold, calibrator, group "
                "definition or reporting criterion",
            ],
            "thresholds": "analytic, t = C / (L + C), from the ratio grid above",
            "scenario_grid": list(RATIO_GRID),
            "metrics": [
                "log loss, Brier score, ROC AUC, average precision",
                "calibration intercept (fixed-offset and joint), slope, ECE (10 equal-frequency "
                "bins), mean predicted, prevalence, observed-to-expected",
                "all measures of the 'measures' block at every ratio",
                "benchmark policy comparisons, H4 disagreement, value of information, "
                "calibration sensitivity, capacity policies by rank, and the fairness audit "
                "with the definitions above",
            ],
            "confirmatory_family": {
                "comparisons": "realized cost per account of the primary economic policy minus the "
                "comparator, for each comparator and ratio below",
                "comparators": list(HOLDOUT_FAMILY_COMPARATORS),
                "ratios": [f"{r:g}:1" for r in HOLDOUT_FAMILY_RATIOS],
                "family_size": len(HOLDOUT_FAMILY_COMPARATORS) * len(HOLDOUT_FAMILY_RATIOS),
                "adjustment": "Bonferroni on percentile bootstrap intervals, level 1 - 0.05 / 6",
                "bootstrap": {
                    "replicates": HOLDOUT_N_BOOTSTRAP,
                    "seed": HOLDOUT_BOOTSTRAP_SEED,
                    "seed_rule": "DEFAULT_SEED + 800",
                },
                "support_criterion": "a comparison is supported if its adjusted interval lies "
                "entirely below zero, and contradicted if it lies entirely above zero. All "
                "other results on the holdout are descriptive.",
                "scope": "conditional on fixed predictions, 2005 Taiwanese cardholders, "
                "hypothetical costs; no claim about a future population or causal effect",
            },
            "prohibited": [
                "choosing a single best cost ratio from any sample",
                "demographic-specific thresholds",
                "using holdout outcomes to revise any frozen element",
                "evaluating the holdout more than once",
            ],
            "integrity_requirements": {
                "model_not_persisted": True,
                "reproduction_tolerance": 1e-9,
                "validation_agreement_required_before_holdout_scoring": True,
            },
        },
        "seeds": {
            "default_seed": DEFAULT_SEED,
            "refit_seed": REFIT_SEED,
            "phase5_bootstrap_seed": DEFAULT_SEED + 600,
            "phase6_validation_bootstrap_seed": BOOTSTRAP_SEED,
            "holdout_bootstrap_seed": HOLDOUT_BOOTSTRAP_SEED,
            "estimator_workers": "credit_risk.resources.worker_limit, default 2, "
            "CREDIT_RISK_MAX_WORKERS overrides",
            "threads": "OpenMP and BLAS pools bounded by credit_risk.resources.bounded_threads",
        },
    }


def protocol_digest(protocol: dict[str, object]) -> str:
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def environment_record() -> dict[str, object]:
    """Software environment of the run. Recorded beside, not inside, the digested protocol."""
    root = project_root()
    lock = root / "requirements.lock"
    packages = {}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "statsmodels",
        "matplotlib",
        "xlrd",
        "threadpoolctl",
    ):
        packages[name] = importlib.metadata.version(name)
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "requirements_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest()
        if lock.is_file()
        else None,
    }


def freeze_protocol(path: Path | None = None) -> dict[str, object]:
    """Write the protocol and its digest, or verify the stored digest against the code."""
    target = path or (project_root() / "reports" / PROTOCOL_FILE)
    protocol = build_protocol()
    digest = protocol_digest(protocol)
    if target.exists():
        stored = json.loads(target.read_text(encoding="utf-8"))
        if stored.get("sha256") != digest:
            raise RuntimeError(
                "the frozen Phase 6 protocol no longer matches the code constants; do not "
                "modify the protocol in response to validation results"
            )
        return stored
    record = {
        "frozen_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": digest,
        "economic_results_computed_before_freeze": False,
        "git": git_checkpoint(APPROVED_CHECKPOINT),
        "environment_at_freeze": environment_record(),
        "protocol": protocol,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record
