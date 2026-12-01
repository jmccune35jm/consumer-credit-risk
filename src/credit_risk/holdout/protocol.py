"""Pre-evaluation records for the final holdout evaluation.

Two records are written, digested and committed before any holdout outcome is read.

``bootstrap_precision_amendment.json``
    A narrowly scoped amendment of the frozen Phase 6 manifest
    (``reports/final_evaluation_protocol.json``). It raises the number of bootstrap
    replicates of the six-comparison confirmatory family from 2,000 to 20,000 so that the
    extreme quantiles that a Bonferroni adjustment needs are estimated more precisely.
    Nothing else changes. The original manifest is never rewritten, and its protocol digest
    and file digest are pinned here.

``final_evaluation_configuration.json``
    The settings the manifest left open for the descriptive holdout analyses (bootstrap
    replicates and seeds, comparison conventions, the reference-group rule, outputs). They
    are fixed here, from code constants, so that no reporting choice is made after outcomes
    are seen.

Both records follow the pattern of the Phase 5 and Phase 6 protocols: the body is serialized
from constants in this module, its SHA-256 is stored beside it, and a later run recomputes
the digest from the code and stops if it differs from the stored one.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from credit_risk.calibration.study import (
    FROZEN_FOREST,
    FROZEN_LOGIT_C,
    REFIT_SEED,
    SELECTION_TOLERANCE,
)
from credit_risk.config import DEFAULT_SEED
from credit_risk.economics.protocol import (
    HOLDOUT_FAMILY_COMPARATORS,
    HOLDOUT_FAMILY_RATIOS,
    HOLDOUT_N_BOOTSTRAP,
    PROTOCOL_FILE,
    RATIO_GRID,
)
from credit_risk.paths import project_root

__all__ = [
    "ADJUSTED_LEVEL",
    "AMENDMENT_FILE",
    "BOOTSTRAP_BATCH",
    "CONFIGURATION_FILE",
    "CONFIRMATORY_REPLICATES",
    "CONFIRMATORY_SEED",
    "DESCRIPTIVE_POLICY_REPLICATES",
    "DESCRIPTIVE_POLICY_SEED",
    "DESCRIPTIVE_PREDICTIVE_REPLICATES",
    "DESCRIPTIVE_PREDICTIVE_SEED",
    "FAMILY_ALPHA",
    "FAMILY_SIZE",
    "ORIGINAL_MANIFEST_FILE_SHA256",
    "ORIGINAL_PROTOCOL_DIGEST",
    "RECEIPT_FILE",
    "build_amendment",
    "build_configuration",
    "digest",
    "freeze_amendment",
    "freeze_configuration",
    "git_state",
    "verify_environment",
    "verify_original_manifest",
]

AMENDMENT_FILE = "bootstrap_precision_amendment.json"
CONFIGURATION_FILE = "final_evaluation_configuration.json"
RECEIPT_FILE = "final_evaluation_receipt.json"

# The frozen Phase 6 manifest, as approved. Both digests are pinned so that either a changed
# protocol body or a changed file layout is detected.
ORIGINAL_PROTOCOL_DIGEST = "ed4d50d91ea378e773675672aec461ff0f79af01c93590a041c1fc09b3926c2b"
ORIGINAL_MANIFEST_FILE_SHA256 = "b9b280502daa744e92a220fd7a024bc0637941000c7561716e0bfc072eae66b0"

# Confirmatory family. The seed convention is the frozen one: DEFAULT_SEED + 800.
CONFIRMATORY_REPLICATES = 20_000
BOOTSTRAP_BATCH = 1_000
CONFIRMATORY_SEED = DEFAULT_SEED + 800
FAMILY_ALPHA = 0.05
FAMILY_SIZE = len(HOLDOUT_FAMILY_COMPARATORS) * len(HOLDOUT_FAMILY_RATIOS)
ADJUSTED_LEVEL = 1.0 - FAMILY_ALPHA / FAMILY_SIZE

# Descriptive analyses repeat the validation conventions. The predictive-metric bootstrap uses
# the Phase 5 convention and the policy bootstrap uses the Phase 6 convention.
DESCRIPTIVE_PREDICTIVE_REPLICATES = 1_000
DESCRIPTIVE_PREDICTIVE_SEED = DEFAULT_SEED + 600
DESCRIPTIVE_POLICY_REPLICATES = 1_000
DESCRIPTIVE_POLICY_SEED = DEFAULT_SEED + 700


def _rank(n_replicates: int, tail: float) -> tuple[int, int]:
    """The one-based order statistics that a linearly interpolated tail quantile lies between."""
    position = (n_replicates - 1) * tail
    return int(position) + 1, int(position) + 2


def digest(body: dict[str, object]) -> str:
    """SHA-256 of the canonical serialization of ``body``."""
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- the amendment


def build_amendment() -> dict[str, object]:
    """The amendment as plain data. Deterministic and independent of the machine."""
    tail = FAMILY_ALPHA / FAMILY_SIZE / 2.0
    return {
        "name": "Final confirmatory bootstrap precision amendment",
        "version": 1,
        "amends": {
            "document": f"reports/{PROTOCOL_FILE}",
            "protocol_digest": ORIGINAL_PROTOCOL_DIGEST,
            "manifest_file_sha256": ORIGINAL_MANIFEST_FILE_SHA256,
            "element": "protocol.holdout_plan.confirmatory_family.bootstrap.replicates",
            "original_value": HOLDOUT_N_BOOTSTRAP,
            "amended_value": CONFIRMATORY_REPLICATES,
        },
        "reason": (
            "The six-comparison Bonferroni adjustment moves each tail of a percentile interval "
            f"from 2.5% to {100.0 * tail:.4f}%. That quantile lies between the "
            f"{_rank(HOLDOUT_N_BOOTSTRAP, tail)[0]}th and {_rank(HOLDOUT_N_BOOTSTRAP, tail)[1]}th "
            f"smallest of {HOLDOUT_N_BOOTSTRAP:,} replicates, an order statistic so deep in the tail "
            "that its numerical (Monte Carlo) error is appreciable. With "
            f"{CONFIRMATORY_REPLICATES:,} replicates it lies between the "
            f"{_rank(CONFIRMATORY_REPLICATES, tail)[0]}th and "
            f"{_rank(CONFIRMATORY_REPLICATES, tail)[1]}th. The amendment changes the numerical "
            "precision of the estimate and does not change the question, the estimand or the "
            "evidence standard."
        ),
        "preserved_unchanged": {
            "family_size": FAMILY_SIZE,
            "comparisons": "realized cost per account of the primary economic policy minus the "
            "comparator, for each comparator and ratio below",
            "comparators": list(HOLDOUT_FAMILY_COMPARATORS),
            "ratios": [f"{r:g}:1" for r in HOLDOUT_FAMILY_RATIOS],
            "family_wise_confidence_level": 1.0 - FAMILY_ALPHA,
            "adjustment": "Bonferroni on percentile bootstrap intervals, level 1 - 0.05 / 6",
            "individual_two_sided_level": ADJUSTED_LEVEL,
            "resampling_unit": "holdout account (row)",
            "pairing": "one bootstrap draw per replicate, shared by every comparison, so that "
            "differences are paired",
            "interval": "percentile",
            "seed": CONFIRMATORY_SEED,
            "seed_rule": "DEFAULT_SEED + 800",
            "support_criterion": "a comparison is supported if its adjusted interval lies "
            "entirely below zero, and contradicted if it lies entirely above zero",
            "scope": "conditional on fixed predictions, 2005 Taiwanese cardholders, "
            "hypothetical costs; no claim about a future population or causal effect",
        },
        "numerical_specification": {
            "quantile_levels": [tail, 1.0 - tail],
            "quantile_method": "linear interpolation between order statistics (numpy default)",
            "batching": {
                "batch_size": BOOTSTRAP_BATCH,
                "stream": "one numpy.random.default_rng(seed) stream. Replicate b draws "
                "integers(0, n, size=n) in sequence, so the replicates do not depend on the batch "
                "size and the first 2,000 replicates are those of the original specification.",
                "memory": "a batch holds a 1,000 x n count matrix (about 48 MB for n = 6,000). "
                "No 20,000 x n matrix is formed.",
            },
            "monte_carlo_check": "the interval from the first 2,000 replicates is also reported, "
            "descriptively, beside the amended one. It is not a second family and it does not "
            "select anything.",
        },
        "constraints": {
            "family_or_comparisons_selected_from_results": False,
            "recorded_before_any_holdout_prediction_or_outcome": True,
            "original_manifest_modified": False,
            "applies_to": "the confirmatory family only. Descriptive bootstraps keep 1,000 "
            "replicates, and validation analyses are unchanged.",
        },
    }


def build_configuration() -> dict[str, object]:
    """Settings the manifest left open for the descriptive holdout analyses."""
    return {
        "name": "Final holdout evaluation configuration",
        "version": 1,
        "references": {
            "manifest_protocol_digest": ORIGINAL_PROTOCOL_DIGEST,
            "manifest_file_sha256": ORIGINAL_MANIFEST_FILE_SHA256,
            "bootstrap_amendment_digest": digest(build_amendment()),
        },
        "models": {
            "primary": {
                "estimator": "random forest",
                "hyperparameters": dict(FROZEN_FOREST),
                "class_weighting": "none",
                "calibrator": "identity",
                "prediction_key": "random_forest/identity",
            },
            "secondary_benchmark": {
                "estimator": f"L2 expanded logit, C = {FROZEN_LOGIT_C:g}",
                "calibrator": "isotonic regression fitted on the logit's development "
                "out-of-fold predictions",
                "prediction_key": "expanded_logit/oof/isotonic",
                "uncalibrated_key_for_sensitivity": "expanded_logit/identity",
            },
            "refit_seed": REFIT_SEED,
            "reproduction_tolerance": 1e-9,
            "no_model_selection": "no feature, model, hyperparameter or calibrator is selected "
            "or revised",
        },
        "procedure": [
            "verify the working tree is clean, the checkpoint, the workbook, partition, "
            "out-of-fold, validation-prediction, knot and Phase 5 digests, the manifest "
            "protocol digest and file digest, the amendment, this configuration and the "
            "software environment",
            "refit the frozen estimators on the development rows only",
            "check the development apparent log loss, the saved validation predictions and the "
            "saved isotonic knots to the tolerance above",
            "load the holdout features with the outcome column removed and score them with the "
            "frozen models and calibrators",
            "write the holdout predictions, compute their SHA-256 and record the prediction "
            "freeze in the receipt",
            "only then reveal the outcomes, against the recorded digest, and evaluate once",
        ],
        "predictive_performance": {
            "models": [
                "primary",
                "secondary_benchmark",
                "uncalibrated expanded logit (sensitivity)",
            ],
            "metrics": [
                "logarithmic loss",
                "Brier score",
                "ROC AUC",
                "average precision (step-wise, scikit-learn definition)",
                "accuracy, sensitivity, specificity, precision, F1 and the confusion matrix at "
                "the conventional 0.5 cutoff (descriptive, threshold dependent)",
            ],
            "bootstrap": {
                "unit": "holdout account",
                "replicates": DESCRIPTIVE_PREDICTIVE_REPLICATES,
                "seed": DESCRIPTIVE_PREDICTIVE_SEED,
                "seed_rule": "DEFAULT_SEED + 600 (the Phase 5 convention)",
                "interval": "percentile 95%",
                "paired": "one draw per replicate shared by every model",
            },
            "comparison_with_development_and_validation": {
                "development": "saved development out-of-fold predictions (random forest family "
                "and expanded logit). The nested procedure that was carried forward is reported "
                "as the Phase 4 benchmark. No interval is recomputed for the development sample.",
                "validation": "validation predictions are re-scored with the same bootstrap and "
                "seed as the holdout, and the holdout-minus-validation difference is the "
                "difference of two independent bootstrap distributions (percentile 95%).",
                "composition": "outcome prevalence, mean predicted probability and a fixed list "
                "of non-outcome covariates (credit limit, September repayment status, age, sex) "
                "by sample, standardized differences, and prevalence-adjusted skill measures "
                "(log-loss and Brier skill against the constant-prevalence predictor)",
                "interpretation": "descriptive. A same-period holdout does not establish future "
                "predictive performance.",
            },
        },
        "calibration": {
            "measures": [
                "mean predicted probability",
                "observed prevalence",
                "observed-to-expected ratio",
                "fixed-offset calibration intercept",
                "joint calibration intercept and slope",
                "expected calibration error, 10 equal-frequency bins (frozen convention)",
                "reliability table with Wilson intervals",
            ],
            "ece_noise_floor": "simulated ECE of exactly calibrated predictions (Phase 5 "
            "convention, 500 draws, seed DEFAULT_SEED + 601), descriptive",
            "identity_retention_diagnostic": {
                "what": "the already fitted Phase 5 recalibrators of the random forest are "
                "applied to the holdout scores and compared with the identity on log loss, "
                "Brier score and ECE, with paired intervals. The Phase 5 selection rule and its "
                "tolerance are applied descriptively, to report whether it would still retain "
                "the identity.",
                "tolerance_nats": SELECTION_TOLERANCE,
                "no_refit": "no calibrator is fit or refit on holdout observations and the "
                "selected calibrator is not changed whatever the result",
            },
        },
        "economics": {
            "ratio_grid": list(RATIO_GRID),
            "analytic_thresholds": "t = C / (L + C)",
            "descriptive_bootstrap": {
                "unit": "holdout account",
                "replicates": DESCRIPTIVE_POLICY_REPLICATES,
                "seed": DESCRIPTIVE_POLICY_SEED,
                "seed_rule": "DEFAULT_SEED + 700 (the Phase 6 convention)",
                "interval": "percentile 95%",
            },
            "analyses": "every analysis of the Phase 6 study, unchanged: scenarios and benchmark "
            "comparisons, H4, value of predictive information, the dense grid, frontier "
            "curves, capacity policies by rank, calibration sensitivity, accepted-set "
            "calibration, isotonic ties and the fairness audit",
            "development_prevalence": "from the saved development out-of-fold outcomes "
            "(chooses the constant policy). Holdout outcomes never choose a policy.",
            "no_best_ratio": "no cost ratio and no threshold is selected from holdout outcomes",
        },
        "confirmatory_family": {
            "defined_in": f"reports/{PROTOCOL_FILE}",
            "amended_by": f"reports/{AMENDMENT_FILE}",
            "replicates": CONFIRMATORY_REPLICATES,
            "seed": CONFIRMATORY_SEED,
            "level": ADJUSTED_LEVEL,
            "reported_together": "all six comparisons, in one table and one figure, whatever the "
            "outcome",
        },
        "fairness": {
            "definitions": "unchanged from the frozen manifest (groups, age bands, undocumented "
            "codes, suppression and flag rules, interval methods)",
            "reference_group": "the largest documented group of each attribute by validation "
            "account count, taken from the stored Phase 6 audit. It is not recomputed from "
            "holdout counts or outcomes.",
            "scenarios": ["1:1", "2:1", "5:1", "10:1"],
            "comparison_with_validation": "descriptive, side by side, with no test of the "
            "difference between samples",
        },
        "outputs": {
            "tracked": [
                "reports/final_evaluation.json",
                "reports/final_evaluation.md",
                "reports/research_summary.md",
                "reports/model_card.md",
                "reports/holdout_fairness_assessment.md",
                f"reports/{RECEIPT_FILE}",
                "notebooks/05_final_holdout_evaluation.ipynb",
                "six figures under reports/figures/holdout_*.png",
            ],
            "gitignored": [
                "artifacts/holdout_predictions.npz",
                "artifacts/holdout_evaluation_arrays.npz",
            ],
            "aggregates_only": "the tracked outputs contain aggregates. No account-level "
            "prediction, identifier, demographic record or outcome array is tracked.",
        },
        "evaluation_once": {
            "rule": "the command that scores the holdout refuses to run if the holdout "
            "prediction artifact or the receipt already exists",
            "regeneration": "reports, figures and the notebook are regenerated from the frozen "
            "artifacts with --render-only, and the JSON is recomputed from the frozen "
            "artifacts with --verify-from-artifacts. Neither re-scores the holdout, refits a "
            "model or changes a method.",
        },
        "resources": {
            "workers": "credit_risk.resources.worker_limit (default 2, CREDIT_RISK_MAX_WORKERS "
            "overrides)",
            "threads": "credit_risk.resources.bounded_threads",
            "bootstrap_memory": "batches of 1,000 replicates",
        },
    }


# --------------------------------------------------------------------------- freezing


def git_state() -> dict[str, object]:
    """HEAD, whether the tree is clean, and the porcelain status (tracked and untracked)."""
    root = project_root()

    def run(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
        return done.stdout.strip()

    status = run("status", "--porcelain")
    return {
        "head": run("rev-parse", "HEAD") or None,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
        "working_tree_clean": status == "",
        "status_porcelain": status.splitlines(),
    }


def _freeze(name: str, builder: object, key: str, *, path: Path | None = None) -> dict[str, object]:
    target = path or (project_root() / "reports" / name)
    body = builder()  # type: ignore[operator]
    current = digest(body)
    if target.exists():
        stored = json.loads(target.read_text(encoding="utf-8"))
        if stored.get("sha256") != current:
            raise RuntimeError(
                f"{name} no longer matches the code constants; do not modify a pre-evaluation "
                "record in response to results"
            )
        return stored
    record = {
        "recorded_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": current,
        "holdout_outcomes_accessed_before_recording": False,
        "holdout_predictions_computed_before_recording": False,
        "git": git_state(),
        key: body,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def freeze_amendment(path: Path | None = None) -> dict[str, object]:
    """Write the bootstrap amendment, or verify the stored one against the code."""
    return _freeze(AMENDMENT_FILE, build_amendment, "amendment", path=path)


def freeze_configuration(path: Path | None = None) -> dict[str, object]:
    """Write the evaluation configuration, or verify the stored one against the code."""
    return _freeze(CONFIGURATION_FILE, build_configuration, "configuration", path=path)


def verify_original_manifest(path: Path | None = None) -> dict[str, object]:
    """The frozen Phase 6 manifest must be byte-identical and carry its approved digest."""
    target = path or (project_root() / "reports" / PROTOCOL_FILE)
    file_digest = _sha256_file(target)
    stored = json.loads(target.read_text(encoding="utf-8"))
    recomputed = digest(stored["protocol"])
    if file_digest != ORIGINAL_MANIFEST_FILE_SHA256:
        raise RuntimeError("the frozen manifest file differs from the approved file digest")
    if stored.get("sha256") != ORIGINAL_PROTOCOL_DIGEST or recomputed != ORIGINAL_PROTOCOL_DIGEST:
        raise RuntimeError("the frozen manifest protocol digest differs from the approved digest")
    plan = stored["protocol"]["holdout_plan"]["confirmatory_family"]
    if (
        plan["bootstrap"]["replicates"] != HOLDOUT_N_BOOTSTRAP
        or plan["bootstrap"]["seed"] != CONFIRMATORY_SEED
        or plan["family_size"] != FAMILY_SIZE
        or plan["comparators"] != list(HOLDOUT_FAMILY_COMPARATORS)
        or plan["ratios"] != [f"{r:g}:1" for r in HOLDOUT_FAMILY_RATIOS]
    ):
        raise RuntimeError("the confirmatory family in the manifest is not the approved one")
    return {
        "manifest_file_sha256": file_digest,
        "protocol_digest_stored": stored["sha256"],
        "protocol_digest_recomputed": recomputed,
        "frozen_at_utc": stored["frozen_at_utc"],
        "confirmatory_family_matches": True,
    }


def verify_environment(path: Path | None = None) -> dict[str, object]:
    """The software environment must match the one recorded in the frozen manifest."""
    target = path or (project_root() / "reports" / PROTOCOL_FILE)
    recorded = json.loads(target.read_text(encoding="utf-8"))["environment_at_freeze"]
    lock = project_root() / "requirements.lock"
    packages = {name: importlib.metadata.version(name) for name in recorded["packages"]}
    current = {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "packages": packages,
        "requirements_lock_sha256": _sha256_file(lock) if lock.is_file() else None,
    }
    mismatches = {
        key: {"recorded": recorded[key], "current": current[key]}
        for key in current
        if recorded.get(key) != current[key]
    }
    if mismatches:
        raise RuntimeError(f"the software environment differs from the frozen record: {mismatches}")
    return {**current, "platform": platform.platform(), "matches_frozen_record": True}
