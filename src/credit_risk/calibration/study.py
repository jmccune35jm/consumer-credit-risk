"""Calibration study: frozen protocol, development fits, validation evaluation.

Data authorization
    Development outcomes fit the candidate calibrators, through the saved
    out-of-fold predictions. Validation outcomes are read only to evaluate
    calibrators that are already fit, and to select among them under a rule
    written before those outcomes were loaded. The holdout is dropped at load
    time and no holdout outcome enters any function here.

The protocol constants below are the frozen protocol. ``build_protocol``
serializes them, ``freeze_protocol`` writes the serialization and its digest
before the validation rows are read, and every later run refuses to proceed if
the code constants no longer reproduce the stored digest.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from credit_risk.calibration.calibrators import (
    IDENTITY_CLIP,
    INPUT_CLIP,
    ISOTONIC_OUTPUT_CLIP,
    OUTPUT_CLIP,
    PARAMETER_BOUND,
    fit_calibrator,
)
from credit_risk.calibration.decisions import (
    COST_SCENARIOS,
    accept_threshold,
    decision_costs,
    scenario_label,
    scenario_summary,
)
from credit_risk.calibration.diagnostics import (
    calibration_intercept,
    calibration_line,
    calibration_summary,
    expected_calibration_error,
    reliability_table,
    tie_summary,
)
from credit_risk.config import DEFAULT_SEED
from credit_risk.data.credit_cards import (
    ID_COLUMN,
    PARTITION_ARTIFACT,
    TARGET_COLUMN,
    WORKBOOK_SHA256,
    acquire_raw_files,
    read_credit_card_table,
    sha256_file,
)
from credit_risk.evaluation.metrics import (
    AVERAGE_PRECISION_DEFINITION,
    PROBABILITY_CLIP,
    average_precision,
    brier_score,
    logarithmic_loss,
    roc_auc,
)
from credit_risk.exceptions import LeakageError
from credit_risk.models.estimators import fit_forest, fit_logistic, positive_probability
from credit_risk.models.study import EXPANDED_SPEC
from credit_risk.paths import artifacts_dir, project_root
from credit_risk.preprocessing.design import FoldDesign
from credit_risk.splits import IndexSplit

__all__ = [
    "APPROVED_CHECKPOINT",
    "CANDIDATES",
    "COMPLEXITY_RANK",
    "FROZEN_FOREST",
    "FROZEN_LOGIT_C",
    "OOF_SHA256",
    "PARTITION_SHA256",
    "SELECTION_TOLERANCE",
    "Candidate",
    "bootstrap_replicates",
    "build_protocol",
    "candidate_metrics",
    "crossfit_development",
    "ece_if_calibrated",
    "fit_candidate_calibrators",
    "fit_frozen_models",
    "freeze_protocol",
    "git_checkpoint",
    "interval",
    "load_authorized_frames",
    "load_development_predictions",
    "protocol_digest",
    "restrict_to_authorized",
    "score_frozen_models",
    "select_candidate",
    "verify_artifacts",
]

APPROVED_CHECKPOINT = "c2d4d7e"
OOF_ARTIFACT = "development_oof_predictions.npz"
OOF_SHA256 = "f56b8d99c714dbf637effac6727a36f580151c7c077be220fef4215fc638b106"
PARTITION_SHA256 = "9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8"
PROTOCOL_FILE = "calibration_protocol.json"

# Frozen estimator configurations, exactly as selected in Phase 4.
FROZEN_FOREST = {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 50, "max_features": 0.5}
FROZEN_LOGIT_C = 0.1
REFIT_SEED = DEFAULT_SEED + 500

# Selection rule, fixed before validation outcomes were read.
SELECTION_TOLERANCE = 0.0005  # nats of validation log loss; about 0.12% of 0.43
COMPLEXITY_RANK = {"identity": 0, "logistic": 1, "beta": 2, "isotonic": 3}
SOURCE_PREFERENCE = {"mixed_nested": 0, "rf_specific": 1, "logit_oof": 0}

N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = DEFAULT_SEED + 600
INTERVAL_LEVEL = 0.95
ECE_BINNING = {
    "primary": (10, "quantile"),
    "sensitivity": [(5, "quantile"), (20, "quantile"), (10, "width")],
}
RELIABILITY_BINS = 10


@dataclass(frozen=True)
class Candidate:
    """One model, calibration source, and calibration method."""

    identifier: str
    model: str
    source: str
    oof_key: str
    method: str


def _build_candidates() -> tuple[Candidate, ...]:
    candidates = [Candidate("random_forest/identity", "random_forest", "none", "", "identity")]
    for source, key, tag in (
        ("mixed_nested", "nested_nonlinear", "mixed"),
        ("rf_specific", "random_forest", "rfoof"),
    ):
        for method in ("logistic", "beta", "isotonic"):
            candidates.append(
                Candidate(f"random_forest/{tag}/{method}", "random_forest", source, key, method)
            )
    candidates.append(
        Candidate("expanded_logit/identity", "expanded_logit", "none", "", "identity")
    )
    for method in ("logistic", "beta", "isotonic"):
        candidates.append(
            Candidate(
                f"expanded_logit/oof/{method}",
                "expanded_logit",
                "logit_oof",
                "expanded_logit",
                method,
            )
        )
    return tuple(candidates)


CANDIDATES = _build_candidates()
IDENTITY_OF = {
    "random_forest": "random_forest/identity",
    "expanded_logit": "expanded_logit/identity",
}


def _scenario_records() -> list[dict[str, object]]:
    return [
        {
            "label": scenario_label(loss, cost),
            "loss_if_default": loss,
            "cost_if_rejected": cost,
            "accept_threshold": accept_threshold(loss, cost),
        }
        for loss, cost in COST_SCENARIOS
    ]


def build_protocol() -> dict[str, object]:
    """The frozen validation protocol as a JSON-serializable mapping."""
    return {
        "version": 1,
        "approved_checkpoint": APPROVED_CHECKPOINT,
        "inputs": {
            "workbook_sha256": WORKBOOK_SHA256,
            "partition_sha256": PARTITION_SHA256,
            "development_oof_sha256": OOF_SHA256,
        },
        "data_use": {
            "fit_calibrators": "development outcomes through saved out-of-fold predictions only",
            "evaluate_and_select": "validation outcomes, after the calibrators are fit",
            "holdout": "dropped at load time; no holdout outcome or probability is computed",
        },
        "frozen_models": {
            "random_forest": {
                **FROZEN_FOREST,
                "class_weight": None,
                "bootstrap": True,
                "random_state": REFIT_SEED,
                "design": EXPANDED_SPEC.name,
                "fit_on": "all 18,000 development rows",
            },
            "expanded_logit": {
                "C": FROZEN_LOGIT_C,
                "penalty": "l2",
                "class_weight": None,
                "random_state": REFIT_SEED,
                "design": EXPANDED_SPEC.name,
                "fit_on": "all 18,000 development rows",
                "configuration_source": (
                    "C = 0.1 was selected in all five Phase 4 outer folds; it was not re-selected "
                    "on the full development sample"
                ),
            },
        },
        "candidates": [
            {
                "id": c.identifier,
                "model": c.model,
                "calibration_source": c.source,
                "oof_key": c.oof_key or None,
                "method": c.method,
            }
            for c in CANDIDATES
        ],
        "calibration_sources": {
            "mixed_nested": "Phase 4 nested nonlinear out-of-fold probabilities (prospective design)",
            "rf_specific": (
                "Phase 4 random forest out-of-fold probabilities. A post-Phase-4 methodological "
                "amendment intended to reduce family mismatch. It is not a prospectively "
                "specified comparison."
            ),
            "logit_oof": "Phase 4 expanded logit out-of-fold probabilities",
        },
        "calibration_methods": {
            "input_clip": INPUT_CLIP,
            "output_clip": {
                "identity": IDENTITY_CLIP,
                "logistic": OUTPUT_CLIP,
                "beta": OUTPUT_CLIP,
                "isotonic": ISOTONIC_OUTPUT_CLIP,
            },
            "parameter_bound": PARAMETER_BOUND,
            "logistic": "logit g(s) = alpha + beta logit(s); beta in [0, bound]; bounded L-BFGS-B ML",
            "beta": (
                "logit g(s) = c + a ln s - b ln(1 - s); a, b in [0, bound]; bounded L-BFGS-B ML"
            ),
            "isotonic": (
                "sklearn IsotonicRegression, increasing, y in [0, 1], out_of_bounds clip, linear "
                "interpolation between knots, tied inputs merged by weighted mean"
            ),
        },
        "selection": {
            "primary_criterion": "validation logarithmic loss (lower is better)",
            "secondary_evidence": "Brier score, calibration intercept and slope, ECE, reliability",
            "scope": (
                "Random forest candidates choose the calibrator for Phase 6. Expanded logit "
                "candidates choose a benchmark calibrator by the same rule. The estimator choice "
                "is not reopened."
            ),
            "tolerance_nats": SELECTION_TOLERANCE,
            "rule": (
                "Take the candidates whose validation log loss is within the tolerance of the best. "
                "Among them choose the simplest method in the order identity, logistic, beta, "
                "isotonic. Within one method prefer the prospectively specified mixed-family "
                "source over the random-forest-specific amendment. A remaining tie goes to the "
                "lower validation log loss."
            ),
            "complexity_order": list(COMPLEXITY_RANK),
            "post_selection_caveat": (
                "The selected candidate's validation performance is optimistic and is not an "
                "independent estimate."
            ),
        },
        "metrics": {
            "average_precision": AVERAGE_PRECISION_DEFINITION,
            "log_loss_clip": PROBABILITY_CLIP,
            "calibration_intercept": "fixed offset (slope 1) and joint (intercept, slope) both reported",
            "ece": {
                "primary": "10 equal-frequency bins with duplicate edges merged",
                "sensitivity": [f"{n} {s}" for n, s in ECE_BINNING["sensitivity"]],
            },
            "reliability": f"{RELIABILITY_BINS} equal-frequency bins, Wilson 95% intervals",
        },
        "bootstrap": {
            "replicates": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "interval": f"percentile {INTERVAL_LEVEL:.0%}",
            "unit": "validation account, resampled with replacement, paired across candidates",
            "conditioning": (
                "conditional on the fixed calibrators and fixed raw probabilities; it assumes "
                "independent accounts and does not carry the uncertainty of the development fits"
            ),
        },
        "h3": {
            "decision_rule": "accept when p <= C / (L + C)",
            "scenarios": _scenario_records(),
            "cost_scale": "C = 1 hypothetical cost unit; L and C are not LGD or EAD estimates",
            "comparison": "selected random forest candidate versus raw random forest probabilities",
            "descriptive_also": "every other candidate against raw, for information only",
            "per_scenario_conclusion": (
                "improves if the 95% paired-bootstrap interval of mean realized cost per account "
                "(calibrated minus raw) lies below zero; worsens if it lies above zero; otherwise "
                "no distinguishable difference"
            ),
            "overall": (
                "reported as the count of scenarios in each category. No pooled claim and no "
                "scenario is chosen after the results."
            ),
            "reported": [
                "realized cost per account",
                "expected cost under the probabilities that made the decision",
                "acceptance rate",
                "default rate among accepted",
                "false acceptances",
                "false rejections",
            ],
        },
    }


def protocol_digest(protocol: dict[str, object]) -> str:
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def freeze_protocol(path: Path | None = None) -> dict[str, object]:
    """Write the protocol and its digest, or verify the stored digest.

    The first call writes the file. A later call recomputes the protocol from
    the code and refuses to continue if the digest differs.
    """
    target = path or (project_root() / "reports" / PROTOCOL_FILE)
    protocol = build_protocol()
    digest = protocol_digest(protocol)
    if target.exists():
        stored = json.loads(target.read_text(encoding="utf-8"))
        if stored.get("sha256") != digest:
            raise RuntimeError(
                "the frozen calibration protocol no longer matches the code constants; "
                "do not modify the protocol in response to validation results"
            )
        return stored
    record = {
        "frozen_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": digest,
        "validation_outcomes_read_before_freeze": False,
        "protocol": protocol,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def git_checkpoint(expected: str = APPROVED_CHECKPOINT) -> dict[str, object]:
    """Record HEAD and whether the approved checkpoint is an ancestor of it."""
    root = project_root()

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)

    head = run("rev-parse", "HEAD")
    ancestor = run("merge-base", "--is-ancestor", expected, "HEAD")
    return {
        "approved_checkpoint": expected,
        "head": head.stdout.strip() or None,
        "checkpoint_is_ancestor_of_head": ancestor.returncode == 0,
    }


def verify_artifacts() -> dict[str, object]:
    """Check the workbook, partition, and saved out-of-fold digests against the record."""
    _zip, workbook = acquire_raw_files()
    partition = artifacts_dir() / PARTITION_ARTIFACT
    oof = artifacts_dir() / OOF_ARTIFACT
    record = {
        "workbook_sha256": sha256_file(workbook),
        "partition_sha256": sha256_file(partition),
        "development_oof_sha256": sha256_file(oof),
    }
    expected = {
        "workbook_sha256": WORKBOOK_SHA256,
        "partition_sha256": PARTITION_SHA256,
        "development_oof_sha256": OOF_SHA256,
    }
    for key, value in expected.items():
        if record[key] != value:
            raise RuntimeError(f"{key} does not match the approved record")
    return {**record, "all_match": True, "git": git_checkpoint()}


def restrict_to_authorized(
    full: pd.DataFrame,
    development: Sequence[int],
    validation: Sequence[int],
    holdout: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the development and validation rows. Holdout rows are never indexed.

    The three index sets must be disjoint and must cover the table. Holdout
    positions are used only to check that coverage, as indices. Nothing is
    read from a holdout row, including its outcome.
    """
    dev = [int(i) for i in development]
    val = [int(i) for i in validation]
    hold = {int(i) for i in holdout}
    dev_set, val_set = set(dev), set(val)
    if len(dev_set) != len(dev) or len(val_set) != len(val):
        raise LeakageError("a partition index repeats")
    if dev_set & val_set or dev_set & hold or val_set & hold:
        raise LeakageError("partition membership overlaps")
    if dev_set | val_set | hold != set(range(len(full.index))):
        raise LeakageError("the partitions do not cover the table")
    development_frame = full.iloc[dev].copy()
    validation_frame = full.iloc[val].copy()
    if set(development_frame.index) & hold or set(validation_frame.index) & hold:
        raise LeakageError("a holdout row reached an analytical frame")
    return development_frame, validation_frame


def load_authorized_frames() -> tuple[pd.DataFrame, pd.DataFrame, IndexSplit]:
    """Read the workbook, keep development and validation rows, drop the holdout.

    The workbook is read whole into memory, as in earlier phases, and the
    holdout rows are dropped before the frames are returned. No count,
    summary, or score is computed from them.
    """
    _zip, workbook = acquire_raw_files()
    if sha256_file(workbook) != WORKBOOK_SHA256:
        raise ValueError("workbook checksum does not match the Phase 2 record")
    payload = json.loads((artifacts_dir() / PARTITION_ARTIFACT).read_text(encoding="utf-8"))
    if payload.get("workbook_sha256") != WORKBOOK_SHA256:
        raise ValueError("partition artifact was not built from the recorded workbook")
    full = read_credit_card_table(workbook)
    development, validation = restrict_to_authorized(
        full, payload["development"], payload["calibration"], payload["holdout"]
    )
    del full
    split = IndexSplit(
        tuple(int(i) for i in payload["development"]),
        tuple(int(i) for i in payload["calibration"]),
        tuple(int(i) for i in payload["holdout"]),
    )
    return development, validation, split


def load_development_predictions() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Saved out-of-fold probabilities, development outcomes, and outer fold labels."""
    path = artifacts_dir() / OOF_ARTIFACT
    if sha256_file(path) != OOF_SHA256:
        raise RuntimeError("the saved out-of-fold predictions do not match the approved digest")
    saved = np.load(path)
    outcome = saved["outcome"].astype(int)
    keys = {c.oof_key for c in CANDIDATES if c.oof_key}
    return {key: saved[key].astype(float) for key in keys}, outcome, saved["fold_id"].astype(int)


def fit_candidate_calibrators(oof: dict[str, np.ndarray], outcome: np.ndarray) -> dict[str, object]:
    """Fit every non-identity candidate on its development out-of-fold source."""
    calibrators: dict[str, object] = {}
    for candidate in CANDIDATES:
        if candidate.method == "identity":
            calibrators[candidate.identifier] = fit_calibrator("identity", [], [])
        else:
            calibrators[candidate.identifier] = fit_calibrator(
                candidate.method, oof[candidate.oof_key], outcome
            )
    return calibrators


def crossfit_development(
    oof: dict[str, np.ndarray], outcome: np.ndarray, fold_id: np.ndarray
) -> dict[str, dict[str, float]]:
    """Development-only descriptive check: fit on four outer folds, score the fifth.

    This reuses no validation row. It describes how much a calibrator that is
    fit on out-of-fold predictions changes loss on development rows it did not
    see. It is not used to select a calibrator.
    """
    results: dict[str, dict[str, float]] = {}
    for candidate in CANDIDATES:
        if candidate.method == "identity":
            continue
        scores = oof[candidate.oof_key]
        pooled = np.empty_like(scores)
        for fold in np.unique(fold_id):
            test = fold_id == fold
            calibrator = fit_calibrator(candidate.method, scores[~test], outcome[~test])
            pooled[test] = calibrator.predict(scores[test])
        results[candidate.identifier] = {
            "logarithmic_loss": logarithmic_loss(outcome, pooled),
            "brier_score": brier_score(outcome, pooled),
            "raw_logarithmic_loss": logarithmic_loss(outcome, scores),
            "raw_brier_score": brier_score(outcome, scores),
        }
    return results


def fit_frozen_models(
    development: pd.DataFrame, split: IndexSplit
) -> tuple[FoldDesign, dict[str, object], dict[str, np.ndarray]]:
    """Refit the two frozen estimators on the development rows with the Phase 4 seed convention."""
    outcome = development[TARGET_COLUMN].to_numpy(dtype=int)
    source_index = development.index.to_numpy(dtype=int)
    working = development.reset_index(drop=True)
    design = FoldDesign(EXPANDED_SPEC).fit(working, source_index, split)
    x_train = design.transform(working)
    forest = fit_forest(x_train, outcome, params=dict(FROZEN_FOREST), seed=REFIT_SEED)
    logit = fit_logistic(x_train, outcome, strength=FROZEN_LOGIT_C, seed=REFIT_SEED)
    models = {"random_forest": forest, "expanded_logit": logit}
    insample = {name: positive_probability(model, x_train) for name, model in models.items()}
    return design, models, insample


def score_frozen_models(
    design: FoldDesign, models: dict[str, object], frame: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Raw probabilities from the frozen development refits on another partition's features."""
    x_rows = design.transform(frame.reset_index(drop=True))
    return {name: positive_probability(model, x_rows) for name, model in models.items()}


def select_candidate(rows: Sequence[dict[str, object]], tolerance: float) -> dict[str, object]:
    """Apply the frozen selection rule to rows with ``id``, ``method``, ``source``, ``loss``."""
    if not rows:
        raise ValueError("there are no candidates to select from")
    best = min(rows, key=lambda r: (float(r["loss"]), str(r["id"])))
    eligible = [r for r in rows if float(r["loss"]) <= float(best["loss"]) + tolerance]
    chosen = min(
        eligible,
        key=lambda r: (
            COMPLEXITY_RANK[str(r["method"])],
            SOURCE_PREFERENCE.get(str(r["source"]), 0),
            float(r["loss"]),
            str(r["id"]),
        ),
    )
    return {
        "selected": chosen["id"],
        "best_by_loss": best["id"],
        "eligible": [r["id"] for r in sorted(eligible, key=lambda r: float(r["loss"]))],
        "tolerance_nats": tolerance,
        "selected_loss": float(chosen["loss"]),
        "best_loss": float(best["loss"]),
        "selected_loss_minus_best": float(chosen["loss"]) - float(best["loss"]),
    }


def interval(values: np.ndarray, level: float = INTERVAL_LEVEL) -> dict[str, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"low": math.nan, "high": math.nan, "se": math.nan, "n": 0}
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(finite, [alpha, 1.0 - alpha])
    return {
        "low": float(low),
        "high": float(high),
        "se": float(finite.std(ddof=1)) if finite.size > 1 else math.nan,
        "n": int(finite.size),
    }


def candidate_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, object]:
    """Point estimates for one candidate on the validation sample."""
    summary = calibration_summary(y, p)
    scenarios = [scenario_summary(y, p, loss, cost) for loss, cost in COST_SCENARIOS]
    ece_sensitivity = {
        f"{n}_{strategy}": expected_calibration_error(y, p, n_bins=n, strategy=strategy)
        for n, strategy in ECE_BINNING["sensitivity"]
    }
    quantiles = np.quantile(p, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    return {
        "logarithmic_loss": logarithmic_loss(y, p),
        "brier_score": brier_score(y, p),
        "roc_auc": roc_auc(y, p),
        "average_precision": average_precision(y, p),
        **summary,
        "ece_sensitivity": ece_sensitivity,
        "probability_quantiles": dict(
            zip(
                ("min", "q10", "q25", "q50", "q75", "q90", "max"),
                map(float, quantiles),
                strict=True,
            )
        ),
        "ties": tie_summary(p),
        "reliability": reliability_table(y, p, n_bins=RELIABILITY_BINS),
        "scenarios": scenarios,
    }


REPLICATE_METRICS = (
    "logarithmic_loss",
    "brier_score",
    "roc_auc",
    "average_precision",
    "mean_predicted",
    "observed_to_expected",
    "intercept_fixed_offset",
    "intercept_joint",
    "slope_joint",
    "ece_10_quantile",
)


def bootstrap_replicates(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Resample validation accounts once per replicate and score every candidate on it.

    The same index draw scores every candidate, so a difference between two
    candidates is paired. Predictions and calibrators are held fixed. The
    intervals describe the sampling of validation accounts under independence
    and say nothing about re-fitting the models or calibrators.
    """
    n = y.size
    rng = np.random.default_rng(seed)
    names = list(predictions)
    scenario_names = [f"cost_{scenario_label(loss, cost)}" for loss, cost in COST_SCENARIOS]
    store = {
        name: {key: np.full(n_boot, np.nan) for key in (*REPLICATE_METRICS, *scenario_names)}
        for name in names
    }
    clipped = {
        name: np.clip(predictions[name], PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP) for name in names
    }
    per_account = {}
    for name in names:
        p = predictions[name]
        parts = {
            "ll": -(y * np.log(clipped[name]) + (1.0 - y) * np.log1p(-clipped[name])),
            "brier": (p - y) ** 2,
        }
        for (loss, cost), key in zip(COST_SCENARIOS, scenario_names, strict=True):
            parts[key] = decision_costs(y, p, loss, cost)["realized"]
        per_account[name] = parts
    for b in range(n_boot):
        index = rng.integers(0, n, size=n)
        yb = y[index]
        if yb.min() == yb.max():
            continue
        for name in names:
            pb = predictions[name][index]
            row = store[name]
            parts = per_account[name]
            row["logarithmic_loss"][b] = parts["ll"][index].mean()
            row["brier_score"][b] = parts["brier"][index].mean()
            row["roc_auc"][b] = roc_auc_score(yb, pb)
            row["average_precision"][b] = average_precision_score(yb, pb)
            row["mean_predicted"][b] = pb.mean()
            expected = pb.sum()
            row["observed_to_expected"][b] = yb.sum() / expected if expected > 0 else math.nan
            row["intercept_fixed_offset"][b] = calibration_intercept(yb, pb)
            line = calibration_line(yb, pb)
            row["intercept_joint"][b] = line["intercept"]
            row["slope_joint"][b] = line["slope"]
            row["ece_10_quantile"][b] = expected_calibration_error(yb, pb)
            for key in scenario_names:
                row[key][b] = parts[key][index].mean()
    return store


def ece_if_calibrated(
    p: np.ndarray, *, n_sim: int = 500, seed: int = BOOTSTRAP_SEED + 1
) -> dict[str, float]:
    """Expected calibration error when the predictions are exactly calibrated.

    Outcomes are drawn as independent Bernoulli variables with the predicted
    probability and the binned statistic is recomputed. The result is the
    value that sampling noise alone produces for these predictions, and so
    the reference against which a reported ECE should be read. It is a
    descriptive diagnostic that was added after the validation run and does
    not enter selection.
    """
    rng = np.random.default_rng(seed)
    draws = np.array(
        [expected_calibration_error(rng.binomial(1, p), p) for _ in range(n_sim)], dtype=float
    )
    return {
        "mean": float(draws.mean()),
        "q95": float(np.quantile(draws, 0.95)),
        "n_sim": int(n_sim),
        "seed": int(seed),
    }


def frame_summary(frame: pd.DataFrame) -> dict[str, object]:
    """Row count, outcome count and identifier uniqueness of an authorized frame."""
    outcome = frame[TARGET_COLUMN].to_numpy(dtype=int)
    return {
        "n": int(outcome.size),
        "n_default": int(outcome.sum()),
        "prevalence": float(outcome.mean()),
        "identifier_unique": bool(not frame[ID_COLUMN].duplicated().any()),
    }
