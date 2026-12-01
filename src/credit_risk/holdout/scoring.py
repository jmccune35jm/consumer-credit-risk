"""Integrity verification, frozen-model reconstruction and sealed holdout scoring.

The order of operations is the protocol.

1. ``verify_preconditions`` checks the repository state, every pinned digest, the frozen
   manifest, the amendment, the evaluation configuration and the software environment.
2. ``reconstruct_frozen`` refits the two frozen estimators on the development rows only and
   fits the calibrators on the development out-of-fold predictions. It then proves that the
   reconstruction is the one that Phase 5 evaluated: the apparent log loss, every saved
   validation prediction and every saved isotonic knot must agree to the tolerance. A failure
   raises ``VerificationError`` before any holdout row is touched.
3. ``load_holdout_features`` reads the holdout rows with the outcome column removed. The
   outcome is held by a ``SealedOutcome`` that releases it only against the SHA-256 of the
   frozen prediction file.
4. ``score_holdout`` applies the frozen models and calibrators, and ``write_frozen_predictions``
   writes the predictions and returns their digest. Nothing in this module fits or selects
   anything with a holdout observation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.calibration.study import (
    CANDIDATES,
    fit_candidate_calibrators,
    fit_frozen_models,
    git_checkpoint,
    load_development_predictions,
    score_frozen_models,
)
from credit_risk.data.credit_cards import (
    DEMOGRAPHIC_FEATURES,
    ID_COLUMN,
    PARTITION_ARTIFACT,
    TARGET_COLUMN,
    WORKBOOK_SHA256,
    acquire_raw_files,
    read_credit_card_table,
    sha256_file,
)
from credit_risk.economics.study import verify_inputs
from credit_risk.evaluation.metrics import logarithmic_loss
from credit_risk.exceptions import LeakageError
from credit_risk.holdout.protocol import (
    AMENDMENT_FILE,
    CONFIGURATION_FILE,
    build_amendment,
    build_configuration,
    digest,
    git_state,
    verify_environment,
    verify_original_manifest,
)
from credit_risk.paths import artifacts_dir, project_root
from credit_risk.splits import IndexSplit

__all__ = [
    "APPROVED_CHECKPOINT",
    "HOLDOUT_ARRAYS_ARTIFACT",
    "HOLDOUT_PREDICTIONS_ARTIFACT",
    "TOLERANCE",
    "Reconstruction",
    "SealedOutcome",
    "VerificationError",
    "load_holdout_features",
    "reconstruct_frozen",
    "score_holdout",
    "verify_preconditions",
    "write_frozen_predictions",
]

APPROVED_CHECKPOINT = "ff71e11"
HOLDOUT_PREDICTIONS_ARTIFACT = "holdout_predictions.npz"
HOLDOUT_ARRAYS_ARTIFACT = "holdout_evaluation_arrays.npz"
TOLERANCE = 1e-9
HOLDOUT_SIZE = 6000
COVARIATES = ("LIMIT_BAL", "PAY_0")


class VerificationError(RuntimeError):
    """A pre-evaluation check failed. The holdout has not been scored."""


# --------------------------------------------------------------------------- preconditions


def _load_record(name: str, builder: object, key: str) -> dict[str, object]:
    """A pre-evaluation record must already exist and match the code. It is never rewritten."""
    path = project_root() / "reports" / name
    if not path.exists():
        raise VerificationError(f"{name} has not been recorded before the evaluation")
    stored = json.loads(path.read_text(encoding="utf-8"))
    body = builder()  # type: ignore[operator]
    if stored.get("sha256") != digest(body) or stored.get(key) != body:
        raise VerificationError(f"{name} does not match the code constants")
    return {
        "sha256": stored["sha256"],
        "file_sha256": sha256_file(path),
        "recorded_at_utc": stored["recorded_at_utc"],
        "recorded_at_head": stored["git"]["head"],
    }


def verify_preconditions(*, require_clean_tree: bool = True) -> dict[str, object]:
    """Everything that must hold before a holdout row is read."""
    git = git_checkpoint(APPROVED_CHECKPOINT)
    if not git["checkpoint_is_ancestor_of_head"]:
        raise VerificationError(f"checkpoint {APPROVED_CHECKPOINT} is not an ancestor of HEAD")
    state = git_state()
    if require_clean_tree and not state["working_tree_clean"]:
        raise VerificationError(
            "the working tree is not clean; commit the pre-evaluation changes first: "
            f"{state['status_porcelain'][:5]}"
        )
    try:
        inputs = verify_inputs()
    except RuntimeError as exc:
        raise VerificationError(str(exc)) from exc
    try:
        manifest = verify_original_manifest()
        environment = verify_environment()
    except RuntimeError as exc:
        raise VerificationError(str(exc)) from exc
    return {
        "git": {**git, **state},
        "input_digests": {k: v for k, v in inputs.items() if k not in ("all_match", "git")},
        "original_manifest": manifest,
        "bootstrap_amendment": _load_record(AMENDMENT_FILE, build_amendment, "amendment"),
        "evaluation_configuration": _load_record(
            CONFIGURATION_FILE, build_configuration, "configuration"
        ),
        "environment": environment,
    }


# --------------------------------------------------------------------------- reconstruction


@dataclass
class Reconstruction:
    """The frozen estimators and calibrators, and the evidence that they are the frozen ones."""

    design: object
    models: dict[str, object]
    calibrators: dict[str, object]
    checks: dict[str, object]
    development_outcome: np.ndarray
    development_prevalence: float
    validation_outcome: np.ndarray


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise VerificationError(f"array shapes differ: {a.shape} versus {b.shape}")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def reconstruct_frozen(
    development: pd.DataFrame, validation: pd.DataFrame, split: IndexSplit
) -> Reconstruction:
    """Refit on development rows only and verify against Phase 5 to ``TOLERANCE``."""
    root = project_root()
    oof, y_oof, _fold = load_development_predictions()
    y_dev = development[TARGET_COLUMN].to_numpy(dtype=int)
    if not np.array_equal(y_dev, y_oof):
        raise VerificationError(
            "the development frame order differs from the saved out-of-fold rows"
        )
    calibrators = fit_candidate_calibrators(oof, y_oof)
    design, models, insample = fit_frozen_models(development, split)
    phase4 = json.loads((root / "reports" / "model_comparison.json").read_text())
    phase5 = json.loads((root / "reports" / "calibration_comparison.json").read_text())
    apparent = {
        "random_forest": logarithmic_loss(y_dev, insample["random_forest"]),
        "expanded_logit": logarithmic_loss(y_dev, insample["expanded_logit"]),
    }
    stored = {
        "random_forest": float(phase4["calibration_handoff"]["apparent_insample_logarithmic_loss"]),
        "expanded_logit": float(
            phase5["frozen_fit"]["expanded_logit"]["apparent_insample_logarithmic_loss"]
        ),
    }
    apparent_diff = {k: abs(apparent[k] - stored[k]) for k in apparent}
    if max(apparent_diff.values()) > TOLERANCE:
        raise VerificationError(
            f"apparent development log loss differs from Phase 5: {apparent_diff}"
        )

    raw = score_frozen_models(design, models, validation)
    saved = np.load(artifacts_dir() / "validation_predictions.npz")
    y_val = validation[TARGET_COLUMN].to_numpy(dtype=int)
    if not np.array_equal(y_val, saved["outcome"].astype(int)):
        raise VerificationError("the validation frame order differs from the saved predictions")
    validation_diff: dict[str, float] = {}
    for name in ("random_forest", "expanded_logit"):
        validation_diff[f"raw__{name}"] = _max_abs(raw[name], saved[f"raw__{name}"])
    for candidate in CANDIDATES:
        rebuilt = calibrators[candidate.identifier].predict(raw[candidate.model])
        validation_diff[f"cand__{candidate.identifier}"] = _max_abs(
            rebuilt, saved[f"cand__{candidate.identifier}"]
        )
    if max(validation_diff.values()) > TOLERANCE:
        worst = max(validation_diff, key=validation_diff.get)
        raise VerificationError(
            f"validation predictions differ from the saved ones: {worst} "
            f"({validation_diff[worst]:.3e})"
        )

    knots_saved = np.load(artifacts_dir() / "calibration_isotonic_knots.npz")
    knot_diff: dict[str, float] = {}
    for candidate in CANDIDATES:
        if candidate.method != "isotonic":
            continue
        x, y = calibrators[candidate.identifier].knots()
        knot_diff[candidate.identifier] = max(
            _max_abs(x, knots_saved[f"{candidate.identifier}__x"]),
            _max_abs(y, knots_saved[f"{candidate.identifier}__y"]),
        )
    if max(knot_diff.values()) > TOLERANCE:
        raise VerificationError(f"isotonic knots differ from the saved knots: {knot_diff}")

    checks = {
        "tolerance": TOLERANCE,
        "apparent_development_log_loss": {
            k: {"refit": apparent[k], "stored": stored[k], "absolute_difference": apparent_diff[k]}
            for k in apparent
        },
        "validation_prediction_max_absolute_difference": validation_diff,
        "isotonic_knot_max_absolute_difference": knot_diff,
        "n_development": int(y_dev.size),
        "n_validation": int(y_val.size),
        "training_rows_are_development_only": True,
        "calibrators_fit_on": "development out-of-fold predictions and outcomes only",
    }
    return Reconstruction(
        design=design,
        models=models,
        calibrators=calibrators,
        checks=checks,
        development_outcome=y_dev,
        development_prevalence=float(y_dev.mean()),
        validation_outcome=y_val,
    )


# --------------------------------------------------------------------------- the sealed holdout


class SealedOutcome:
    """The holdout outcome, released only against the digest of the frozen predictions.

    The object exists so that the order of events is enforced by the code and not by habit.
    ``freeze`` records the digest of the written prediction file. ``reveal`` recomputes the
    digest of the file on disk and returns the outcome only if it still equals the frozen one.
    """

    def __init__(self, identifiers: np.ndarray, outcome: np.ndarray) -> None:
        self._identifiers = np.asarray(identifiers, dtype=int).copy()
        self._outcome = np.asarray(outcome, dtype=int).copy()
        self._frozen: str | None = None
        self.n = int(self._outcome.size)

    @property
    def is_frozen(self) -> bool:
        return self._frozen is not None

    def freeze(self, predictions_sha256: str) -> None:
        if self._frozen is not None:
            raise LeakageError("the holdout predictions were already frozen")
        self._frozen = predictions_sha256

    def reveal(self, predictions_path: Path) -> tuple[np.ndarray, np.ndarray]:
        if self._frozen is None:
            raise LeakageError(
                "the holdout outcome cannot be read before the predictions are frozen"
            )
        if sha256_file(predictions_path) != self._frozen:
            raise LeakageError("the holdout predictions changed after they were frozen")
        return self._identifiers.copy(), self._outcome.copy()


def _check_partition_membership(
    full: pd.DataFrame, payload: dict[str, object]
) -> dict[str, object]:
    development = [int(i) for i in payload["development"]]
    calibration = [int(i) for i in payload["calibration"]]
    holdout = [int(i) for i in payload["holdout"]]
    sets = [set(development), set(calibration), set(holdout)]
    if sum(len(s) for s in sets) != len(development) + len(calibration) + len(holdout):
        raise LeakageError("a partition index repeats")
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise LeakageError("partition membership overlaps")
    if sets[0] | sets[1] | sets[2] != set(range(len(full.index))):
        raise LeakageError("the partitions do not cover the table")
    if len(holdout) != HOLDOUT_SIZE:
        raise VerificationError(f"the holdout has {len(holdout)} rows, expected {HOLDOUT_SIZE}")
    ids = full[ID_COLUMN].to_numpy(dtype=int)
    holdout_ids = set(ids[holdout].tolist())
    other_ids = set(ids[development].tolist()) | set(ids[calibration].tolist())
    if holdout_ids & other_ids or len(holdout_ids) != len(holdout):
        raise LeakageError("a holdout identifier appears in another partition or repeats")
    return {
        "n_holdout": len(holdout),
        "n_development": len(development),
        "n_validation": len(calibration),
        "partitions_disjoint": True,
        "partitions_cover_table": True,
        "holdout_identifiers_unique": True,
        "holdout_identifiers_disjoint_from_other_partitions": True,
        "holdout_identifier_set_sha256": hashlib.sha256(
            ",".join(str(i) for i in sorted(holdout_ids)).encode()
        ).hexdigest(),
    }


def load_holdout_features() -> tuple[pd.DataFrame, SealedOutcome, dict[str, object]]:
    """Holdout feature rows with the outcome column removed, and the sealed outcome."""
    _zip, workbook = acquire_raw_files()
    if sha256_file(workbook) != WORKBOOK_SHA256:
        raise VerificationError("workbook checksum does not match the recorded one")
    payload = json.loads((artifacts_dir() / PARTITION_ARTIFACT).read_text(encoding="utf-8"))
    if payload.get("workbook_sha256") != WORKBOOK_SHA256:
        raise VerificationError("the partition was not built from the recorded workbook")
    full = read_credit_card_table(workbook)
    membership = _check_partition_membership(full, payload)
    rows = [int(i) for i in payload["holdout"]]
    holdout = full.iloc[rows].reset_index(drop=True)
    del full
    outcome = holdout[TARGET_COLUMN].to_numpy(dtype=int)
    identifiers = holdout[ID_COLUMN].to_numpy(dtype=int)
    features = holdout.drop(columns=[TARGET_COLUMN])
    del holdout
    if TARGET_COLUMN in features.columns:
        raise LeakageError("the outcome column reached the holdout feature frame")
    return features, SealedOutcome(identifiers, outcome), membership


def score_holdout(
    reconstruction: Reconstruction, features: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    """Raw and calibrated holdout probabilities from the frozen models. No outcome is used."""
    if TARGET_COLUMN in features.columns:
        raise LeakageError("the holdout features must not contain the outcome")
    raw = score_frozen_models(reconstruction.design, reconstruction.models, features)
    predictions = {
        c.identifier: reconstruction.calibrators[c.identifier].predict(raw[c.model])
        for c in CANDIDATES
    }
    unseen = reconstruction.design.unseen_category_rows(features.reset_index(drop=True))
    return raw, predictions, unseen


def write_frozen_predictions(
    path: Path,
    identifiers: np.ndarray,
    raw: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
) -> str:
    """Write the frozen holdout predictions and return their SHA-256."""
    arrays: dict[str, np.ndarray] = {"id": np.asarray(identifiers, dtype=int)}
    arrays.update({f"raw__{name}": values for name, values in raw.items()})
    arrays.update({f"cand__{name}": values for name, values in predictions.items()})
    np.savez_compressed(path, **arrays)
    return sha256_file(path)


def covariate_arrays(features: pd.DataFrame) -> dict[str, np.ndarray]:
    """Audit demographics and the fixed composition covariates, as arrays."""
    columns = (*DEMOGRAPHIC_FEATURES, *COVARIATES)
    return {name: features[name].to_numpy(dtype=int) for name in columns}
