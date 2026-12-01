"""Run the Phase 7 final holdout evaluation.

``python -m credit_risk.holdout.runner`` from the repository root performs the single evaluation.

Order of events (enforced here and in ``scoring``):

1. verify the checkpoint, a clean working tree, every pinned digest, the original manifest, the
   bootstrap amendment, the evaluation configuration and the software environment;
2. refit the frozen estimators on development rows and verify them against Phase 5 to 1e-9;
3. load the holdout rows with the outcome column removed and verify membership;
4. score with the frozen models, write the predictions and record their SHA-256 (receipt stage 1);
5. release the outcome only against that digest, compute every result and write the result file
   and the receipt (stage 2), then the figures, reports, model card, summary and notebook.

The command refuses to run if the holdout prediction artifact, the evaluation arrays or the
receipt already exist. Other modes never score the holdout for evaluation:

``--freeze-pre-evaluation``  write the bootstrap amendment and evaluation configuration records.
``--verify-only``            checks 1 and 2, with no holdout access (``--allow-dirty`` for a dev tree).
``--verify-from-artifacts``  recompute every number from the frozen artifacts and compare with the stored result.
``--render-only``            regenerate figures, reports, model card, summary and notebook from the stored result.
``--complete-from-frozen-predictions``  resume after an interruption that followed the prediction freeze,
                             without re-scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from credit_risk.calibration.study import load_authorized_frames
from credit_risk.data.credit_cards import ID_COLUMN, sha256_file
from credit_risk.economics.protocol import BENCHMARK, PRIMARY
from credit_risk.economics.runner import _jsonable
from credit_risk.exceptions import LeakageError
from credit_risk.holdout.analysis import analyze, reference_context
from credit_risk.holdout.output import load_arrays, save_arrays, write_outputs
from credit_risk.holdout.protocol import (
    CONFIRMATORY_REPLICATES,
    RECEIPT_FILE,
    digest,
    freeze_amendment,
    freeze_configuration,
    git_state,
)
from credit_risk.holdout.scoring import (
    HOLDOUT_ARRAYS_ARTIFACT,
    HOLDOUT_PREDICTIONS_ARTIFACT,
    VerificationError,
    covariate_arrays,
    load_holdout_features,
    reconstruct_frozen,
    score_holdout,
    verify_preconditions,
    write_frozen_predictions,
)
from credit_risk.paths import artifacts_dir, project_root
from credit_risk.resources import bounded_threads, worker_limit

__all__ = ["main", "run_evaluation"]

RESULT_FILE = "final_evaluation.json"
DEMOGRAPHICS = ("SEX", "EDUCATION", "MARRIAGE", "AGE")


# --------------------------------------------------------------------------- helpers


def _utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def content_digest(arrays: dict[str, np.ndarray]) -> str:
    """A digest of array content that does not depend on how the archive was zipped."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        values = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(str(values.dtype).encode())
        h.update(str(values.shape).encode())
        h.update(values.tobytes())
    return h.hexdigest()


def _npz_content(path: Path) -> dict[str, np.ndarray]:
    stored = np.load(path)
    return {key: stored[key] for key in stored.files}


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _receipt_digest(receipt: dict[str, object]) -> str:
    return digest({k: v for k, v in receipt.items() if k != "sha256"})


def _paths() -> tuple[Path, Path, Path, Path]:
    root = project_root()
    return (
        artifacts_dir() / HOLDOUT_PREDICTIONS_ARTIFACT,
        artifacts_dir() / HOLDOUT_ARRAYS_ARTIFACT,
        root / "reports" / RECEIPT_FILE,
        root / "reports" / RESULT_FILE,
    )


def _differences(a: object, b: object, path: str = "", tolerance: float = 1e-12) -> list[str]:
    """Paths at which two JSON-like structures differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: keys {sorted(set(a) ^ set(b))}"] if set(a) != set(b) else []
        for key in set(a) & set(b):
            out += _differences(a[key], b[key], f"{path}/{key}", tolerance)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        out = []
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            out += _differences(u, v, f"{path}[{i}]", tolerance)
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(a - b) <= tolerance * max(1.0, abs(a)) else [f"{path}: {a} vs {b}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


# --------------------------------------------------------------------------- arrays


def _assemble_arrays(
    predictions_path: Path, expected_sha256: str, features: object, sealed: object
) -> dict[str, object]:
    """Join the frozen predictions with the outcome, which is released only against their digest."""
    sealed.freeze(expected_sha256)  # type: ignore[attr-defined]
    identifiers, outcome = sealed.reveal(predictions_path)  # type: ignore[attr-defined]
    frozen = np.load(predictions_path)
    if not np.array_equal(frozen["id"].astype(int), identifiers):
        raise LeakageError("the frozen prediction identifiers differ from the holdout identifiers")
    if not np.array_equal(features[ID_COLUMN].to_numpy(dtype=int), identifiers):  # type: ignore[index]
        raise LeakageError("the holdout feature rows are not aligned with the outcome rows")
    cov = covariate_arrays(features)  # type: ignore[arg-type]
    p = {
        key.split("cand__", 1)[1]: frozen[key].astype(float)
        for key in frozen.files
        if key.startswith("cand__")
    }
    return {
        "id": identifiers,
        "y": outcome,
        "p": p,
        "demographics": {k: cov[k] for k in DEMOGRAPHICS},
        "covariates": cov,
    }


def _arrays_content(arrays: dict[str, object]) -> dict[str, np.ndarray]:
    flat: dict[str, np.ndarray] = {"y": arrays["y"], "id": arrays["id"]}  # type: ignore[dict-item]
    flat.update({f"p__{k}": v for k, v in arrays["p"].items()})  # type: ignore[union-attr]
    flat.update({f"demo__{k}": v for k, v in arrays["demographics"].items()})  # type: ignore[union-attr]
    flat.update({f"cov__{k}": v for k, v in arrays["covariates"].items()})  # type: ignore[union-attr]
    return {k: np.asarray(v) for k, v in flat.items()}


# --------------------------------------------------------------------------- analysis


def _result(
    pre: dict[str, object],
    arrays: dict[str, object],
    context: dict[str, object],
    predictions_content: str,
    arrays_content: str,
    n_confirmatory: int,
) -> dict[str, object]:
    started = time.perf_counter()
    stages: dict[str, float] = {}
    analysis = analyze(arrays, context, n_confirmatory=n_confirmatory, stage_seconds=stages)
    stages = analysis.pop("stage_seconds")  # type: ignore[assignment]
    result: dict[str, object] = {
        "phase": 7,
        "status": "final holdout evaluation, executed once on the protected 6,000-account holdout",
        "protocol": {
            "original_manifest_file": "reports/final_evaluation_protocol.json",
            "original_protocol_digest": pre["original_manifest"]["protocol_digest_recomputed"],  # type: ignore[index]
            "original_manifest_file_sha256": pre["original_manifest"]["manifest_file_sha256"],  # type: ignore[index]
            "bootstrap_amendment_sha256": pre["bootstrap_amendment"]["sha256"],  # type: ignore[index]
            "evaluation_configuration_sha256": pre["evaluation_configuration"]["sha256"],  # type: ignore[index]
            "evidence_classes": [
                "prospective hypotheses",
                "methodological amendment (bootstrap precision, recorded before evaluation)",
                "exploratory validation analyses",
                "frozen confirmatory holdout comparisons (six)",
            ],
        },
        "inputs": {
            "primary_probability": PRIMARY,
            "benchmark_probability": BENCHMARK,
            "holdout_predictions_content_sha256": predictions_content,
            "holdout_arrays_content_sha256": arrays_content,
        },
        **analysis,
    }
    result = _jsonable(result)  # type: ignore[assignment]
    stages["analysis_total"] = time.perf_counter() - started
    result["execution"] = {  # type: ignore[index]
        "max_workers": worker_limit(),
        "stage_seconds": stages,
        "total_seconds": stages["analysis_total"],
    }
    return result


# --------------------------------------------------------------------------- modes


def freeze_pre_evaluation() -> int:
    amendment = freeze_amendment()
    configuration = freeze_configuration()
    print(f"bootstrap amendment sha256={amendment['sha256']}")
    print(f"evaluation configuration sha256={configuration['sha256']}")
    return 0


def verify_only(*, allow_dirty: bool) -> int:
    started = time.perf_counter()
    pre = verify_preconditions(require_clean_tree=not allow_dirty)
    development, validation, split = load_authorized_frames()
    reconstruction = reconstruct_frozen(development, validation, split)
    checks = reconstruction.checks
    print("preconditions: passed")
    print(
        "reconstruction: passed; largest differences "
        f"apparent={max(v['absolute_difference'] for v in checks['apparent_development_log_loss'].values()):.2e} "
        f"validation={max(checks['validation_prediction_max_absolute_difference'].values()):.2e} "
        f"knots={max(checks['isotonic_knot_max_absolute_difference'].values()):.2e}"
    )
    print(f"git head={pre['git']['head']} clean={pre['git']['working_tree_clean']}")
    print(f"seconds={time.perf_counter() - started:.1f}")
    return 0


def run_evaluation(*, n_confirmatory: int = CONFIRMATORY_REPLICATES) -> dict[str, object]:
    predictions_path, arrays_path, receipt_path, result_path = _paths()
    for path in (predictions_path, arrays_path, receipt_path):
        if path.exists():
            raise VerificationError(
                f"{path.name} already exists: the holdout is evaluated once. Use "
                "--verify-from-artifacts, --render-only or --complete-from-frozen-predictions"
            )
    started = time.perf_counter()
    runtime: dict[str, float] = {}
    mark = time.perf_counter()

    def tick(name: str) -> None:
        nonlocal mark
        now = time.perf_counter()
        runtime[name] = now - mark
        mark = now

    pre = verify_preconditions(require_clean_tree=True)
    tick("verify_preconditions")
    development, validation, split = load_authorized_frames()
    reconstruction = reconstruct_frozen(development, validation, split)
    context = reference_context(development, validation)
    tick("reconstruct_and_verify")

    features, sealed, membership = load_holdout_features()
    with bounded_threads():
        raw, predictions, unseen = score_holdout(reconstruction, features)
    identifiers = features[ID_COLUMN].to_numpy(dtype=int)
    predictions_sha = write_frozen_predictions(predictions_path, identifiers, raw, predictions)
    predictions_content = content_digest(_npz_content(predictions_path))
    frozen_at = _utc()
    tick("score_and_freeze_predictions")

    holdout_record = {
        "n": int(identifiers.size),
        "membership": membership,
        "unseen_category_rows": unseen,
        "predictions_sha256": predictions_sha,
        "predictions_content_sha256": predictions_content,
        "predictions_frozen_at_utc": frozen_at,
        "outcome_read_before_freeze": False,
    }
    base_receipt = _receipt_base(pre, reconstruction.checks, holdout_record)
    stage1 = {**base_receipt, "stage": "predictions_frozen", "recorded_at_utc": frozen_at}
    stage1["sha256"] = _receipt_digest(stage1)
    _write_json(receipt_path, stage1)

    arrays = _assemble_arrays(predictions_path, predictions_sha, features, sealed)
    holdout_record["n_default"] = int(np.sum(arrays["y"]))  # type: ignore[arg-type]
    holdout_record["prevalence"] = float(np.mean(arrays["y"]))  # type: ignore[arg-type]
    save_arrays(arrays_path, arrays)
    arrays_content = content_digest(_npz_content(arrays_path))
    holdout_record["arrays_content_sha256"] = arrays_content
    tick("reveal_outcome_and_write_arrays")

    result = _result(pre, arrays, context, predictions_content, arrays_content, n_confirmatory)
    tick("analysis")
    _write_json(result_path, result)
    receipt = _final_receipt(base_receipt, holdout_record, result_path, runtime, started)
    _write_json(receipt_path, receipt)
    write_outputs(result, receipt)
    return {"result": result, "receipt": receipt}


def _receipt_base(
    pre: dict[str, object], reconstruction: dict[str, object], holdout: dict[str, object]
) -> dict[str, object]:
    return {
        "schema": "final_evaluation_receipt/1",
        "evaluation_command": "python -m credit_risk.holdout.runner",
        "git": {
            "approved_checkpoint": pre["git"]["approved_checkpoint"],  # type: ignore[index]
            "checkpoint_is_ancestor_of_head": pre["git"]["checkpoint_is_ancestor_of_head"],  # type: ignore[index]
            "head": pre["git"]["head"],  # type: ignore[index]
            "branch": pre["git"]["branch"],  # type: ignore[index]
            "working_tree_clean": pre["git"]["working_tree_clean"],  # type: ignore[index]
        },
        "input_digests": pre["input_digests"],
        "original_manifest": pre["original_manifest"],
        "bootstrap_amendment": pre["bootstrap_amendment"],
        "evaluation_configuration": pre["evaluation_configuration"],
        "environment": pre["environment"],
        "reconstruction": reconstruction,
        "holdout": holdout,
    }


def _final_receipt(
    base: dict[str, object],
    holdout: dict[str, object],
    result_path: Path,
    runtime: dict[str, float],
    started: float,
) -> dict[str, object]:
    receipt = {
        **base,
        "holdout": holdout,
        "stage": "evaluation_complete",
        "recorded_at_utc": _utc(),
        "result_file": "reports/final_evaluation.json",
        "result_sha256": sha256_file(result_path),
        "runtime_seconds": {**runtime, "total": time.perf_counter() - started},
        "note": "the receipt digest is the SHA-256 of this record without its own 'sha256' field",
    }
    receipt["sha256"] = _receipt_digest(receipt)
    return receipt


def complete_from_frozen_predictions() -> int:
    """Resume after an interruption that followed the prediction freeze. Nothing is re-scored."""
    predictions_path, arrays_path, receipt_path, result_path = _paths()
    if not predictions_path.exists() or not receipt_path.exists():
        raise VerificationError("there are no frozen predictions to complete from")
    if arrays_path.exists() or result_path.exists():
        raise VerificationError("the evaluation already completed; use --verify-from-artifacts")
    started = time.perf_counter()
    receipt1 = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt1.get("stage") != "predictions_frozen":
        raise VerificationError("the receipt is not at the prediction-freeze stage")
    pre = verify_preconditions(require_clean_tree=False)
    features, sealed, _membership = load_holdout_features()
    arrays = _assemble_arrays(
        predictions_path, receipt1["holdout"]["predictions_sha256"], features, sealed
    )
    holdout = {
        **receipt1["holdout"],
        "n_default": int(np.sum(arrays["y"])),
        "prevalence": float(np.mean(arrays["y"])),
    }  # type: ignore[arg-type]
    save_arrays(arrays_path, arrays)
    holdout["arrays_content_sha256"] = content_digest(_npz_content(arrays_path))
    development, validation, _split = load_authorized_frames()
    context = reference_context(development, validation)
    result = _result(
        pre,
        arrays,
        context,
        holdout["predictions_content_sha256"],
        holdout["arrays_content_sha256"],
        CONFIRMATORY_REPLICATES,
    )
    _write_json(result_path, result)
    base = {k: v for k, v in receipt1.items() if k not in ("stage", "recorded_at_utc", "sha256")}
    receipt = _final_receipt(base, holdout, result_path, {}, started)
    receipt["resumed_after_prediction_freeze"] = True
    receipt["sha256"] = _receipt_digest({k: v for k, v in receipt.items() if k != "sha256"})
    _write_json(receipt_path, receipt)
    write_outputs(result, receipt)
    print(f"completed from frozen predictions; receipt sha256={receipt['sha256']}")
    return 0


def verify_from_artifacts(*, regenerate_predictions: bool = False) -> int:
    """Recompute every number from the frozen artifacts and compare with the stored result."""
    predictions_path, arrays_path, receipt_path, result_path = _paths()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    stored = json.loads(result_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    if receipt["sha256"] != _receipt_digest(receipt):
        problems.append("receipt digest does not match its content")
    if sha256_file(predictions_path) != receipt["holdout"]["predictions_sha256"]:
        problems.append("holdout predictions file differs from the frozen digest")
    if (
        content_digest(_npz_content(predictions_path))
        != receipt["holdout"]["predictions_content_sha256"]
    ):
        problems.append("holdout predictions content differs from the frozen digest")
    if content_digest(_npz_content(arrays_path)) != receipt["holdout"]["arrays_content_sha256"]:
        problems.append("evaluation arrays differ from the recorded digest")
    if sha256_file(result_path) != receipt["result_sha256"]:
        problems.append("final_evaluation.json differs from the receipt")
    pre = verify_preconditions(require_clean_tree=False)
    arrays = load_arrays(arrays_path)
    development, validation, _split = load_authorized_frames()
    context = reference_context(development, validation)
    recomputed = _result(
        pre,
        arrays,
        context,
        receipt["holdout"]["predictions_content_sha256"],
        receipt["holdout"]["arrays_content_sha256"],
        stored["confirmatory_family"]["replicates"],
    )
    differences = _differences(
        {k: v for k, v in recomputed.items() if k != "execution"},
        {k: v for k, v in stored.items() if k != "execution"},
    )
    problems += [f"result differs at {d}" for d in differences[:20]]
    if regenerate_predictions:
        development, validation, split = load_authorized_frames()
        reconstruction = reconstruct_frozen(development, validation, split)
        features, _sealed, _membership = load_holdout_features()
        with bounded_threads():
            raw, predictions, _unseen = score_holdout(reconstruction, features)
        frozen = np.load(predictions_path)
        worst = 0.0
        for name, values in predictions.items():
            worst = max(worst, float(np.max(np.abs(values - frozen[f"cand__{name}"]))))
        for name, values in raw.items():
            worst = max(worst, float(np.max(np.abs(values - frozen[f"raw__{name}"]))))
        print(f"regenerated holdout predictions; largest absolute difference {worst:.2e}")
        if worst > 1e-9:
            problems.append("regenerated predictions differ from the frozen predictions")
    if problems:
        print("VERIFICATION FAILED")
        for line in problems:
            print(" -", line)
        return 1
    print(
        f"VERIFIED: recomputed result equals the stored result; receipt sha256={receipt['sha256']}"
    )
    return 0


def render_only() -> int:
    _predictions, _arrays, receipt_path, result_path = _paths()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    write_outputs(result, receipt)
    print("rendered figures, reports, model card, summary and notebook from the stored result")
    return 0


def _parse_arguments(args: list[str]) -> argparse.Namespace:
    """Reject unknown options and answer ``--help`` instead of starting a run."""
    parser = argparse.ArgumentParser(
        prog="python -m credit_risk.holdout.runner",
        description="Final holdout evaluation. With no option it runs the single evaluation, which refuses to run twice.",
    )
    parser.add_argument(
        "--freeze-pre-evaluation",
        action="store_true",
        help="record the amendment and configuration, then stop",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify integrity and reconstruction without reading holdout outcomes",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="with --verify-only, tolerate a dirty working tree",
    )
    parser.add_argument(
        "--verify-from-artifacts",
        action="store_true",
        help="recompute every result from the frozen artifacts and compare",
    )
    parser.add_argument(
        "--regenerate-predictions",
        action="store_true",
        help="with --verify-from-artifacts, also refit the frozen models",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="rebuild figures, reports and notebook from the stored result",
    )
    parser.add_argument(
        "--complete-from-frozen-predictions",
        action="store_true",
        help="finish an interrupted evaluation from frozen predictions",
    )
    return parser.parse_args(args)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    _parse_arguments(args)
    # BLAS and OpenMP pools are bounded for every mode: unbounded matmul crashes numpy on this
    # platform, and the calibrator fits and refits run in the same process.
    with bounded_threads():
        return _dispatch(args)


def _dispatch(args: list[str]) -> int:
    if "--freeze-pre-evaluation" in args:
        return freeze_pre_evaluation()
    if "--verify-only" in args:
        return verify_only(allow_dirty="--allow-dirty" in args)
    if "--verify-from-artifacts" in args:
        return verify_from_artifacts(regenerate_predictions="--regenerate-predictions" in args)
    if "--render-only" in args:
        return render_only()
    if "--complete-from-frozen-predictions" in args:
        return complete_from_frozen_predictions()
    outcome = run_evaluation()
    receipt = outcome["receipt"]
    print(f"evaluation complete; receipt sha256={receipt['sha256']}")  # type: ignore[index]
    print(f"runtime_seconds={receipt['runtime_seconds']['total']:.1f}")  # type: ignore[index]
    print(f"git head={git_state()['head']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
