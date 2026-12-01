"""Regenerate the development-sample model comparison.

Run ``python -m credit_risk.models.report`` from the repository root.
The command checks the workbook and partition digests, writes aggregate
results, and stores account-level out-of-fold probabilities under
``artifacts/``, which is gitignored. It does not read validation or holdout
outcomes and it does not fit a calibrator.

``python -m credit_risk.models.report --refresh-from-artifacts`` does not
train anything. It recomputes the aggregate metrics from the saved
out-of-fold probabilities, refits the cheap unpenalized interpretation
logits, and rewrites the report, figures, and notebook. It exists because an
evaluation metric changed after the study ran.

The workbook loader reads the whole source workbook into memory and then
keeps the development rows. That is the same read-then-restrict design as
the exploratory phase. The separation of partitions is enforced after the
read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.data.credit_cards import (
    PARTITION_ARTIFACT,
    TARGET_COLUMN,
    WORKBOOK_SHA256,
    acquire_raw_files,
    partition_accounts,
    sha256_file,
)
from credit_risk.evaluation.metrics import AVERAGE_PRECISION_DEFINITION, score_bundle
from credit_risk.features.financial import engineer_financial_features
from credit_risk.models.figures import save_figures
from credit_risk.models.narrative import render_report
from credit_risk.models.study import (
    _interpretation,
    grid_boundary_report,
    handoff_selection_fields,
    run_development_study,
)
from credit_risk.paths import artifacts_dir, notebooks_dir, project_root
from credit_risk.resources import DEFAULT_MAX_WORKERS, worker_limit
from credit_risk.splits import IndexSplit
from credit_risk.statistics.development import load_development_frame

__all__ = ["main", "partition_integrity", "refresh_from_artifacts"]

PREDICTION_ARTIFACT = "development_oof_predictions.npz"
PRIMARY_MODELS = (
    "intercept",
    "limit_logit",
    "expanded_logit",
    "random_forest",
    "gradient_boosting",
    "nested_nonlinear",
)
SCORE_KEYS = ("logarithmic_loss", "brier_score", "roc_auc", "average_precision", "at_one_half")


def _parse_arguments(args: list[str]) -> argparse.Namespace:
    """Reject unknown options and answer ``--help`` instead of starting a run."""
    parser = argparse.ArgumentParser(
        prog="python -m credit_risk.models.report",
        description="Phase 4 development cross-validation study (a long run).",
    )
    parser.add_argument(
        "--refresh-from-artifacts",
        action="store_true",
        help="recompute aggregates from the saved out-of-fold predictions; trains nothing",
    )
    return parser.parse_args(args)


def main() -> None:
    _parse_arguments(sys.argv[1:])
    if "--refresh-from-artifacts" in sys.argv[1:]:
        refresh_from_artifacts()
        return
    partition_path = artifacts_dir() / PARTITION_ARTIFACT
    before = partition_path.read_bytes()
    payload = json.loads(before)
    frame, meta = load_development_frame()
    split = IndexSplit(
        tuple(payload["development"]),
        tuple(payload["calibration"]),
        tuple(payload["holdout"]),
    )
    started = time.perf_counter()
    result, probabilities = run_development_study(frame, split)
    result["runtime_seconds"] = time.perf_counter() - started
    result["partition_counts"] = meta
    if partition_path.read_bytes() != before:
        raise RuntimeError("the partition file changed during model development")
    result["integrity"] = partition_integrity(partition_path)
    result["execution"] = {
        "max_workers": worker_limit(),
        "note": (
            f"This run used at most {worker_limit()} workers. The default is {DEFAULT_MAX_WORKERS}, "
            "and `CREDIT_RISK_MAX_WORKERS` overrides it."
        ),
    }
    outcome = frame[TARGET_COLUMN].to_numpy(dtype=int)
    artifact = artifacts_dir() / PREDICTION_ARTIFACT
    np.savez_compressed(artifact, outcome=outcome, **probabilities)
    _write_outputs(result, outcome, probabilities, meta)
    print(
        f"development n={result['sample']['n']} selected={result['selected_procedure']} "
        f"runtime_seconds={result['runtime_seconds']:.1f}"
    )


def partition_integrity(partition_path: Path) -> dict[str, object]:
    """Digest the partition file and compare it with the Phase 2 assignment.

    The Phase 2 rule is ``grouped_split`` on the account identifiers with the
    recorded seed. Only the identifier column of the workbook is read into a
    table here. The assignment is regenerated in memory and compared. The
    stored file is not rewritten.
    """
    payload = json.loads(partition_path.read_text(encoding="utf-8"))
    _zip_path, workbook = acquire_raw_files()
    workbook_sha = sha256_file(workbook)
    identifiers = pd.read_excel(
        workbook, sheet_name="Data", header=None, engine="xlrd", usecols=[0], skiprows=2
    ).iloc[:, 0]
    ids = tuple(int(value) for value in identifiers.tolist())
    expected = partition_accounts(ids, seed=int(payload["seed"]))
    matches = (
        tuple(payload["development"]) == expected.train
        and tuple(payload["calibration"]) == expected.validation
        and tuple(payload["holdout"]) == expected.test
    )
    return {
        "workbook_sha256": workbook_sha,
        "workbook_matches_record": workbook_sha == WORKBOOK_SHA256,
        "partition_sha256": sha256_file(partition_path),
        "partition_embeds_workbook_sha256": payload.get("workbook_sha256") == WORKBOOK_SHA256,
        "matches_phase2_assignment": bool(matches),
        "regenerated_from": "grouped_split on the ID column, seed from the stored file",
        "numpy_recorded_in_partition": payload.get("numpy"),
        "numpy_running": np.__version__,
    }


def refresh_from_artifacts() -> None:
    """Rewrite the aggregates and the report from saved out-of-fold probabilities.

    No model is trained. Metrics that do not depend on the corrected
    definition must reproduce the stored values, otherwise the refresh stops.
    """
    root = project_root()
    result_path = root / "reports" / "model_comparison.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    partition_path = artifacts_dir() / PARTITION_ARTIFACT
    saved = np.load(artifacts_dir() / PREDICTION_ARTIFACT)
    outcome = saved["outcome"].astype(int)
    probabilities = {name: saved[name] for name in (*PRIMARY_MODELS, "fold_id")}
    fold_id = probabilities["fold_id"]
    if outcome.size != int(result["sample"]["n"]) or int(outcome.sum()) != int(
        result["sample"]["n_default"]
    ):
        raise RuntimeError("the saved predictions do not match the stored sample size")

    changed = _refresh_metrics(result, outcome, probabilities, fold_id)
    withheld = _withhold_unrecomputable(result)
    if "metric_refresh" not in result:
        # A second refresh finds nothing left to change, so the first record is kept.
        result["metric_refresh"] = {
            "average_precision": AVERAGE_PRECISION_DEFINITION,
            "recomputed_from": f"artifacts/{PREDICTION_ARTIFACT}",
            "changed_pooled_average_precision": changed,
            "withheld_without_saved_predictions": withheld,
            "summary": _refresh_summary(changed, withheld),
        }

    frame, meta = load_development_frame()
    working = frame.reset_index(drop=True)
    working = pd.concat([working, engineer_financial_features(working)], axis=1)
    refit = _interpretation(working, working[TARGET_COLUMN].to_numpy(dtype=int))
    _verify_unchanged_fits(result["interpretation"], refit)
    result["interpretation"] = refit

    handoff = result["calibration_handoff"]
    families = [
        str(row["parameters"]["kind"]) for row in result["models"]["nested_nonlinear"]["folds"]
    ]
    handoff.update(
        handoff_selection_fields(
            str(result["selected_procedure"]), families, str(handoff["full_sample_estimator"])
        )
    )
    result["protocol"]["average_precision"] = AVERAGE_PRECISION_DEFINITION
    grids = {
        "expanded_logit": [{"C": float(value)} for value in result["grids"]["logistic_C"]],
        "random_forest": result["grids"]["random_forest"],
        "gradient_boosting": result["grids"]["gradient_boosting"],
    }
    result["grid_boundary"] = grid_boundary_report(grids, result["models"])
    result["integrity"] = partition_integrity(partition_path)
    result["execution"] = {
        "max_workers": None,
        "note": (
            "The stored study ran before a worker limit existed. Its random forest used "
            "`n_jobs=-1`, which uses every available core, and its OpenMP threads were not "
            "bounded. Estimators now cap workers at two, and `CREDIT_RISK_MAX_WORKERS` overrides "
            "that. A refit of outer fold 0 for the expanded logit, the random forest, and gradient "
            "boosting under the two-worker limit reproduced the stored out-of-fold probabilities "
            "to within 2.3e-16. "
            "Under the command sandbox of the development environment, the nested-study pytest test first crashed with a segmentation fault. "
            "The same test and the full suite passed when run outside that sandbox. "
            "After the worker cap was added, the sandboxed run instead failed because the joblib loky backend could not count physical cores and its warning was raised as an error by pytest. "
            "With the core count taken from the worker limit (`LOKY_MAX_CPU_COUNT`, set for the process only when unset), the full suite passed both inside and outside the sandbox. "
            "These observations do not establish the root cause of the original segmentation fault. "
            "No operating-system setting was changed."
        ),
    }
    result["partition_counts"] = meta
    _write_outputs(result, outcome, probabilities, meta)
    print(f"refreshed from artifacts; changed pooled average precision for {sorted(changed)}")


def _refresh_metrics(
    result: dict[str, object],
    outcome: np.ndarray,
    probabilities: dict[str, np.ndarray],
    fold_id: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Recompute pooled and per-fold bundles. Only average precision may move."""
    changed: dict[str, dict[str, float]] = {}
    for name in PRIMARY_MODELS:
        block = result["models"][name]
        score = probabilities[name]
        new_oof = score_bundle(outcome, score)
        _assert_same_except_average_precision(block["oof"], new_oof, name)
        if abs(new_oof["average_precision"] - block["oof"]["average_precision"]) > 1e-12:
            changed[name] = {
                "stored": float(block["oof"]["average_precision"]),
                "corrected": float(new_oof["average_precision"]),
            }
        block["oof"] = new_oof
        for row in block["folds"]:
            rows = fold_id == int(row["fold"])
            fresh = score_bundle(outcome[rows], score[rows])
            _assert_same_except_average_precision(row, fresh, f"{name} fold {row['fold']}")
            for key in SCORE_KEYS:
                row[key] = fresh[key]
    return changed


def _assert_same_except_average_precision(
    stored: dict[str, object], fresh: dict[str, object], label: str
) -> None:
    for key in ("logarithmic_loss", "brier_score", "roc_auc"):
        if abs(float(stored[key]) - float(fresh[key])) > 1e-12:
            raise RuntimeError(f"{label}: {key} does not reproduce from the saved predictions")
    if stored["at_one_half"] != fresh["at_one_half"]:
        raise RuntimeError(f"{label}: cutoff counts do not reproduce from the saved predictions")


def _withhold_unrecomputable(result: dict[str, object]) -> list[str]:
    """Blank average precision where predictions were not saved to recompute it."""
    withheld = []
    for section in ("temporal_sensitivity", "exploratory_features"):
        block = result[section]
        if not isinstance(block, dict) or block.get("status") == "not_run":
            continue
        for key in ("logistic", "selected_nonlinear"):
            model = block[key]
            model["oof"]["average_precision"] = None
            for row in model["folds"]:
                row["average_precision"] = None
            model["average_precision_status"] = (
                "withheld: computed with the earlier tie handling, and these predictions were "
                "not saved"
            )
            withheld.append(f"{section}.{key}")
    return withheld


def _refresh_summary(changed: dict[str, dict[str, float]], withheld: list[str]) -> str:
    if changed:
        moved = ", ".join(
            f"`{name}` {values['stored']:.6f} to {values['corrected']:.6f}"
            for name, values in changed.items()
        )
    else:
        moved = "none"
    return (
        "An earlier version of the average-precision function broke ties by row order. "
        "The pooled and per-fold values were recomputed from the saved out-of-fold probabilities, "
        "and the logarithmic loss, Brier score, ROC AUC, and cutoff counts reproduced to within 1e-12. "
        f"Pooled average precision, earlier value to corrected value: {moved}. "
        "The sensitivity analyses did not save their predictions, so their average precision "
        f"is withheld ({len(withheld)} blocks) rather than reported under the earlier tie handling."
    )


def _verify_unchanged_fits(stored: dict[str, object], fresh: dict[str, object]) -> None:
    for key in ("limit_only", "reduced_financial", "exploratory_financial"):
        old, new = stored[key], fresh[key]
        if (
            old["converged"] != new["converged"]
            or abs(float(old["log_likelihood"]) - float(new["log_likelihood"])) > 1e-6
        ):
            raise RuntimeError(f"interpretation fit {key} does not reproduce")
        for left, right in zip(old["coefficients"], new["coefficients"], strict=True):
            if abs(float(left["coefficient"]) - float(right["coefficient"])) > 1e-8:
                raise RuntimeError(f"interpretation coefficient in {key} does not reproduce")
    if fresh["saturated_expanded"]["design_rank"] >= fresh["saturated_expanded"]["n_columns"]:
        raise RuntimeError("the saturated design was expected to be rank deficient")


def _write_outputs(
    result: dict[str, object],
    outcome: np.ndarray,
    probabilities: dict[str, np.ndarray],
    meta: dict[str, object],
) -> None:
    root = project_root()
    report_dir = root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    figures = save_figures(result, outcome, probabilities, report_dir / "figures")
    serializable = _jsonable(result)
    (report_dir / "model_comparison.json").write_text(
        json.dumps(serializable, indent=2),
        encoding="utf-8",
    )
    markdown = render_report(serializable)
    (report_dir / "model_development.md").write_text(markdown, encoding="utf-8")
    _write_notebook(markdown, figures, notebooks_dir() / "02_model_development.ipynb", meta)
    print(f"wrote {len(figures)} figures")


def _write_notebook(
    markdown: str, figures: list[Path], path: Path, meta: dict[str, object]
) -> None:
    image_lines = "\n".join(
        f"![{figure.stem}](../reports/figures/{figure.name})" for figure in figures
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": markdown},
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": (
                    "## Figures\n\nThe images are the development out-of-fold figures written by "
                    "`python -m credit_risk.models.report`.\n\n" + image_lines
                ),
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": 1,
                "source": (
                    "from credit_risk.statistics.development import load_development_frame\n"
                    "frame, meta = load_development_frame()\n"
                    "print(meta['n_development'])\n"
                    "print(sorted(meta))\n"
                ),
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": f"{meta['n_development']}\n{sorted(meta)}\n",
                    }
                ],
            },
        ],
    }
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def _jsonable(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return None
        return number
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"result value of type {type(value)} is not serializable")


if __name__ == "__main__":
    main()
