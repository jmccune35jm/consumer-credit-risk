"""Run the Phase 5 calibration study.

``python -m credit_risk.calibration.runner`` from the repository root:

1. verifies the approved checkpoint, workbook, partition and out-of-fold digests;
2. verifies the frozen protocol against the code, writing it first if absent;
3. fits every candidate calibrator on development out-of-fold predictions;
4. refits the two frozen estimators on the development rows, checks that the
   random forest reproduces the stored Phase 4 refit, and scores the
   validation features;
5. evaluates every candidate on validation, selects under the frozen rule,
   and writes the aggregate JSON, report, figures and notebook.

Account-level probabilities, outcomes and isotonic knots are written to
``artifacts/``, which is gitignored. The holdout is dropped at load time.

``--from-artifacts`` skips the refit and rebuilds the aggregates, figures and
report from the saved validation predictions and development out-of-fold
predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from credit_risk.calibration.calibrators import IsotonicCalibrator
from credit_risk.calibration.decisions import COST_SCENARIOS, decision_costs, scenario_label
from credit_risk.calibration.diagnostics import calibration_summary
from credit_risk.calibration.study import (
    CANDIDATES,
    FROZEN_FOREST,
    FROZEN_LOGIT_C,
    IDENTITY_OF,
    N_BOOTSTRAP,
    SELECTION_TOLERANCE,
    bootstrap_replicates,
    candidate_metrics,
    crossfit_development,
    ece_if_calibrated,
    fit_candidate_calibrators,
    fit_frozen_models,
    frame_summary,
    freeze_protocol,
    interval,
    load_authorized_frames,
    load_development_predictions,
    score_frozen_models,
    select_candidate,
    verify_artifacts,
)
from credit_risk.data.credit_cards import TARGET_COLUMN
from credit_risk.evaluation.metrics import logarithmic_loss
from credit_risk.paths import artifacts_dir, project_root
from credit_risk.resources import worker_limit

__all__ = ["main", "run_study"]

VALIDATION_ARTIFACT = "validation_predictions.npz"
KNOT_ARTIFACT = "calibration_isotonic_knots.npz"
RESULT_FILE = "calibration_comparison.json"
CONTRAST_METRICS = (
    "logarithmic_loss",
    "brier_score",
    "roc_auc",
    "average_precision",
    "ece_10_quantile",
)


def _jsonable(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def run_study(*, from_artifacts: bool = False) -> dict[str, object]:
    started = time.perf_counter()
    stages: dict[str, float] = {}

    def tick(name: str, since: float) -> float:
        now = time.perf_counter()
        stages[name] = now - since
        return now

    mark = time.perf_counter()
    integrity = verify_artifacts()
    protocol_record = freeze_protocol()
    oof, y_dev, fold = load_development_predictions()
    mark = tick("verify_and_load_development", mark)

    calibrators = fit_candidate_calibrators(oof, y_dev)
    development = _development_block(oof, y_dev, fold, calibrators)
    mark = tick("fit_calibrators_and_development_diagnostics", mark)

    if from_artifacts:
        saved = np.load(artifacts_dir() / VALIDATION_ARTIFACT)
        y_val = saved["outcome"].astype(int)
        raw = {name: saved[f"raw__{name}"] for name in ("random_forest", "expanded_logit")}
        frozen_fit = json.loads((project_root() / "reports" / RESULT_FILE).read_text())[
            "frozen_fit"
        ]
        validation_sample = json.loads((project_root() / "reports" / RESULT_FILE).read_text())[
            "validation"
        ]["sample"]
    else:
        dev_frame, val_frame, split = load_authorized_frames()
        mark = tick("load_authorized_partitions", mark)
        design, models, insample = fit_frozen_models(dev_frame, split)
        y_fit = dev_frame[TARGET_COLUMN].to_numpy(dtype=int)
        stored = json.loads((project_root() / "reports" / "model_comparison.json").read_text())[
            "calibration_handoff"
        ]
        apparent = logarithmic_loss(y_fit, insample["random_forest"])
        difference = abs(apparent - float(stored["apparent_insample_logarithmic_loss"]))
        if difference > 1e-9:
            raise RuntimeError("the refit random forest does not reproduce the Phase 4 refit")
        raw = score_frozen_models(design, models, val_frame)
        y_val = val_frame[TARGET_COLUMN].to_numpy(dtype=int)
        validation_sample = frame_summary(val_frame)
        validation_sample["unseen_category_rows"] = design.unseen_category_rows(
            val_frame.reset_index(drop=True)
        )
        frozen_fit = {
            "random_forest": {
                **FROZEN_FOREST,
                "apparent_insample_logarithmic_loss": apparent,
                "stored_phase4_apparent_insample_logarithmic_loss": float(
                    stored["apparent_insample_logarithmic_loss"]
                ),
                "reproduces_phase4_refit": True,
                "absolute_difference": difference,
            },
            "expanded_logit": {
                "C": FROZEN_LOGIT_C,
                "apparent_insample_logarithmic_loss": logarithmic_loss(
                    y_fit, insample["expanded_logit"]
                ),
            },
            "insample_probability_quantiles": {
                name: _quantiles(insample[name]) for name in ("random_forest", "expanded_logit")
            },
        }
        mark = tick("refit_frozen_models_and_score_validation", mark)

    predictions = {
        c.identifier: calibrators[c.identifier].predict(raw[c.model]) for c in CANDIDATES
    }
    metrics = {name: candidate_metrics(y_val, p) for name, p in predictions.items()}
    mark = tick("validation_metrics", mark)

    replicates = bootstrap_replicates(y_val, predictions)
    mark = tick("paired_bootstrap", mark)

    intervals = {
        name: {key: interval(values) for key, values in block.items()}
        for name, block in replicates.items()
    }
    contrasts = _contrasts(metrics, replicates)
    selection = _selection(metrics)
    h3 = _h3(y_val, predictions, metrics, replicates, selection)
    mechanics = _isotonic_ties(metrics)
    handoff = _handoff_record(selection)
    mark = tick("summaries", mark)

    if not from_artifacts:
        _write_artifacts(y_val, raw, predictions, calibrators)

    result = {
        "phase": 5,
        "protocol_sha256": protocol_record["sha256"],
        "protocol_frozen_at_utc": protocol_record["frozen_at_utc"],
        "integrity": integrity,
        "development": development,
        "frozen_fit": frozen_fit,
        "validation": {
            "sample": validation_sample,
            "raw_probability_quantiles": {name: _quantiles(raw[name]) for name in raw},
            "candidates": {
                name: {
                    **metrics[name],
                    "ece_if_calibrated": ece_if_calibrated(predictions[name]),
                    "intervals": intervals[name],
                    "parameters": calibrators[name].parameters(),
                }
                for name in predictions
            },
            "contrasts": contrasts,
            "selection": selection,
            "h3": h3,
            "isotonic_ties": mechanics,
        },
        "handoff": handoff,
        "post_run_additions": [
            "ece_if_calibrated: simulated ECE of exactly calibrated predictions, descriptive",
            "h3.descriptive_expanded_logit_candidates: the H3 comparison for benchmark candidates",
            "scenario fields mean_predicted_among_accepted and expected_false_accept: "
            "descriptive decomposition of the expected-versus-realized cost gap",
        ],
        "bootstrap": {
            "replicates": N_BOOTSTRAP,
            "seed": protocol_record["protocol"]["bootstrap"]["seed"],
        },
        "execution": {
            "max_workers": worker_limit(),
            "from_artifacts": from_artifacts,
            "stage_seconds": stages,
            "total_seconds": time.perf_counter() - started,
        },
    }
    result = _jsonable(result)
    result_path = project_root() / "reports" / RESULT_FILE
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _quantiles(values: np.ndarray) -> dict[str, float]:
    keys = ("q01", "q10", "q25", "q50", "q75", "q90", "q99")
    cuts = np.quantile(values, [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    return dict(zip(keys, map(float, cuts), strict=True))


def _development_block(
    oof: dict[str, np.ndarray],
    y_dev: np.ndarray,
    fold: np.ndarray,
    calibrators: dict[str, object],
) -> dict[str, object]:
    sources = {
        key: {
            "n": int(y_dev.size),
            "n_default": int(y_dev.sum()),
            "logarithmic_loss": logarithmic_loss(y_dev, oof[key]),
            "quantiles": _quantiles(oof[key]),
            **calibration_summary(y_dev, oof[key]),
        }
        for key in oof
    }
    return {
        "oof_sources": sources,
        "calibrator_parameters": {name: calibrators[name].parameters() for name in calibrators},
        "crossfit": crossfit_development(oof, y_dev, fold),
        "note": (
            "Calibrators are fit on the pooled development out-of-fold predictions. "
            "The cross-fit block fits on four outer folds and scores the fifth. It is descriptive "
            "and does not select a calibrator."
        ),
    }


def _contrasts(
    metrics: dict[str, dict[str, object]], replicates: dict[str, dict[str, np.ndarray]]
) -> list[dict[str, object]]:
    pairs: list[tuple[str, str, str]] = []
    for candidate in CANDIDATES:
        if candidate.method != "identity":
            pairs.append((candidate.identifier, IDENTITY_OF[candidate.model], "vs_raw"))
    for method in ("logistic", "beta", "isotonic"):
        pairs.append(
            (
                f"random_forest/mixed/{method}",
                f"random_forest/rfoof/{method}",
                "mixed_minus_family_matched",
            )
        )
    rows: list[dict[str, object]] = []
    scenario_keys = [f"cost_{scenario_label(loss, cost)}" for loss, cost in COST_SCENARIOS]
    for a, b, kind in pairs:
        for key in (*CONTRAST_METRICS, *scenario_keys):
            if key.startswith("cost_"):
                index = scenario_keys.index(key)
                estimate = float(
                    metrics[a]["scenarios"][index]["realized_cost_per_account"]
                ) - float(metrics[b]["scenarios"][index]["realized_cost_per_account"])
            else:
                estimate = float(metrics[a][key]) - float(metrics[b][key])
            band = interval(replicates[a][key] - replicates[b][key])
            rows.append(
                {
                    "kind": kind,
                    "a": a,
                    "b": b,
                    "metric": key,
                    "estimate": estimate,
                    "low": band["low"],
                    "high": band["high"],
                    "se": band["se"],
                }
            )
    return rows


def _selection(metrics: dict[str, dict[str, object]]) -> dict[str, object]:
    def rows(model: str) -> list[dict[str, object]]:
        return [
            {
                "id": c.identifier,
                "method": c.method,
                "source": c.source,
                "loss": metrics[c.identifier]["logarithmic_loss"],
            }
            for c in CANDIDATES
            if c.model == model
        ]

    primary = select_candidate(rows("random_forest"), SELECTION_TOLERANCE)
    benchmark = select_candidate(rows("expanded_logit"), SELECTION_TOLERANCE)
    return {
        "random_forest": {
            **primary,
            "losses": {r["id"]: r["loss"] for r in rows("random_forest")},
        },
        "expanded_logit": {
            **benchmark,
            "losses": {r["id"]: r["loss"] for r in rows("expanded_logit")},
        },
        "caveat": (
            "The selection used these validation rows. The selected candidate's validation "
            "metrics are optimistic and are not an independent performance estimate."
        ),
    }


def _h3(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    metrics: dict[str, dict[str, object]],
    replicates: dict[str, dict[str, np.ndarray]],
    selection: dict[str, object],
) -> dict[str, object]:
    raw_id = IDENTITY_OF["random_forest"]
    logit_raw_id = IDENTITY_OF["expanded_logit"]
    selected = str(selection["random_forest"]["selected"])
    labels = [scenario_label(loss, cost) for loss, cost in COST_SCENARIOS]

    def compare(candidate: str, raw_id: str = raw_id) -> list[dict[str, object]]:
        out = []
        for index, label in enumerate(labels):
            loss, cost = COST_SCENARIOS[index]
            key = f"cost_{label}"
            band = interval(replicates[candidate][key] - replicates[raw_id][key])
            estimate = float(
                metrics[candidate]["scenarios"][index]["realized_cost_per_account"]
            ) - float(metrics[raw_id]["scenarios"][index]["realized_cost_per_account"])
            if candidate == raw_id:
                verdict = "not applicable: the selected candidate is the raw probability"
            elif band["high"] < 0.0:
                verdict = "improves"
            elif band["low"] > 0.0:
                verdict = "worsens"
            else:
                verdict = "no distinguishable difference"
            raw_decisions = decision_costs(y, predictions[raw_id], loss, cost)["accept"]
            new_decisions = decision_costs(y, predictions[candidate], loss, cost)["accept"]
            out.append(
                {
                    "scenario": label,
                    "cost_difference_per_account": estimate,
                    "low": band["low"],
                    "high": band["high"],
                    "verdict": verdict,
                    "decisions_changed": int(np.count_nonzero(raw_decisions != new_decisions)),
                }
            )
        return out

    primary = compare(selected)
    tally = {}
    for row in primary:
        tally[row["verdict"]] = tally.get(row["verdict"], 0) + 1
    all_candidates = {
        c.identifier: compare(c.identifier)
        for c in CANDIDATES
        if c.model == "random_forest" and c.method != "identity"
    }
    reference = []
    for index, label in enumerate(labels):
        loss, cost = COST_SCENARIOS[index]
        accept_all = float(((y == 1) * loss).mean())
        reject_all = float(((y == 0) * cost).mean())
        reference.append(
            {
                "scenario": label,
                "accept_all_cost_per_account": accept_all,
                "reject_all_cost_per_account": reject_all,
            }
        )
    return {
        "selected_candidate": selected,
        "selected_is_raw": selected == raw_id,
        "primary_comparison": primary,
        "tally": tally,
        "descriptive_all_random_forest_candidates": all_candidates,
        "descriptive_expanded_logit_candidates": {
            c.identifier: compare(c.identifier, logit_raw_id)
            for c in CANDIDATES
            if c.model == "expanded_logit" and c.method != "identity"
        },
        "reference_policies": reference,
        "note": (
            "A strictly increasing calibration map changes decisions only by moving the cutoff on "
            "the raw score. The comparison therefore measures the effect of that moved cutoff."
        ),
    }


def _isotonic_ties(metrics: dict[str, dict[str, object]]) -> dict[str, object]:
    out = {}
    for c in CANDIDATES:
        if c.method == "isotonic":
            out[c.identifier] = {
                "raw_distinct": metrics[IDENTITY_OF[c.model]]["ties"]["n_distinct"],
                "calibrated": metrics[c.identifier]["ties"],
                "raw_auc": metrics[IDENTITY_OF[c.model]]["roc_auc"],
                "calibrated_auc": metrics[c.identifier]["roc_auc"],
            }
    return out


def _handoff_record(selection: dict[str, object]) -> dict[str, object]:
    chosen = str(selection["random_forest"]["selected"])
    benchmark = str(selection["expanded_logit"]["selected"])
    raw = chosen == IDENTITY_OF["random_forest"]
    return {
        "frozen_model": {"estimator": "random_forest", **FROZEN_FOREST, "class_weight": None},
        "selected_calibrator": chosen,
        "selected_is_identity": raw,
        "selected_note": (
            "No calibration: the raw random forest probability. All candidate calibrators were "
            "within the pre-specified tolerance of the best, so the frozen rule chose the simplest."
            if raw
            else "Calibrator fit on development out-of-fold predictions."
        ),
        "benchmark_model": {"estimator": "expanded_logit", "C": FROZEN_LOGIT_C},
        "benchmark_calibrator": benchmark,
        "holdout_procedure": (
            "refit on the development sample, apply the selected calibrator fit on development "
            "out-of-fold predictions; no refit on validation"
        ),
        "recommended_strategy": (
            "Use the raw random forest probability with the constant-cost rule p <= C / (L + C) "
            "across a grid of hypothetical L:C ratios, not a single scenario. Fix each scenario's "
            "threshold on the development-fitted score before the holdout, and report realized and "
            "expected cost with bootstrap intervals and against accept-all, reject-all and the 0.5 "
            "cutoff (H4). Treat logistic and beta recalibration as a threshold-sensitivity check, "
            "pay particular attention to the high-L region where the accepted group is a "
            "low-probability tail and expected cost overstates realized cost, and do not use "
            "isotonic probabilities for threshold decisions because they create large ties."
        ),
    }


def _write_artifacts(
    y_val: np.ndarray,
    raw: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    calibrators: dict[str, object],
) -> None:
    arrays: dict[str, np.ndarray] = {"outcome": y_val}
    arrays.update({f"raw__{name}": values for name, values in raw.items()})
    arrays.update({f"cand__{name}": values for name, values in predictions.items()})
    np.savez_compressed(artifacts_dir() / VALIDATION_ARTIFACT, **arrays)
    knots: dict[str, np.ndarray] = {}
    for name, calibrator in calibrators.items():
        if isinstance(calibrator, IsotonicCalibrator):
            x, y = calibrator.knots()
            knots[f"{name}__x"] = x
            knots[f"{name}__y"] = y
    np.savez_compressed(artifacts_dir() / KNOT_ARTIFACT, **knots)


def _parse_arguments(args: list[str]) -> argparse.Namespace:
    """Reject unknown options and answer ``--help`` instead of starting a run."""
    parser = argparse.ArgumentParser(
        prog="python -m credit_risk.calibration.runner",
        description="Phase 5 calibration study on the validation sample.",
    )
    parser.add_argument(
        "--from-artifacts",
        action="store_true",
        help="rebuild from the saved validation predictions",
    )
    parser.add_argument("--freeze-only", action="store_true", help="freeze the protocol and stop")
    return parser.parse_args(args)


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    _parse_arguments(arguments)
    from_artifacts = "--from-artifacts" in arguments
    if "--freeze-only" in arguments:
        record = freeze_protocol()
        print(f"protocol frozen at {record['frozen_at_utc']} sha256={record['sha256']}")
        return
    result = run_study(from_artifacts=from_artifacts)
    selection = result["validation"]["selection"]["random_forest"]
    print(
        f"selected={selection['selected']} runtime_seconds={result['execution']['total_seconds']:.1f}"
    )
    _build_outputs(result)


def _build_outputs(result: dict[str, object]) -> None:
    from credit_risk.calibration.output import write_outputs

    write_outputs(result)


if __name__ == "__main__":
    main()
