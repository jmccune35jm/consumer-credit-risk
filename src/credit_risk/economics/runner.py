"""Run the Phase 6 economic decision, sensitivity and fairness study.

``python -m credit_risk.economics.runner`` from the repository root:

1. verifies the approved checkpoint and every digest that the frozen protocol
   pins, and verifies the frozen protocol against the code;
2. loads the saved validation predictions (nothing is refit) and the validation
   demographics, with the holdout dropped at load time;
3. evaluates every policy at every cost ratio with one paired bootstrap;
4. writes ``reports/economic_decisions.json`` and then the reports, figures and
   notebook.

``--render-only`` rebuilds the reports, figures and notebook from the stored
JSON without recomputation. ``--freeze-only`` writes the protocol if absent.
No account-level result is written to a tracked path, and the holdout is not
read, scored, or evaluated.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from credit_risk.economics.protocol import (
    BENCHMARK,
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
    PRIMARY,
    RATIO_GRID,
    freeze_protocol,
)
from credit_risk.economics.study import (
    COST,
    PairedBootstrap,
    calibration_sensitivity_block,
    capacity_block,
    dense_block,
    evaluate_grid,
    fairness_block,
    frontier_block,
    h4_block,
    load_validation_inputs,
    phase5_consistency,
    scenario_block,
    tail_calibration_block,
    tie_block,
    undefined_handling_demo,
    value_block,
    verify_inputs,
)
from credit_risk.paths import project_root
from credit_risk.resources import bounded_threads, worker_limit

__all__ = ["main", "run_study"]

RESULT_FILE = "economic_decisions.json"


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


def run_study() -> dict[str, object]:
    started = time.perf_counter()
    stages: dict[str, float] = {}

    def tick(name: str, since: float) -> float:
        now = time.perf_counter()
        stages[name] = now - since
        return now

    mark = time.perf_counter()
    integrity = verify_inputs()
    protocol_record = freeze_protocol()
    inputs = load_validation_inputs()
    mark = tick("verify_and_load", mark)
    phase5 = json.loads((project_root() / "reports" / "calibration_comparison.json").read_text())

    with bounded_threads():
        y = inputs["y"]
        boot = PairedBootstrap(y.size, N_BOOTSTRAP, BOOTSTRAP_SEED)
        mark = tick("bootstrap_draws", mark)
        store = evaluate_grid(inputs, boot, RATIO_GRID, include_sensitivity=True)
        mark = tick("policy_grid", mark)
        consistency = phase5_consistency(store, phase5)
        scenarios = scenario_block(inputs, store)
        h4 = h4_block(inputs, store)
        value = value_block(inputs, boot, store)
        mark = tick("scenarios_h4_value", mark)
        dense = dense_block(inputs, boot)
        mark = tick("dense_grid", mark)
        frontier = frontier_block(inputs)
        capacity = capacity_block(inputs, boot)
        mark = tick("frontier_and_capacity", mark)
        sensitivity = calibration_sensitivity_block(inputs, store)
        ties = tie_block(inputs)
        tails = tail_calibration_block(inputs, store)
        mark = tick("calibration_sensitivity", mark)
        fairness = fairness_block(inputs, store)
        mark = tick("fairness", mark)

    n = int(y.size)
    result = {
        "phase": 6,
        "status": "executed on the validation sample; the final holdout was not evaluated",
        "protocol": {
            "sha256": protocol_record["sha256"],
            "frozen_at_utc": protocol_record["frozen_at_utc"],
            "economic_results_computed_before_freeze": protocol_record[
                "economic_results_computed_before_freeze"
            ],
            "file": "reports/final_evaluation_protocol.json",
            "validation_outcomes_already_examined": True,
            "classification": protocol_record["protocol"]["status_of_evidence"]["classification"],
        },
        "integrity": integrity,
        "inputs": {
            "n_validation": n,
            "n_default": int(y.sum()),
            "validation_prevalence": float(y.mean()),
            "development_prevalence": inputs["development_prevalence"],
            "n_development": inputs["n_development"],
            "primary_probability": PRIMARY,
            "benchmark_probability": BENCHMARK,
            "cost_if_rejected": COST,
            "alignment": inputs["alignment"],
            "primary_probability_mean": float(inputs["p"][PRIMARY].mean()),
            "benchmark_probability_mean": float(inputs["p"][BENCHMARK].mean()),
        },
        "phase5_consistency": consistency,
        "scenarios": scenarios,
        "h4": h4,
        "value_of_information": value,
        "dense_grid": dense,
        "frontier": frontier,
        "capacity": capacity,
        "calibration_sensitivity": sensitivity,
        "isotonic_ties": ties,
        "tail_calibration": tails,
        "fairness": fairness,
        "undefined_handling": undefined_handling_demo(),
        "bootstrap": {
            "unit": "validation account",
            "replicates": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "interval": "percentile 95%",
            "conditional_on": "fixed predictions, calibrators and thresholds",
        },
        "execution": {
            "max_workers": worker_limit(),
            "stage_seconds": stages,
            "total_seconds": time.perf_counter() - started,
        },
    }
    result = _jsonable(result)
    (project_root() / "reports" / RESULT_FILE).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _parse_arguments(args: list[str]) -> argparse.Namespace:
    """Reject unknown options and answer ``--help`` instead of starting a run."""
    parser = argparse.ArgumentParser(
        prog="python -m credit_risk.economics.runner",
        description="Phase 6 economic decision study on the validation sample.",
    )
    parser.add_argument("--freeze-only", action="store_true", help="freeze the protocol and stop")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="rebuild reports, figures and notebook from the stored JSON",
    )
    parser.add_argument(
        "--json-only", action="store_true", help="write the result JSON without rendering"
    )
    return parser.parse_args(args)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    _parse_arguments(args)
    if "--freeze-only" in args:
        record = freeze_protocol()
        print(f"protocol sha256={record['sha256']}")
        return 0
    if "--render-only" in args:
        from credit_risk.economics.output import write_outputs

        result = json.loads((project_root() / "reports" / RESULT_FILE).read_text())
        write_outputs(result)
        print("rendered reports, figures and notebook from the stored results")
        return 0
    result = run_study()
    if "--json-only" not in args:
        from credit_risk.economics.output import write_outputs

        write_outputs(result)
    print(f"runtime_seconds={result['execution']['total_seconds']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
