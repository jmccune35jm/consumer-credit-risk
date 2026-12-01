"""Write the Phase 7 figures, reports, model card and notebook from the stored results.

``write_outputs`` reads the stored result and receipt, plus the gitignored holdout arrays and the
saved validation predictions to draw the curves. Everything it writes to a tracked path is an
aggregate: no account-level prediction, identifier, demographic record or outcome array.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from credit_risk.economics.fairness_report import build_fairness_report
from credit_risk.economics.protocol import BENCHMARK, PRIMARY
from credit_risk.holdout.figures import save_figures
from credit_risk.holdout.report import build_report
from credit_risk.holdout.scoring import HOLDOUT_ARRAYS_ARTIFACT
from credit_risk.holdout.synthesis import build_model_card, build_research_summary
from credit_risk.paths import artifacts_dir, project_root

REPORT_FILE = "final_evaluation.md"
FAIRNESS_FILE = "holdout_fairness_assessment.md"
SUMMARY_FILE = "research_summary.md"
MODEL_CARD_FILE = "model_card.md"
NOTEBOOK_FILE = "05_final_holdout_evaluation.ipynb"

__all__ = ["load_arrays", "save_arrays", "write_outputs"]


def save_arrays(path: Path, arrays: dict[str, object]) -> None:
    """Flatten the nested evaluation arrays into one gitignored ``.npz``."""
    flat: dict[str, np.ndarray] = {"y": np.asarray(arrays["y"], dtype=np.int64)}
    flat["id"] = np.asarray(arrays["id"], dtype=np.int64)
    for name, values in arrays["p"].items():  # type: ignore[union-attr]
        flat[f"p__{name}"] = np.asarray(values, dtype=np.float64)
    for name, values in arrays["demographics"].items():  # type: ignore[union-attr]
        flat[f"demo__{name}"] = np.asarray(values, dtype=np.int64)
    for name, values in arrays["covariates"].items():  # type: ignore[union-attr]
        flat[f"cov__{name}"] = np.asarray(values, dtype=np.int64)
    np.savez_compressed(path, **flat)


def load_arrays(path: Path | None = None) -> dict[str, object]:
    """Inverse of ``save_arrays``."""
    stored = np.load(path or (artifacts_dir() / HOLDOUT_ARRAYS_ARTIFACT))
    out: dict[str, object] = {
        "y": stored["y"].astype(int),
        "id": stored["id"].astype(int),
        "p": {},
        "demographics": {},
        "covariates": {},
    }
    for key in stored.files:
        prefix, _, name = key.partition("__")
        if prefix == "p":
            out["p"][name] = stored[key].astype(float)  # type: ignore[index]
        elif prefix == "demo":
            out["demographics"][name] = stored[key].astype(int)  # type: ignore[index]
        elif prefix == "cov":
            out["covariates"][name] = stored[key].astype(int)  # type: ignore[index]
    return out


def _validation_curves() -> dict[str, np.ndarray]:
    saved = np.load(artifacts_dir() / "validation_predictions.npz")
    return {
        "y": saved["outcome"].astype(int),
        PRIMARY: saved[f"cand__{PRIMARY}"].astype(float),
        BENCHMARK: saved[f"cand__{BENCHMARK}"].astype(float),
    }


def _notebook_summary(result: dict[str, object]) -> str:
    family = result["confirmatory_family"]  # type: ignore[index]
    lines = [
        f"holdout n={family['n']}  replicates={family['replicates']}  seed={family['seed']}  "
        f"level={family['individual_level']:.6f}"
    ]
    for r in family["comparisons"]:
        lines.append(
            f"{r['id']:<36} diff={r['difference']:+.4f}  "
            f"adjusted=[{r['adjusted_interval']['low']:+.4f}, {r['adjusted_interval']['high']:+.4f}]  "
            f"{r['verdict']}"
        )
    return "\n".join(lines) + "\n"


def _write_notebook(markdown: str, fairness: str, path: Path, result: dict[str, object]) -> None:
    fix = ("](figures/", "](../reports/figures/")
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": markdown.replace(*fix)},
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": 1,
                "source": (
                    "import json\n"
                    "from pathlib import Path\n"
                    "result = json.loads(Path('../reports/final_evaluation.json').read_text())\n"
                    "family = result['confirmatory_family']\n"
                    "print(f\"holdout n={family['n']}  replicates={family['replicates']}  \"\n"
                    "      f\"seed={family['seed']}  level={family['individual_level']:.6f}\")\n"
                    "for r in family['comparisons']:\n"
                    "    a = r['adjusted_interval']\n"
                    "    print(f\"{r['id']:<36} diff={r['difference']:+.4f}  \"\n"
                    "          f\"adjusted=[{a['low']:+.4f}, {a['high']:+.4f}]  {r['verdict']}\")\n"
                ),
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": _notebook_summary(result)}
                ],
            },
            {"cell_type": "markdown", "metadata": {}, "source": fairness.replace(*fix)},
        ],
    }
    path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")


def write_outputs(result: dict[str, object], receipt: dict[str, object]) -> list[Path]:
    """Render the six figures, the reports, the model card, the summary and the notebook.

    The inputs are first normalized through a JSON round trip, which is what the stored result
    and receipt look like, so a full run and a ``--render-only`` run produce identical text.
    """
    result = json.loads(json.dumps(result, sort_keys=True))
    receipt = json.loads(json.dumps(receipt, sort_keys=True))
    root = project_root()
    arrays = load_arrays()
    holdout = {"y": arrays["y"], PRIMARY: arrays["p"][PRIMARY], BENCHMARK: arrays["p"][BENCHMARK]}  # type: ignore[index]
    figures = save_figures(result, holdout, _validation_curves(), root / "reports" / "figures")

    report = build_report(result, receipt)
    fairness = build_fairness_report(result, sample="holdout")
    outputs = {
        root / "reports" / REPORT_FILE: report,
        root / "reports" / FAIRNESS_FILE: fairness,
        root / "reports" / SUMMARY_FILE: build_research_summary(result, receipt),
        root / "reports" / MODEL_CARD_FILE: build_model_card(result, receipt),
    }
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8")
    notebook = root / "notebooks" / NOTEBOOK_FILE
    _write_notebook(report, fairness, notebook, result)
    return [*figures, *outputs, notebook]
