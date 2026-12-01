"""Write the Phase 6 reports, figures and notebook from the executed results.

``write_outputs`` is called by ``python -m credit_risk.economics.runner``. It reads the saved
validation predictions only to draw the rank-based policy curves. It writes no account-level or
demographic record to a tracked path: the reports contain aggregates only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from credit_risk.economics.fairness_report import build_fairness_report
from credit_risk.economics.figures import save_figures
from credit_risk.economics.protocol import BENCHMARK, PRIMARY
from credit_risk.economics.report import build_report
from credit_risk.economics.study import VALIDATION_ARTIFACT
from credit_risk.paths import artifacts_dir, project_root

REPORT_FILE = "economic_decisions.md"
FAIRNESS_FILE = "fairness_assessment.md"
NOTEBOOK_FILE = "04_economic_decisions.ipynb"


def _notebook_summary(result: dict[str, object]) -> str:
    """The text printed by the notebook's code cell, built from the same result."""
    lines = [str(result["protocol"]["sha256"])]  # type: ignore[index]
    for scenario in result["scenarios"]:  # type: ignore[union-attr]
        policy = scenario["policies"]["rf_economic"]
        lines.append(
            f"{scenario['label']:>6}  threshold={scenario['threshold']:.4f}  "
            f"acceptance={policy['acceptance_rate']:.4f}  "
            f"realized_cost={policy['realized_cost_per_account']:.4f}  "
            f"expected_cost={policy['expected_cost_per_account']:.4f}"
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
                    "result = json.loads(Path('../reports/economic_decisions.json').read_text())\n"
                    "print(result['protocol']['sha256'])\n"
                    "for scenario in result['scenarios']:\n"
                    "    policy = scenario['policies']['rf_economic']\n"
                    "    print(f\"{scenario['label']:>6}  threshold={scenario['threshold']:.4f}  \"\n"
                    "          f\"acceptance={policy['acceptance_rate']:.4f}  \"\n"
                    "          f\"realized_cost={policy['realized_cost_per_account']:.4f}  \"\n"
                    "          f\"expected_cost={policy['expected_cost_per_account']:.4f}\")\n"
                ),
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": _notebook_summary(result)}
                ],
            },
            {"cell_type": "markdown", "metadata": {}, "source": fairness.replace(*fix)},
        ],
    }
    path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")


def write_outputs(result: dict[str, object]) -> list[Path]:
    """Render the figures, the two markdown reports and the notebook."""
    root = project_root()
    saved = np.load(artifacts_dir() / VALIDATION_ARTIFACT)
    predictions = {
        PRIMARY: saved[f"cand__{PRIMARY}"].astype(float),
        BENCHMARK: saved[f"cand__{BENCHMARK}"].astype(float),
    }
    outcome = saved["outcome"].astype(int)
    figures = save_figures(result, predictions, outcome, root / "reports" / "figures")

    report = build_report(result)
    fairness = build_fairness_report(result)
    (root / "reports" / REPORT_FILE).write_text(report, encoding="utf-8")
    (root / "reports" / FAIRNESS_FILE).write_text(fairness, encoding="utf-8")
    notebook = root / "notebooks" / NOTEBOOK_FILE
    notebook.parent.mkdir(parents=True, exist_ok=True)
    _write_notebook(report, fairness, notebook, result)
    return [
        *figures,
        root / "reports" / REPORT_FILE,
        root / "reports" / FAIRNESS_FILE,
        notebook,
    ]
