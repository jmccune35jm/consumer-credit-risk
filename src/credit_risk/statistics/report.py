"""Regenerate the development-sample report, figures, and notebook.

Run ``python -m credit_risk.statistics.report`` from the repository root
after the locked environment is installed. The command reads the Phase 2
partition file and does not rewrite it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from credit_risk.features.financial import engineer_financial_features
from credit_risk.paths import artifacts_dir, notebooks_dir, project_root
from credit_risk.statistics.development import analyze_development, load_development_frame
from credit_risk.statistics.figures import save_figures
from credit_risk.statistics.narrative import render_report

PARTITION_NAME = "uci350_partition_indices.json"


def _parse_arguments(args: list[str]) -> argparse.Namespace:
    """Reject unknown options and answer ``--help`` instead of starting a run."""
    parser = argparse.ArgumentParser(
        prog="python -m credit_risk.statistics.report",
        description="Regenerate the development-sample exploratory report, figures and notebook.",
    )
    return parser.parse_args(args)


def main() -> None:
    _parse_arguments(sys.argv[1:])
    partition_path = artifacts_dir() / PARTITION_NAME
    before = partition_path.read_bytes()
    frame, meta = load_development_frame()
    result = analyze_development(frame)
    result["partition_counts"] = meta
    if partition_path.read_bytes() != before:
        raise RuntimeError("the partition file changed during exploratory analysis")
    root = project_root()
    report_dir = root / "reports"
    figure_dir = report_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    features = engineer_financial_features(frame)
    columns = {
        "LIMIT_BAL": frame["LIMIT_BAL"].to_numpy(dtype=float),
        "BILL_AMT1": frame["BILL_AMT1"].to_numpy(dtype=float),
        "PAY_AMT1": frame["PAY_AMT1"].to_numpy(dtype=float),
        "utilization_bill_amt1": features["utilization_bill_amt1"].to_numpy(dtype=float),
    }
    figures = save_figures(result, columns, figure_dir)
    payload = _jsonable(result)
    (report_dir / "exploratory_statistics.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    markdown = render_report(payload)
    (report_dir / "exploratory_analysis.md").write_text(markdown, encoding="utf-8")
    _write_notebook(markdown, figures, notebooks_dir() / "01_exploratory_analysis.ipynb", meta)
    sample = payload["sample"]
    print(
        f"development n={sample['n']} defaults={sample['n_default']} "
        f"prevalence={sample['prevalence']:.6f}"
    )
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
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": markdown,
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": (
                    "## Figures\n\nThe images are the development-sample figures written by "
                    "`python -m credit_risk.statistics.report`.\n\n" + image_lines
                ),
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": 1,
                "source": (
                    "from credit_risk.statistics.development import load_development_frame, analyze_development\n"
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
        if not math.isfinite(number):
            return None
        return number
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"result value of type {type(value)} is not serializable")


if __name__ == "__main__":
    main()
