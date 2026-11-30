"""Figures for the development-sample exploratory report.

Every title names the development partition and its sample size. The
functions draw the supplied aggregates. They do not read validation or
holdout outcomes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from credit_risk.data.credit_cards import BILL_AMOUNTS, PAYMENT_AMOUNTS, REPAYMENT_STATUS
from credit_risk.statistics.development import UTILIZATION_BIN_ORDER

NAVY = "#1f4e79"
RUST = "#b85c38"
SLATE = "#4d4d4d"
GRID = "#d9d9d9"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def _sample_title(ax: Axes, title: str, n: int) -> None:
    ax.set_title(f"{title}\nDevelopment sample, n = {n:,}")


def save_figures(
    result: dict[str, object], frame_columns: dict[str, np.ndarray], directory: Path
) -> list[Path]:
    """Write the report figures and return their paths."""
    _style()
    directory.mkdir(parents=True, exist_ok=True)
    n = int(result["sample"]["n"])
    paths = [
        _distributions(frame_columns, n, directory / "development_financial_distributions.png"),
        _prevalence(result, n, directory / "development_default_prevalence.png"),
        _heatmap(result, n, directory / "development_spearman_heatmap.png"),
        _repayment(result, n, directory / "development_repayment_patterns.png"),
        _information_value(result, n, directory / "development_information_value.png"),
        _effect_sizes(result, n, directory / "development_effect_sizes.png"),
        _utilization(result, n, directory / "development_utilization_default.png"),
    ]
    plt.close("all")
    return paths


def _distributions(columns: dict[str, np.ndarray], n: int, path: Path) -> Path:
    specs = (
        ("LIMIT_BAL", "Credit limit (NT$)"),
        ("BILL_AMT1", "September statement (NT$)"),
        ("PAY_AMT1", "September payment (NT$)"),
        ("utilization_bill_amt1", "September utilization"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    for ax, (key, label) in zip(axes.ravel(), specs, strict=True):
        values = columns[key]
        values = values[np.isfinite(values)]
        low, high = np.quantile(values, [0.01, 0.99])
        shown = values[(values >= low) & (values <= high)]
        ax.hist(shown, bins=30, color=NAVY, edgecolor="white", linewidth=0.3)
        ax.set_xlabel(label)
        ax.set_ylabel("Accounts")
        ax.text(
            0.98,
            0.95,
            f"plotted {len(shown):,} of {len(values):,}\ninside the 1st-99th percentiles",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color=SLATE,
        )
    figure.suptitle(f"Financial distributions, development sample, n = {n:,}", fontsize=13)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    return path


def _prevalence(result: dict[str, object], n: int, path: Path) -> Path:
    rows = list(reversed(result["frequencies"]["PAY_0"]))
    figure, ax = plt.subplots(figsize=(10.2, 6.6))
    y = np.arange(len(rows))
    prevalence = [row["prevalence"] for row in rows]
    low = [max(0.0, row["prevalence"] - row["wilson_low"]) for row in rows]
    high = [max(0.0, row["wilson_high"] - row["prevalence"]) for row in rows]
    ax.barh(y, prevalence, color=NAVY, height=0.72)
    ax.errorbar(prevalence, y, xerr=[low, high], fmt="none", ecolor=RUST, capsize=3, linewidth=1)
    ax.axvline(result["sample"]["prevalence"], color=SLATE, linestyle="--", linewidth=1)
    ax.set_yticks(y, [f"{row['label']} (n={row['n']:,})" for row in rows])
    ax.set_xlabel("Default prevalence")
    ax.set_xlim(0, 1)
    _sample_title(ax, "Next-month default by September repayment code", n)
    figure.text(
        0.01,
        0.005,
        "Wilson 95% intervals. The dashed line is the development prevalence. Codes run from the smallest integer at the top, which is not a verified severity scale.",
        fontsize=8,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, bbox_inches="tight")
    return path


def _heatmap(result: dict[str, object], n: int, path: Path) -> Path:
    variables = result["correlations"]["variables"]
    size = len(variables)
    matrix = np.zeros((size, size))
    lookup = {
        (row["row"], row["column"]): row["value"] for row in result["correlations"]["spearman"]
    }
    for i, row_name in enumerate(variables):
        for j, column_name in enumerate(variables):
            value = lookup[(row_name, column_name)]
            matrix[i, j] = np.nan if value is None else value
    figure, ax = plt.subplots(figsize=(10.2, 8.2))
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(size), [_short(name) for name in variables], rotation=45, ha="right")
    ax.set_yticks(range(size), [_short(name) for name in variables])
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Spearman correlation")
    _sample_title(ax, "Rank correlation of limits, statements, and payments", n)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    return path


def _repayment(result: dict[str, object], n: int, path: Path) -> Path:
    codes = sorted(
        {row["level"] for column in REPAYMENT_STATUS for row in result["frequencies"][column]}
    )
    shares = np.zeros((len(codes), len(REPAYMENT_STATUS)))
    for month, column in enumerate(REPAYMENT_STATUS):
        lookup = {row["level"]: row["share"] for row in result["frequencies"][column]}
        for row_index, code in enumerate(codes):
            shares[row_index, month] = lookup.get(code, 0.0)
    figure, ax = plt.subplots(figsize=(9.5, 5.8))
    image = ax.imshow(
        shares, cmap="Blues", aspect="auto", vmin=0, vmax=max(0.05, float(shares.max()))
    )
    ax.set_xticks(range(len(REPAYMENT_STATUS)), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"])
    ax.set_yticks(range(len(codes)), [str(code) for code in codes])
    ax.set_xlabel("Statement month in 2005")
    ax.set_ylabel("Repayment code")
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Share of development accounts")
    _sample_title(ax, "Repayment-code mix by month", n)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    return path


def _information_value(result: dict[str, object], n: int, path: Path) -> Path:
    rows = sorted(result["information_value"]["primary"], key=lambda row: row["information_value"])
    figure, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.barh(
        [row["variable"] for row in rows], [row["information_value"] for row in rows], color=NAVY
    )
    ax.set_xlabel("Information value, development sample, smoothing 0.5")
    _sample_title(ax, "Exploratory information value of pre-specified encodings", n)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    return path


def _effect_sizes(result: dict[str, object], n: int, path: Path) -> Path:
    rows = list(reversed(result["tests"]["financial_rank"]))
    figure, ax = plt.subplots(figsize=(9.5, 6.2))
    y = np.arange(len(rows))
    delta = [row["cliffs_delta"] for row in rows]
    low = [row["cliffs_delta"] - row["cliffs_low"] for row in rows]
    high = [row["cliffs_high"] - row["cliffs_delta"] for row in rows]
    ax.errorbar(delta, y, xerr=[low, high], fmt="o", color=NAVY, ecolor=RUST, capsize=3)
    ax.axvline(0, color=SLATE, linewidth=1)
    ax.set_yticks(y, [row["variable"] for row in rows])
    ax.set_xlabel("Cliff's delta (positive: default accounts tend to have larger values)")
    _sample_title(ax, "Rank effect sizes with percentile bootstrap 95% intervals", n)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    return path


def _utilization(result: dict[str, object], n: int, path: Path) -> Path:
    lookup = {row["level"]: row for row in result["frequencies"]["utilization_bill_amt1"]}
    rows = [lookup[label] for label in UTILIZATION_BIN_ORDER if label in lookup]
    figure, ax = plt.subplots(figsize=(9.2, 5.2))
    x = np.arange(len(rows))
    prevalence = [row["prevalence"] for row in rows]
    low = [row["prevalence"] - row["wilson_low"] for row in rows]
    high = [row["wilson_high"] - row["prevalence"] for row in rows]
    ax.bar(x, prevalence, color=NAVY, width=0.72)
    ax.errorbar(x, prevalence, yerr=[low, high], fmt="none", ecolor=RUST, capsize=3)
    ax.axhline(result["sample"]["prevalence"], color=SLATE, linestyle="--", linewidth=1)
    ax.set_xticks(x, [f"{row['label']}\nn={row['n']:,}" for row in rows])
    ax.set_ylabel("Default prevalence")
    ax.set_ylim(0, min(1, max(row["wilson_high"] for row in rows) * 1.2))
    _sample_title(ax, "Next-month default by September utilization", n)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    return path


def _short(name: str) -> str:
    replacements = {
        "LIMIT_BAL": "limit",
        **{column: column.replace("BILL_AMT", "bill ") for column in BILL_AMOUNTS},
        **{column: column.replace("PAY_AMT", "pay ") for column in PAYMENT_AMOUNTS},
    }
    return replacements.get(name, name)
