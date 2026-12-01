"""Development out-of-fold figures.

Titles name the development sample. Curves use outer-fold probabilities.
The reliability panel is a binning of those probabilities. It is not a fitted calibrator.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from credit_risk.evaluation.metrics import roc_auc

NAVY = "#1f4e79"
RUST = "#b85c38"
SLATE = "#4d4d4d"
TEAL = "#2f6f6a"
GOLD = "#a67c2d"
PURPLE = "#5c4b7a"
CURVE_COLORS = {
    "intercept": SLATE,
    "limit_logit": GOLD,
    "expanded_logit": NAVY,
    "random_forest": RUST,
    "gradient_boosting": TEAL,
    "nested_nonlinear": PURPLE,
}
CURVE_LABELS = {
    "intercept": "Intercept",
    "limit_logit": "Limit logit",
    "expanded_logit": "Expanded logit",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "nested_nonlinear": "Nested nonlinear",
}

__all__ = ["save_figures"]


def save_figures(
    result: dict[str, object],
    y: np.ndarray,
    probabilities: dict[str, np.ndarray],
    directory: Path,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    n = int(result["sample"]["n"])
    written = [
        _roc(y, probabilities, n, directory / "development_roc_curves.png"),
        _precision_recall(y, probabilities, n, directory / "development_precision_recall.png"),
        _comparison(result, n, directory / "development_model_comparison.png"),
        _reliability(y, probabilities, n, directory / "development_reliability.png"),
    ]
    coefficient_path = directory / "development_logistic_coefficients.png"
    if _coefficients(result, n, coefficient_path):
        written.append(coefficient_path)
    plt.close("all")
    return written


def _roc(y: np.ndarray, probabilities: dict[str, np.ndarray], n: int, path: Path) -> Path:
    figure, ax = plt.subplots(figsize=(7.2, 6.2))
    for name in CURVE_COLORS:
        false_positive, true_positive, _thresholds = roc_curve(y, probabilities[name])
        area = roc_auc(y, probabilities[name])
        ax.plot(
            false_positive,
            true_positive,
            color=CURVE_COLORS[name],
            linewidth=1.8,
            label=f"{CURVE_LABELS[name]} ({area:.3f})",
        )
    ax.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    _title(ax, "ROC curves, development out-of-fold probabilities", n)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _precision_recall(
    y: np.ndarray, probabilities: dict[str, np.ndarray], n: int, path: Path
) -> Path:
    figure, ax = plt.subplots(figsize=(7.2, 6.2))
    prevalence = float(np.mean(y))
    for name in CURVE_COLORS:
        precision, recall, _thresholds = precision_recall_curve(y, probabilities[name])
        ax.plot(
            recall,
            precision,
            color=CURVE_COLORS[name],
            linewidth=1.8,
            label=CURVE_LABELS[name],
            drawstyle="steps-post",
        )
    ax.axhline(prevalence, color=SLATE, linestyle="--", linewidth=1, label="Prevalence")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    _title(ax, "Precision-recall curves, development out-of-fold probabilities", n)
    figure.text(
        0.01,
        0.01,
        "Step curves: tied scores form one operating point, so no precision is interpolated between them.",
        fontsize=8,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _comparison(result: dict[str, object], n: int, path: Path) -> Path:
    figure, ax = plt.subplots(figsize=(8.2, 5.4))
    names = list(CURVE_COLORS)
    losses = []
    low = []
    high = []
    for name in names:
        block = result["models"][name]
        losses.append(float(block["oof"]["logarithmic_loss"]))
        fold_losses = [float(row["logarithmic_loss"]) for row in block["folds"]]
        low.append(min(fold_losses))
        high.append(max(fold_losses))
    y_pos = np.arange(len(names))
    ax.hlines(y_pos, low, high, color=SLATE, linewidth=2)
    ax.scatter(losses, y_pos, color=[CURVE_COLORS[name] for name in names], s=40, zorder=3)
    ax.set_yticks(y_pos, [CURVE_LABELS[name] for name in names])
    ax.set_xlabel("Logarithmic loss")
    _title(ax, "Out-of-fold log loss and the range across folds", n)
    figure.text(
        0.01,
        0.01,
        "The point is the pooled out-of-fold score. The line is the minimum and maximum fold score, not a confidence interval.",
        fontsize=8,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _reliability(y: np.ndarray, probabilities: dict[str, np.ndarray], n: int, path: Path) -> Path:
    figure, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1)
    for name in ("expanded_logit", "nested_nonlinear"):
        predicted, observed = _equal_count_bins(y, probabilities[name], 10)
        ax.plot(predicted, observed, marker="o", color=CURVE_COLORS[name], label=CURVE_LABELS[name])
    ax.set_xlabel("Mean predicted probability in the bin")
    ax.set_ylabel("Observed default frequency")
    ax.set_xlim(0, max(0.6, ax.get_xlim()[1]))
    ax.set_ylim(0, max(0.6, ax.get_ylim()[1]))
    ax.legend(frameon=False)
    _title(ax, "Descriptive reliability, development out-of-fold probabilities", n)
    figure.text(
        0.01,
        0.01,
        "Ten equal-count bins. No calibrator is fit.",
        fontsize=8,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _coefficients(result: dict[str, object], n: int, path: Path) -> bool:
    interpretation = result["interpretation"]
    if not isinstance(interpretation, dict) or interpretation.get("status") == "not_run":
        return False
    for key, title in (
        ("reduced_financial", "Reduced unpenalized logit, odds ratios"),
        ("limit_only", "Limit-only unpenalized logit, odds ratio"),
        ("exploratory_financial", "Exploratory unpenalized logit, odds ratios"),
    ):
        fit = interpretation[key]
        if fit.get("wald_intervals_reported"):
            return _odds_plot(fit, n, path, title)
    return False


def _odds_plot(fit: dict[str, object], n: int, path: Path, title: str) -> bool:
    rows = [row for row in fit["coefficients"] if row["term"] != "intercept"]
    if not rows:
        return False
    rows = rows[:16]
    figure, ax = plt.subplots(figsize=(8.4, 6.4))
    y_pos = np.arange(len(rows))
    odds = [float(row["odds_ratio"]) for row in rows]
    low = [float(row["odds_low"]) for row in rows]
    high = [float(row["odds_high"]) for row in rows]
    ax.hlines(y_pos, low, high, color=RUST, linewidth=1.5)
    ax.scatter(odds, y_pos, color=NAVY, s=28, zorder=3)
    ax.axvline(1.0, color=SLATE, linestyle="--", linewidth=1)
    ax.set_yticks(y_pos, [str(row["term"]) for row in rows])
    ax.set_xlabel("Odds ratio, development-sample maximum likelihood")
    _title(ax, title, n)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return True


def _equal_count_bins(
    y: np.ndarray, probability: np.ndarray, n_bins: int
) -> tuple[list[float], list[float]]:
    order = np.argsort(probability, kind="mergesort")
    edges = np.linspace(0, probability.size, n_bins + 1).astype(int)
    predicted: list[float] = []
    observed: list[float] = []
    for start, end in itertools.pairwise(edges):
        rows = order[start:end]
        if rows.size == 0:
            continue
        predicted.append(float(probability[rows].mean()))
        observed.append(float(y[rows].mean()))
    return predicted, observed


def _title(ax: plt.Axes, text: str, n: int) -> None:
    ax.set_title(f"{text}\nDevelopment sample, n = {n:,}", fontsize=12)
