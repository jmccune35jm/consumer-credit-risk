"""Validation calibration figures.

Titles name the validation sample. The reliability panels bin the validation
predictions of a calibrator that was fit on development rows. Observed
frequencies carry Wilson 95% intervals that treat accounts in a bin as
independent. The comparison panel draws paired bootstrap intervals that are
conditional on the fixed predictions.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from credit_risk.calibration.decisions import COST_SCENARIOS, accept_threshold

NAVY = "#1f4e79"
RUST = "#b85c38"
SLATE = "#4d4d4d"
TEAL = "#2f6f6a"
GOLD = "#a67c2d"
PURPLE = "#5c4b7a"

LABELS = {
    "random_forest/identity": "RF raw",
    "random_forest/mixed/logistic": "RF mixed logistic",
    "random_forest/mixed/beta": "RF mixed beta",
    "random_forest/mixed/isotonic": "RF mixed isotonic",
    "random_forest/rfoof/logistic": "RF matched logistic",
    "random_forest/rfoof/beta": "RF matched beta",
    "random_forest/rfoof/isotonic": "RF matched isotonic",
    "expanded_logit/identity": "Logit raw",
    "expanded_logit/oof/logistic": "Logit logistic",
    "expanded_logit/oof/beta": "Logit beta",
    "expanded_logit/oof/isotonic": "Logit isotonic",
}
COLORS = {
    "random_forest/identity": SLATE,
    "random_forest/mixed/logistic": RUST,
    "random_forest/mixed/beta": RUST,
    "random_forest/mixed/isotonic": RUST,
    "random_forest/rfoof/logistic": TEAL,
    "random_forest/rfoof/beta": TEAL,
    "random_forest/rfoof/isotonic": TEAL,
    "expanded_logit/identity": SLATE,
    "expanded_logit/oof/logistic": NAVY,
    "expanded_logit/oof/beta": NAVY,
    "expanded_logit/oof/isotonic": NAVY,
}
N = "Validation sample"


def save_figures(
    result: dict[str, object],
    predictions: dict[str, np.ndarray],
    directory: Path,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = [
        _reliability(result, directory / "validation_reliability.png"),
        _comparison(result, directory / "validation_calibration_comparison.png"),
        _distributions(result, predictions, directory / "validation_probability_distributions.png"),
    ]
    return paths


def _reliability(result: dict[str, object], path: Path) -> Path:
    validation = result["validation"]
    selection = validation["selection"]
    rf_selected = selection["random_forest"]["selected"]
    rf_best = selection["random_forest"]["best_by_loss"]
    logit_selected = selection["expanded_logit"]["selected"]
    panels = [
        (
            "random_forest/identity",
            "Random forest, raw\n"
            + (
                "(selected under the frozen rule)"
                if rf_selected == "random_forest/identity"
                else ""
            ),
        ),
        (rf_best, f"Random forest, best by loss\n{LABELS[rf_best]}"),
        ("expanded_logit/identity", "Expanded logit, raw"),
        (logit_selected, f"Expanded logit, selected\n{LABELS[logit_selected]}"),
    ]
    figure, axes = plt.subplots(
        2, 4, figsize=(15.5, 6.6), gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08}
    )
    limit = 0.0
    for key, _title in panels:
        for row in validation["candidates"][key]["reliability"]:
            limit = max(limit, row["observed_high"], row["mean_predicted"])
    limit = float(np.ceil(limit * 20) / 20)
    for column, (key, title) in enumerate(panels):
        top, bottom = axes[0, column], axes[1, column]
        rows = validation["candidates"][key]["reliability"]
        predicted = np.array([r["mean_predicted"] for r in rows])
        observed = np.array([r["observed_rate"] for r in rows])
        low = np.array([r["observed_low"] for r in rows])
        high = np.array([r["observed_high"] for r in rows])
        counts = [r["n"] for r in rows]
        top.plot([0, limit], [0, limit], color=SLATE, linewidth=1.0, linestyle="--")
        top.errorbar(
            predicted,
            observed,
            yerr=[observed - low, high - observed],
            fmt="o",
            color=COLORS[key] if key != "random_forest/identity" else RUST,
            ecolor=SLATE,
            capsize=2,
            markersize=4.5,
            linewidth=1.0,
        )
        top.set_xlim(0, limit)
        top.set_ylim(0, limit)
        top.set_title(title, fontsize=10)
        top.set_xticklabels([])
        if column == 0:
            top.set_ylabel("Observed default frequency")
        ece = validation["candidates"][key]["ece_10_quantile"]
        top.text(
            0.04,
            0.93,
            f"ECE (10 bins) {ece:.4f}",
            transform=top.transAxes,
            fontsize=8,
            color=SLATE,
        )
        bottom.bar(range(len(counts)), counts, color=SLATE, alpha=0.55)
        bottom.set_xticks(
            range(len(counts)), [f"{p:.2f}" for p in predicted], fontsize=6, rotation=60
        )
        bottom.set_xlabel("Mean predicted probability in bin")
        if column == 0:
            bottom.set_ylabel("Accounts")
        bottom.set_ylim(0, max(counts) * 1.25)
    figure.suptitle(
        f"Reliability, {N} (n = {validation['sample']['n']:,}). Equal-frequency bins, Wilson 95% intervals",
        fontsize=12,
    )
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _comparison(result: dict[str, object], path: Path) -> Path:
    contrasts = [row for row in result["validation"]["contrasts"] if row["kind"] == "vs_raw"]
    ids = [row["a"] for row in contrasts if row["metric"] == "logarithmic_loss"]
    tolerance = float(result["validation"]["selection"]["random_forest"]["tolerance_nats"])
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    for axis, metric, title in (
        (axes[0], "logarithmic_loss", "Log loss minus raw"),
        (axes[1], "brier_score", "Brier score minus raw"),
    ):
        rows = {row["a"]: row for row in contrasts if row["metric"] == metric}
        positions = np.arange(len(ids))[::-1]
        for position, key in zip(positions, ids, strict=True):
            row = rows[key]
            axis.errorbar(
                row["estimate"],
                position,
                xerr=[[row["estimate"] - row["low"]], [row["high"] - row["estimate"]]],
                fmt="o",
                color=COLORS[key],
                capsize=3,
            )
        axis.axvline(0.0, color=SLATE, linewidth=1.0)
        if metric == "logarithmic_loss":
            axis.axvspan(-tolerance, tolerance, color=GOLD, alpha=0.15, label="selection tolerance")
            axis.legend(loc="upper right", fontsize=8, framealpha=0.9)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Difference (negative favors the calibrated probability)")
        axis.set_yticks(positions, [LABELS[key] for key in ids])
    figure.suptitle(
        f"Calibrated versus raw probabilities, {N}. Paired bootstrap 95% intervals, "
        "conditional on fixed predictions",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _distributions(
    result: dict[str, object], predictions: dict[str, np.ndarray], path: Path
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    bins = np.linspace(0.0, 1.0, 51)
    shown = (
        "random_forest/identity",
        "random_forest/mixed/logistic",
        "random_forest/mixed/beta",
        "random_forest/mixed/isotonic",
    )
    styles = {
        "random_forest/identity": (SLATE, "-", 2.2),
        "random_forest/mixed/logistic": (RUST, "-", 1.3),
        "random_forest/mixed/beta": (GOLD, "--", 1.3),
        "random_forest/mixed/isotonic": (TEAL, "-", 1.3),
    }
    for key in shown:
        colour, style, width = styles[key]
        axes[0].hist(
            predictions[key],
            bins=bins,
            histtype="step",
            density=True,
            color=colour,
            linestyle=style,
            linewidth=width,
            label=LABELS[key],
        )
    for loss, cost in COST_SCENARIOS:
        threshold = accept_threshold(loss, cost)
        axes[0].axvline(threshold, color=PURPLE, linewidth=0.8, linestyle=":")
        axes[0].text(
            threshold,
            axes[0].get_ylim()[1] * 0.97,
            f" {loss:g}:1",
            fontsize=7,
            color=PURPLE,
            va="top",
        )
    axes[0].set_xlabel("Predicted probability")
    axes[0].set_ylabel("Density")
    axes[0].set_title(
        "Distribution of predicted probabilities (dotted: accept thresholds)", fontsize=10
    )
    axes[0].legend(fontsize=8)
    raw = predictions["random_forest/identity"]
    order = np.argsort(raw, kind="mergesort")
    axes[1].plot([0, 1], [0, 1], color=SLATE, linewidth=0.8, linestyle="--")
    for key in (*shown[1:], "random_forest/rfoof/isotonic"):
        colour = TEAL if "rfoof" in key else styles[key][0]
        axes[1].plot(
            raw[order],
            predictions[key][order],
            color=colour,
            linestyle=(":" if "rfoof" in key else styles[key][1]),
            linewidth=1.4,
            label=LABELS[key],
        )
    axes[1].set_xlabel("Raw random forest probability")
    axes[1].set_ylabel("Calibrated probability")
    axes[1].set_title("Calibration maps applied to validation scores", fontsize=10)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8, loc="upper left")
    figure.suptitle(f"Predicted probability distributions and maps, {N}", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path
