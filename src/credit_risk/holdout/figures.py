"""Figures of the final holdout evaluation.

Every figure is drawn from ``final_evaluation.json`` and, for the curves that need account-level
values (ROC, precision-recall, the validation reliability overlay), from the frozen holdout
arrays and the saved validation predictions. Titles name the sample. Costs are hypothetical cost
units per account with C = 1 and are not profits or losses. Intervals are bootstrap percentile
intervals conditional on fixed predictions, or Wilson intervals where stated.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from credit_risk.calibration.diagnostics import reliability_table
from credit_risk.economics.protocol import BENCHMARK, PRIMARY
from credit_risk.paths import project_root

NAVY = "#1f4e79"
RUST = "#b85c38"
SLATE = "#4d4d4d"
TEAL = "#2f6f6a"
GOLD = "#a67c2d"
PURPLE = "#5c4b7a"
GREY = "#9a9a9a"
VERDICT_COLOR = {"supported": TEAL, "contradicted": RUST, "inconclusive": GREY}

__all__ = ["save_figures"]

MODEL_STYLE = (
    ("random forest (identity)", PRIMARY, NAVY),
    ("logit + isotonic (benchmark)", BENCHMARK, RUST),
)


def save_figures(
    result: dict[str, object],
    holdout: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    directory: Path,
) -> list[Path]:
    """Draw the six figures. ``holdout`` and ``validation`` hold ``y`` and the probabilities."""
    directory.mkdir(parents=True, exist_ok=True)
    return [
        _roc(result, holdout, validation, directory / "holdout_roc_curves.png"),
        _precision_recall(result, holdout, validation, directory / "holdout_precision_recall.png"),
        _reliability(result, holdout, validation, directory / "holdout_reliability.png"),
        _cost_comparison(result, directory / "holdout_cost_comparison.png"),
        _confirmatory(result, directory / "holdout_confirmatory_intervals.png"),
        _fairness(result, directory / "holdout_fairness.png"),
    ]


def _finish(figure, path: Path) -> Path:
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def _metric(result: dict[str, object], model: str, key: str) -> dict[str, object]:
    return result["predictive_performance"]["models"][model]["intervals"][key]  # type: ignore[index]


def _validation_metric(result: dict[str, object], model: str, key: str) -> float:
    return result["comparison_with_earlier_samples"]["holdout_vs_validation"][model][key][  # type: ignore[index]
        "validation"
    ]


def _curves(
    result: dict[str, object],
    holdout: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    path: Path,
    *,
    kind: str,
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for ax, (label, key, color), model in zip(
        axes, MODEL_STYLE, ("random_forest", "logistic_benchmark"), strict=True
    ):
        for sample, data, style, alpha in (
            ("holdout", holdout, "-", 1.0),
            ("validation", validation, "--", 0.55),
        ):
            y, p = data["y"], data[key]
            if kind == "roc":
                x_, y_, _ = roc_curve(y, p)
            else:
                y_, x_, _ = precision_recall_curve(y, p)
            ax.plot(x_, y_, color=color, linestyle=style, alpha=alpha, linewidth=1.8, label=sample)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=GREY, linestyle=":", linewidth=1)
            metric, name = "roc_auc", "AUC"
            ax.set_xlabel("false positive rate (1 - specificity)")
            ax.set_ylabel("true positive rate (sensitivity)")
        else:
            for data in (holdout, validation):
                ax.axhline(float(data["y"].mean()), color=GREY, linestyle=":", linewidth=1)
            metric, name = "average_precision", "AP"
            ax.set_xlabel("recall (sensitivity)")
            ax.set_ylabel("precision")
        est = _metric(result, model, metric)
        val = _validation_metric(result, model, metric)
        ax.set_title(
            f"{label}\nholdout {name} {est['estimate']:.4f} [{est['low']:.4f}, {est['high']:.4f}]; "
            f"validation {val:.4f}",
            fontsize=9.5,
        )
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.legend(loc="lower right" if kind == "roc" else "upper right", fontsize=8.5)
    note = (
        "Holdout 6,000 accounts (solid); validation 6,000 accounts (dashed, already examined). "
        "Bracketed values are 95% bootstrap percentile intervals conditional on fixed predictions."
    )
    if kind == "pr":
        note += " Dotted lines are the sample default prevalences."
    figure.suptitle(
        "Final holdout: " + ("ROC curves" if kind == "roc" else "precision-recall curves")
    )
    figure.text(0.5, 0.005, note, ha="center", fontsize=8, color=SLATE)
    figure.tight_layout(rect=(0, 0.03, 1, 0.96))
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def _roc(result, holdout, validation, path):
    return _curves(result, holdout, validation, path, kind="roc")


def _precision_recall(result, holdout, validation, path):
    return _curves(result, holdout, validation, path, kind="pr")


def _reliability(
    result: dict[str, object],
    holdout: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    path: Path,
) -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), height_ratios=(4, 1))
    calibration = result["calibration"]["models"]  # type: ignore[index]
    for column, (label, key, color), model in zip(
        range(2), MODEL_STYLE, ("random_forest", "logistic_benchmark"), strict=True
    ):
        ax, hist = axes[0, column], axes[1, column]
        table = calibration[model]["reliability"]
        x = np.array([r["mean_predicted"] for r in table])
        y = np.array([r["observed_rate"] for r in table])
        low = np.array([r["observed_low"] for r in table])
        high = np.array([r["observed_high"] for r in table])
        top = float(max(high.max(), x.max())) * 1.08
        ax.plot(
            [0, top], [0, top], color=GREY, linestyle=":", linewidth=1, label="perfect calibration"
        )
        ax.errorbar(
            x,
            y,
            yerr=[y - low, high - y],
            fmt="o-",
            color=color,
            capsize=3,
            linewidth=1.4,
            label="holdout (10 equal-frequency bins, Wilson 95%)",
        )
        vt = reliability_table(validation["y"], validation[key])
        ax.plot(
            [r["mean_predicted"] for r in vt],
            [r["observed_rate"] for r in vt],
            "s--",
            color=color,
            alpha=0.5,
            markersize=4,
            linewidth=1,
            label="validation",
        )
        stats = calibration[model]["intervals"]
        o_e = stats["observed_to_expected"]
        ece = stats["ece_10_quantile"]
        floor = calibration[model]["ece_if_calibrated"]["mean"]
        ax.set_title(
            f"{label}\nO/E {o_e['estimate']:.3f} [{o_e['low']:.3f}, {o_e['high']:.3f}]; "
            f"ECE {ece['estimate']:.4f} (noise floor {floor:.4f})",
            fontsize=9.5,
        )
        ax.set_xlabel("mean predicted probability")
        ax.set_ylabel("observed default rate")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.legend(loc="upper left", fontsize=8)
        hist.hist(holdout[key], bins=40, color=color, alpha=0.75)
        hist.set_xlim(0, top)
        hist.set_xlabel("predicted probability (holdout)")
        hist.set_ylabel("accounts")
    figure.suptitle("Final holdout: reliability of the frozen probabilities")
    figure.text(
        0.5,
        0.005,
        "Wilson intervals treat each bin as independent Bernoulli draws and ignore that the bin "
        "edges come from the same predictions.",
        ha="center",
        fontsize=8,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.96))
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def _series(rows: list[dict[str, object]], key: str = "estimate") -> np.ndarray:
    return np.array([np.nan if r[key] is None else r[key] for r in rows], dtype=float)


def _log_ratio_axis(axis) -> None:
    axis.set_xscale("log")
    ticks = [0.5, 1, 2, 3, 5, 10, 20]
    axis.set_xticks(ticks)
    axis.set_xticklabels([f"{t:g}:1" for t in ticks])
    axis.minorticks_off()
    axis.grid(alpha=0.25, linewidth=0.6)


def _cost_comparison(result: dict[str, object], path: Path) -> Path:
    dense = result["dense_grid"]  # type: ignore[index]
    x = np.array(dense["ratios"])
    family = result["confirmatory_family"]  # type: ignore[index]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    ax = axes[0]
    curves = dense["realized_cost"]
    for name, label, color, style, width in (
        ("accept_all", "accept all", GREY, "--", 1.4),
        ("reject_all", "reject all", GREY, ":", 1.6),
        ("rf_conventional", "random forest, 0.5 cutoff", PURPLE, "-", 1.6),
        ("dev_constant", "development constant policy", SLATE, "-", 2.4),
        ("logit_economic", "logit + isotonic, economic rule", RUST, "-", 1.6),
        ("rf_economic", "random forest, economic rule", NAVY, "-", 2.2),
    ):
        ax.plot(
            x, _series(curves[name]), color=color, linestyle=style, linewidth=width, label=label
        )
    ax.fill_between(
        x,
        _series(curves["rf_economic"], "low"),
        _series(curves["rf_economic"], "high"),
        color=NAVY,
        alpha=0.15,
        linewidth=0,
    )
    for ratio in family["ratios"]:
        ax.axvline(float(ratio.split(":")[0]), color=GOLD, alpha=0.35, linewidth=1)
    _log_ratio_axis(ax)
    ax.set_xlabel("cost ratio L:C (C = 1)")
    ax.set_ylabel("realized hypothetical cost per account")
    ax.set_title("Holdout cost by policy (band: random forest economic rule, 95%)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    ax.axhline(0, color="black", linewidth=0.8)
    for series, label, color in (
        (dense["realized_saving_of_rf_economic_vs_conventional_cutoff"], "vs 0.5 cutoff", PURPLE),
        (
            dense["realized_saving_vs_development_constant"]["rf_economic"],
            "vs development constant",
            SLATE,
        ),
    ):
        ax.plot(x, _series(series), color=color, linewidth=1.8, label=label)
        ax.fill_between(
            x, _series(series, "low"), _series(series, "high"), color=color, alpha=0.15, linewidth=0
        )
    for ratio in family["ratios"]:
        ax.axvline(float(ratio.split(":")[0]), color=GOLD, alpha=0.35, linewidth=1)
    _log_ratio_axis(ax)
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_xlabel("cost ratio L:C (C = 1)")
    ax.set_ylabel("cost saving of the economic rule per account (comparator - economic)")
    ax.set_title(
        "Descriptive saving, 95% bands (gold lines: confirmatory ratios 2:1, 5:1, 10:1)",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left")
    figure.suptitle(
        "Final holdout: hypothetical realized cost (not profit, LGD, EAD or realized savings)"
    )
    figure.text(
        0.5,
        0.005,
        "Bands are 95% paired bootstrap percentile intervals, conditional on fixed predictions, "
        "unadjusted for multiplicity. Only the six comparisons of the confirmatory figure are "
        "pre-specified inferential claims.",
        ha="center",
        fontsize=8,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.95))
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def _confirmatory(result: dict[str, object], path: Path) -> Path:
    family = result["confirmatory_family"]  # type: ignore[index]
    rows = family["comparisons"]
    labels = {
        "conventional_0.5_cutoff": "vs conventional 0.5 cutoff",
        "development_constant_policy": "vs development constant policy",
    }
    figure, ax = plt.subplots(figsize=(10.5, 5.2))
    order = sorted(rows, key=lambda r: (r["ratio"], r["comparator"]))
    for i, row in enumerate(order):
        y = len(order) - 1 - i
        color = VERDICT_COLOR[row["verdict"]]
        a, u = row["adjusted_interval"], row["unadjusted_95_interval"]
        ax.plot([u["low"], u["high"]], [y, y], color=color, linewidth=1.2, alpha=0.6)
        ax.plot([a["low"], a["high"]], [y, y], color=color, linewidth=4.2, solid_capstyle="butt")
        ax.plot(row["difference"], y, "o", color="black", markersize=5)
        ax.text(
            max(a["high"], u["high"]) + 0.01 * (1 + abs(row["difference"])),
            y,
            row["verdict"],
            va="center",
            fontsize=8.5,
            color=color,
        )
    ax.axvline(0, color="black", linewidth=0.9)
    lows = [min(r["adjusted_interval"]["low"], r["unadjusted_95_interval"]["low"]) for r in order]
    highs = [
        max(r["adjusted_interval"]["high"], r["unadjusted_95_interval"]["high"]) for r in order
    ]
    span = max([*highs, 0.0]) - min([*lows, 0.0])
    ax.set_xlim(min([*lows, 0.0]) - 0.03 * span, max([*highs, 0.0]) + 0.22 * span)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(
        [f"{r['label']}  {labels[r['comparator']]}" for r in reversed(order)], fontsize=9
    )
    ax.set_xlabel(
        "economic policy minus comparator, realized cost per account (negative = economic rule cheaper)"
    )
    ax.set_title(
        f"Six confirmatory comparisons on the holdout: Bonferroni {100 * family['individual_level']:.2f}% "
        f"intervals (thick), unadjusted 95% (thin)\n{family['replicates']:,} paired bootstrap replicates, "
        f"seed {family['seed']}, n = {family['n']:,}",
        fontsize=9.5,
    )
    ax.grid(alpha=0.25, linewidth=0.6, axis="x")
    figure.text(
        0.5,
        0.005,
        "Supported: adjusted interval entirely below zero. Contradicted: entirely above zero. Conditional on fixed "
        "predictions; hypothetical costs; one 2005 Taiwanese snapshot.",
        ha="center",
        fontsize=8,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def _fairness(result: dict[str, object], path: Path) -> Path:
    validation = json.loads(
        (project_root() / "reports" / "economic_decisions.json").read_text(encoding="utf-8")
    )["fairness"]
    holdout = result["fairness"]  # type: ignore[index]
    scenario = "5:1"
    attributes = [a for a in ("SEX", "AGE", "EDUCATION", "MARRIAGE") if a in holdout["attributes"]]
    figure, axes = plt.subplots(1, len(attributes), figsize=(19, 5.6), sharey=False)
    for ax, attribute in zip(axes, attributes, strict=True):
        groups_h = {
            g["label"]: g
            for g in holdout["attributes"][attribute]["groups"]
            if g["status"] != "suppressed" and g["kind"] != "undocumented_pooled"
        }
        groups_v = {g["label"]: g for g in validation["attributes"][attribute]["groups"]}
        labels = list(groups_h)
        for i, label in enumerate(labels):
            for offset, source, color, marker in (
                (-0.12, groups_v.get(label), GREY, "s"),
                (0.12, groups_h[label], NAVY, "o"),
            ):
                if not source or source["status"] == "suppressed":
                    continue
                rate = source["scenarios"][scenario]["acceptance_rate"]
                if rate["value"] is None:
                    continue
                ax.errorbar(
                    rate["value"],
                    i + offset,
                    xerr=[[rate["value"] - rate["low"]], [rate["high"] - rate["value"]]],
                    fmt=marker,
                    color=color,
                    capsize=2.5,
                    markersize=5,
                    alpha=0.9 if color == NAVY else 0.65,
                )
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(
            [
                f"{label[:26]}{' †' if groups_h[label]['status'] == 'small' else ''}"
                for label in labels
            ],
            fontsize=8,
        )
        ax.invert_yaxis()
        ax.set_title(attribute, fontsize=10)
        ax.set_xlabel(f"acceptance rate at {scenario} (Wilson 95%)")
        ax.grid(alpha=0.25, linewidth=0.6, axis="x")
    axes[0].plot([], [], "o", color=NAVY, label="holdout")
    axes[0].plot([], [], "s", color=GREY, label="validation")
    axes[0].legend(fontsize=8, loc="lower right")
    figure.suptitle(
        f"Final holdout fairness audit: acceptance rate of the economic rule at {scenario} "
        "(descriptive; audit attributes are not model or policy inputs)"
    )
    figure.text(
        0.5,
        0.005,
        "† group below 200 accounts. Groups below 50 are suppressed. Descriptive: no claim about intent, causation, "
        "or regulatory compliance, and no group-specific threshold.",
        ha="center",
        fontsize=8,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.94))
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path
