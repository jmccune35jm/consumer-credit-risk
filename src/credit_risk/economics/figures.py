"""Phase 6 validation figures.

Every figure is drawn from the executed results (``economic_decisions.json``)
and, for the rank curves, from the saved validation predictions. Titles name
the validation sample. Intervals are paired bootstrap percentile intervals that
are conditional on fixed predictions, or Wilson intervals where stated. Costs
are hypothetical cost units per account with ``C = 1``. Nothing is an observed
profit or loss.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from credit_risk.economics.protocol import BENCHMARK, PRIMARY, RATIO_GRID
from credit_risk.economics.study import rank_curve

NAVY = "#1f4e79"
RUST = "#b85c38"
SLATE = "#4d4d4d"
TEAL = "#2f6f6a"
GOLD = "#a67c2d"
PURPLE = "#5c4b7a"
GREY = "#9a9a9a"
N = "Validation sample"
SCENARIO_COLORS = {"1:1": NAVY, "2:1": TEAL, "5:1": GOLD, "10:1": RUST}

__all__ = ["save_figures"]


def save_figures(
    result: dict[str, object],
    predictions: dict[str, np.ndarray],
    outcome: np.ndarray,
    directory: Path,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return [
        _cost_curves(result, directory / "validation_cost_curves.png"),
        _frontier(result, predictions, outcome, directory / "validation_policy_frontier.png"),
        _sensitivity(result, directory / "validation_acceptance_sensitivity.png"),
        _value(result, directory / "validation_value_of_information.png"),
        _fairness(result, directory / "validation_fairness.png"),
    ]


def _series(rows: list[dict[str, object]], key: str = "estimate") -> np.ndarray:
    return np.array([np.nan if r[key] is None else r[key] for r in rows], dtype=float)


def _band(axis, x, rows, color, label, linestyle="-", alpha=0.18):
    est, low, high = _series(rows), _series(rows, "low"), _series(rows, "high")
    axis.plot(x, est, color=color, linestyle=linestyle, linewidth=1.8, label=label)
    axis.fill_between(x, low, high, color=color, alpha=alpha, linewidth=0)


def _log_ratio_axis(axis) -> None:
    axis.set_xscale("log")
    ticks = [0.5, 1, 2, 3, 5, 10, 20]
    axis.set_xticks(ticks)
    axis.set_xticklabels([f"{t:g}:1" for t in ticks])
    axis.minorticks_off()
    axis.grid(alpha=0.25, linewidth=0.6)


def _cost_curves(result: dict[str, object], path: Path) -> Path:
    dense = result["dense_grid"]
    x = np.array(dense["ratios"])
    pi_dev = result["inputs"]["development_prevalence"]
    indifference = (1.0 - pi_dev) / pi_dev
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    ax = axes[0]
    curves = dense["realized_cost"]
    ax.plot(x, _series(curves["accept_all"]), color=GREY, linestyle="--", label="accept all")
    ax.plot(x, _series(curves["reject_all"]), color=GREY, linestyle=":", label="reject all")
    ax.plot(x, _series(curves["rf_conventional"]), color=PURPLE, label="random forest, 0.5 cutoff")
    ax.plot(
        x,
        _series(curves["dev_constant"]),
        color=SLATE,
        linewidth=2.2,
        alpha=0.7,
        label="development constant policy",
    )
    _band(ax, x, curves["logit_economic"], NAVY, "logistic benchmark, economic rule")
    _band(ax, x, curves["rf_economic"], RUST, "random forest, economic rule")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Realized hypothetical cost per account (C = 1)")
    ax.set_title(
        "Realized cost by policy\n(accept-all and the 0.5 cutoff leave the frame at high ratios)",
        fontsize=10,
    )
    ax.legend(fontsize=7.5, loc="lower right")
    _log_ratio_axis(ax)
    ax.set_xlabel("Cost ratio L : C")

    ax = axes[1]
    _band(
        ax,
        x,
        dense["realized_saving_of_rf_economic_vs_conventional_cutoff"],
        PURPLE,
        "vs random forest 0.5 cutoff",
    )
    _band(
        ax,
        x,
        dense["realized_saving_vs_development_constant"]["rf_economic"],
        RUST,
        "vs development constant policy",
    )
    ax.axhline(0, color=SLATE, linewidth=0.8)
    ax.axvline(indifference, color=GREY, linestyle=":", linewidth=1.0)
    ax.text(
        indifference * 1.04,
        0.03,
        "constant policy\nswitches",
        fontsize=7.5,
        color=SLATE,
        transform=ax.get_xaxis_transform(),
    )
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_ylim(-0.01, None)
    ax.set_ylabel("Cost reduction of the economic rule (symlog)")
    ax.set_title(
        "Realized cost reduction, random forest economic rule\n95% paired bootstrap bands",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left")
    _log_ratio_axis(ax)
    ax.set_xlabel("Cost ratio L : C")

    ax = axes[2]
    scenarios = result["scenarios"]
    sx = np.array([s["ratio"] for s in scenarios])
    realized = [s["policies"]["rf_economic"]["realized_cost_interval"] for s in scenarios]
    expected = np.array(
        [s["policies"]["rf_economic"]["expected_cost_per_account"] for s in scenarios]
    )
    est = np.array([r["estimate"] for r in realized])
    low = np.array([r["low"] for r in realized])
    high = np.array([r["high"] for r in realized])
    ax.errorbar(
        sx,
        est,
        yerr=[est - low, high - est],
        fmt="o-",
        color=RUST,
        capsize=3,
        label="realized (95% interval)",
    )
    ax.plot(sx, expected, "s--", color=NAVY, label="expected under the model's probabilities")
    ax.set_ylabel("Cost per account (C = 1)")
    ax.set_title(
        "Random forest economic rule:\nexpected versus realized cost at the ten ratios", fontsize=10
    )
    ax.legend(fontsize=8, loc="upper left")
    _log_ratio_axis(ax)
    ax.set_xlabel("Cost ratio L : C")
    figure.suptitle(f"{N}: economic cost curves under hypothetical decision costs", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _frontier(
    result: dict[str, object],
    predictions: dict[str, np.ndarray],
    outcome: np.ndarray,
    path: Path,
) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    show = (1.0, 2.0, 5.0, 10.0)
    colors = {1.0: NAVY, 2.0: TEAL, 5.0: GOLD, 10.0: RUST}
    rf = rank_curve(outcome, predictions[PRIMARY], RATIO_GRID)
    lg = rank_curve(outcome, predictions[BENCHMARK], RATIO_GRID)
    scenarios = result["scenarios"]

    ax = axes[0]
    keep = rf["acceptance_rate"] >= 0.05
    ax.plot(
        rf["acceptance_rate"][keep],
        rf["observed_default_rate"][keep],
        color=RUST,
        label="observed, random forest",
    )
    ax.plot(
        rf["acceptance_rate"][keep],
        rf["expected_default_rate"][keep],
        color=RUST,
        linestyle="--",
        label="expected (mean predicted), random forest",
    )
    keep = lg["acceptance_rate"] >= 0.05
    ax.plot(
        lg["acceptance_rate"][keep],
        lg["observed_default_rate"][keep],
        color=NAVY,
        label="observed, isotonic logistic benchmark",
    )
    for s in scenarios:
        pol = s["policies"]["rf_economic"]
        if pol["default_rate_among_accepted"] is not None:
            ax.plot(
                pol["acceptance_rate"],
                pol["default_rate_among_accepted"],
                "o",
                color=SLATE,
                markersize=4,
            )
            ax.annotate(
                s["label"],
                (pol["acceptance_rate"], pol["default_rate_among_accepted"]),
                fontsize=7,
                xytext=(3, -9),
                textcoords="offset points",
            )
    ax.set_xlabel("Acceptance rate (accept the lowest probabilities first)")
    ax.set_ylabel("Default prevalence among accepted accounts")
    ax.set_title(
        "Acceptance rate versus default prevalence\ndots: economic thresholds of the ten ratios",
        fontsize=10,
    )
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25, linewidth=0.6)

    ax = axes[1]
    hindsight = {h["ratio"]: h for h in result["frontier"]["hindsight_exploratory"]}
    for ratio in show:
        key = f"cost_{ratio:g}"
        ax.plot(rf["acceptance_rate"], rf[key], color=colors[ratio], label=f"{ratio:g}:1")
        h = hindsight[ratio]
        ax.plot(
            h["analytic_acceptance_rate"],
            h["analytic_realized_cost"],
            "o",
            color=colors[ratio],
            markersize=6,
        )
        ax.plot(
            h["hindsight_acceptance_rate"],
            h["hindsight_realized_cost"],
            "o",
            markerfacecolor="white",
            color=colors[ratio],
            markersize=7,
        )
    for fraction in (0.25, 0.5, 0.75):
        ax.axvline(fraction, color=GREY, linestyle=":", linewidth=0.9)
    ax.set_xlabel("Acceptance rate")
    ax.set_ylabel("Realized hypothetical cost per account (C = 1)")
    ax.set_title(
        "Realized cost along the random forest ranking\nfilled: analytic threshold; hollow: in-sample minimum (exploratory)\ndotted: 25%, 50%, 75% capacity",
        fontsize=10,
    )
    ax.legend(fontsize=8, title="L : C", loc="upper left")
    ax.grid(alpha=0.25, linewidth=0.6)

    ax = axes[2]
    grid = np.geomspace(0.4, 25, 200)
    ax.plot(grid, 1.0 / (1.0 + grid), color=SLATE, label=r"analytic threshold $t = C/(L+C)$")
    ax.axhline(0.5, color=PURPLE, linestyle="--", linewidth=1.0, label="conventional 0.5 cutoff")
    ratios = [h["ratio"] for h in hindsight.values()]
    cutoffs = [h["hindsight_probability_at_cutoff"] for h in hindsight.values()]
    ax.plot(
        ratios,
        cutoffs,
        "o",
        markerfacecolor="white",
        color=RUST,
        label="in-sample cost-minimizing cutoff (exploratory)",
    )
    ax.plot(
        ratios,
        [h["analytic_threshold"] for h in hindsight.values()],
        "o",
        color=SLATE,
        markersize=4,
    )
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 3, 5, 10, 20])
    ax.set_xticklabels(["0.5:1", "1:1", "2:1", "3:1", "5:1", "10:1", "20:1"])
    ax.minorticks_off()
    ax.set_xlabel("Cost ratio L : C")
    ax.set_ylabel("Probability threshold")
    ax.set_title(
        "Cost ratio versus optimal threshold\nthe in-sample minimum never sets a holdout threshold",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, linewidth=0.6)
    figure.suptitle(f"{N}: policy frontiers and thresholds", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _sensitivity(result: dict[str, object], path: Path) -> Path:
    rows = result["calibration_sensitivity"]["rows"]
    x = np.array([r["ratio"] for r in rows])
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    series = {
        "alt::random_forest/mixed/logistic": ("mixed logistic", RUST, "-"),
        "alt::random_forest/mixed/beta": ("mixed beta", RUST, "--"),
        "alt::random_forest/rfoof/logistic": ("RF-OOF logistic", TEAL, "-"),
        "shift::-0.10": ("log-odds shift -0.10", GOLD, "-"),
        "shift::+0.10": ("log-odds shift +0.10", GOLD, "--"),
        "shift::+0.25": ("log-odds shift +0.25", PURPLE, "--"),
        "shift::-0.25": ("log-odds shift -0.25", PURPLE, "-"),
    }
    ax = axes[0, 0]
    for key, (label, color, style) in series.items():
        values = [r["alternatives"][key]["acceptance_rate_minus_primary"] for r in rows]
        ax.plot(x, values, marker="o", markersize=3, color=color, linestyle=style, label=label)
    ax.axhline(0, color=SLATE, linewidth=0.8)
    ax.set_ylabel("Acceptance rate minus the raw random forest's")
    ax.set_title("Change in acceptance rate", fontsize=10)
    ax.legend(fontsize=7.5, ncol=2)
    _log_ratio_axis(ax)

    ax = axes[0, 1]
    for key, (label, color, style) in series.items():
        values = [r["alternatives"][key]["share_decisions_changed"] for r in rows]
        ax.plot(x, values, marker="o", markersize=3, color=color, linestyle=style, label=label)
    near = [r["near_threshold"]["within_0.25_log_odds"]["share"] for r in rows]
    ax.plot(
        x,
        near,
        color=SLATE,
        linestyle=":",
        linewidth=1.6,
        label="accounts within 0.25 log odds of the threshold",
    )
    ax.set_ylabel("Share of accounts whose decision changes")
    ax.set_title("Decisions that change, and accounts near the threshold", fontsize=10)
    ax.legend(fontsize=7.5)
    _log_ratio_axis(ax)

    ax = axes[1, 0]
    offsets = {
        "alt::random_forest/mixed/logistic": -0.03,
        "alt::random_forest/mixed/beta": 0.0,
        "shift::+0.10": 0.03,
    }
    for key, shift in offsets.items():
        label, color, _ = series[key]
        est = np.array(
            [r["alternatives"][key]["realized_cost_minus_primary"]["estimate"] for r in rows]
        )
        low = np.array([r["alternatives"][key]["realized_cost_minus_primary"]["low"] for r in rows])
        high = np.array(
            [r["alternatives"][key]["realized_cost_minus_primary"]["high"] for r in rows]
        )
        xs = x * np.exp(shift)
        ax.errorbar(
            xs,
            est,
            yerr=[est - low, high - est],
            fmt="o",
            markersize=3,
            color=color,
            capsize=2,
            linewidth=1,
            label=label,
        )
    ax.axhline(0, color=SLATE, linewidth=0.8)
    ax.set_ylabel("Realized cost minus the raw random forest's")
    ax.set_title(
        "Realized cost difference, 95% paired intervals\n(descriptive, unadjusted for multiplicity)",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    _log_ratio_axis(ax)
    ax.set_xlabel("Cost ratio L : C")

    ax = axes[1, 1]
    tails = [t for t in result["tail_calibration"]["rows"] if t["model"] == "random_forest"]
    tx = np.array([t["ratio"] for t in tails])
    mean_p = np.array([t["mean_predicted"] for t in tails])
    obs = np.array([t["observed_default_rate"] for t in tails])
    low = np.array([t["observed_default_rate_interval"]["low"] for t in tails])
    high = np.array([t["observed_default_rate_interval"]["high"] for t in tails])
    ax.plot(tx, mean_p, "s--", color=NAVY, label="mean predicted")
    ax.errorbar(
        tx,
        obs,
        yerr=[obs - low, high - obs],
        fmt="o",
        color=RUST,
        capsize=3,
        label="observed (Wilson 95%)",
    )
    ax.set_ylabel("Default rate within the accepted set")
    ax.set_title("Calibration inside the accepted set of the economic rule", fontsize=10)
    ax.legend(fontsize=8)
    _log_ratio_axis(ax)
    ax.set_xlabel("Cost ratio L : C")
    axes[0, 0].set_xlabel("Cost ratio L : C")
    axes[0, 1].set_xlabel("Cost ratio L : C")
    figure.suptitle(
        f"{N}: sensitivity of decisions to modest changes in probabilities", fontsize=12
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _value(result: dict[str, object], path: Path) -> Path:
    dense = result["dense_grid"]
    x = np.array(dense["ratios"])
    pi_dev = result["inputs"]["development_prevalence"]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    ax = axes[0]
    _band(ax, x, dense["model_implied_value"]["random_forest"], RUST, "random forest")
    _band(
        ax,
        x,
        dense["model_implied_value"]["logistic_benchmark"],
        NAVY,
        "isotonic logistic benchmark",
    )
    ax.set_ylabel("Model-implied value of information V = R0 - R1")
    ax.set_title(
        "Model-implied value of predictive information\n(nonnegative by construction; 95% paired bands)",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left")
    _log_ratio_axis(ax)
    ax.set_xlabel("Cost ratio L : C")

    ax = axes[1]
    _band(
        ax,
        x,
        dense["realized_saving_vs_development_constant"]["rf_economic"],
        RUST,
        "random forest",
    )
    _band(
        ax,
        x,
        dense["realized_saving_vs_development_constant"]["logit_economic"],
        NAVY,
        "isotonic logistic benchmark",
    )
    ax.axhline(0, color=SLATE, linewidth=0.8)
    ax.axvline((1 - pi_dev) / pi_dev, color=GREY, linestyle=":", linewidth=1.0)
    ax.set_ylabel("Realized cost reduction against the development constant policy")
    ax.set_title(
        "Realized value against the development constant policy\n(not forced to be nonnegative)",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left")
    _log_ratio_axis(ax)
    ax.set_xlabel("Cost ratio L : C")

    ax = axes[2]
    rows = result["value_of_information"]["rows"]
    rx = np.arange(len(rows))
    est = np.array([1000 * r["realized"]["random_forest_minus_logistic"]["estimate"] for r in rows])
    low = np.array([1000 * r["realized"]["random_forest_minus_logistic"]["low"] for r in rows])
    high = np.array([1000 * r["realized"]["random_forest_minus_logistic"]["high"] for r in rows])
    ax.errorbar(
        rx - 0.1,
        est,
        yerr=[est - low, high - est],
        fmt="o",
        color=RUST,
        capsize=3,
        label="realized (95% paired interval)",
    )
    implied = np.array(
        [
            1000 * r["model_implied"]["difference_random_forest_minus_logistic"]["estimate"]
            for r in rows
        ]
    )
    ax.plot(
        rx + 0.1, implied, "s", color=NAVY, label="model-implied (each model's own probabilities)"
    )
    ax.axhline(0, color=SLATE, linewidth=0.8)
    ax.set_xticks(rx)
    ax.set_xticklabels([r["label"] for r in rows], rotation=45)
    ax.set_ylabel("Random forest minus logistic benchmark, cost units per 1,000 accounts")
    ax.set_title(
        "Incremental value of the random forest over the benchmark\npositive favors the random forest",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.set_xlabel("Cost ratio L : C")
    figure.suptitle(f"{N}: economic value of predictive information", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _fairness(result: dict[str, object], path: Path) -> Path:
    fairness = result["fairness"]
    attributes = fairness["attributes"]
    labels = fairness["scenarios"]
    metrics = (
        ("acceptance_rate", "Acceptance rate"),
        ("false_acceptance_rate", "False acceptance rate\n(accepted defaults / defaults)"),
        ("false_rejection_rate", "False rejection rate\n(rejected non-defaults / non-defaults)"),
    )
    figure, axes = plt.subplots(4, 4, figsize=(18, 15), gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    for row, attribute in enumerate(("SEX", "AGE", "EDUCATION", "MARRIAGE")):
        groups = [
            g
            for g in attributes[attribute]["groups"]
            if g["status"] != "suppressed" and g["kind"] != "undocumented_code"
        ]
        ypos = np.arange(len(groups))[::-1]
        names = [
            f"{g['label'].replace('pooled undocumented codes', 'undocumented')} (n={g['n']})"
            for g in groups
        ]
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            for k, label in enumerate(labels):
                offset = (k - 1.5) * 0.16
                for y, g in zip(ypos, groups, strict=True):
                    rec = g["scenarios"][label][metric]
                    if rec["value"] is None:
                        continue
                    hollow = g["status"] == "small" or rec["status"] == "low_precision"
                    ax.errorbar(
                        rec["value"],
                        y + offset,
                        xerr=[[rec["value"] - rec["low"]], [rec["high"] - rec["value"]]],
                        fmt="o",
                        markersize=4,
                        color=SCENARIO_COLORS[label],
                        markerfacecolor="white" if hollow else SCENARIO_COLORS[label],
                        capsize=1.5,
                        linewidth=0.9,
                    )
            ax.set_yticks(ypos)
            ax.set_yticklabels(names if col == 0 else [], fontsize=8)
            ax.grid(alpha=0.25, linewidth=0.6)
            if row == 0:
                ax.set_title(title, fontsize=10)
            ax.set_xlim(0, 1)
        ax = axes[row, 3]
        for y, g in zip(ypos, groups, strict=True):
            c = g["calibration"]
            d, lo, hi = (
                c["calibration_discrepancy"],
                c["calibration_discrepancy_low"],
                c["calibration_discrepancy_high"],
            )
            hollow = g["status"] == "small"
            ax.errorbar(
                d,
                y,
                xerr=[[d - lo], [hi - d]],
                fmt="o",
                markersize=5,
                color=SLATE,
                markerfacecolor="white" if hollow else SLATE,
                capsize=2,
            )
        ax.axvline(0, color=SLATE, linewidth=0.8)
        ax.set_yticks(ypos)
        ax.set_yticklabels([])
        ax.grid(alpha=0.25, linewidth=0.6)
        if row == 0:
            ax.set_title("Calibration discrepancy\nmean predicted minus observed", fontsize=10)
        axes[row, 0].set_ylabel(attribute, fontsize=11)
    handles = [
        plt.Line2D([0], [0], marker="o", color=c, linestyle="", label=f"L:C {k}")
        for k, c in SCENARIO_COLORS.items()
    ]
    handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color=SLATE,
            markerfacecolor="white",
            linestyle="",
            label="hollow: small group or low-precision rate",
        )
    )
    figure.legend(handles=handles, loc="lower center", ncol=5, fontsize=9)
    figure.suptitle(
        f"{N}: descriptive fairness audit of the random forest economic rule (Wilson 95% intervals; "
        "groups with n < 50 and rates with denominator < 30 suppressed)",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.97))
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path
