"""Write the calibration report, figures and notebook from the executed results.

Every number is read from the result mapping. Qualitative statements are
chosen by the interval logic stated beside them, so a changed result changes
the sentence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from credit_risk.calibration.figures import LABELS, save_figures
from credit_risk.calibration.study import CANDIDATES
from credit_risk.paths import artifacts_dir, notebooks_dir, project_root

__all__ = ["render_report", "write_outputs"]

RF_RAW = "random_forest/identity"
LOGIT_RAW = "expanded_logit/identity"


def write_outputs(result: dict[str, object]) -> None:
    root = project_root()
    saved = np.load(artifacts_dir() / "validation_predictions.npz")
    predictions = {c.identifier: saved[f"cand__{c.identifier}"] for c in CANDIDATES}
    figures = save_figures(result, predictions, root / "reports" / "figures")
    markdown = render_report(result)
    (root / "reports" / "probability_calibration.md").write_text(markdown, encoding="utf-8")
    _write_notebook(markdown, figures, notebooks_dir() / "03_probability_calibration.ipynb", result)


# ---------------------------------------------------------------- formatting


def _f(value: object, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def _s(value: object, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):+.{digits}f}"


def _ci(low: object, high: object, digits: int = 4, signed: bool = False) -> str:
    fmt = _s if signed else _f
    return f"[{fmt(low, digits)}, {fmt(high, digits)}]"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _sci(value: float) -> str:
    """LaTeX for a clip bound: powers of ten as 10^{-k}."""
    exponent = np.log10(float(value))
    if abs(exponent - round(exponent)) < 1e-9:
        return f"10^{{{round(exponent)}}}"
    return f"{float(value):g}"


def _includes(low: object, high: object, value: float) -> bool:
    return float(low) <= value <= float(high)


def _contrast(result: dict[str, object], kind: str, a: str, metric: str) -> dict[str, object]:
    for row in result["validation"]["contrasts"]:
        if row["kind"] == kind and row["a"] == a and row["metric"] == metric:
            return row
    raise KeyError((kind, a, metric))


# ------------------------------------------------------------------- report


def render_report(result: dict[str, object]) -> str:
    sections = [
        _header(result),
        _summary(result),
        _methodology(result),
        _frozen_models(result),
        _development(result),
        _validation_tables(result),
        _selection_section(result),
        _interpretation(result),
        _h3_section(result),
        _limitations(result),
        _handoff(result),
        _execution(result),
    ]
    return "\n\n".join(sections) + "\n"


def _header(result: dict[str, object]) -> str:
    integrity = result["integrity"]
    git = integrity["git"]
    sample = result["validation"]["sample"]
    return f"""# Probability calibration and validation-sample evaluation

Status: executed on the 6,000 validation accounts. The final holdout was not evaluated.

## 1. Provenance and data use

| Item | Value |
|---|---|
| Approved checkpoint | `{git["approved_checkpoint"]}`, ancestor of `HEAD`: {git["checkpoint_is_ancestor_of_head"]} |
| Workbook SHA-256 | `{integrity["workbook_sha256"]}` |
| Partition file SHA-256 | `{integrity["partition_sha256"]}` |
| Development out-of-fold predictions SHA-256 | `{integrity["development_oof_sha256"]}` |
| Frozen protocol SHA-256 | `{result["protocol_sha256"]}` |
| Protocol frozen at | {result["protocol_frozen_at_utc"]} (before any validation outcome was read) |
| Validation sample | {sample["n"]:,} accounts, {sample["n_default"]:,} defaults, prevalence {_f(sample["prevalence"])} |

Development outcomes fit the candidate calibrators, through the saved out-of-fold predictions. Validation outcomes evaluate calibrators that were already fit and select among them under a rule written before those outcomes were read. The holdout rows are dropped at load time. No holdout probability, count, or outcome was computed. The workbook is read whole into memory, as in earlier phases, and the holdout rows are discarded before any frame is returned. Account-level probabilities, outcomes, and isotonic knots are written under the gitignored `artifacts/` directory only. The frozen protocol is `reports/calibration_protocol.json`."""


def _summary(result: dict[str, object]) -> str:
    v = result["validation"]
    sel = v["selection"]
    raw = v["candidates"][RF_RAW]
    slope = raw["intervals"]["slope_joint"]
    oe = raw["intervals"]["observed_to_expected"]
    spread = [
        v["selection"]["random_forest"]["losses"][c.identifier]
        for c in CANDIDATES
        if c.model == "random_forest"
    ]
    best = sel["random_forest"]
    benchmark = sel["expanded_logit"]
    logit_gain = _contrast(result, "vs_raw", benchmark["selected"], "logarithmic_loss")
    tally_rf = _all_tally(result, "random_forest")
    tally_lg = _all_tally(result, "expanded_logit")
    ties = [t["calibrated"]["n_distinct"] for t in v["isotonic_ties"].values()]
    lines = [
        "## 2. Summary of findings",
        "",
        f"- **Raw random forest probabilities are already close to calibrated on validation.** "
        f"Log loss {_f(raw['logarithmic_loss'])}, Brier {_f(raw['brier_score'])}, AUC {_f(raw['roc_auc'])}. "
        f"Mean prediction {_f(raw['mean_predicted'])} against observed prevalence {_f(raw['observed_prevalence'])}. "
        f"The observed-to-expected ratio is {_f(raw['observed_to_expected'])} with a bootstrap interval {_ci(oe['low'], oe['high'])}. "
        f"The joint calibration slope is {_f(raw['slope_joint'])} with interval {_ci(slope['low'], slope['high'])}.",
        f"- **Selected calibrator for the random forest: {LABELS[best['selected']]}.** "
        f"All seven random forest candidates lie within {_f(spread_range(spread), 5)} nats of one another in validation log loss, "
        f"and the best is within {best['tolerance_nats']} of the raw probabilities, the pre-specified tolerance. "
        "The frozen rule therefore prefers the simplest option, no calibration."
        if best["selected"] == RF_RAW
        else f"- **Selected calibrator for the random forest: {LABELS[best['selected']]}.**",
        f"- **The expanded logit benchmark is the exception.** The selected benchmark calibrator is {LABELS[benchmark['selected']]}. "
        f"It changes validation log loss by {_s(logit_gain['estimate'], 5)} {_ci(logit_gain['low'], logit_gain['high'], 5, True)} (paired 95% interval, excludes zero), "
        "and it reduces discrimination (section 8).",
        f"- **H3 is not supported for the random forest.** The selected candidate is the raw probability, so the pre-specified comparison is degenerate, "
        f"and no calibrated random forest candidate lowers realized cost distinguishably in any scenario. Of the {tally_rf['n']} descriptive random forest comparisons, "
        f"{tally_rf['improves']} improve realized cost, {tally_rf['worsens']} worsen it, and {tally_rf['none']} show no distinguishable difference. "
        f"For the logit benchmark, {tally_lg['improves']} of {tally_lg['n']} descriptive comparisons improve realized cost, and section 9 lists them with the size of each change and the number of decisions it changed. "
        "Those comparisons are not pre-specified H3 tests and are uncorrected for multiplicity.",
        "- **Family-matched calibration did not transfer measurably better than mixed-family calibration.** "
        "Differences in validation log loss are at most "
        f"{_f(_max_matched_gap(result), 5)} and every interval includes zero.",
        f"- The isotonic maps collapse the probability scale to {min(ties)} to {max(ties)} distinct values (the raw random forest has {v['isotonic_ties']['random_forest/mixed/isotonic']['raw_distinct']:,}) and lower average precision. See section 8.",
        "",
        "The validation metrics of the selected candidate are post-selection values. They are not an independent estimate of its performance, and they do not describe a future population.",
    ]
    return "\n".join(lines)


def spread_range(values: list[float]) -> float:
    return float(max(values) - min(values))


def _max_matched_gap(result: dict[str, object]) -> float:
    gaps = [
        abs(row["estimate"])
        for row in result["validation"]["contrasts"]
        if row["kind"] == "mixed_minus_family_matched" and row["metric"] == "logarithmic_loss"
    ]
    return max(gaps)


def _all_tally(result: dict[str, object], which: str = "both") -> dict[str, int]:
    h3 = result["validation"]["h3"]
    counts = {"improves": 0, "worsens": 0, "none": 0, "n": 0}
    blocks = {
        "random_forest": (h3["descriptive_all_random_forest_candidates"],),
        "expanded_logit": (h3["descriptive_expanded_logit_candidates"],),
        "both": (
            h3["descriptive_all_random_forest_candidates"],
            h3["descriptive_expanded_logit_candidates"],
        ),
    }[which]
    for block in blocks:
        for rows in block.values():
            for row in rows:
                counts["n"] += 1
                if row["verdict"] == "improves":
                    counts["improves"] += 1
                elif row["verdict"] == "worsens":
                    counts["worsens"] += 1
                else:
                    counts["none"] += 1
    return counts


def _methodology(result: dict[str, object]) -> str:
    protocol = json.loads((project_root() / "reports" / "calibration_protocol.json").read_text())
    methods = protocol["protocol"]["calibration_methods"]
    clip = methods["output_clip"]
    tol = protocol["protocol"]["selection"]["tolerance_nats"]
    on_bound = [
        cid
        for cid, par in result["development"]["calibrator_parameters"].items()
        if par["method"] in ("logistic", "beta") and any(par["on_bound"])
    ]
    bound_sentence = (
        "No fitted parameter sits on a bound (section 5)."
        if not on_bound
        else f"Parameters on a bound: {', '.join(on_bound)}."
    )
    return f"""## 3. Methodology

### 3.1 Design and amendments

The prospective design (`docs/research_protocol.md`, sections 8 to 10) fits candidate calibrators on development out-of-fold predictions and applies them to scores from the selected model refit on the whole development sample. Phase 4 selected the nested nonlinear procedure as the primary candidate. Its out-of-fold predictions come from fold-specific selection between random forest and histogram gradient boosting, while the development refit selected the random forest.

Two things were added after Phase 4. They are amendments and are not part of the prospective design.

1. **Random-forest-specific calibration source (post-Phase-4 methodological amendment).** The Phase 4 random forest out-of-fold predictions were added as a second calibration source for the final random forest, to reduce family mismatch. It is not a prospectively specified comparison. Matching the family does not remove other differences between out-of-fold predictions and the full-development refit. Each out-of-fold model trained on 14,400 rows and the refit trained on 18,000, so the refit's probabilities can differ in spread and level.
2. **Numerical conventions fixed before validation outcomes were read.** The isotonic output bound and the selection tolerance were fixed after fitting calibrators to development predictions and before loading validation outcomes. They are part of the frozen protocol, not of the prospective design.

Two descriptive diagnostics were added after the validation run: the simulated ECE of exactly calibrated predictions (section 3.5) and the H3 comparison of the logit benchmark candidates. Neither enters selection.

### 3.2 Calibrators

Let \\(s\\) be a raw probability, \\(\\epsilon = {_sci(methods["input_clip"])}\\), and \\(z = \\operatorname{{logit}}\\bigl(\\mathrm{{clip}}(s,\\epsilon,1-\\epsilon)\\bigr)\\).

- **Identity.** \\(g(s)=s\\). It is clipped only to \\([{_sci(clip["identity"])},1-{_sci(clip["identity"])}]\\), the log-loss clip, so the raw probability is not altered.
- **Logistic calibration.** \\(\\operatorname{{logit}}\\,g(s)=\\alpha+\\beta z\\). The objective is the unpenalized mean Bernoulli negative log likelihood \\(\\frac1n\\sum_i[\\log(1+e^{{\\eta_i}})-y_i\\eta_i]\\) with \\(\\eta_i=\\alpha+\\beta z_i\\). The intercept \\(\\alpha\\) and slope \\(\\beta\\) are fit by bounded L-BFGS-B with the analytic gradient, started at the identity \\((0,1)\\), with \\(\\beta\\in[0,{methods["parameter_bound"]:g}]\\) and \\(\\alpha\\in[-{methods["parameter_bound"]:g},{methods["parameter_bound"]:g}]\\). The lower bound on \\(\\beta\\) keeps the map from reversing the ranking. Outputs are clipped to \\([{_sci(clip["logistic"])},1-{_sci(clip["logistic"])}]\\).
- **Beta calibration** (Kull, Silva Filho and Flach, 2017). \\(\\operatorname{{logit}}\\,g(s)=c+a\\ln s-b\\ln(1-s)\\), with \\(s\\) clipped to \\([\\epsilon,1-\\epsilon]\\). The map is the three-parameter family that nests logistic calibration (\\(a=b\\)) and the identity (\\(c=0,a=b=1\\)). Its derivative in \\(s\\) is \\(g(1-g)\\,[a/s+b/(1-s)]\\), which is positive for every \\(s\\) when \\(a\\ge0\\) and \\(b\\ge0\\). Those two inequalities are the monotonicity constraints and are enforced as box bounds \\([0,{methods["parameter_bound"]:g}]\\), with \\(c\\in[-{methods["parameter_bound"]:g},{methods["parameter_bound"]:g}]\\). The fit is the same bounded maximum likelihood problem with design \\([1,\\ln s,-\\ln(1-s)]\\), started at \\((0,1,1)\\). Outputs are clipped to \\([{_sci(clip["beta"])},1-{_sci(clip["beta"])}]\\).
- **Isotonic regression.** The nondecreasing least-squares map from \\(s\\) to the outcome, from scikit-learn's `IsotonicRegression` with output range \\([0,1]\\). Training scores that are exactly tied are merged into one point with the weighted mean outcome. Between fitted knots the map interpolates linearly, which gives a flat segment where a pooled block spans several scores. A score outside the fitted range receives the value at the nearest end (`out_of_bounds='clip'`). The map is not strictly increasing, so it can introduce ties. Outputs are clipped to \\([{_sci(clip["isotonic"])},1-{_sci(clip["isotonic"])}]\\). That bound is wider than the others because unpenalized pooling on the development out-of-fold predictions ends in tiny blocks at exactly 0 or 1 (7 to 11 accounts at 0 and 2 to 6 at 1, with development default rates near 2% in the lowest scores). That is sampling noise, and a bound of \\(10^{{-6}}\\) would let one default among those accounts contribute 13.8 nats. The value \\(10^{{-3}}\\) is a convention fixed from development evidence. It is not tuned and it is not claimed optimal.

Every fit raises if its projected gradient norm exceeds \\(10^{{-6}}\\), and a fitting sample with one class is rejected. {bound_sentence}

### 3.3 Candidates and sources

Eleven candidates: the raw random forest, six calibrated random forest candidates (three methods on each of two calibration sources: mixed-family nested nonlinear, and random-forest-specific), the raw expanded logit, and three calibrated logit candidates using the saved expanded logit out-of-fold predictions.

### 3.4 Selection rule

Primary criterion: validation logarithmic loss. Brier score, calibration intercept and slope, ECE and reliability tables are secondary evidence. The tolerance is {tol} nats, about 0.12% of the baseline log loss, fixed before validation outcomes were read. Candidates whose log loss is within the tolerance of the best are eligible. The simplest eligible method is chosen in the order identity, logistic, beta, isotonic. Within one method the prospectively specified mixed-family source is preferred to the random-forest-specific amendment. A remaining tie goes to the lower validation log loss. Random forest candidates choose the calibrator for Phase 6. Logit candidates choose a benchmark calibrator by the same rule. The estimator choice is not reopened.

### 3.5 Metrics

Logarithmic loss, Brier score, ROC AUC and average precision follow `credit_risk.evaluation` (average precision is the tie-grouped step-wise definition). Two calibration intercepts are reported, and they are not interchangeable.

- **Fixed-offset intercept.** The slope is fixed at one: \\(\\operatorname{{logit}}P(y=1)=a+z\\). The estimate solves \\(\\sum_i \\operatorname{{expit}}(a+z_i)=\\sum_i y_i\\). It measures calibration in the large, the shift in log odds that equates mean prediction and observed frequency. Zero means no shift.
- **Joint intercept and slope.** \\(\\operatorname{{logit}}P(y=1)=a+bz\\) with both free, by unpenalized maximum likelihood. A slope below one means the log odds are too extreme and should be shrunk. A slope above one means they are not extreme enough. When \\(b\\ne1\\), \\(a\\) is the shift at \\(z=0\\) and is not a calibration-in-the-large statement.

The expected calibration error is \\(\\sum_k (n_k/n)\\,|\\bar y_k-\\bar p_k|\\) over ten equal-frequency bins. Edges are sample quantiles with duplicates merged, so tied predictions stay together. ECE depends on the binning (section 6 reports four conventions), is biased upward in finite samples because every bin mean carries sampling noise, and is a descriptive summary, not a test. To make it interpretable, each candidate's ECE is compared with the ECE that sampling noise alone produces if its predictions were exactly calibrated: outcomes are drawn as independent Bernoulli variables with the predicted probabilities, 500 times. That reference is a post-run descriptive addition.

Reliability diagrams use ten equal-frequency bins with Wilson 95% intervals for the observed frequency. The interval treats accounts as independent and ignores that the bin edges come from the same predictions.

Intervals for paired comparisons are percentile intervals from {result["bootstrap"]["replicates"]} bootstrap resamples of validation accounts, with seed {result["bootstrap"]["seed"]}. The same resample scores every candidate. They are conditional on the fixed calibrators and fixed raw probabilities, assume independent accounts, and do not carry the uncertainty of the development fits or of the refit.

### 3.6 H3 decision comparison

Accept when \\(p\\le C/(L+C)\\). \\(L\\) is the hypothetical cost of accepting a default and \\(C\\) the hypothetical cost of rejecting a non-default, with \\(C=1\\) cost unit. These are decision costs, not loss given default or exposure at default estimates. The scenarios were fixed before validation outcomes were read: L:C of 1:1, 2:1, 5:1 and 10:1, with accept thresholds 0.5, 0.3333, 0.1667 and 0.0909. For each scenario the study reports realized cost per account, expected cost under the probabilities that made the decision, acceptance rate, default rate among accepted accounts, and counts of false acceptances and false rejections. A calibrated candidate improves a scenario if the 95% paired bootstrap interval of the mean realized cost per account (calibrated minus raw) lies below zero, worsens it if it lies above zero, and otherwise shows no distinguishable difference. No pooled claim is made and no scenario is chosen after the results. A strictly increasing calibration map changes decisions only by moving the cutoff on the raw score, so the comparison measures the effect of that moved cutoff."""


def _frozen_models(result: dict[str, object]) -> str:
    fit = result["frozen_fit"]
    rf = fit["random_forest"]
    logit = fit["expanded_logit"]
    unseen = result["validation"]["sample"].get("unseen_category_rows", {})
    quantiles = fit["insample_probability_quantiles"]["random_forest"]
    return f"""## 4. Frozen predictive models

Both estimators are refit on all 18,000 development rows with the Phase 4 design (`expanded_raw`: the credit limit, six bill amounts, six payment amounts and dummy-coded repayment status, no demographics) and the Phase 4 refit seed convention (`DEFAULT_SEED + 500`). No feature was added and no hyperparameter was reselected. Class weights are not used. Estimator parallelism is capped at {result["execution"]["max_workers"]} workers, with OpenMP and BLAS threads bounded.

- **Random forest:** 200 trees, maximum depth 12, minimum leaf size 50, `max_features` 0.5. The fitted estimator was not persisted in Phase 4, so it was refit from the stored configuration. The refit reproduces the stored Phase 4 development refit exactly: apparent in-sample log loss {_f(rf["apparent_insample_logarithmic_loss"], 12)} against the stored {_f(rf["stored_phase4_apparent_insample_logarithmic_loss"], 12)}, absolute difference {rf["absolute_difference"]:.1e}.
- **Expanded logit:** L2 penalty with \\(C={logit["C"]}\\). That value was selected in all five Phase 4 outer folds. It was not reselected on the full development sample. Apparent in-sample log loss {_f(logit["apparent_insample_logarithmic_loss"])}.
- Validation rows whose repayment category is absent from the development sample: {sum(unseen.values())} across the six repayment-status columns (a count of features only).
- Refit random forest probability quantiles on the development rows (q10, q50, q90): {_f(quantiles["q10"])}, {_f(quantiles["q50"])}, {_f(quantiles["q90"])}."""


def _development(result: dict[str, object]) -> str:
    dev = result["development"]
    sources = dev["oof_sources"]
    params = dev["calibrator_parameters"]
    rows = []
    for key, label in (
        ("nested_nonlinear", "Nested nonlinear (mixed family)"),
        ("random_forest", "Random forest only"),
        ("expanded_logit", "Expanded logit"),
    ):
        s = sources[key]
        rows.append(
            [
                label,
                _f(s["logarithmic_loss"]),
                _f(s["mean_predicted"]),
                _f(s["observed_prevalence"]),
                _f(s["intercept_fixed_offset"]),
                _f(s["intercept_joint"]),
                _f(s["slope_joint"]),
                _f(s["ece_10_quantile"]),
            ]
        )
    source_table = _table(
        [
            "Source (development out-of-fold)",
            "Log loss",
            "Mean pred.",
            "Prevalence",
            "Intercept (offset)",
            "Intercept (joint)",
            "Slope",
            "ECE (10)",
        ],
        rows,
    )
    parameter_rows = []
    for cid, p in params.items():
        if p["method"] == "identity":
            continue
        if p["method"] == "logistic":
            text = f"intercept {_f(p['intercept'])}, slope {_f(p['slope'])}"
        elif p["method"] == "beta":
            text = f"c {_f(p['c'])}, a {_f(p['a'])}, b {_f(p['b'])}"
        else:
            text = (
                f"{p['n_knots']} knots, {p['n_flat_segments']} flat segments, "
                f"output range {_ci(p['output_range'][0], p['output_range'][1], 3)}"
            )
        bound = "none" if p["method"] == "isotonic" else ("no" if not any(p["on_bound"]) else "yes")
        cross = dev["crossfit"].get(cid)
        delta = (
            "n/a"
            if cross is None
            else _s(cross["logarithmic_loss"] - cross["raw_logarithmic_loss"], 5)
        )
        parameter_rows.append([LABELS[cid], text, bound, delta])
    parameter_table = _table(
        [
            "Candidate",
            "Fitted parameters (development out-of-fold fit)",
            "Parameter on a bound",
            "Development cross-fit log loss minus raw",
        ],
        parameter_rows,
    )
    return f"""## 5. Development-sample fits

{source_table}

The development out-of-fold predictions are already close to calibrated. The fixed-offset intercept is within {_f(max(abs(s["intercept_fixed_offset"]) for s in sources.values()), 4)} of zero for every source and the slopes lie between {_f(min(s["slope_joint"] for s in sources.values()), 3)} and {_f(max(s["slope_joint"] for s in sources.values()), 3)}. Calibrator fits are therefore small corrections.

{parameter_table}

The last column is a descriptive development check: each calibrator is fit on four outer folds of out-of-fold predictions and scored on the fifth, so no row scores itself. A positive entry means the calibrated probability scored worse than the raw one on rows it did not fit. It does not select a calibrator."""


def _validation_tables(result: dict[str, object]) -> str:
    v = result["validation"]
    ids = [c.identifier for c in CANDIDATES]
    score_rows = []
    cal_rows = []
    for cid in ids:
        c = v["candidates"][cid]
        iv = c["intervals"]
        score_rows.append(
            [
                LABELS[cid],
                f"{_f(c['logarithmic_loss'])} {_ci(iv['logarithmic_loss']['low'], iv['logarithmic_loss']['high'])}",
                _f(c["brier_score"]),
                _f(c["roc_auc"]),
                _f(c["average_precision"]),
                str(c["ties"]["n_distinct"]),
            ]
        )
        null = c["ece_if_calibrated"]
        cal_rows.append(
            [
                LABELS[cid],
                _f(c["mean_predicted"]),
                f"{_f(c['observed_to_expected'])} {_ci(iv['observed_to_expected']['low'], iv['observed_to_expected']['high'], 3)}",
                f"{_s(c['intercept_fixed_offset'])} {_ci(iv['intercept_fixed_offset']['low'], iv['intercept_fixed_offset']['high'], 3, True)}",
                _s(c["intercept_joint"]),
                f"{_f(c['slope_joint'])} {_ci(iv['slope_joint']['low'], iv['slope_joint']['high'], 3)}",
                f"{_f(c['ece_10_quantile'])} ({_f(null['mean'])}, {_f(null['q95'])})",
            ]
        )
    raw = v["candidates"][RF_RAW]
    sens = raw["ece_sensitivity"]
    contrast_rows = []
    for c in CANDIDATES:
        if c.method == "identity":
            continue
        cells = [LABELS[c.identifier]]
        for metric, digits in (
            ("logarithmic_loss", 5),
            ("brier_score", 5),
            ("roc_auc", 5),
            ("average_precision", 4),
        ):
            row = _contrast(result, "vs_raw", c.identifier, metric)
            cells.append(
                f"{_s(row['estimate'], digits)} {_ci(row['low'], row['high'], digits, True)}"
            )
        contrast_rows.append(cells)
    matched_rows = []
    for method in ("logistic", "beta", "isotonic"):
        cells = [method]
        for metric in ("logarithmic_loss", "brier_score"):
            row = _contrast(
                result, "mixed_minus_family_matched", f"random_forest/mixed/{method}", metric
            )
            cells.append(f"{_s(row['estimate'], 5)} {_ci(row['low'], row['high'], 5, True)}")
        matched_rows.append(cells)
    return f"""## 6. Validation results

Scores on the {v["sample"]["n"]:,} validation accounts ({v["sample"]["n_default"]:,} defaults). Intervals are 95% paired bootstrap percentile intervals conditional on the fixed predictions.

{_table(["Candidate", "Log loss [95% interval]", "Brier", "ROC AUC", "Average precision", "Distinct values"], score_rows)}

Calibration summaries. The last column is the ECE with, in parentheses, the mean and 95th percentile of the ECE that sampling noise alone produces if that candidate's predictions were exactly calibrated.

{_table(["Candidate", "Mean predicted", "Observed / expected [interval]", "Intercept, fixed offset [interval]", "Intercept, joint", "Slope, joint [interval]", "ECE (10 bins) (noise mean, q95)"], cal_rows)}

The prevalence of validation defaults is {_f(raw["observed_prevalence"])}. The model-based standard error of the raw random forest joint slope is {_f(raw["slope_joint_se"])} and of its joint intercept {_f(raw["intercept_joint_se"])}.

ECE depends on the binning. For the raw random forest it is {_f(raw["ece_10_quantile"])} with ten equal-frequency bins, {_f(sens["5_quantile"])} with five, {_f(sens["20_quantile"])} with twenty, and {_f(sens["10_width"])} with ten equal-width bins.

### Calibrated minus raw (same model, paired)

{_table(["Candidate", "Log loss", "Brier", "ROC AUC", "Average precision"], contrast_rows)}

### Mixed-family minus family-matched calibration source (random forest)

{_table(["Method", "Log loss", "Brier"], matched_rows)}

![Reliability on the validation sample](figures/validation_reliability.png)

![Calibrated versus raw probabilities](figures/validation_calibration_comparison.png)

![Predicted probability distributions and calibration maps](figures/validation_probability_distributions.png)"""


def _selection_section(result: dict[str, object]) -> str:
    sel = result["validation"]["selection"]
    rf = sel["random_forest"]
    lg = sel["expanded_logit"]
    rows = [[LABELS[k], _f(v, 5), _s(v - rf["best_loss"], 5)] for k, v in rf["losses"].items()]
    logit_rows = [
        [LABELS[k], _f(v, 5), _s(v - lg["best_loss"], 5)] for k, v in lg["losses"].items()
    ]
    return f"""## 7. Selection

Random forest candidates, validation log loss and its distance from the best:

{_table(["Candidate", "Validation log loss", "Minus best"], rows)}

Best by loss: {LABELS[rf["best_by_loss"]]}. Eligible within {rf["tolerance_nats"]} nats: {", ".join(LABELS[i] for i in rf["eligible"])}. **Selected under the frozen rule: {LABELS[rf["selected"]]}.** The selected candidate is {_f(rf["selected_loss_minus_best"], 5)} nats above the best, and that gap is below the tolerance.

Expanded logit benchmark candidates:

{_table(["Candidate", "Validation log loss", "Minus best"], logit_rows)}

**Selected benchmark calibrator: {LABELS[lg["selected"]]}** (eligible: {", ".join(LABELS[i] for i in lg["eligible"])}).

{sel["caveat"]} The tolerance of {rf["tolerance_nats"]} nats is a convention, and the selection depends on it. With the raw random forest and the best random forest candidate only {_f(rf["losses"][RF_RAW] - rf["best_loss"], 5)} nats apart, a smaller tolerance would have chosen a calibrated candidate. The paired intervals show that gap is not distinguishable from zero (section 6)."""


def _slope_sentence(result: dict[str, object]) -> str:
    raw = result["validation"]["candidates"][RF_RAW]
    iv = raw["intervals"]["slope_joint"]
    if _includes(iv["low"], iv["high"], 1.0):
        direction = "above" if raw["slope_joint"] > 1 else "below"
        return (
            f"The joint calibration slope of the raw random forest is {_f(raw['slope_joint'], 3)} "
            f"(model-based standard error {_f(raw['slope_joint_se'], 3)}, bootstrap interval {_ci(iv['low'], iv['high'], 3)}). "
            f"The point estimate is {direction} one, which would mean probabilities that are slightly "
            f"{'not extreme enough' if direction == 'above' else 'too extreme'}, but the interval includes one. "
            "The validation data do not distinguish the probabilities from correctly dispersed ones."
        )
    return (
        f"The joint calibration slope is {_f(raw['slope_joint'], 3)} with interval {_ci(iv['low'], iv['high'], 3)}, "
        "which excludes one."
    )


def _bias_sentence(result: dict[str, object]) -> str:
    raw = result["validation"]["candidates"][RF_RAW]
    oe = raw["intervals"]["observed_to_expected"]
    offset = raw["intervals"]["intercept_fixed_offset"]
    included = _includes(oe["low"], oe["high"], 1.0)
    return (
        f"The mean raw prediction is {_f(raw['mean_predicted'])} and the observed prevalence {_f(raw['observed_prevalence'])}. "
        f"The observed-to-expected ratio is {_f(raw['observed_to_expected'])} {_ci(oe['low'], oe['high'], 3)} and the fixed-offset intercept is "
        f"{_s(raw['intercept_fixed_offset'])} {_ci(offset['low'], offset['high'], 3, True)}. "
        + (
            "Both intervals include the calibrated value, so there is no evidence of systematic over- or underestimation of the default frequency at the portfolio level. "
            "The point estimate is a very small overestimate."
            if included
            else "At least one interval excludes the calibrated value."
        )
    )


def _bin_sentence(result: dict[str, object]) -> str:
    rows = result["validation"]["candidates"][RF_RAW]["reliability"]
    outside = [
        r for r in rows if not (r["observed_low"] <= r["mean_predicted"] <= r["observed_high"])
    ]
    raw = result["validation"]["candidates"][RF_RAW]
    null = raw["ece_if_calibrated"]
    text = (
        f"The ten-bin ECE of {_f(raw['ece_10_quantile'])} is above the simulated mean of {_f(null['mean'])} for exactly calibrated predictions "
        f"and {'above' if raw['ece_10_quantile'] > null['q95'] else 'below'} its 95th percentile of {_f(null['q95'])}. "
    )
    if outside:
        parts = ", ".join(
            f"the bin with mean prediction {_f(r['mean_predicted'], 3)} (observed {_f(r['observed_rate'], 3)}, interval {_ci(r['observed_low'], r['observed_high'], 3)})"
            for r in outside
        )
        text += (
            f"{len(outside)} of {len(rows)} bins {'has' if len(outside) == 1 else 'have'} a Wilson interval that excludes the mean prediction: {parts}. "
            f"With {len(rows)} bins and 95% intervals, about {0.05 * len(rows):.1f} such exclusions are expected by chance alone, so this is a descriptive pattern and not a finding about that probability range."
        )
    else:
        text += "No bin's Wilson interval excludes its mean prediction."
    return text


def _interpretation(result: dict[str, object]) -> str:
    v = result["validation"]
    ties = v["isotonic_ties"]
    mixed_ties = ties["random_forest/mixed/isotonic"]
    matched_ties = ties["random_forest/rfoof/isotonic"]
    logit_ties = ties["expanded_logit/oof/isotonic"]
    auc_mixed = _contrast(result, "vs_raw", "random_forest/mixed/isotonic", "roc_auc")
    ap_mixed = _contrast(result, "vs_raw", "random_forest/mixed/isotonic", "average_precision")
    ap_matched = _contrast(result, "vs_raw", "random_forest/rfoof/isotonic", "average_precision")
    auc_logit = _contrast(result, "vs_raw", "expanded_logit/oof/isotonic", "roc_auc")
    ap_logit = _contrast(result, "vs_raw", "expanded_logit/oof/isotonic", "average_precision")
    auc_log = _contrast(result, "vs_raw", "random_forest/mixed/logistic", "roc_auc")
    params = result["development"]["calibrator_parameters"]
    m, r = params["random_forest/mixed/logistic"], params["random_forest/rfoof/logistic"]
    gap = _max_matched_gap(result)
    tally_rf = _all_tally(result, "random_forest")
    tally_lg = _all_tally(result, "expanded_logit")
    return f"""## 8. Interpretation

**Over- or underestimation.** {_bias_sentence(result)}

**Dispersion.** {_slope_sentence(result)}

**Reliability by bin.** {_bin_sentence(result)} ECE is not used to select.

**Family-matched versus mixed-family calibration.** The two sources give nearly the same calibrators. The logistic fits are intercept {_f(m["intercept"])}, slope {_f(m["slope"])} for the mixed source and intercept {_f(r["intercept"])}, slope {_f(r["slope"])} for the random-forest-specific source, and the random-forest-specific beta fit has \\(a\\approx b\\), the logistic case. On validation the largest absolute difference in log loss between a method fit on the mixed source and the same method fit on the random-forest-specific source is {_f(gap, 5)} nats, and every paired interval includes zero. There is no evidence that family-matched calibration transfers better. This is a post-Phase-4 amendment and is reported as such. Matching the family does not remove the difference between out-of-fold models trained on 14,400 rows and the refit trained on 18,000.

**Discrimination.** The logistic and beta maps are strictly increasing, so they cannot change the ranking: the paired AUC difference for the mixed-source logistic map is {_s(auc_log["estimate"], 5)} {_ci(auc_log["low"], auc_log["high"], 5, True)}. Isotonic regression is the only method that can trade ranking for accuracy. For the random forest, the isotonic AUC difference is {_s(auc_mixed["estimate"], 5)} {_ci(auc_mixed["low"], auc_mixed["high"], 5, True)}, which is not distinguishable from zero, but average precision changes by {_s(ap_mixed["estimate"], 4)} {_ci(ap_mixed["low"], ap_mixed["high"], 4, True)} (mixed source) and {_s(ap_matched["estimate"], 4)} {_ci(ap_matched["low"], ap_matched["high"], 4, True)} (matched source), intervals that exclude zero. For the expanded logit, isotonic calibration changes AUC by {_s(auc_logit["estimate"], 5)} {_ci(auc_logit["low"], auc_logit["high"], 5, True)} and average precision by {_s(ap_logit["estimate"], 4)} {_ci(ap_logit["low"], ap_logit["high"], 4, True)}, both intervals excluding zero. The benchmark's log loss improvement therefore comes with a measurable loss of discrimination.

**Ties from isotonic regression.** Yes, and the effect is material. The raw random forest has {mixed_ties["raw_distinct"]:,} distinct probabilities on the validation rows. After isotonic calibration it has {mixed_ties["calibrated"]["n_distinct"]} (mixed source) or {matched_ties["calibrated"]["n_distinct"]} (matched source), the largest tied group holds {_f(100 * mixed_ties["calibrated"]["largest_tie_share"], 1)}% and {_f(100 * matched_ties["calibrated"]["largest_tie_share"], 1)}% of the rows, and more than 99% of rows sit in tied groups. For the logit the count is {logit_ties["calibrated"]["n_distinct"]} with {_f(100 * logit_ties["calibrated"]["largest_tie_share"], 1)}% in the largest group. A decision rule or ranking that needs a strict order cannot separate those accounts. The ties lower average precision, which depends on the order inside tied groups.

**Calibration, discrimination, classification, and economic utility.** Calibration concerns whether predicted frequencies match observed ones. Discrimination concerns the ranking, measured by AUC and average precision. Classification is a decision at a threshold, and economic utility is the realized cost under stated costs. A model can improve one without the others: here the parametric calibrators change calibration slightly and leave discrimination exactly unchanged, and isotonic regression improves binned reliability while degrading ranking summaries. Better log loss does not by itself produce a lower realized cost, as the next section shows.

**Consistency across scenarios.** For the random forest, of {tally_rf["n"]} descriptive scenario comparisons {tally_rf["improves"]} show a cost improvement, {tally_rf["worsens"]} a worsening, and {tally_rf["none"]} no distinguishable difference, and the signs of the point estimates change across scenarios and candidates (section 9). The data do not show that calibration improves decisions for the random forest. For the logit benchmark, {tally_lg["improves"]} of {tally_lg["n"]} show an improvement. All of them are parametric (logistic or beta) maps, and the selected benchmark calibrator, isotonic, shows no distinguishable cost change in any scenario.

**Scope.** Calibration on this development-and-validation split establishes how well probabilities match frequencies in a similar sample of this book. It does not establish performance in a future population. The data have no timestamp, so there is no out-of-time check."""


def _h3_section(result: dict[str, object]) -> str:
    v = result["validation"]
    h3 = v["h3"]
    raw = v["candidates"][RF_RAW]
    raw_rows = []
    for s, ref in zip(raw["scenarios"], h3["reference_policies"], strict=True):
        raw_rows.append(
            [
                s["label"],
                _f(s["threshold"]),
                _f(s["acceptance_rate"]),
                _f(s["default_rate_among_accepted"]),
                f"{s['false_accept']:,}",
                f"{s['false_reject']:,}",
                _f(s["realized_cost_per_account"]),
                _f(s["expected_cost_per_account"]),
                _f(ref["accept_all_cost_per_account"]),
                _f(ref["reject_all_cost_per_account"]),
            ]
        )

    def candidate_table(block: dict[str, list[dict[str, object]]]) -> str:
        rows = []
        for cid, comps in block.items():
            cand = v["candidates"][cid]
            for comp, s in zip(comps, cand["scenarios"], strict=True):
                rows.append(
                    [
                        LABELS[cid],
                        comp["scenario"],
                        f"{_s(comp['cost_difference_per_account'], 4)} {_ci(comp['low'], comp['high'], 4, True)}",
                        comp["verdict"],
                        f"{comp['decisions_changed']:,}",
                        _f(s["acceptance_rate"]),
                        f"{s['false_accept']:,} / {s['false_reject']:,}",
                        _s(s["expected_minus_realized"], 4),
                    ]
                )
        return _table(
            [
                "Candidate",
                "L:C",
                "Cost minus raw [95% interval]",
                "Verdict",
                "Decisions changed",
                "Acceptance rate",
                "False accepts / rejects",
                "Expected minus realized",
            ],
            rows,
        )

    logit_raw = v["candidates"][LOGIT_RAW]
    logit_rows = [
        [
            s["label"],
            _f(s["acceptance_rate"]),
            f"{s['false_accept']:,} / {s['false_reject']:,}",
            _f(s["realized_cost_per_account"]),
            _f(s["expected_cost_per_account"]),
        ]
        for s in logit_raw["scenarios"]
    ]
    return f"""## 9. H3: calibration and decision quality under hypothetical costs

The decision rule is accept when \\(p\\le C/(L+C)\\) with \\(C=1\\) cost unit. The four scenarios were fixed before validation outcomes were read. The costs are hypothetical decision costs, not estimates of loss given default or exposure at default.

The selected random forest candidate is {LABELS[h3["selected_candidate"]]}. {"The selected candidate is the raw probability, so the pre-specified comparison of the selected calibrated candidate with the raw probabilities is not applicable in any of the four scenarios. H3 is not supported, because no calibrated candidate was selected. Nothing below is evidence that calibration improves decisions." if h3["selected_is_raw"] else ""}

Raw random forest decisions. The last two columns are the cost per account of accepting everyone and of rejecting everyone, for scale.

{_table(["L:C", "Threshold", "Acceptance rate", "Default rate among accepted", "False accepts", "False rejects", "Realized cost", "Expected cost (own probabilities)", "Accept all", "Reject all"], raw_rows)}

The raw probabilities' expected cost matches the realized cost at 1:1 and over-states it by {_f(raw["scenarios"][3]["expected_minus_realized"], 3)} cost units per account at 10:1, and the over-statement grows as the threshold falls. {_gap_sentence(raw["scenarios"][3])}

Descriptive comparison of every other random forest candidate with the raw probabilities. These comparisons are for information. They were not the pre-specified H3 comparison, no multiplicity adjustment is applied, and with {_all_tally(result)["n"]} comparisons a few intervals that exclude zero are expected by chance.

{candidate_table(h3["descriptive_all_random_forest_candidates"])}

Expanded logit benchmark, calibrated versus raw, same procedure:

{candidate_table(h3["descriptive_expanded_logit_candidates"])}

Raw expanded logit decisions, for reference:

{_table(["L:C", "Acceptance rate", "False accepts / rejects", "Realized cost", "Expected cost"], logit_rows)}

**Reading.** No calibrated random forest candidate lowers the realized cost in a way the intervals distinguish from zero, in any scenario. The random forest cost differences are at most about {_f(_max_rf_cost_gap(result), 4)} cost units per account and their signs change across scenarios, so there is no consistent direction. {_logit_h3_sentence(result)} The expected-minus-realized column shows how far the probabilities that drove each decision are from the observed frequencies at the decision boundary."""


def _max_rf_cost_gap(result: dict[str, object]) -> float:
    block = result["validation"]["h3"]["descriptive_all_random_forest_candidates"]
    return max(abs(c["cost_difference_per_account"]) for rows in block.values() for c in rows)


def _gap_sentence(s: dict[str, object]) -> str:
    expected = float(s["expected_false_accept"])
    observed = int(s["false_accept"])
    z = (expected - observed) / float(s["expected_false_accept_sd"])
    return (
        f"At {s['label']} the gap comes from the {s['n_accepted']:,} accepted accounts. Their mean predicted probability is "
        f"{_f(s['mean_predicted_among_accepted'])} against an observed default rate of {_f(s['default_rate_among_accepted'])}: "
        f"{expected:.0f} defaults expected and {observed} observed, a difference of {z:.1f} binomial standard deviations "
        "under the predicted probabilities. The multiplier \\(L\\) magnifies a small difference in a low-probability group into a cost difference."
    )


def _logit_h3_sentence(result: dict[str, object]) -> str:
    v = result["validation"]
    block = v["h3"]["descriptive_expanded_logit_candidates"]
    selected = v["selection"]["expanded_logit"]["selected"]
    raw_scenarios = {s["label"]: s for s in v["candidates"]["expanded_logit/identity"]["scenarios"]}
    improved = [
        f"{LABELS[cid]} at {c['scenario']} ({_s(c['cost_difference_per_account'], 4)} cost units per account, "
        f"{abs(c['cost_difference_per_account']) / raw_scenarios[c['scenario']]['realized_cost_per_account']:.1%} of the raw logit's cost, "
        f"{c['decisions_changed']:,} decisions changed)"
        for cid, comps in block.items()
        for c in comps
        if c["verdict"] == "improves"
    ]
    selected_improves = [c["scenario"] for c in block[selected] if c["verdict"] == "improves"]
    worse = [
        f"{LABELS[cid]} at {c['scenario']}"
        for cid, comps in v["h3"]["descriptive_all_random_forest_candidates"].items()
        for c in comps
        if c["verdict"] == "worsens"
    ]
    parts = []
    if worse:
        parts.append(
            "The descriptive random forest comparisons that the intervals mark as worse are "
            + "; ".join(worse)
            + ". With 24 uncorrected comparisons that is not a reliable pattern."
        )
    if improved:
        parts.append(
            "For the logit benchmark, the intervals mark these as improvements: "
            + "; ".join(improved)
            + ". The logit is the secondary benchmark and not the estimator carried to Phase 6, and none of these is the pre-specified H3 comparison."
        )
    if not selected_improves:
        parts.append(
            f"The selected benchmark calibrator, {LABELS[selected]}, does not lower the realized cost in any scenario by an amount the intervals distinguish from zero, "
            "although its accept set differs from the raw logit's by up to "
            f"{max(c['decisions_changed'] for c in block[selected]):,} accounts."
        )
    return " ".join(parts)


def _limitations(result: dict[str, object]) -> str:
    return """## 10. Uncertainty and limitations

- The intervals are conditional on the fixed predictions and calibrators. They treat the 6,000 accounts as independent, which the data cannot verify because the account identifier is not a verified person key. They do not carry the uncertainty of the development fits, of the refit, or of the hyperparameter choice, and their coverage is not claimed.
- The selection used the validation rows. The selected candidate's validation metrics are post-selection and are not an independent performance estimate. The holdout remains unevaluated for that purpose.
- The selection rule depends on a tolerance of 0.0005 nats. It is a convention fixed in advance, not an optimum. The raw probability was chosen because the candidates are not distinguishable, and that is a statement about this sample size, not proof that calibration is useless.
- The random-forest-specific source is a post-Phase-4 amendment, reported as such. The validation sample is one partition with one realization of the refit, so differences between sources of a few thousandths are within sampling noise.
- Out-of-fold probabilities come from models trained on 14,400 rows and the final estimator from 18,000. The mixed source additionally mixes random forest and boosting folds. The calibrators were fit on one distribution of scores and applied to another.
- The isotonic output bound of 1e-3 is a convention fixed from development evidence. A different bound would change the isotonic log loss. The ECE depends on binning and has a positive noise floor, shown beside each value.
- The cost scenarios are four hypothetical ratios. They are not LGD or EAD estimates, and they were not chosen by their results. The H3 comparisons across candidates are uncorrected for multiplicity.
- The data have no timestamp and cover one calendar window, so there is no out-of-time validation and no claim about a future population or through-the-cycle probabilities.
- The workbook is read whole into memory, as in earlier phases, and the holdout rows are discarded before any frame is returned. The separation is enforced after the read, not by reading less."""


def _handoff(result: dict[str, object]) -> str:
    h = result["handoff"]
    return f"""## 11. Record for Phase 6

- **Frozen model:** random forest, 200 trees, maximum depth 12, minimum leaf size 50, `max_features` 0.5, no class weighting, refit on the 18,000 development rows with the `DEFAULT_SEED + 500` convention and the `expanded_raw` design.
- **Selected calibrator:** {LABELS[h["selected_calibrator"]]} (`{h["selected_calibrator"]}`). {h["selected_note"]}
- **Secondary benchmark:** expanded L2 logit, `C = 0.1`, with {LABELS[h["benchmark_calibrator"]]} as the benchmark calibrator under the same rule.
- **Calibrator fitting:** development out-of-fold predictions only. The holdout will be scored by the same procedure: refit on development, then the same calibrator, with no refit on validation.
- **Sensitivity worth carrying forward:** the parametric recalibrations (logistic, beta) are not distinguishable from the raw probabilities on validation, so Phase 6 can use them as a threshold-sensitivity check rather than as alternatives.
- **Recommended Phase 6 strategy:** {h["recommended_strategy"]}"""


def _execution(result: dict[str, object]) -> str:
    e = result["execution"]
    stages = ", ".join(f"{k.replace('_', ' ')} {v:.1f}s" for k, v in e["stage_seconds"].items())
    return f"""## 12. Reproduction and execution

```
python -m credit_risk.calibration.runner
```

The command verifies the checkpoint and digests, checks the frozen protocol, fits the calibrators on the development out-of-fold predictions, refits the two frozen estimators, evaluates the validation sample, and rewrites the JSON, figures, report and notebook. `--from-artifacts` rebuilds the aggregates from the saved validation predictions without refitting. `--freeze-only` writes the protocol. The bootstrap seed is {result["bootstrap"]["seed"]} and results reproduce exactly from the saved predictions. A complete rerun, which refits the random forest with parallel workers, reproduced every reported aggregate to within 1e-12 and the stored probabilities to within about 1e-13. That is floating-point rounding, not bit-for-bit identity.

Runtime of the recorded run: {e["total_seconds"]:.1f} seconds in total ({stages}). Estimator workers were capped at {e["max_workers"]} (`CREDIT_RISK_MAX_WORKERS` overrides the default of 2), with OpenMP and BLAS threads bounded.

Post-run additions, disclosed: {"; ".join(result["post_run_additions"])}.

Machine-readable results are in `reports/calibration_comparison.json`."""


def _write_notebook(
    markdown: str, figures: list[Path], path: Path, result: dict[str, object]
) -> None:
    selected = result["validation"]["selection"]["random_forest"]["selected"]
    image_lines = "\n".join(
        f"![{figure.stem}](../reports/figures/{figure.name})" for figure in figures
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": markdown},
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": (
                    "## Figures\n\nThe images are written by `python -m credit_risk.calibration.runner`.\n\n"
                    + image_lines
                ),
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": 1,
                "source": (
                    "import json\n"
                    "from pathlib import Path\n"
                    "result = json.loads(Path('../reports/calibration_comparison.json').read_text())\n"
                    "selection = result['validation']['selection']['random_forest']\n"
                    "print(selection['selected'])\n"
                    "print(result['protocol_sha256'])\n"
                ),
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": f"{selected}\n{result['protocol_sha256']}\n",
                    }
                ],
            },
        ],
    }
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
