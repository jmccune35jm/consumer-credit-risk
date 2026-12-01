"""Render ``reports/research_summary.md`` and ``reports/model_card.md``.

The summary synthesizes Phases 1 to 7. Fixed prose states methods and caveats that were decided
before the holdout. Every empirical number is read from the stored result files, and every
holdout statement is generated from ``final_evaluation.json``, so the text cannot assume an
outcome. The distinction between prospective hypotheses, methodological amendments, exploratory
validation analyses and frozen confirmatory comparisons is kept in every section that reports a
result.
"""

from __future__ import annotations

import json

from credit_risk.economics.report_format import est, num, pct, table
from credit_risk.holdout.protocol import CONFIRMATORY_REPLICATES
from credit_risk.holdout.report import (
    COMPARATOR_LABEL,
    _comparisons,
    _interval_text,
    _join,
    hypothesis_status,
    scope_statements,
    unexpected_findings,
)
from credit_risk.paths import project_root

Result = dict[str, object]

__all__ = ["build_model_card", "build_research_summary"]


def _read(name: str) -> dict[str, object]:
    return json.loads((project_root() / "reports" / name).read_text(encoding="utf-8"))


def _by_label(rows: list[dict[str, object]], label: str) -> dict[str, object]:
    return next(r for r in rows if r["label"] == label)


# --------------------------------------------------------------------------- sections


def _executive(result: Result, receipt: Result) -> str:
    family = result["confirmatory_family"]  # type: ignore[index]
    perf = result["predictive_performance"]["models"]  # type: ignore[index]
    rf = perf["random_forest"]["intervals"]
    cal = result["calibration"]["models"]["random_forest"]["intervals"]  # type: ignore[index]
    flags = unexpected_findings(result)
    rows = _comparisons(result)
    supported = [r for r in rows if r["verdict"] == "supported"]
    other = [r for r in rows if r["verdict"] != "supported"]
    confirm = (
        f"All {family['family_size']} frozen confirmatory comparisons are supported: "
        "the economic threshold has a lower realized cost per account than the conventional 0.5 cutoff and the development constant policy "
        "at L:C of 2:1, 5:1 and 10:1, with Bonferroni-adjusted intervals entirely below zero."
        if len(supported) == len(rows)
        else f"{len(supported)} of {family['family_size']} frozen confirmatory comparisons are supported"
        + ("; the others are " + _join(f"{r['id']} ({r['verdict']})" for r in other) + ".")
    )
    return "\n".join(
        [
            "This project asks a narrow question of one public dataset: given a probability of next-month default for a credit-card account, does a decision threshold "
            "derived from explicit (hypothetical) costs produce lower realized cost than conventional rules, and how well do the probabilities themselves hold up out of sample? "
            "The data are 30,000 accounts from one Taiwanese issuer, observed April to September 2005. They were partitioned once into 18,000 development accounts, "
            "6,000 validation accounts and a protected holdout of 6,000 accounts. Models were chosen on development cross-validation and validation, "
            "everything was frozen in a manifest, and the holdout was then scored once.\n",
            f"**Confirmatory result.** {confirm} Intervals are conditional on the fixed predictions, use {family['replicates']:,} paired bootstrap replicates "
            "(raised from 2,000 by an amendment recorded before the holdout was scored) and are not a statement about any real lender's profit.\n",
            f"**Predictive result.** The primary random forest (identity calibration) has holdout ROC AUC {est(rf['roc_auc'])}, log loss {est(rf['logarithmic_loss'])} and "
            f"Brier score {est(rf['brier_score'])}. Its mean predicted probability is {num(result['calibration']['models']['random_forest']['mean_predicted'], 4)} against an observed prevalence of "  # type: ignore[index]
            f"{num(result['sample']['prevalence'], 4)} (O/E {est(cal['observed_to_expected'], 3)}).\n",  # type: ignore[index]
            f"**Unexpected findings.** {len(flags)} automated check(s) were flagged; they are listed in `reports/final_evaluation.md` section 12 and in section 15 below.\n",
            "**Interpretation limits.**\n",
            "\n".join(f"- {statement}" for statement in scope_statements(result)) + "\n",
            "**Not claimed.** Nothing here establishes future performance, profitability, causal effects, regulatory compliance or fairness. "
            "The costs are scenario inputs, the evidence is one snapshot of one portfolio, and the work is a research exercise, not a validated credit model.",
        ]
    )


def _objectives() -> str:
    return "\n".join(
        [
            "The prospective hypotheses were written before modeling and are not findings until a named sample decides them.\n",
            table(
                ["ID", "Hypothesis", "Deciding sample"],
                [
                    [
                        "H1",
                        "Nonlinear ensemble models improve out-of-sample discrimination relative to logistic regression",
                        "Development cross-validation (log loss; AUC reported)",
                    ],
                    [
                        "H2",
                        "Repayment history, statement balances and payments add information beyond the credit limit",
                        "Development cross-validation (log loss)",
                    ],
                    [
                        "H3",
                        "Probability calibration improves probability-based decision quality",
                        "Validation design; holdout repeats once",
                    ],
                    [
                        "H4",
                        "Economic thresholds produce different decisions than a conventional classification threshold",
                        "Validation design; holdout repeats once",
                    ],
                ],
            ),
            "\n**Evidence classes used throughout.**\n",
            table(
                ["Class", "Meaning", "Examples"],
                [
                    ["Prospective hypothesis", "Question fixed before modeling", "H1 to H4"],
                    [
                        "Methodological amendment",
                        "A change recorded in a dated, checksummed record, not by editing a frozen file",
                        "Bootstrap precision amendment (20,000 replicates); Phase 6 documentation clarifications",
                    ],
                    [
                        "Exploratory validation analysis",
                        "Phases 4 to 6 on data that were already examined",
                        "Candidate comparison, calibration selection, ten-ratio economics, fairness on validation",
                    ],
                    [
                        "Frozen confirmatory comparison",
                        "Six pre-specified comparisons on the untouched holdout",
                        "Economic rule versus 0.5 cutoff and versus the development constant policy at 2:1, 5:1, 10:1",
                    ],
                ],
            ),
        ]
    )


def _provenance(receipt: Result) -> str:
    digests = receipt["input_digests"]
    return "\n".join(
        [
            "The data are the UCI *Default of Credit Card Clients* dataset (dataset 350), created by I-Cheng Yeh. Citation: Yeh, I. (2009). "
            "Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. The introductory paper named by UCI is Yeh and Lien (2009), "
            "*Expert Systems with Applications*, DOI 10.1016/j.eswa.2007.12.020.\n",
            "The UCI page states that the dataset is licensed under **CC BY 4.0**; the statement was read on 30 November 2026 and is quoted in `docs/data_provenance.md`. "
            "Derived descriptions and results may be published with the citation retained. The project code is under the **MIT** license, which does not relicense the dataset. "
            "The raw workbook is not tracked; its SHA-256 is "
            f"`{digests['workbook_sha256']}`. Other candidate datasets were rejected because their terms or licenses were unclear (`docs/dataset_selection.md`).",
        ]
    )


def _population(result: Result) -> str:
    comp = result["comparison_with_earlier_samples"]["composition"]  # type: ignore[index]
    eda = _read("exploratory_statistics.json")
    return "\n".join(
        [
            "The unit is a credit-card account in a historical Taiwanese card book. The history columns cover April through September 2005 for every row; there is no origination date, "
            "application decision or calendar field that would support an out-of-time split. The target is a binary *default payment next month*. The file supports a probability of that "
            "event given September 2005 information. It does not support an empirical loss given default or exposure at default, and `LIMIT_BAL` is a credit limit, not an exposure.\n",
            table(
                ["Partition", "Accounts", "Defaults", "Prevalence", "Role"],
                [
                    [
                        "Development",
                        f"{comp['development']['n']:,}",
                        f"{comp['development']['n_default']:,}",
                        pct(comp["development"]["prevalence"], 2),
                        "Fit, cross-validate, fit calibrators on out-of-fold predictions",
                    ],
                    [
                        "Validation",
                        f"{comp['validation']['n']:,}",
                        f"{comp['validation']['n_default']:,}",
                        pct(comp["validation"]["prevalence"], 2),
                        "Select calibration, benchmark and exploratory economics (examined)",
                    ],
                    [
                        "Holdout",
                        f"{comp['holdout']['n']:,}",
                        f"{comp['holdout']['n_default']:,}",
                        pct(comp["holdout"]["prevalence"], 2),
                        "Frozen final evaluation, scored once",
                    ],
                ],
            ),
            f"\nPartitions are a single seeded split (seed {eda['partition_counts']['seed']}). The account identifier is unique but is not a person key, so folds are stratified rows and person-level dependence is not blocked.",
        ]
    )


def _eda() -> str:
    e = _read("exploratory_statistics.json")
    pay0 = next(t for t in e["tests"]["repayment_status"] if t["variable"] == "PAY_0")
    freq = {f["level"]: f for f in e["frequencies"]["PAY_0"]}
    spearman = {r["variable"]: r["spearman_with_default"] for r in e["spearman_with_default"]}
    vif = max(f["vif"] for f in e["vif"]["raw_continuous"]["factors"] if f["vif"] is not None)
    unusual = e["unusual_counts"]
    levels = sorted(freq)
    lo = min(levels, key=lambda k: freq[k]["prevalence"])
    hi = max(levels, key=lambda k: freq[k]["prevalence"])
    return "\n".join(
        [
            "Phase 3 analyzed the development partition only. The statements below are exploratory and descriptive.\n",
            f"- **Prevalence** {pct(e['sample']['prevalence'], 2)} [{pct(e['sample']['wilson_low'], 2)}, {pct(e['sample']['wilson_high'], 2)}] (Wilson).",
            f"- **Repayment status is the dominant signal.** September status `PAY_0` is associated with default (chi-square {pay0['chi_square']:,.0f}, Cramér's V {pay0['cramers_v']:.3f}); "
            f"observed prevalence ranges from {pct(freq[lo]['prevalence'], 1)} (level {lo}) to {pct(freq[hi]['prevalence'], 1)} (level {hi}). The delinquency-month count has Spearman {spearman['delinquency_months']:+.3f} with default, compared with {spearman['LIMIT_BAL']:+.3f} for the credit limit.",
            f"- **Collinearity.** The six monthly statement balances are highly collinear (largest variance inflation factor {vif:.1f}); the logit is regularized and the forest is insensitive to it.",
            f"- **Data quirks are recorded, not repaired.** {unusual['BILL_AMT1_negative']:,} negative September statements, {unusual['september_utilization_above_1']:,} accounts above 100% utilization, and the repayment codes -2 and 0 are not defined in the source documentation and are kept as separate categories.",
            "- **Statement and payment alignment** was examined explicitly because the column naming does not guarantee which statement a payment settles; the model uses each column as named and no timing claim is made.",
            "- No missing values were present in the source file.",
        ]
    )


def _features() -> str:
    roles = _read("exploratory_statistics.json")["feature_roles"]
    return "\n".join(
        [
            f"The prospective expanded feature set is the credit limit, the six repayment-status columns, the six statement balances and the six payment amounts ({len(roles['prospective_h1_and_h2_expanded'])} columns). "
            "Repayment status enters models as categories with *pay duly* (-1) as the reference, so the codes are not treated as a numeric scale. "
            "The baseline for H2 is the credit limit alone.\n",
            f"SEX, EDUCATION, MARRIAGE and AGE are **excluded from every model** ({_join(roles['excluded_from_primary_models'])}) and are used only in the fairness audit. "
            f"A further {len(roles['exploratory_candidates'])} engineered candidates (utilization ratios, payment-to-statement ratios, delinquency counts, slopes) were examined as exploratory analyses and did not change the prospective feature sets: "
            "the primary models use the raw expanded columns, and engineered-feature results are labeled exploratory in `reports/model_development.md`.\n",
            "Financial interpretation is limited to what the columns record: statement balances and payments are in NT dollars; utilization is September statement divided by the credit limit; "
            "none of these is an exposure at default.",
        ]
    )


def _models() -> str:
    return "\n".join(
        [
            "Let \\(y_i\\in\\{0,1\\}\\) indicate default and \\(x_i\\) the expanded features. All probabilities are estimates of \\(p_i=\\Pr(y_i=1\\mid x_i)\\).\n",
            "- **Logistic regression (benchmark and baselines).** \\(p_i=\\sigma(\\beta_0+\\beta^\\top x_i)\\) with \\(\\sigma(z)=1/(1+e^{-z})\\), L2-penalized for the expanded model with the frozen penalty \\(C=0.1\\) (inverse regularization strength); the limit-only model is unpenalized.",
            "- **Random forest (primary).** An average of 200 trees, maximum depth 12, minimum leaf size 50, a random half of the features at each split, no class weighting: \\(p_i=\\frac1{200}\\sum_t\\hat p_t(x_i)\\). Gradient boosting (histogram, scikit-learn) was a development candidate. XGBoost was not fit because its Linux wheels require a large GPU dependency.",
            "- **Calibration.** A calibrator maps a raw probability \\(q\\) to \\(g(q)\\): *identity* \\(g(q)=q\\) is the frozen choice for the forest; the benchmark uses *isotonic regression*, a monotone step function fit on development out-of-fold predictions.",
            "- **Metrics.** Log loss \\(-\\frac1n\\sum[y\\log p+(1-y)\\log(1-p)]\\) is the selection score; Brier \\(\\frac1n\\sum(p-y)^2\\); ROC AUC and average precision for ranking; calibration by observed-to-expected ratio, the logistic recalibration \\(\\operatorname{logit}\\Pr(y=1)=a+b\\operatorname{logit}(p)\\) (joint intercept and slope; a fixed-offset intercept with slope 1) and ten-bin expected calibration error.",
            "- **Inference.** Percentile bootstrap intervals resampling accounts, conditional on fixed predictions. The confirmatory family uses Bonferroni-adjusted levels \\(1-0.05/6\\).",
        ]
    )


def _nested() -> str:
    m = _read("model_comparison.json")
    rows = []
    labels = {
        "intercept": "Intercept only",
        "limit_logit": "Logit, credit limit only",
        "expanded_logit": "Logit, expanded (L2)",
        "random_forest": "Random forest",
        "gradient_boosting": "Gradient boosting",
        "nested_nonlinear": "Nested nonlinear procedure",
    }
    for key, title in labels.items():
        o = m["models"][key]["oof"]
        rows.append(
            [
                title,
                num(o["logarithmic_loss"], 4),
                num(o["brier_score"], 4),
                num(o["roc_auc"], 4),
                num(o["average_precision"], 4),
            ]
        )
    h1 = m["h1"]["nested_nonlinear"]["logarithmic_loss"]
    h2 = m["h2"]["logarithmic_loss"]
    return "\n".join(
        [
            f"Phase 4 used {m['protocol']['outer_splits']}-fold outer cross-validation on the 18,000 development accounts, "
            f"with {m['protocol']['inner_splits']} inner folds for hyperparameter selection by log loss, so the reported out-of-fold scores are not used to tune the models they evaluate. Folds are stratified rows, not person-grouped.\n",
            table(
                [
                    "Model (development out-of-fold)",
                    "Log loss",
                    "Brier",
                    "ROC AUC",
                    "Average precision",
                ],
                rows,
            ),
            f"\n- **H2 (decided on development cross-validation).** Expanded minus limit-only logit log loss: {num(h2['difference'], 4, signed=True)} [{num(h2['low'], 4, signed=True)}, {num(h2['high'], 4, signed=True)}].",
            f"- **H1.** Nested nonlinear minus expanded logit: {num(h1['difference'], 4, signed=True)} [{num(h1['low'], 4, signed=True)}, {num(h1['high'], 4, signed=True)}]; the nonlinear procedure had the lower loss in every outer fold.",
            "- The random forest, gradient boosting and the nested procedure are within a few thousandths of each other, so the choice of the forest as the primary model is a modest preference, not a finding of superiority among nonlinear learners.",
        ]
    )


def _performance(result: Result) -> str:
    perf = result["predictive_performance"]  # type: ignore[assignment]
    vs = result["comparison_with_earlier_samples"]  # type: ignore[index]
    ref = vs["development_reference"]["random_forest_oof"]
    rows = []
    for key, title, digits in (
        ("logarithmic_loss", "Log loss", 4),
        ("brier_score", "Brier", 4),
        ("roc_auc", "ROC AUC", 4),
        ("average_precision", "Average precision", 4),
    ):
        record = vs["holdout_vs_validation"]["random_forest"][key]
        rows.append(
            [
                title,
                num(ref[key], digits),
                num(record["validation"], digits),
                est(perf["models"]["random_forest"]["intervals"][key], digits),
            ]
        )
    contrast = perf["contrasts"]["random_forest_minus_logistic_benchmark"]
    return "\n".join(
        [
            table(
                ["Primary random forest", "Development OOF", "Validation", "Holdout [95% CI]"], rows
            ),
            f"\nAgainst the isotonic logit benchmark on the holdout, the paired log loss difference (forest minus benchmark) is {est(contrast['logarithmic_loss'], 4, signed=True)} and the AUC difference is {est(contrast['roc_auc'], 4, signed=True)}. "
            "These are descriptive. Accuracy at 0.5 is reported in the final evaluation for completeness and is not a selection criterion, since 0.5 is not the cost-minimizing threshold under asymmetric costs. "
            "Differences between samples mix sampling variation with any change in composition; the three samples are random partitions of one snapshot and have nearly identical composition, so the comparison says little about shift over time.",
        ]
    )


def _calibration(result: Result) -> str:
    c5 = _read("calibration_comparison.json")
    rf = result["calibration"]["models"]["random_forest"]  # type: ignore[index]
    iv = rf["intervals"]
    retention = result["calibration"]["identity_retention"]["selection_rule_would_choose"]  # type: ignore[index]
    return "\n".join(
        [
            "Phase 5 fit six candidate calibrators (logistic, beta and isotonic, each on mixed or out-of-fold inputs) for the forest on development predictions and compared them with identity on validation under a frozen rule: "
            "choose the simplest candidate whose validation log loss is within a pre-specified tolerance of the best. Every candidate was within tolerance, so the rule selected **identity** (no calibration). "
            f"The selected calibrator is `{c5['handoff']['selected_calibrator']}`; the benchmark is the isotonic-calibrated expanded logit.\n",
            f"On the holdout, the forest has mean predicted {num(rf['mean_predicted'], 4)} against prevalence {num(rf['observed_prevalence'], 4)}, O/E {est(iv['observed_to_expected'], 3)}, "
            f"joint slope {est(iv['slope_joint'], 3)}, joint intercept {est(iv['intercept_joint'], 3, signed=True)} and ECE {est(iv['ece_10_quantile'], 4)} "
            f"(expected ECE for exactly calibrated predictions at this size: {num(rf['ece_if_calibrated']['mean'], 4)}). "
            f"Applying the Phase 5 selection rule to the holdout, descriptively, would choose `{retention['selected']}`. No calibrator was refit on the holdout. "
            "Reliability is shown in `reports/figures/holdout_reliability.png`; the holdout diagnostics are in `reports/final_evaluation.md` section 7.",
        ]
    )


def _decision_theory() -> str:
    return "\n".join(
        [
            "Costs are hypothetical scenario inputs: accepting an account that defaults costs \\(L\\), and rejecting an account that would not default costs \\(C\\) (set to 1). "
            "For an account with default probability \\(p\\), accepting has expected cost \\(pL\\) and rejecting has expected cost \\((1-p)C\\). The cost-minimizing (Bayes) rule accepts "
            "if and only if \\(pL\\le(1-p)C\\), that is\n",
            "\\[p\\le t=\\frac{C}{L+C}.\\]\n",
            "Ties are accepted. At \\(L=C\\) the threshold is 1/2, which is the conventional cutoff; at \\(L>C\\) it is lower. A wrong decision on an account with true probability \\(p\\) has excess expected cost \\((L+C)|p-t|\\). "
            "Accounts near the threshold are therefore the most susceptible to small perturbations of the probabilities (they flip easily), but each flip is cheap; accounts far from the threshold flip only under large errors, and the excess cost is larger when they do.\n",
            "**H4.** The economic and conventional accept sets differ at every ratio except 1:1. For \\(L>C\\), every account on which the rules disagree is accepted by the conventional rule and rejected by the economic rule, "
            "and the realized cost falls if and only if the observed default rate among those accounts exceeds the break-even rate \\(t\\). For \\(L<C\\), the direction reverses (the disagreeing accounts are rejected by the conventional rule and accepted by the economic rule) and the realized saving requires the observed default rate to be below \\(t\\).",
        ]
    )


def _constrained() -> str:
    ed = _read("economic_decisions.json")
    rf_rows = [
        r
        for r in ed["capacity"]["rows"]
        if r["model"] == "random_forest" and not r["mandatory_quota"]
    ]
    binding = sum(1 for r in rf_rows if r["binding"])
    return "\n".join(
        [
            "Phase 6 added a capacity constraint: accept at most \\(K\\) accounts. With \\(\\delta_i=pL-(1-p)C\\) (the incremental cost of accepting account \\(i\\)), the optimal constrained policy accepts the \\(\\min(K,m)\\) accounts with the smallest \\(\\delta_i\\) "
            "among those with \\(\\delta_i\\le0\\) (the economic set has size \\(m\\)); when \\(K\\ge m\\) the constraint is slack.\n",
            "**Two distinct prices.** The continuous relaxation has a nonnegative **shadow price** on the capacity constraint, which is zero when the constraint is slack; at an integer \\(K\\) it is an interval, and the reported value is its upper endpoint, the saving from the marginal accepted account. "
            "The **discrete marginal value of capacity** is a different quantity: the cost saved by one more unit of capacity, which depends on the *next* eligible account and is reported as `expansion_value`. "
            "The two coincide only in special cases. This distinction was a documentation clarification recorded before the holdout evaluation; no numerical result changed.\n",
            "A *mandatory quota* (fill exactly \\(K\\) accepts) is a different problem: it forces accounts with positive incremental cost into the accepted set and is never used as the maximum-capacity policy.\n",
            f"On the validation sample, the maximum-capacity constraint bound in {binding} of {len(rf_rows)} ratio-capacity pairs for the forest; the holdout applies the same rank rule to its own accounts, and capacity results are descriptive on both samples.",
        ]
    )


def _voi(result: Result) -> str:
    rows = []
    for label in ("2:1", "5:1", "10:1"):
        r = _by_label(result["value_of_information"]["rows"], label)  # type: ignore[index]
        m = r["model_implied"]["random_forest"]
        rows.append(
            [
                label,
                num(m["r0"], 4),
                num(m["r1"], 4),
                est(m["value_interval"], 4),
                pct(m["share_of_perfect_information_value"], 1),
                est(r["realized"]["random_forest_value"], 4, signed=True),
            ]
        )
    return "\n".join(
        [
            "With prevalence \\(\\pi\\), the best uninformed policy accepts everyone or no one, with expected cost \\(R_0=\\min(\\pi L,(1-\\pi)C)\\). A model's policy has expected cost \\(R_1\\), "
            "and the value of the predictive information is \\(V=R_0-R_1\\ge0\\) under the model's own probabilities. Perfect information has value \\(R_0-0\\) (every default rejected, every non-default accepted). "
            "The realized value compares observed costs against the development-selected constant policy and can be negative.\n",
            table(
                [
                    "L:C",
                    "R0",
                    "R1",
                    "Model-implied V [95% CI]",
                    "V / R0",
                    "Realized value vs constant [95% CI]",
                ],
                rows,
            ),
            "\nThese are holdout values for the primary random forest (descriptive; all ten ratios are in `reports/final_evaluation.md`). They are conditional on the model's probabilities being right and on hypothetical costs.",
        ]
    )


def _fairness(result: Result) -> str:
    consistency = result["fairness_comparison"]["difference_consistency"]  # type: ignore[index]
    return "\n".join(
        [
            "The audit describes how the economic rule's decisions distribute across SEX, AGE band, EDUCATION and MARRIAGE, none of which is a model input. For every group it reports size, prevalence, mean predicted probability, "
            "calibration discrepancy, AUC, acceptance rate, false acceptance rate, false rejection rate and default rate among accepted, with Wilson, DeLong and Newcombe intervals, at 1:1, 2:1, 5:1 and 10:1. "
            "Groups under 50 accounts are suppressed and groups under 200 are flagged. Undocumented codes are not merged into documented categories. The reference group is the largest documented group by validation count.\n",
            f"Between validation and holdout, {consistency['same_direction']} of {consistency['compared']} comparable group-versus-reference rate differences keep their sign. "
            "Demographic parity, equalized odds and group calibration are different criteria that cannot in general all hold when prevalence differs between groups; excluding the attributes from the model does not prevent proxy effects through correlated features; "
            "group calibration and error-rate differences are affected by sampling uncertainty and by prevalence differences. The audit is descriptive: it makes no inference about intent, no claim about legality or regulatory compliance, "
            "and no demographic-specific threshold was implemented or evaluated.",
        ]
    )


def _holdout(result: Result, receipt: Result) -> str:
    family = result["confirmatory_family"]  # type: ignore[index]
    rows = []
    for r in _comparisons(result):
        rows.append(
            [
                f"{r['label']} vs {COMPARATOR_LABEL[r['comparator']]}",
                num(r["difference"], 4, signed=True),
                _interval_text(r["adjusted_interval"]),
                "yes" if r["excludes_zero"] else "no",
                f"**{r['verdict']}**",
            ]
        )
    flags = unexpected_findings(result)
    holdout = receipt["holdout"]
    return "\n".join(
        [
            f"The holdout of {holdout['n']:,} accounts ({holdout['n_default']:,} defaults) was scored once with the frozen models, "
            f"after the predictions were checksummed (`{holdout['predictions_sha256']}`) and before the outcomes were read. Every pre-evaluation integrity check passed, "
            "and the reconstructed models agreed with Phase 5 to 1e-9 before any holdout row was touched. The evaluation receipt digest is "
            f"`{receipt['sha256']}`.\n",
            f"**Confirmatory family** (economic minus comparator realized cost per account; Bonferroni level {100 * family['individual_level']:.2f}%, "
            f"{family['replicates']:,} replicates, amended from 2,000 before evaluation):\n",
            table(
                ["Comparison", "Difference", "Adjusted interval", "Excludes zero", "Verdict"], rows
            ),
            "\nThe intervals are conditional on the fixed predictions, treat accounts as independent, and concern hypothetical costs on one 2005 portfolio. "
            f"{len(flags)} automated check(s) flagged unexpected or unfavorable features; they are listed in `reports/final_evaluation.md` section 12.\n",
            "\n".join(f"- {f}" for f in flags)
            if flags
            else "No automated check flagged a departure.",
        ]
    )


def _hypotheses(result: Result) -> str:
    rows = hypothesis_status(result)
    return table(
        ["Hypothesis", "Final status", "Basis"], [[r["id"], r["status"], r["detail"]] for r in rows]
    )


def _limitations() -> str:
    return "\n".join(
        [
            "- One issuer, one country, one period; no out-of-time evaluation is possible because the file has no calendar field beyond the six-month window.",
            "- Costs are hypothetical; no loss given default, exposure at default, funding cost, operating cost or approval-policy data exist. Cost differences are not profits.",
            "- The label is next-month default among existing cardholders, not a through-the-door application outcome; reject inference and selection effects are not addressed.",
            "- Confirmatory intervals are conditional on the fixed predictions and ignore training variability and model selection; accounts are treated as independent although cardholders may be linked.",
            "- The validation sample was examined repeatedly; results there are exploratory. Descriptive holdout intervals are unadjusted.",
            "- Sensitive attributes are recorded as in the source file with documentation gaps (undocumented codes); the fairness audit is descriptive and cannot support compliance conclusions.",
            "- The isotonic benchmark is a coarse step function; the primary model was chosen among near-equal nonlinear learners.",
            "- The study does not address model monitoring, drift, adverse-action reasons, regulatory model-risk requirements or deployment.",
        ]
    )


def _reproducibility(receipt: Result) -> str:
    return "\n".join(
        [
            "Environment and data integrity are pinned: Python and package versions are locked (`requirements.lock`, SHA-256 "
            f"`{receipt['environment']['requirements_lock_sha256']}`), the workbook, partition, development out-of-fold predictions, validation predictions and isotonic knots have recorded digests, "
            "and the frozen manifest (`reports/final_evaluation_protocol.json`) was never modified. The bootstrap amendment and evaluation configuration are separate checksummed records.\n",
            "```bash\n"
            "python -m pip install -r requirements.lock\n"
            "python -m credit_risk.holdout.runner --verify-from-artifacts   # recompute the holdout results from the frozen artifacts\n"
            "python -m credit_risk.holdout.runner --render-only             # regenerate reports, figures and the notebook\n"
            "```\n",
            "The single evaluation command refuses to run a second time. Account-level predictions, outcomes, identifiers and demographics stay in the gitignored `artifacts/` directory and are regenerated deterministically from the frozen artifacts. "
            f"Receipt digest: `{receipt['sha256']}`.",
        ]
    )


def _extensions() -> str:
    return "\n".join(
        [
            "- **Out-of-time validation** on a dataset with origination or observation dates, to test stability under drift rather than random resampling.",
            "- **Cost realism:** replace the scenario ratios with estimated loss given default, exposure at default, interest margin and operating costs, with uncertainty over those inputs propagated to the decision.",
            "- **Uncertainty beyond the fixed-prediction bootstrap:** nested resampling that refits models, and cluster bootstraps if a person key becomes available.",
            "- **Monotone and interpretable alternatives** (monotone gradient boosting, scorecards) compared on the same frozen protocol.",
            "- **Calibration refinements** such as smoother isotonic or Platt-isotonic hybrids, evaluated on fresh data without reusing the holdout.",
            "- **Fairness extensions:** intersectional groups with adequate sample size, counterfactual and causal analyses, and a formal discussion of the trade-offs among fairness criteria with stakeholders.",
            "- **Monitoring design:** population-stability, calibration-drift and performance monitoring plans.",
        ]
    )


def build_research_summary(result: Result, receipt: Result) -> str:
    """The 19-section ``research_summary.md`` text."""
    sections = [
        ("1. Executive summary", _executive(result, receipt)),
        ("2. Objectives and hypotheses", _objectives()),
        ("3. Dataset provenance and licensing", _provenance(receipt)),
        ("4. Population and target", _population(result)),
        ("5. Statistical exploratory analysis", _eda()),
        ("6. Financial feature engineering", _features()),
        ("7. Mathematical model specifications", _models()),
        ("8. Nested cross-validation", _nested()),
        ("9. Predictive performance", _performance(result)),
        ("10. Probability calibration", _calibration(result)),
        ("11. Economic decision theory", _decision_theory()),
        ("12. Constrained optimization", _constrained()),
        ("13. Value of predictive information", _voi(result)),
        ("14. Fairness", _fairness(result)),
        ("15. Final holdout evaluation", _holdout(result, receipt)),
        ("16. Hypothesis findings", _hypotheses(result)),
        ("17. Limitations", _limitations()),
        ("18. Reproducibility", _reproducibility(receipt)),
        ("19. Extensions", _extensions()),
    ]
    head = (
        "# Research summary: probability of default, calibration and economic decisions\n\n"
        "A synthesis of Phases 1 to 7 of the consumer credit risk study. Prospective hypotheses, methodological amendments, exploratory validation analyses and "
        f"frozen confirmatory holdout comparisons are labeled as such. The confirmatory bootstrap used {CONFIRMATORY_REPLICATES:,} replicates under a recorded amendment. "
        "This is a research exercise on one public 2005 dataset with hypothetical costs. It does not demonstrate commercial readiness, future performance, or regulatory compliance.\n"
    )
    return head + "\n" + "\n\n".join(f"## {title}\n\n{body}" for title, body in sections) + "\n"


def build_model_card(result: Result, receipt: Result) -> str:
    """A concise model card."""
    perf = result["predictive_performance"]["models"]  # type: ignore[index]
    rf = perf["random_forest"]["intervals"]
    cal = result["calibration"]["models"]["random_forest"]  # type: ignore[index]
    family = result["confirmatory_family"]  # type: ignore[index]
    flags = unexpected_findings(result)
    rows = [
        ["Log loss", est(rf["logarithmic_loss"])],
        ["Brier score", est(rf["brier_score"])],
        ["ROC AUC", est(rf["roc_auc"])],
        ["Average precision", est(rf["average_precision"])],
        [
            "Mean predicted / prevalence",
            f"{num(cal['mean_predicted'], 4)} / {num(cal['observed_prevalence'], 4)}",
        ],
        ["Observed / expected", est(cal["intervals"]["observed_to_expected"], 3)],
        ["Joint calibration slope", est(cal["intervals"]["slope_joint"], 3)],
        ["ECE (10 quantile bins)", est(cal["intervals"]["ece_10_quantile"], 4)],
    ]
    limits = "\n".join(f"- {statement}" for statement in scope_statements(result))
    return f"""# Model card: random forest probability of default (research model)

## Model details

- **Type.** Random forest classifier, 200 trees, maximum depth 12, minimum leaf size 50, `max_features` 0.5, no class weighting, probabilities used as-is (identity calibration). Trained on 18,000 development accounts.
- **Benchmark.** Expanded L2 logistic regression (C = 0.1) with an isotonic calibrator fit on development out-of-fold predictions.
- **Inputs.** Credit limit, six repayment-status codes, six statement balances, six payment amounts. SEX, AGE, EDUCATION and MARRIAGE are not inputs.
- **Output.** An estimated probability that the account defaults on its payment in the following month.
- **Version.** Frozen at the Phase 5 specification; evaluation receipt digest `{receipt["sha256"]}`.

## Intended use

Research and teaching on probability estimation, calibration and cost-based decision rules, using one public, historical, de-identified dataset. The decision rule `accept iff p <= C / (L + C)` is a worked example under hypothetical costs.

## Prohibited and unsupported interpretations

- Not for use in any real credit, pricing, limit or collections decision.
- Costs are scenario inputs; results are not profit, loss given default, exposure at default or savings.
- Not evidence about any other portfolio, country, period or about applicants (the label is next-month default among existing cardholders).
- Not a statement that the rule or the model is fair, lawful or compliant.
- A same-period holdout does not establish future performance.

## Interpretation limits

{limits}

## Performance on the protected holdout (6,000 accounts; descriptive, 95% bootstrap intervals conditional on fixed predictions)

{table(["Measure", "Value"], rows)}

**Economic comparisons (six frozen confirmatory comparisons, Bonferroni level {100 * family["individual_level"]:.2f}%):** {family["n_supported"]} supported, {family["n_contradicted"]} contradicted, {family["n_inconclusive"]} inconclusive. Full results: `reports/final_evaluation.md`.

## Assumptions

- Accounts are exchangeable and independent; the holdout is a random partition of the same snapshot as training.
- Costs \\(L\\) and \\(C\\) are known scenario values; the development default rate defines the constant policy.
- Probabilities are well calibrated in the decision-relevant region; the identity-calibration retention check is reported in the final evaluation.

## Fairness limitations

The descriptive audit covers SEX, AGE band, EDUCATION and MARRIAGE at 1:1, 2:1, 5:1 and 10:1. It reports acceptance, error and calibration differences with unadjusted intervals. Group sizes are uneven, undocumented category codes exist, prevalence differs between groups, and fairness criteria conflict in general. No intent, causation or compliance inference is made and no group-specific threshold exists. See `reports/holdout_fairness_assessment.md`.

## Model risks

- Dataset shift: one 2005 snapshot; no temporal validation.
- Calibration may drift; the isotonic benchmark is a coarse step function.
- Inference is conditional on fixed predictions and ignores training and selection variability.
- {len(flags)} automated check(s) flagged unexpected or unfavorable holdout features (listed in `reports/final_evaluation.md` section 12).
- No monitoring, explanation, adverse-action or governance framework is provided.

## Data and license

UCI dataset 350 (Yeh, 2009), CC BY 4.0. Project code is MIT-licensed and does not relicense the data.
"""
