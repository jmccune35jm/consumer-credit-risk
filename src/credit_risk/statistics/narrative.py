"""Prose for the development-sample exploratory report.

Every number is read from the analysis result. The wording does not treat
an association as a cause, and it does not describe a prospectively
specified hypothesis as having been tested.
"""

from __future__ import annotations


def render_report(result: dict[str, object]) -> str:
    sample = result["sample"]
    n = int(sample["n"])
    prevalence = float(sample["prevalence"])
    tests = result["tests"]
    rank = {row["variable"]: row for row in tests["financial_rank"]}
    means = {row["variable"]: row for row in tests["financial_mean"]}
    repayment = {row["variable"]: row for row in tests["repayment_status"]}
    audit = {row["variable"]: row for row in tests["audit_categorical"]}
    age = tests["audit_rank"][0]
    distributions = {row["variable"]: row for row in result["distributions"]["overall"]}
    by_outcome = result["distributions"]["by_outcome"]
    iv_primary = sorted(
        result["information_value"]["primary"],
        key=lambda row: row["information_value"],
        reverse=True,
    )
    iv_audit = result["information_value"]["audit_excluded_from_predictors"]
    sensitivity = {row["variable"]: row for row in result["information_value"]["sensitivity"]}
    unusual = result["unusual_counts"]
    alignment = result["statement_payment_alignment"]
    lines = [
        "# Exploratory analysis of next-month card default",
        "",
        "Development sample only. Validation and holdout outcomes were not read. No classifier was fit.",
        "",
        "## 1. Executive summary",
        "",
        (
            f"The development partition contains {n:,} credit-card accounts from the UCI "
            f"Default of Credit Card Clients extract. {int(sample['n_default']):,} of them, "
            f"{_pct(prevalence)}, have the next-month default indicator equal to 1. "
            f"The Wilson 95% interval is {_pct(sample['wilson_low'])} to {_pct(sample['wilson_high'])}. "
            "That interval treats the development accounts as independent Bernoulli draws from this "
            "extract. It is not a confidence interval for a national Taiwanese population, and it is "
            "not a probability for a contemporary US portfolio."
        ),
        "",
        _rank_lead(rank),
        "",
        (
            f"The largest exploratory information value among the pre-specified primary encodings is "
            f"{iv_primary[0]['information_value']:.3f} for `{iv_primary[0]['variable']}`, using additive "
            "smoothing of one half. Information value is an in-sample screening number. It is not an "
            "out-of-sample performance measure, and it was not used to change the prospectively "
            "specified H1 or H2 feature sets."
        ),
        "",
        _vif_lead(result["vif"]),
        "",
        (
            "Repayment codes -2 and 0, education codes 0, 5, and 6, and marriage code 0 remain "
            "explicitly unverified. The UCI dataset page does not define them. Secondary accounts of "
            "a personal communication with the data author were not treated as a legend. The codes "
            "were not placed on a continuous severity scale, and no account was deleted."
        ),
        "",
        "## 2. Research objective",
        "",
        (
            "The question for this phase is descriptive and associational. How is next-month default "
            "distributed across the development accounts, and which decision-time financial quantities "
            "move with it strongly enough to matter for a later probability model?"
        ),
        "",
        (
            "Two hypotheses were specified before this file was modeled, and they are not tested here. "
            "H1 asks whether a nonlinear ensemble improves development cross-validated logarithmic loss "
            "relative to a logit on the expanded raw feature set. H2 asks whether the six-month history "
            "improves that score relative to a logit that uses only the credit limit. H3 and H4 concern "
            "calibration and economic thresholds. Those comparisons require fitted scores. This phase "
            "stops before any score is fit."
        ),
        "",
        (
            "Associations estimated below are exploratory. A small multiplicity-adjusted p-value, in a "
            f"sample of {n:,}, is evidence against an exact null of no difference. It is not evidence "
            "that the difference is large, and it is not evidence that the variable causes default."
        ),
        "",
        "## 3. Dataset and population",
        "",
        (
            "The source is UCI dataset 350, Yeh (2009), DOI 10.24432/C55S3H, licensed CC BY 4.0. "
            "The workbook checksum was checked against the Phase 2 record before any summary. "
            "The unit is one account identifier in a historical Taiwanese card book observed from "
            "April through September 2005. The target is the binary default payment in the following "
            "month. The UCI page does not state a days-past-due cutoff inside that month and does not "
            "state the sampling fraction."
        ),
        "",
        (
            "The Phase 2 `grouped_split` on `ID`, seed 20261130, assigns 18,000 development rows, "
            "6,000 calibration rows, and 6,000 holdout rows. Membership was not redrawn. Identifier "
            "order matches the row order and is not a clock, so the development sample is not an "
            "earlier vintage. A unique identifier is not proof of a unique person. Demographic fields "
            "are summarized for a later fairness audit and are excluded from the primary predictive set."
        ),
        "",
        "## 4. Statistical methodology",
        "",
        (
            "Let `Y = 1` denote next-month default. The development prevalence is `k / n`, where `k` "
            f"is {int(sample['n_default']):,} and `n` is {n:,}. The Wilson interval uses the 0.975 "
            "standard-normal quantile and no continuity correction."
        ),
        "",
        (
            "Continuous summaries use the finite values of each variable. The standard deviation is "
            "the sample standard deviation with divisor `n - 1`. Skewness is the bias-adjusted "
            "Fisher-Pearson coefficient. Quantiles use the linear method. Undefined ratios, created "
            "by a non-positive denominator, are excluded from that variable's moments and are counted. "
            "They are not imputed, and negative statement balances are not recoded as missing."
        ),
        "",
        (
            "Categorical association uses Pearson's chi-square without Yates's correction. Levels with "
            "a development count below 5 are pooled into one analysis category. Pooling uses the "
            "marginal count, not the default rate. The frequency tables themselves are unpooled. "
            "Cramér's V is the classical transformation `sqrt(chi-square / (n * (min(r, c) - 1)))`, "
            "not the bias-corrected version. Expected cell counts are reported because the chi-square "
            "approximation is poor when many cells have expectation below 5."
        ),
        "",
        (
            "For a financial variable, the primary comparison is the two-sided Mann-Whitney test of "
            "the default rows against the non-default rows. The effect size is Cliff's delta, "
            "`2U / (n1 n0) - 1`, which is positive when default accounts tend to have larger values. "
            f"The 95% interval is a percentile interval from {int(sample['bootstrap_replicates']):,} "
            f"bootstrap resamples with seed `{int(sample['bootstrap_seed'])}` plus the variable's "
            "position in the pre-specified list. The resample draws the two outcome groups separately."
        ),
        "",
        (
            "Welch's test is reported only for the credit limit, the mean statement, and the mean "
            "payment, where the difference in means is an amount of NT dollars. The interval uses "
            "Welch-Satterthwaite degrees of freedom. Skewness in these amounts is large, so the rank "
            "comparison is the more appropriate description of the whole distribution. The mean "
            "difference remains the right description of the average dollar gap. Neither test assumes "
            "that the accounts are a simple random sample of a larger nation."
        ),
        "",
        (
            "Benjamini-Hochberg q-values are computed inside five families that were fixed before the "
            "p-values were read: six repayment-status tables; three audit categoricals (sex, education, "
            "marriage); ten financial rank comparisons; three financial mean comparisons; and the age "
            "rank comparison. A q-value at or below 0.05 is a rejection inside that family. Families "
            "are not pooled."
        ),
        "",
        (
            "Pearson and Spearman correlations describe redundancy among the limit, the six statement "
            "balances, and the six payment amounts. Variance inflation factors come from the "
            "regression of each column on the others with an intercept. Rows with a non-finite value "
            "are omitted from that VIF calculation only. An infinite VIF is reported as exact linear "
            "collinearity. No variable is removed because its VIF exceeds a cutoff."
        ),
        "",
        (
            "Weight of evidence for a level is `ln((g_j / g) / (b_j / b))`, with non-default as the "
            "reference class. A positive value means the level contains a larger share of non-defaults "
            "than of defaults. Information value sums `(g_j / g - b_j / b)` times that weight. Every "
            "observed level receives an additive count of 0.5 in both classes before the shares are "
            "formed. A sensitivity repeats the most recent repayment status with smoothing 1, and "
            "repeats September utilization with marginal quintiles instead of the pre-specified bins. "
            "Quintile edges are functions of the development marginal distribution. They do not use a "
            "supervised search. Any of these target-informed tables, if used in a later model, has to "
            "be refit inside each cross-validation training fold. The tables in this report are "
            "full-development screening tables and will not be applied to the calibration or holdout rows."
        ),
        "",
        "## 5. Empirical findings",
        "",
        "### Default prevalence",
        "",
        (
            f"Development prevalence is {_pct(prevalence)} "
            f"({int(sample['n_default']):,} defaults and {int(sample['n_non_default']):,} non-defaults). "
            f"Wilson 95% interval: {_pct(sample['wilson_low'])} to {_pct(sample['wilson_high'])}."
        ),
        "",
        "### Repayment status",
        "",
        _repayment_paragraph(result, repayment),
        "",
        _chi_square_table(list(repayment.values())),
        "",
        "### Financial levels",
        "",
        _distribution_sentence(distributions, by_outcome),
        "",
        _rank_table(list(rank.values())),
        "",
        _welch_paragraph(means, distributions),
        "",
        "### Audit attributes",
        "",
        (
            "Sex, education, marriage, and age are not candidate predictors. The associations below "
            "are recorded so a later audit has a development-sample baseline. They are not a reason "
            "to add these fields to the primary score."
        ),
        "",
        _audit_paragraph(result, audit, age),
        "",
        "### Correlation and variance inflation",
        "",
        _alignment_paragraph(alignment),
        "",
        _vif_paragraph(result["vif"]),
        "",
        "### Information value",
        "",
        _iv_paragraph(iv_primary, iv_audit, sensitivity),
        "",
        "## 6. Financial interpretation",
        "",
        _financial_interpretation(rank, means, distributions, unusual, result),
        "",
        "## 7. Effect sizes and uncertainty",
        "",
        (
            "The intervals in this report are conditional on treating the development accounts as "
            "independent observations from the extract. The sampling mechanism inside the issuer's "
            "book is unknown. Two identifiers can belong to one person, and every account shares the "
            "2005 calendar. Dependence of either kind makes the reported intervals too narrow for a "
            "population beyond this extract. The historical book is also not a contemporary US book."
        ),
        "",
        (
            f"With {n:,} rows, a rank shift that is small on Cliff's scale can still produce a q-value "
            "far below 0.05. The tables above therefore lead with the effect size and its interval. "
            "The q-value answers a different question: whether a zero difference is plausible inside "
            "this extract under the independence calculation."
        ),
        "",
        "## 8. Limitations",
        "",
        (
            "The outcome window is one month, and the page does not define the delinquency threshold "
            "inside it. September repayment status is the closest history to that label. The file does "
            "not say whether the September code is fixed before the label is assigned."
        ),
        "",
        (
            "Codes -2 and 0 are common and undefined on the official page. Counting only codes of 1 or "
            "more as documented delinquency is a consequence of the UCI legend, not a finding that -2 "
            "and 0 are current. Education codes 0, 5, and 6 and marriage code 0 are likewise unlabeled. "
            "Leaving them as their own categories avoids an invented translation. It also leaves their "
            "economic meaning unresolved."
        ),
        "",
        (
            "Payment ratios are undefined when the chosen statement is not strictly positive. The "
            "prior-statement alignment is an assumption about the billing cycle. The same-month "
            "alignment matches the month names in the UCI text and does not, by itself, identify which "
            "bill was being paid. Neither ratio is exposure at default, and the credit limit is not "
            "exposure at default. No loss given default is observed."
        ),
        "",
        (
            "Statement balances are strongly associated across adjacent months. A logit coefficient on "
            "one month, with the other months in the same equation, will not have a clean partial "
            "interpretation. That is a reason to plan an exploratory specification with summaries. It "
            "is not a reason to delete the prospectively listed history columns before H2 is estimated."
        ),
        "",
        (
            "No account was removed, clipped, or imputed. The histograms display the central 98% of "
            "each plotted variable so the shape is readable; the moments and tests use the unclipped "
            "development values, aside from ratios that are undefined."
        ),
        "",
        "## 9. Implications for subsequent modeling",
        "",
        (
            "Phase 4 can fit the intercept-only Bernoulli model and the logit GLM on the development "
            "rows. H2 compares `LIMIT_BAL` alone with the expanded raw set: the limit, the six "
            "repayment codes, the six statements, and the six payments. Demographics and `ID` stay out. "
            "Repayment codes enter as categories. A linear score in the integer code would treat "
            "unverified codes as points on a delay scale, which the legend does not support. "
            "The development information values rank the September status and the count of documented delays "
            "well above utilization and the limit quintiles. That ranking is a reason to keep the status codes "
            "in the pre-specified logit. It is not an out-of-sample test of H2."
        ),
        "",
        (
            "H1 compares one nonlinear ensemble with that logit on the same expanded set, using "
            "development cross-validated logarithmic loss. The ensemble's hyperparameters, if it has "
            "any, are chosen inside that cross-validation. The calibration partition is not a model-selection sample."
        ),
        "",
        (
            "The engineered utilization, trend, delinquency-count, and payment-ratio features are an "
            "exploratory specification. They are not part of H1 or H2. If a later comparison adds them, "
            "the write-up has to label the comparison as exploratory. Quintile edges and weight-of-evidence "
            "maps are refit on each cross-validation training fold. The full-development tables in this "
            "report are not those maps."
        ),
        "",
        (
            "Class imbalance stays in the Bernoulli likelihood. Reweighting would change the probability "
            "being estimated. Costs belong in the later threshold. Loss given default and exposure at "
            "default remain hypothetical scenario inputs. The holdout stays unread until the score, the "
            "calibrator, and the threshold are frozen."
        ),
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m credit_risk.statistics.report",
        "```",
        "",
        (
            "The command checks the workbook SHA-256, reads `artifacts/uci350_partition_indices.json` "
            "without modifying it, and rewrites this report, `reports/exploratory_statistics.json`, "
            "the figures under `reports/figures/`, and `notebooks/01_exploratory_analysis.ipynb`."
        ),
        "",
    ]
    return "\n".join(lines)


def _rank_lead(rank: dict[str, dict[str, object]]) -> str:
    limit = rank["LIMIT_BAL"]
    utilization = rank["utilization_mean"]
    delay = rank["delinquency_months"]
    return (
        f"On Cliff's delta, default accounts tend to have {_side(limit, 'larger', 'smaller')} credit limits "
        f"(delta {_num(limit['cliffs_delta'])}, 95% bootstrap interval {_num(limit['cliffs_low'])} to {_num(limit['cliffs_high'])}), "
        f"{_side(utilization, 'higher', 'lower')} average utilization "
        f"(delta {_num(utilization['cliffs_delta'])}, {_num(utilization['cliffs_low'])} to {_num(utilization['cliffs_high'])}), "
        f"and {_side(delay, 'more', 'fewer')} documented delay months "
        f"(delta {_num(delay['cliffs_delta'])}, {_num(delay['cliffs_low'])} to {_num(delay['cliffs_high'])}). "
        "These are associations inside the development extract."
    )


def _side(row: dict[str, object], positive: str, negative: str) -> str:
    return positive if float(row["cliffs_delta"]) >= 0 else negative


def _repayment_paragraph(result: dict[str, object], tests: dict[str, dict[str, object]]) -> str:
    rows = result["frequencies"]["PAY_0"]
    bits = []
    for row in rows:
        bits.append(
            f"{row['label']} (code {row['level']}): {_pct(row['prevalence'])} "
            f"of {int(row['n']):,} accounts, Wilson {_pct(row['wilson_low'])} to {_pct(row['wilson_high'])}"
        )
    pay0 = tests["PAY_0"]
    return (
        "September repayment status is associated with next-month default in the development sample. "
        f"Cramér's V is {_num(pay0['cramers_v'])}, the chi-square statistic is {_num(pay0['chi_square'], 1)} "
        f"on {int(pay0['degrees_of_freedom'])} degrees of freedom, and the family q-value is {_p(pay0['q_value'])}. "
        f"The smallest expected cell count in the analysis table is {_num(pay0['min_expected'], 1)}; "
        f"{int(pay0['cells_below_5'])} of {int(pay0['n_cells'])} cells fall below 5. "
        "Those sparse delay codes make the chi-square tail probability a rough approximation. "
        "The Wilson intervals are the description of codes 4 through 8. "
        f"Pooled rare codes: {pay0['pooled_levels'] or 'none'}. "
        "Unpooled September prevalences: " + "; ".join(bits) + "."
    )


def _distribution_sentence(
    distributions: dict[str, dict[str, object]], by_outcome: list[dict[str, object]]
) -> str:
    limit = distributions["LIMIT_BAL"]
    bill = distributions["BILL_AMT1"]
    payment = distributions["PAY_AMT1"]
    use = distributions["utilization_bill_amt1"]
    grouped = {(row["variable"], row["outcome"]): row for row in by_outcome}
    limit_default = grouped[("LIMIT_BAL", "default")]
    limit_other = grouped[("LIMIT_BAL", "non_default")]
    return (
        f"The development credit limit has median {_ntd(limit['median'])}, mean {_ntd(limit['mean'])}, "
        f"and skewness {_num(limit['skewness'])}. "
        f"Default accounts have median limit {_ntd(limit_default['median'])}; non-default accounts have "
        f"median {_ntd(limit_other['median'])}. "
        f"The September statement has median {_ntd(bill['median'])} and skewness {_num(bill['skewness'])}. "
        f"The September payment has median {_ntd(payment['median'])} and skewness {_num(payment['skewness'])}. "
        f"September utilization, where the limit is positive, has median {_num(use['median'])} "
        f"({int(use['n_undefined']):,} undefined)."
    )


def _welch_paragraph(
    means: dict[str, dict[str, object]], distributions: dict[str, dict[str, object]]
) -> str:
    parts = []
    for name, label in (
        ("LIMIT_BAL", "credit limit"),
        ("bill_mean_ntd", "of the six-month average statement"),
        ("payment_mean_ntd", "of the six-month average payment"),
    ):
        row = means[name]
        skew = distributions[name]["skewness"]
        parts.append(
            f"The mean {label} is {_gap(row['difference_default_minus_non_default'])} among default accounts "
            f"(Welch 95% interval {_ntd(row['low'])} to {_ntd(row['high'])}, q-value {_p(row['q_value'])}). "
            f"The development skewness of this variable is {_num(skew)}."
        )
    return " ".join(parts)


def _audit_paragraph(
    result: dict[str, object], audit: dict[str, dict[str, object]], age: dict[str, object]
) -> str:
    sex = _prevalence_phrase(result["frequencies"]["SEX"])
    education = _prevalence_phrase(result["frequencies"]["EDUCATION"])
    marriage = _prevalence_phrase(result["frequencies"]["MARRIAGE"])
    return (
        f"Sex: {sex} Cramér's V is {_num(audit['SEX']['cramers_v'])} and the audit-family q-value is {_p(audit['SEX']['q_value'])}. "
        f"Education: {education} Cramér's V is {_num(audit['EDUCATION']['cramers_v'])}, q-value {_p(audit['EDUCATION']['q_value'])}. "
        f"Marriage: {marriage} Cramér's V is {_num(audit['MARRIAGE']['cramers_v'])}, q-value {_p(audit['MARRIAGE']['q_value'])}. "
        f"Age has Cliff's delta {_num(age['cliffs_delta'])} "
        f"({_num(age['cliffs_low'])} to {_num(age['cliffs_high'])}), q-value {_p(age['q_value'])}. "
        "A detectable demographic association does not identify a permissible pricing variable."
    )


def _alignment_paragraph(rows: list[dict[str, object]]) -> str:
    same = next(
        row
        for row in rows
        if row["payment"] == "PAY_AMT1" and row["alignment"] == "same month name"
    )
    prior = next(
        row
        for row in rows
        if row["payment"] == "PAY_AMT1" and row["alignment"] == "previous statement"
    )
    return (
        f"September payments have Spearman correlation {_num(same['spearman'])} with the September statement "
        f"and {_num(prior['spearman'])} with the August statement (n = {int(same['n']):,} for the same-month pair "
        f"and {int(prior['n']):,} for the prior-statement pair). "
        "The UCI text assigns both the payment and the statement a month name and does not say which statement "
        "the payment settles. The rank tests use the prior-statement ratio because that is the ordinary billing "
        "cycle, and the same-month ratio is retained as a sensitivity. The correlations do not identify the cycle."
    )


def _vif_lead(vif: dict[str, object]) -> str:
    factors = vif["raw_continuous"]["factors"]
    finite = [row for row in factors if row["vif"] is not None]
    infinite = [row["variable"] for row in factors if str(row["status"]).startswith("infinite")]
    largest = max(finite, key=lambda row: row["vif"]) if finite else None
    if infinite:
        return (
            "The raw continuous design has exact linear collinearity in "
            + ", ".join(infinite)
            + ". Those VIF values are infinite. No column was dropped."
        )
    return (
        f"In the raw continuous design of the limit, six statements, and six payments, the largest VIF is "
        f"{_num(largest['vif'], 1)} for `{largest['variable']}` "
        f"({int(vif['raw_continuous']['n_used']):,} complete development rows). No VIF in that design is infinite. "
        "No column was dropped because of its VIF."
    )


def _vif_paragraph(vif: dict[str, object]) -> str:
    def _lines(block: dict[str, object]) -> str:
        parts = [
            f"`{row['variable']}`: {'infinite' if row['vif'] is None else _num(row['vif'], 1)} ({row['status']})"
            for row in block["factors"]
        ]
        return (
            f"n used = {int(block['n_used']):,} of {int(block['n_input']):,}; "
            f"matrix rank including the intercept = {block['rank']}. " + "; ".join(parts) + "."
        )

    return (
        "Raw continuous set. "
        + _lines(vif["raw_continuous"])
        + " Exploratory candidate set, which replaces "
        "the six raw statements and payments with summaries and ratios. "
        + _lines(vif["exploratory_candidates"])
    )


def _iv_paragraph(
    primary: list[dict[str, object]],
    audit: list[dict[str, object]],
    sensitivity: dict[str, dict[str, object]],
) -> str:
    ranking = ", ".join(
        f"`{row['variable']}` {_num(row['information_value'], 3)}" for row in primary
    )
    audit_bits = ", ".join(
        f"`{row['variable']}` {_num(row['information_value'], 3)}" for row in audit
    )
    recent = next(row for row in primary if row["variable"] == "most_recent_repayment_status")
    alternate = sensitivity["most_recent_repayment_status"]
    quintiles = sensitivity["september_utilization_quintiles"]
    return (
        "Primary encodings, smoothing 0.5, ordered by information value: " + ranking + ". "
        f"Smoothing of 1.0 changes the most recent repayment status from {_num(recent['information_value'], 3)} "
        f"to {_num(alternate['information_value'], 3)}. "
        f"September utilization on marginal quintiles has information value {_num(quintiles['information_value'], 3)}, "
        "against the pre-specified utilization bins in the primary list. "
        "Audit encodings, which are excluded from predictor selection: "
        + audit_bits
        + ". A larger audit information value would still not admit the demographic column to the primary model."
    )


def _financial_interpretation(
    rank: dict[str, dict[str, object]],
    means: dict[str, dict[str, object]],
    distributions: dict[str, dict[str, object]],
    unusual: dict[str, int],
    result: dict[str, object],
) -> str:
    delay_share = next(
        row
        for row in result["frequencies"]["delinquency_months_grouped"]
        if row["level"] == "0 documented delay months"
    )
    return (
        f"Default accounts carry {_side(rank['LIMIT_BAL'], 'larger', 'smaller')} limits in the rank comparison, "
        f"and the mean limit is {_gap(means['LIMIT_BAL']['difference_default_minus_non_default'])}. "
        "A lower limit among accounts that later default is consistent with the issuer having already priced "
        "or constrained risk, and it is also consistent with a tighter limit causing distress. The extract "
        "cannot separate those readings. The limit is not treated as exposure at default."
        " "
        f"Average utilization is {_side(rank['utilization_mean'], 'higher', 'lower')} among default accounts "
        f"(Cliff's delta {_num(rank['utilization_mean']['cliffs_delta'])}). "
        f"Documented delay months are {_side(rank['delinquency_months'], 'more common', 'less common')} "
        f"(delta {_num(rank['delinquency_months']['cliffs_delta'])}). "
        "The Welch interval for the six-month mean statement includes zero, and the rank delta for that mean "
        f"is only {_num(rank['bill_mean_ntd']['cliffs_delta'])}. Statement level is a weak separator next to "
        "the limit, the payment amount, and the repayment record. "
        f"The prior-statement payment ratio uses {int(rank['payment_ratio_prior_sep']['n_default']) + int(rank['payment_ratio_prior_sep']['n_non_default']):,} "
        "accounts whose August statement is positive; the remaining accounts stay in the file with an undefined ratio. "
        f"{_pct(delay_share['share'])} of development accounts have no documented delay month; "
        f"their next-month default prevalence is {_pct(delay_share['prevalence'])}."
        " "
        f"Negative September statements: {unusual['BILL_AMT1_negative']:,}. "
        f"September utilization above the limit: {unusual['september_utilization_above_1']:,}. "
        f"September utilization above five times the limit: {unusual['september_utilization_above_5']:,}. "
        f"Non-positive credit limits: {unusual['nonpositive_credit_limit']:,}. "
        f"Negative payment-amount cells across six months: {unusual['negative_payment_amounts']:,}. "
        f"Zero payment-amount cells: {unusual['zero_payment_amounts']:,}. "
        f"Unverified repayment-code cells: {unusual['repayment_unverified_code_cells']:,}, "
        f"of which code -2 accounts for {unusual['repayment_code_minus_2_cells']:,} and code 0 for "
        f"{unusual['repayment_code_0_cells']:,}. "
        f"Undocumented education rows: {unusual['EDUCATION_undocumented']:,}. "
        f"Undocumented marriage rows: {unusual['MARRIAGE_undocumented']:,}. "
        "These rows stay in the sample. The median September payment is "
        f"{_ntd(distributions['PAY_AMT1']['median'])}, so a large mass of small payments is part of the "
        "distribution rather than a data error that has been demonstrated."
    )


def _chi_square_table(rows: list[dict[str, object]]) -> str:
    header = "| Variable | Chi-square | df | Cramér's V | Minimum expected cell | Cells below 5 | q-value |"
    rule = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    body = []
    for row in rows:
        body.append(
            f"| `{row['variable']}` | {_num(row['chi_square'], 1)} | {int(row['degrees_of_freedom'])} | "
            f"{_num(row['cramers_v'])} | {_num(row['min_expected'], 1)} | {int(row['cells_below_5'])} | {_p(row['q_value'])} |"
        )
    return "\n".join([header, rule, *body])


def _rank_table(rows: list[dict[str, object]]) -> str:
    header = "| Variable | n default | n non-default | Cliff's delta | 95% interval | q-value |"
    rule = "| --- | ---: | ---: | ---: | --- | ---: |"
    body = []
    for row in rows:
        body.append(
            f"| `{row['variable']}` | {int(row['n_default']):,} | {int(row['n_non_default']):,} | "
            f"{_num(row['cliffs_delta'])} | {_num(row['cliffs_low'])} to {_num(row['cliffs_high'])} | {_p(row['q_value'])} |"
        )
    return "\n".join([header, rule, *body])


def _prevalence_phrase(rows: list[dict[str, object]]) -> str:
    return (
        "; ".join(f"{row['label']} {_pct(row['prevalence'])} (n={int(row['n']):,})" for row in rows)
        + "."
    )


def _pct(value: object) -> str:
    return f"{100 * float(value):.1f}%"


def _num(value: object, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _ntd(value: object) -> str:
    number = float(value)
    sign = "-" if number < 0 else ""
    return f"{sign}NT${abs(number):,.0f}"


def _gap(value: object) -> str:
    number = float(value)
    direction = "higher" if number >= 0 else "lower"
    return f"{_ntd(abs(number))} {direction}"


def _p(value: object) -> str:
    number = float(value)
    if number == 0:
        return "<1e-300"
    if number < 0.001:
        return f"{number:.2e}"
    return f"{number:.3f}"
