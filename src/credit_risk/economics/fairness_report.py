"""Render ``reports/fairness_assessment.md`` from the executed Phase 6 fairness block.

The report describes group-level disparities of a hypothetical decision rule on the validation
sample. It uses attributes that are excluded from the models, implements no demographic-specific
threshold and makes no claim about intent, legality or compliance. Every number is read from the
result dictionary.
"""

from __future__ import annotations

from credit_risk.economics.report_format import (
    diff_cell,
    num,
    pct,
    rate_cell,
    table,
)

Result = dict[str, object]

ATTRIBUTE_ORDER = ("SEX", "AGE", "EDUCATION", "MARRIAGE")
METRICS = (
    ("acceptance_rate", "Acceptance rate"),
    ("false_acceptance_rate", "False acceptance rate"),
    ("false_rejection_rate", "False rejection rate"),
    ("default_rate_among_accepted", "Default rate among accepted"),
)

DEFINITIONS = r"""
Let \(a_i=1\) if account \(i\) is accepted by the economic rule \(p_i\le t\), \(y_i=1\) if it defaulted
and \(g_i\) its group. Every rate is a count divided by a stated denominator.

| Measure | Definition | Denominator |
| --- | --- | --- |
| Sample size | accounts in the group | n |
| Prevalence | defaults / accounts | accounts in the group |
| Mean predicted | mean of \(p\) | accounts in the group |
| Calibration discrepancy | mean of \((p-y)\) | accounts in the group |
| Observed to expected | defaults / sum of \(p\) | |
| AUC | probability a random defaulter outranks a random non-defaulter | needs at least one of each; undefined otherwise |
| Acceptance rate | accepted / accounts | accounts in the group |
| False acceptance rate (FAR) | accepted defaults / defaults | defaulting accounts in the group |
| False rejection rate (FRR) | rejected non-defaulters / non-defaulters | non-defaulting accounts in the group |
| Default rate among accepted | accepted defaults / accepted | accepted accounts in the group |

Intervals: Wilson (95%) for proportions, a normal interval for the mean residual, DeLong for the AUC,
and the Newcombe hybrid-score interval for a difference of two proportions against the reference group.
All are conditional on the fixed predictions and thresholds, ignore dependence between cardholders and are
descriptive; none is adjusted for multiplicity.
"""


def _group_row(group: dict[str, object]) -> list[str]:
    if group["status"] == "suppressed":
        return [str(group["label"]), f"{group['n']:,}", "suppressed", "", "", "", ""]
    cal = group["calibration"]
    auc = group["roc_auc"]
    discrepancy = (
        f"{cal['calibration_discrepancy']:+.4f} "  # type: ignore[index]
        f"[{cal['calibration_discrepancy_low']:+.4f}, {cal['calibration_discrepancy_high']:+.4f}]"  # type: ignore[index]
    )
    auc_text = (
        f"{auc['auc']:.3f} [{auc['low']:.3f}, {auc['high']:.3f}]"  # type: ignore[index]
        if auc["auc"] is not None  # type: ignore[index]
        else f"undefined ({auc['n_default']} defaults, {auc['n_nondefault']} non-defaults)"  # type: ignore[index]
    )
    flag = " †" if group["status"] == "small" else ""
    return [
        f"{group['label']}{flag}",
        f"{group['n']:,}",
        rate_cell(cal["prevalence"]),  # type: ignore[index]
        num(cal["mean_predicted"], 4),  # type: ignore[index]
        discrepancy,
        num(cal["observed_to_expected"], 3),  # type: ignore[index]
        auc_text,
    ]


def _scenario_table(attribute: dict[str, object], scenario: str) -> str:
    rows = []
    for group in attribute["groups"]:  # type: ignore[index]
        if group["status"] == "suppressed":
            rows.append(
                [str(group["label"]), "", "suppressed (group below 50 accounts)", "", "", ""]
            )
            continue
        record = group["scenarios"][scenario]
        diffs = (
            group.get("difference_vs_reference", {}).get("scenarios", {}).get(scenario)  # type: ignore[union-attr]
            if "difference_vs_reference" in group
            else None
        )
        cells = [
            f"{group['label']}{' †' if group['status'] == 'small' else ''}",
            f"{record['n_accepted']:,}",
        ]
        for key, _ in METRICS:
            text = rate_cell(record[key])
            if diffs is None:
                text += " (reference)"
            else:
                text += f" (Δ {diff_cell(diffs.get(key))})"
            cells.append(text)
        rows.append(cells)
    return table(
        ["Group", "Accepted", *[title for _, title in METRICS]],
        rows,
    )


def _summary_table(result: Result) -> str:
    rows = []
    attributes = result["fairness"]["attributes"]  # type: ignore[index]
    for name in ATTRIBUTE_ORDER:
        summary = attributes[name]["comparison_summary_over_reliable_documented_groups"]
        for scenario in result["fairness"]["scenarios"]:  # type: ignore[index]
            block = summary[scenario]
            rows.append(
                [
                    name,
                    scenario,
                    f"{pct(block['acceptance_rate']['min'])} to {pct(block['acceptance_rate']['max'])} (ratio {num(block['acceptance_rate']['min_over_max'], 3)})",
                    f"{pct(block['false_acceptance_rate']['min'])} to {pct(block['false_acceptance_rate']['max'])}",
                    f"{pct(block['false_rejection_rate']['min'])} to {pct(block['false_rejection_rate']['max'])}",
                    f"{pct(block['default_rate_among_accepted']['min'])} to {pct(block['default_rate_among_accepted']['max'])}",
                ]
            )
    return table(
        [
            "Attribute",
            "L:C",
            "Acceptance rate, min to max (min / max)",
            "FAR, min to max",
            "FRR, min to max",
            "Default rate among accepted, min to max",
        ],
        rows,
    )


def _largest_gaps(result: Result) -> str:
    attributes = result["fairness"]["attributes"]  # type: ignore[index]
    best = None
    for name in ATTRIBUTE_ORDER:
        summary = attributes[name]["comparison_summary_over_reliable_documented_groups"]
        for scenario in result["fairness"]["scenarios"]:  # type: ignore[index]
            gap = summary[scenario]["acceptance_rate"]["range"]
            if best is None or gap > best[0]:
                best = (gap, name, scenario)
    assert best is not None
    cal = {
        name: attributes[name]["comparison_summary_over_reliable_documented_groups"][
            "calibration_discrepancy"
        ]
        for name in ATTRIBUTE_ORDER
    }
    prev = {
        name: attributes[name]["comparison_summary_over_reliable_documented_groups"]["prevalence"]
        for name in ATTRIBUTE_ORDER
    }
    lines = [
        f"- The largest acceptance-rate range across reliable documented groups is {100 * best[0]:.1f} percentage points "
        f"({best[1]}, {best[2]}).",
        "- Prevalence ranges across reliable documented groups: "
        + "; ".join(f"{n} {pct(prev[n]['min'])} to {pct(prev[n]['max'])}" for n in ATTRIBUTE_ORDER)
        + ".",
        "- Calibration discrepancy ranges (mean of predicted minus observed): "
        + "; ".join(f"{n} {cal[n]['min']:+.4f} to {cal[n]['max']:+.4f}" for n in ATTRIBUTE_ORDER)
        + ".",
        _miscalibrated_groups(result),
    ]
    return "\n".join(lines)


def _miscalibrated_groups(result: Result) -> str:
    """Groups whose calibration-discrepancy interval excludes zero, with the multiplicity caveat."""
    attributes = result["fairness"]["attributes"]  # type: ignore[index]
    tested = 0
    flagged = []
    for name in ATTRIBUTE_ORDER:
        for group in attributes[name]["groups"]:
            if group["status"] == "suppressed":
                continue
            cal = group["calibration"]
            if cal["calibration_discrepancy_low"] is None:
                continue
            tested += 1
            if cal["calibration_discrepancy_low"] > 0 or cal["calibration_discrepancy_high"] < 0:
                direction = "overstates" if cal["calibration_discrepancy"] > 0 else "understates"
                small = " †" if group["status"] == "small" else ""
                flagged.append(
                    f"{name} {group['label']}{small} (n = {group['n']:,}, discrepancy "
                    f"{cal['calibration_discrepancy']:+.4f}; the model {direction} risk)"
                )
    if not flagged:
        return (
            f"- Of {tested} groups with a computable calibration discrepancy, none has a 95% interval that excludes zero "
            "(unadjusted for multiplicity)."
        )
    return (
        f"- Of {tested} groups with a computable calibration discrepancy, {len(flagged)} have a 95% interval that excludes zero: "
        + "; ".join(flagged)
        + f". These intervals are unadjusted, and at the 95% level about {tested / 20:.1f} of {tested} would exclude zero "
        "by chance if every group were calibrated, but groups within one attribute partition the same sample and are not "
        "independent (for example, a positive discrepancy in one MARRIAGE group tends to accompany a negative one in another). † marks a flagged small group, whose interval is wide and whose "
        "estimate is unstable. A group-level probability error matters for decisions to the extent that it moves "
        "accounts across the threshold; accounts near the threshold are the most susceptible, and a flipped decision "
        "costs more the farther the account is from it. Overstated risk raises the rejection rate relative to what correct "
        "probabilities would give, other things equal. The acceptance rates in the tables below are what the rule "
        "actually produced."
    )


def _proxy(result: Result) -> str:
    attrs = result["fairness"]["attributes"]  # type: ignore[index]
    sex = attrs["SEX"]["score_association"]
    age = attrs["AGE"]["score_association"]
    edu = attrs["EDUCATION"]["score_association"]
    mar = attrs["MARRIAGE"]["score_association"]
    rows = [
        [
            "SEX",
            sex["statistic"],
            f"{sex['auc']:.3f} [{sex['low']:.3f}, {sex['high']:.3f}]",
            f"{sex['n_female']:,} female, {sex['n_male']:,} male",
        ],
        [
            "AGE",
            age["statistic"],
            f"{age['rho']:+.3f} [{age['low']:+.3f}, {age['high']:+.3f}]",
            f"{age['n']:,}",
        ],
        ["EDUCATION", edu["statistic"], f"{edu['eta_squared']:.4f}", f"{edu['n']:,}"],
        ["MARRIAGE", mar["statistic"], f"{mar['eta_squared']:.5f}", f"{mar['n']:,}"],
    ]
    return table(["Attribute", "Statistic", "Value [95% CI]", "Accounts"], rows)


DISCUSSION = r"""
**Demographic parity** asks that the acceptance rate be equal across groups. The economic rule has no
reason to satisfy it: if groups differ in their default risk the cost-minimizing rule accepts them at different
rates. The acceptance-rate ranges above measure how far the rule is from parity; they do not say
whether the difference is justified.

**Equalized odds** asks for equal false acceptance and false rejection rates across groups. The
rates above are the quantities to compare. Differences in FAR and FRR arise whenever score distributions differ
across groups, which happens when base rates differ even if the score is equally accurate. An interval for a
difference that includes zero is consistent with equality but is not a demonstration of it, and these intervals
are not adjusted for the number of comparisons.

**Group calibration** asks that a predicted probability mean the same thing in every group. The table of
calibration discrepancies and observed-to-expected ratios is the descriptive check. Good group calibration of the score does not imply that the
decisions at a common threshold have equal error rates across groups.

**Base rates and the incompatibility of criteria.** When prevalence differs between groups, a score
that is calibrated within groups cannot in general also equalize false acceptance and false rejection rates, unless
prediction is perfect (Kleinberg, Mullainathan and Raghavan, 2016; Chouldechova, 2017). The three criteria therefore
cannot all be satisfied simultaneously here, and choosing among them is a normative decision, not a statistical one.
The report does not choose, and it does not adjust the rule to approach any criterion.

**Proxy discrimination.** The models do not use SEX, AGE, EDUCATION or MARRIAGE, but exclusion does not guarantee that
the score is unrelated to them: other features (payment history, bill and payment amounts, credit limit) may carry
group information. The association diagnostics show how strongly the score is related to each attribute. A
weak association does not rule out disparity in group error rates, and a strong one would not by itself show that
a group is treated differently for a prohibited reason.

**Tradeoffs.** Imposing parity or equalized error rates through group-specific thresholds would raise expected
cost under the model, would use the attribute directly in the decision, and might itself be restricted. No such
threshold is implemented or evaluated, and the frozen protocol prohibits them.

**Undocumented codes.** The source documentation defines SEX as 1 and 2, EDUCATION as 1 to 4 and MARRIAGE as 1 to 3.
Codes that appear in the data but not in the documentation (EDUCATION 0, 5 and 6, MARRIAGE 0) are not recoded or merged
into documented categories. They are reported as separate and pooled "unknown" rows, flagged or
suppressed according to size, and are excluded from the comparisons among documented groups.

**What this analysis does not do.** It does not infer intent or causation, does not assess legality or regulatory
compliance, and does not establish that the rule is or is not fair. It describes how a hypothetical decision rule, whose costs
are scenario inputs, would be distributed across groups in one 2005 Taiwanese validation sample.
"""


def build_fairness_report(result: Result, *, sample: str = "validation") -> str:
    """The full fairness assessment text for the ``validation`` (Phase 6) or ``holdout`` (Phase 7) sample."""
    holdout = sample == "holdout"
    fairness = result["fairness"]
    attributes = fairness["attributes"]  # type: ignore[index]
    scenarios = list(fairness["scenarios"])  # type: ignore[index]
    opening = (
        "Phase 7 of the consumer credit risk study, **final holdout sample** (6,000 accounts, scored once). "
        if holdout
        else "Phase 6 of the consumer credit risk study, **validation sample only**. "
    )
    sections = [
        "# Fairness assessment of the economic decision rule"
        + (" on the final holdout" if holdout else ""),
        opening + "SEX, AGE, EDUCATION and MARRIAGE are "
        "excluded from the models. This audit describes how the primary random forest (identity calibration) applied at "
        "the analytic threshold \\(t=C/(L+C)\\) is distributed across those groups at "
        f"{', '.join(scenarios[:-1])} and {scenarios[-1]}. It describes, and does not certify. It makes no claim about intent, legality or regulatory compliance, "
        "and implements no group-specific threshold. "
        + (
            "The audit definitions, groups and reliability rules are those frozen in Phase 6 and were not changed after the "
            "holdout was scored. The audit is descriptive and is not one of the six confirmatory comparisons. "
            if holdout
            else "All results are exploratory and descriptive and are conditional "
            "on fixed predictions; intervals are unadjusted for multiplicity and do not allow for dependence between cardholders."
        )
        + (
            "Intervals are conditional on fixed predictions, are unadjusted for multiplicity and do not allow for dependence "
            "between cardholders."
            if holdout
            else ""
        ),
        "## 1. Definitions",
        DEFINITIONS,
        "## 2. Groups and reliability rules",
        "Groups were fixed in advance. SEX, EDUCATION and MARRIAGE use the documented codes. AGE uses the bands 21-29, 30-39, 40-49 and 50+ "
        "(ages below 21 would receive their own label rather than be dropped). The reference group for differences is the largest documented "
        + (
            "group by validation account count (the frozen rule, not recomputed from holdout counts). "
            if holdout
            else "group. "
        )
        + "Undocumented codes keep their own row, and are also pooled. Reliability rules, defined before the results: "
        "groups with fewer than 50 accounts are suppressed (no rate is shown); groups below 200 accounts are flagged †; a rate with a denominator below 30 is suppressed "
        "and below 100 is flagged †; an AUC needs both outcome classes and is undefined otherwise. Suppressed or undefined values are never printed as zero.",
        "## 3. Summary across groups",
        "Minimum and maximum over reliable documented groups (the documented groups that are neither suppressed nor flagged small). "
        "These are descriptive ranges, not tests.\n",
        _largest_gaps(result),
        "",
        _summary_table(result),
        "\n![Holdout fairness](figures/holdout_fairness.png)"
        if holdout
        else "\n![Validation fairness](figures/validation_fairness.png)",
    ]
    for index, name in enumerate(ATTRIBUTE_ORDER, start=4):
        attribute = attributes[name]
        rows = [_group_row(g) for g in attribute["groups"]]
        sections.append(f"## {index}. {name}")
        sections.append(
            f"Reference group: **{attribute['reference_group']}**. Differences (Δ) are in percentage points against the reference "
            "group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.\n"
        )
        sections.append("#### Prevalence, calibration and discrimination\n")
        sections.append(
            table(
                [
                    "Group",
                    "n",
                    "Prevalence [95% CI]",
                    "Mean predicted",
                    "Calibration discrepancy, mean(p - y) [95% CI]",
                    "Observed / expected",
                    "AUC [95% CI]",
                ],
                rows,
            )
        )
        for scenario in scenarios:
            sections.append(f"\n#### Decisions at {scenario}\n")
            sections.append(_scenario_table(attribute, scenario))
    sections.extend(
        [
            "## 8. Is the score associated with the attributes? (proxy diagnostics)",
            "These diagnostics measure how strongly the score is associated with each attribute. "
            "For SEX, the value below 0.5 means females tend to have lower scores than males.\n",
            _proxy(result),
            "## 9. Discussion",
            DISCUSSION.replace("2005 Taiwanese validation sample", "2005 Taiwanese holdout sample")
            if holdout
            else DISCUSSION,
            "## 10. Limitations",
            "- One snapshot of one issuer in 2005, in one country. The attributes are recorded as in the source file, and their coding was not verified beyond the published documentation.\n"
            "- Group sample sizes are modest for some groups, and many group-level intervals are wide. A difference with an interval that includes zero is not evidence of equality.\n"
            "- The costs are scenario inputs, and the decisions are hypothetical. The audit says nothing about actual lending practice.\n"
            + (
                "- The holdout audit is descriptive and is not one of the pre-specified confirmatory comparisons. Its groups were not redefined after the results were seen.\n"
                if holdout
                else "- Comparisons are on the same validation sample that was already used in Phases 4 and 5, so none of these results is confirmatory.\n"
            )
            + "- Intersectional groups (for example SEX by AGE) are not examined because of sample size.\n"
            "- Proxy diagnostics are marginal associations and do not identify which features carry group information.",
        ]
    )
    return "\n\n".join(sections) + "\n"
