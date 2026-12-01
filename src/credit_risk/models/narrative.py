"""Markdown report rendered only from the development-sample result dictionary."""

from __future__ import annotations

from credit_risk.models.estimators import XGBOOST_DECISION

__all__ = ["render_report"]


def render_report(result: dict[str, object]) -> str:
    sample = result["sample"]
    models = result["models"]
    selected = str(result["selected_procedure"])
    lines = [
        "# Development-sample model comparison",
        "",
        "Development partition only. Validation and holdout outcomes were not read. "
        "No calibrator was fit.",
        "",
        "## 1. Executive summary",
        "",
        (
            f"The development partition has {int(sample['n']):,} accounts and a default prevalence of "
            f"{_pct(sample['prevalence'])}. Every probability below is an outer-fold prediction: "
            "the row was excluded from preprocessing, from the estimator, and from the inner search "
            "that chose that fold's hyperparameters."
        ),
        "",
        _headline(result),
        "",
        _choice_paragraph(result, selected),
        "",
        "## 2. Specifications",
        "",
        (
            "The Bernoulli contribution of one account is `y ln p + (1 - y) ln(1 - p)`. "
            "The sample is not reweighted, and no synthetic minority rows are added. "
            "The intercept-only maximum likelihood estimate on a training fold is the fold prevalence: "
            "the score `k / p - (n - k) / (1 - p)` is zero at `p = k / n`."
        ),
        "",
        (
            "Model 1 is an unpenalized logit on `LIMIT_BAL` alone. "
            "The out-of-fold fit standardizes the limit with the training-fold mean and population "
            "standard deviation. Standardization does not change the unpenalized fitted probabilities. "
            "The reported odds ratio uses a separate development-sample fit in units of NT$100,000."
        ),
        "",
        (
            "Model 2, the H2 expanded logit, uses the credit limit, the six repayment-status codes, "
            "the six statement balances, and the six payment amounts. "
            "Status codes are indicators. The reference category is documented pay duly, code -1, "
            "when that code is in the fitting fold. A code that is absent from the fitting fold and "
            "present in the prediction fold stays in the sample and is coded as the reference. "
            "The predictive specification is L2-penalized. `C` is chosen by inner logarithmic loss "
            "from 0.01, 0.1, 1, 10, and 100. Penalized coefficients are not given Wald intervals."
        ),
        "",
        (
            "Model 3 is a random forest on the same expanded design. The grid has eight entries "
            "covering 200 or 400 trees, depth 4, 8, 12, or unrestricted, minimum leaf size 20 or 50, "
            "and feature subsampling `sqrt` or one half."
        ),
        "",
        XGBOOST_DECISION
        + " The prospective protocol called for one nonlinear ensemble and did not name an "
        "implementation. Fitting two families and a nested procedure that chooses between them, "
        "and using histogram gradient boosting in place of XGBoost, are methodological amendments "
        "made after the prospective design. They are not part of it. The boosting grid has eight entries covering depth 3 or 5, learning rate 0.05 or 0.1, "
        "100 or 200 rounds, L2 regularization 1 or 10, and column subsampling 0.8 or 1. "
        "Early stopping is off, so the inner search, rather than an internal validation slice, "
        "chooses the number of rounds. The minimum leaf size is fixed at 20.",
        "",
        (
            "H1 compares the expanded logit with each pre-specified nonlinear family and with the "
            "nested procedure that picks the family inside the outer training fold. "
            "The family-specific out-of-fold scores are honest for those pre-specified families. "
            "Picking the family with the better out-of-fold score after seeing both scores would "
            "reuse the evaluation rows. The nested score does the selection inside the training fold. "
            "Equal inner losses keep the random forest."
        ),
        "",
        "## 3. Cross-validation",
        "",
        (
            f"Outer cross-validation is stratified {int(result['protocol']['outer_splits'])}-fold, "
            f"shuffled with seed {int(result['protocol']['seed'])}. "
            f"Inner selection is stratified {int(result['protocol']['inner_splits'])}-fold. "
            "The same outer folds are used for every specification. "
            f"{result['protocol']['account_split_limitation']} "
            "The fold losses are not treated as independent draws and are not entered in a t-test."
        ),
        "",
        "## 4. Out-of-fold performance",
        "",
        _metric_table(models),
        "",
        _metric_notes(result),
        "",
        _fold_table(models),
        "",
        _cutoff_paragraph(models),
        "",
        "## 5. H2. History beyond the credit limit",
        "",
        _comparison_paragraph(
            "The expanded logit minus the limit-only logit",
            result["h2"],
            "A negative loss difference means the expanded logit assigns higher Bernoulli likelihood.",
        ),
        "",
        "## 6. H1. Nonlinear ensembles against the expanded logit",
        "",
        _comparison_paragraph(
            "Random forest minus expanded logit",
            result["h1"]["random_forest"],
            "A negative loss difference means the forest assigns higher Bernoulli likelihood.",
        ),
        "",
        _comparison_paragraph(
            "Gradient boosting minus expanded logit",
            result["h1"]["gradient_boosting"],
            "A negative loss difference means the boosting model assigns higher Bernoulli likelihood.",
        ),
        "",
        _comparison_paragraph(
            "Nested nonlinear procedure minus expanded logit",
            result["h1"]["nested_nonlinear"],
            "This is the comparison that includes family selection inside each training fold.",
        ),
        "",
        (
            "Folds selecting each family, by inner logarithmic loss: "
            + ", ".join(
                f"{name} {count}" for name, count in result["h1"]["folds_selecting_family"].items()
            )
            + f". Tie break: {result['h1']['tie_break']}."
        ),
        "",
        (
            "These intervals resample accounts while holding the generated probabilities fixed, so "
            "they are conditional on those predictions. They do not repeat training or "
            "hyperparameter search, and they do not widen the interval for person-level or "
            "calendar dependence. They may therefore understate the full uncertainty, and their "
            "actual coverage is not known. "
            "Development cross-validation does not establish performance on a later book."
        ),
        "",
        "## 7. Unpenalized coefficients",
        "",
        _coefficient_section(result["interpretation"]),
        "",
        "## 8. Permutation importance",
        "",
        _importance_section(result["permutation_importance"]),
        "",
        "## 9. Temporal sensitivity",
        "",
        _sensitivity_section(
            result["temporal_sensitivity"],
            models,
            (
                "September repayment status, September statement balance, and the September payment "
                "are removed. The outer folds stay the same. The nonlinear family in each fold is the "
                "family the primary inner search selected; its hyperparameters are retuned on the "
                "reduced columns. This does not identify whether the September status is fixed before "
                "the label."
            ),
        ),
        "",
        "## 10. Exploratory financial features",
        "",
        _sensitivity_section(
            result["exploratory_features"],
            models,
            (
                "This specification is not H1 or H2. It uses the limit, September status, documented "
                "delay months, average utilization, statement and payment slopes, the six-month mean "
                "payment, and the September-over-August payment ratio. Undefined ratios are median-imputed "
                "from the training fold and marked with a missing indicator. Average utilization is the "
                "only utilization summary, so the mean, the maximum, and the September ratio are not "
                "entered together. Raw monthly statements and payments are not in this specification."
            ),
        ),
        "",
        "## 11. Calibration handoff",
        "",
        _handoff_section(result["calibration_handoff"]),
        "",
        "## 12. Limitations",
        "",
        (
            "The accounts are a 2005 Taiwanese extract with an unknown sampling fraction. "
            "A unique account identifier is not a unique person. Every account shares the same "
            "calendar window, so the holdout that a later phase will score is not an out-of-time test. "
            "The outcome is next-month default, and the source page does not define a days-past-due "
            "cutoff inside that month. September fields are the history closest to the label."
        ),
        "",
        (
            "Codes -2 and 0 remain unverified. They are separate indicators, not points on a delay scale. "
            "The credit limit is not exposure at default. No loss given default is estimated. "
            "Demographic columns and the identifier are not in any primary design. "
            "Associations in the coefficients are conditional on the other included columns. "
            "They are not causal effects."
        ),
        "",
        (
            "The bootstrap and the fold ranges understate uncertainty from retraining, from the "
            "hyperparameter grid, and from dependence across accounts. "
            "The grids are a documented modest design, not an exhaustive search. "
            "Histogram gradient boosting does not subsample rows."
        ),
        "",
        _boundary_paragraph(result.get("grid_boundary")),
        "",
        "## 13. Integrity and execution notes",
        "",
        _integrity_section(result),
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m credit_risk.models.report",
        "```",
        "",
    ]
    return "\n".join(lines)


def _headline(result: dict[str, object]) -> str:
    models = result["models"]
    h2 = result["h2"]["logarithmic_loss"]
    h1 = result["h1"]["nested_nonlinear"]["logarithmic_loss"]
    return (
        f"Out-of-fold logarithmic loss is {_num(models['intercept']['oof']['logarithmic_loss'])} "
        f"for the intercept, {_num(models['limit_logit']['oof']['logarithmic_loss'])} for the limit-only logit, "
        f"{_num(models['expanded_logit']['oof']['logarithmic_loss'])} for the expanded logit, "
        f"{_num(models['random_forest']['oof']['logarithmic_loss'])} for the random forest, "
        f"{_num(models['gradient_boosting']['oof']['logarithmic_loss'])} for gradient boosting, and "
        f"{_num(models['nested_nonlinear']['oof']['logarithmic_loss'])} for the nested nonlinear procedure. "
        f"H2, expanded minus limit, changes logarithmic loss by {_signed(h2['difference'])} "
        f"(percentile interval {_signed(h2['low'])} to {_signed(h2['high'])}). "
        f"H1, nested procedure minus expanded logit, changes logarithmic loss by {_signed(h1['difference'])} "
        f"(percentile interval {_signed(h1['low'])} to {_signed(h1['high'])})."
    )


def _metric_table(models: dict[str, dict[str, object]]) -> str:
    header = (
        "| Model | Log loss | Brier | ROC AUC | Average precision | Fold log-loss SD |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |"
    )
    order = (
        "intercept",
        "limit_logit",
        "expanded_logit",
        "random_forest",
        "gradient_boosting",
        "nested_nonlinear",
    )
    body = []
    for name in order:
        block = models[name]
        oof = block["oof"]
        body.append(
            f"| `{name}` | {_num(oof['logarithmic_loss'])} | {_num(oof['brier_score'])} | "
            f"{_num(oof['roc_auc'])} | {_num(oof['average_precision'])} | {_num(block['fold_log_loss_sd'])} |"
        )
    return "\n".join([header, *body])


def _fold_table(models: dict[str, dict[str, object]]) -> str:
    names = (
        "intercept",
        "limit_logit",
        "expanded_logit",
        "random_forest",
        "gradient_boosting",
        "nested_nonlinear",
    )
    n_folds = len(models["intercept"]["folds"])
    header = (
        "| Fold | "
        + " | ".join(f"`{name}`" for name in names)
        + " |\n| --- | "
        + " | ".join("---:" for _ in names)
        + " |"
    )
    body = []
    for fold_id in range(n_folds):
        cells = []
        for name in names:
            cells.append(_num(models[name]["folds"][fold_id]["logarithmic_loss"]))
        body.append(f"| {fold_id} | " + " | ".join(cells) + " |")
    return "Fold logarithmic losses.\n\n" + "\n".join([header, *body])


def _cutoff_paragraph(models: dict[str, dict[str, object]]) -> str:
    parts = [
        "At a cutoff of 0.5 the following counts are descriptive. The cutoff is not a selection rule and is not an economic threshold."
    ]
    for name in ("expanded_logit", "random_forest", "gradient_boosting", "nested_nonlinear"):
        counts = models[name]["oof"]["at_one_half"]
        parts.append(
            f"`{name}` predicts {int(counts['predicted_defaults']):,} defaults, "
            f"accuracy {_pct(counts['accuracy'])}, sensitivity {_maybe_pct(counts['sensitivity'])}, "
            f"specificity {_maybe_pct(counts['specificity'])}, precision {_maybe_pct(counts['precision'])}, "
            f"F1 {_maybe_num(counts['f1'])}."
        )
    return " ".join(parts)


def _comparison_paragraph(title: str, block: dict[str, object], gloss: str) -> str:
    lines = [f"### {title}", "", gloss, ""]
    for metric in ("logarithmic_loss", "brier_score", "roc_auc"):
        row = block[metric]
        relative = row["relative_to_reference"]
        relative_text = "undefined" if relative is None else _pct(relative)
        lines.append(
            f"- {metric}: difference {_signed(row['difference'])}, "
            f"percentile interval {_signed(row['low'])} to {_signed(row['high'])}, "
            f"relative to the reference score {relative_text}."
        )
    return "\n".join(lines)


def _coefficient_section(interpretation: dict[str, object]) -> str:
    if interpretation.get("status") == "not_run":
        return "The unpenalized fits were not run."
    parts = [
        (
            "Maximum likelihood estimates below use the whole development sample. "
            "They are a reading of the fitted logit, not the out-of-fold score. "
            "A Wald interval is reported only when the fit converged, every coefficient and "
            "standard error is finite, no coefficient exceeds 15 in absolute value, no standard "
            "error exceeds 10, and the design condition number is below 1e8. "
            "Those rules guard against a singular design and against very large coefficients. "
            "They do not test for separation. A large coefficient is a heuristic flag, and a "
            "singular matrix is a statement about the rank of the design. "
            "None of this is a claim that the retained coefficients are causal."
        )
    ]
    for key, label in (
        ("limit_only", "Limit-only logit"),
        ("saturated_expanded", "Saturated expanded logit"),
        ("reduced_financial", "Reduced financial logit"),
        ("exploratory_financial", "Exploratory financial logit"),
    ):
        fit = interpretation[key]
        parts.append(_fit_paragraph(label, fit))
    parts.append(_utilization_sentence(interpretation["exploratory_financial"]))
    parts.append(str(interpretation["reduced_definition"]))
    parts.append(str(interpretation["exploratory_definition"]))
    return "\n\n".join(parts)


def _fit_paragraph(label: str, fit: dict[str, object]) -> str:
    diagnosis = (
        f"{label}: converged {fit['converged']}, design rank {int(fit['design_rank'])} of "
        f"{int(fit['n_columns'])} columns, rank deficient {fit['rank_deficient']}, "
        f"condition number {_num(fit['condition_number'], 1)}, "
        f"large-coefficient flag {_flag(fit['large_coefficient_flag'])}, "
        "separation not established (no formal test was run), "
        f"Wald intervals reported {fit['wald_intervals_reported']}."
    )
    if not fit["wald_intervals_reported"]:
        failure = fit.get("failure")
        if fit["rank_deficient"]:
            diagnosis += (
                " The design is rank deficient, so the unpenalized maximum likelihood estimate is "
                "not identified. Sparse repayment categories make quasi-separation plausible, "
                "but no diagnostic that establishes it was run."
            )
        if failure:
            return diagnosis + f" The optimizer reported: {failure}."
        return diagnosis + " Intervals are withheld."
    shown = []
    for row in fit["coefficients"]:
        if row["term"] == "intercept":
            continue
        shown.append(
            f"{row['term']}: odds ratio {_num(row['odds_ratio'])} "
            f"(interval {_num(row['odds_low'])} to {_num(row['odds_high'])})"
        )
        if len(shown) >= 8:
            break
    extra = ""
    if len(fit["coefficients"]) > 9:
        extra = " The remaining terms are in the machine-readable result."
    return diagnosis + " " + "; ".join(shown) + "." + extra


def _importance_section(rows: list[dict[str, object]]) -> str:
    if not rows:
        return "Permutation importance was not run."
    header = (
        "Importance is the increase in outer-test logarithmic loss after permuting one raw column. "
        "Dummy columns that belong to one status variable are moved together because the raw code is permuted "
        "before the training-fold design is applied. Adjacent statement balances are highly correlated, "
        "so a modest increase can mean the signal is shared rather than absent.\n\n"
        "| Column | Mean log-loss increase | SD |\n| --- | ---: | ---: |"
    )
    body = [
        f"| `{row['column']}` | {_num(row['mean_log_loss_increase'])} | {_num(row['sd'])} |"
        for row in rows[:12]
    ]
    return "\n".join([header, *body])


def _sensitivity_section(
    block: dict[str, object],
    models: dict[str, dict[str, object]],
    introduction: str,
) -> str:
    if block.get("status") == "not_run":
        return introduction + " This sensitivity was not run."
    logit = block["logistic"]["oof"]["logarithmic_loss"]
    nonlinear = block["selected_nonlinear"]["oof"]["logarithmic_loss"]
    primary = models["expanded_logit"]["oof"]["logarithmic_loss"]
    return (
        f"{introduction} Out-of-fold logarithmic loss is {_num(logit)} for the retuned logit and "
        f"{_num(nonlinear)} for the frozen-family nonlinear model. "
        f"The primary expanded logit, which keeps the September columns, has logarithmic loss {_num(primary)}. "
        f"The logit difference, sensitivity minus primary, is {_signed(float(logit) - float(primary))}."
    )


def _handoff_section(block: dict[str, object]) -> str:
    families = ", ".join(
        f"fold {index} {name}" for index, name in enumerate(block["oof_family_by_fold"])
    )
    mismatch = (
        "The refit family matches the family chosen in every fold."
        if block["refit_family_matches_every_fold"]
        else (
            "The out-of-fold probabilities of the nested procedure come from fold-specific family "
            f"selection ({families}), whereas the development refit selected "
            f"`{block['refit_family']}` once. A calibrator is fit on the former and applied to the "
            "latter, so the two probability distributions are not produced by one fixed estimator. "
            "Phase 5 must account for that difference when it fits and evaluates calibrators."
        )
    )
    return (
        f"`{block['primary_candidate']}` is the primary candidate for Phase 5, and "
        f"`{block['secondary_benchmark']}` is retained as a secondary benchmark. "
        f"Phase 5 should fit candidate calibrators on the out-of-fold probabilities of `{block['selected_procedure']}` "
        f"and apply them to a development-sample refit. The refit selected by a fresh inner search is "
        f"`{block['full_sample_estimator']}` with parameters `{block['full_sample_parameters']}`. "
        f"{mismatch} "
        f"Its apparent in-sample logarithmic loss is {_num(block['apparent_insample_logarithmic_loss'])}. "
        f"The out-of-fold logarithmic loss of the same procedure is {_num(block['oof_logarithmic_loss'])}. "
        f"Out-of-fold probability deciles are {_deciles(block['oof_probability_deciles'])}. "
        f"In-sample probability deciles are {_deciles(block['insample_probability_deciles'])}. "
        f"{block['note']}"
    )


def _deciles(values: dict[str, float]) -> str:
    return ", ".join(f"{name} {_num(value)}" for name, value in values.items())


def _num(value: object, digits: int = 4) -> str:
    if value is None:
        return "undefined"
    return f"{float(value):.{digits}f}"


def _signed(value: object) -> str:
    number = float(value)
    return f"{number:+.{4}f}"


def _pct(value: object) -> str:
    return f"{100 * float(value):.1f}%"


def _maybe_pct(value: object) -> str:
    if value is None:
        return "undefined"
    return _pct(value)


def _maybe_num(value: object) -> str:
    if value is None:
        return "undefined"
    return _num(value)


def _choice_paragraph(result: dict[str, object], selected: str) -> str:
    models = result["models"]
    nested = [float(row["logarithmic_loss"]) for row in models["nested_nonlinear"]["folds"]]
    expanded = [float(row["logarithmic_loss"]) for row in models["expanded_logit"]["folds"]]
    favoring = sum(1 for left, right in zip(nested, expanded, strict=True) if left < right)
    return (
        f"The procedure carried forward for calibration is `{selected}`, the primary candidate "
        "for Phase 5. The expanded regularized logit stays as a secondary benchmark. "
        "The final choice between those two compares pooled outer-fold logarithmic loss. "
        "The nested search protects the family and hyperparameter choice inside each training "
        "fold, but it does not protect this last comparison, so the outer folds that evaluate "
        "the procedures also informed which one was carried forward. "
        f"The nested procedure has the lower fold loss in {favoring} of {len(nested)} outer folds. "
        "A tie would keep the expanded logit."
    )


def _metric_notes(result: dict[str, object]) -> str:
    notes = [
        "Average precision is the step-wise sum of `(R_k - R_{k-1}) P_k` over distinct score "
        "thresholds, as in scikit-learn. Accounts with the same score enter the ranking together."
    ]
    refresh = result.get("metric_refresh")
    if isinstance(refresh, dict):
        notes.append(str(refresh["summary"]))
    notes.append(
        "The pooled intercept-only ROC AUC can differ slightly from 0.5. Each outer fold predicts "
        "its own training-fold prevalence, so the constant score differs a little between folds. "
        "Within one fold the scores are tied and the AUC is exactly 0.5. After pooling, accounts "
        "from folds with a higher constant score rank above accounts from folds with a lower one, "
        "and that ordering carries only the small differences between fold prevalences. It is not "
        "information about individual accounts."
    )
    return " ".join(notes)


def _utilization_sentence(fit: dict[str, object]) -> str:
    for row in fit["coefficients"]:
        if str(row["term"]).startswith("average utilization") and "odds_low" in row:
            low, high = float(row["odds_low"]), float(row["odds_high"])
            includes = low <= 1.0 <= high
            return (
                "In the exploratory logit, the estimated conditional association of average "
                f"utilization with the log odds of default is close to zero (odds ratio "
                f"{_num(row['odds_ratio'])}, interval {_num(low)} to {_num(high)}), and the "
                f"interval {'includes' if includes else 'excludes'} the null value of 1. "
                "That describes this specification and sample. It does not show that utilization "
                "is unrelated to default."
            )
    return "Average utilization has no reported interval in the exploratory logit."


def _flag(value: object) -> str:
    return "not available" if value is None else str(bool(value))


def _boundary_paragraph(findings: object) -> str:
    if not findings:
        return "No numeric hyperparameter was chosen at the same grid extreme in every outer fold."
    items = "; ".join(
        f"{row['family']} `{row['parameter']}` = {row['value']} was the {row['edge']} offered value "
        f"({', '.join(row['offered'])}) in all {int(row['n_folds'])} outer folds"
        for row in findings
    )
    return (
        "Grid boundary. "
        + items
        + ". Each of these choices sits at an edge of the grid that was offered, so a setting "
        "beyond that edge was not evaluated and might have scored better. The grids were not "
        "widened after this was observed, and the grids are partial designs, not full factorials."
    )


def _integrity_section(result: dict[str, object]) -> str:
    integrity = result.get("integrity")
    execution = result.get("execution")
    parts = []
    if isinstance(integrity, dict):
        parts.append(
            f"Workbook SHA-256 `{integrity['workbook_sha256']}`. Partition file SHA-256 "
            f"`{integrity['partition_sha256']}`. "
            + (
                "The partition membership was regenerated from the Phase 2 rule "
                "(`grouped_split` on the identifiers 1 through 30,000, seed "
                f"{int(result['protocol']['seed'])}) and matches the stored file exactly. "
                if integrity.get("matches_phase2_assignment")
                else "The partition membership was not confirmed against the Phase 2 rule. "
            )
            + "The partition file was not rewritten."
        )
    parts.append(
        "The workbook loader reads the whole source workbook into memory and then keeps only the "
        "development rows. Rows of the calibration and holdout partitions are present in memory "
        "for that moment, are not returned, and are not summarized, scored, or analyzed. "
        "The separation of partitions is enforced after the read, not by reading less."
    )
    if isinstance(execution, dict):
        parts.append(str(execution["note"]))
    return "\n\n".join(parts)
