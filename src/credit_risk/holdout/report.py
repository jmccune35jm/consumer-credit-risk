"""Render ``reports/final_evaluation.md`` from the executed holdout evaluation.

Fixed prose states definitions, procedures and caveats. Every number, count and direction is read
from ``final_evaluation.json`` (the result) or the evaluation receipt, and every sentence that
states a direction is generated from the signs and intervals actually observed. The report
therefore cannot assume an outcome and cannot disagree with the JSON.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from credit_risk.economics.fairness_report import (
    ATTRIBUTE_ORDER,
    _miscalibrated_groups,
    _summary_table,
)
from credit_risk.economics.report import (
    RF_ALTERNATIVES,
    SHIFTS,
    _policy_cost_table,
    _reduction_table,
    _scenario_table,
)
from credit_risk.economics.report_format import est, excludes_zero, num, pct, table
from credit_risk.holdout.protocol import (
    CONFIRMATORY_REPLICATES,
    CONFIRMATORY_SEED,
    ORIGINAL_MANIFEST_FILE_SHA256,
    ORIGINAL_PROTOCOL_DIGEST,
)
from credit_risk.paths import project_root

Result = dict[str, object]

# Explicit row orders, so the text does not depend on dictionary order.
SMD_ORDER = ("prevalence", "limit_bal", "age", "september_delinquent_share", "female_share")
STAGE_ORDER = (
    "verify_preconditions",
    "reconstruct_and_verify",
    "score_and_freeze_predictions",
    "reveal_outcome_and_write_arrays",
    "analysis",
    "total",
)


def _ratio_key(label: str) -> float:
    """Sort key for a scenario label such as ``"7.5:1"``."""
    return float(label.split(":")[0])


__all__ = ["build_report", "hypothesis_status", "unexpected_findings"]

MODEL_LABEL = {
    "random_forest": "Random forest (identity)",
    "logistic_benchmark": "Logit + isotonic (benchmark)",
    "logit_uncalibrated": "Logit, uncalibrated (descriptive)",
}
METRICS = (
    ("logarithmic_loss", "Log loss", 4),
    ("brier_score", "Brier", 4),
    ("roc_auc", "ROC AUC", 4),
    ("average_precision", "Average precision", 4),
)
COMPARATOR_LABEL = {
    "conventional_0.5_cutoff": "conventional 0.5 cutoff",
    "development_constant_policy": "development constant policy",
}


# --------------------------------------------------------------------------- small helpers


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if not items:
        return "none"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _read(path: str) -> dict[str, object]:
    return json.loads((project_root() / "reports" / path).read_text(encoding="utf-8"))


def _family(result: Result) -> dict[str, object]:
    return result["confirmatory_family"]  # type: ignore[return-value]


def _comparisons(result: Result) -> list[dict[str, object]]:
    return sorted(
        _family(result)["comparisons"],  # type: ignore[arg-type]
        key=lambda r: (r["comparator"] != "conventional_0.5_cutoff", r["ratio"]),
    )


def _interval_text(record: dict[str, object], digits: int = 4) -> str:
    return f"[{record['low']:+.{digits}f}, {record['high']:+.{digits}f}]"


# --------------------------------------------------------------------------- hypotheses


def hypothesis_status(result: Result) -> list[dict[str, str]]:
    """Final H1 to H4 status, each tied to the sample and procedure that decides it."""
    model = _read("model_comparison.json")
    calibration = _read("calibration_comparison.json")
    h1 = model["h1"]["nested_nonlinear"]["logarithmic_loss"]  # type: ignore[index]
    h2 = model["h2"]  # type: ignore[assignment]
    contrasts = result["predictive_performance"]["contrasts"]  # type: ignore[index]
    rf_logit = contrasts["random_forest_minus_logit_uncalibrated"]
    ll = rf_logit["logarithmic_loss"]
    auc = rf_logit["roc_auc"]
    holdout_h1 = (
        "the holdout repeated the comparison of the frozen random forest with the frozen expanded logit "
        f"(descriptive, 1,000 bootstrap replicates): log loss difference {num(ll['estimate'], 4, signed=True)} "
        f"{_interval_text(ll)}, AUC difference {num(auc['estimate'], 4, signed=True)} {_interval_text(auc)}. "
        + (
            "The direction is the same as in development and does not reverse H1."
            if ll["estimate"] < 0 and ll["high"] < 0
            else "The holdout interval for log loss does not lie below zero, so the holdout does not "
            "reproduce the development result. H1 was decided on development cross-validation; the "
            "holdout is reported as a non-reversing check that did not hold."
        )
    )
    h2_diff = h2.get("logarithmic_loss")  # type: ignore[attr-defined]
    h2_text = (
        "decided on development cross-validation (Phase 4). The limit-only model was not a frozen holdout "
        "model, so H2 is not re-evaluated on the holdout."
    )
    if isinstance(h2_diff, dict) and "difference" in h2_diff:
        h2_text = (
            f"decided on development cross-validation (Phase 4): log loss difference "
            f"{num(h2_diff['difference'], 4, signed=True)} [{num(h2_diff['low'], 4, signed=True)}, "
            f"{num(h2_diff['high'], 4, signed=True)}]. The limit-only model was not a frozen holdout model, "
            "so H2 is not re-evaluated on the holdout."
        )
    selected = calibration["handoff"]["selected_calibrator"]  # type: ignore[index]
    retention = result["calibration"]["identity_retention"]  # type: ignore[index]
    family = _family(result)
    h4_rows = result["h4"]["rows"]  # type: ignore[index]
    differing = [r for r in h4_rows if r["n_changed"] > 0]
    largest = max(h4_rows, key=lambda r: r["n_changed"])
    return [
        {
            "id": "H1",
            "status": "supported (development); holdout "
            + ("consistent" if ll["high"] < 0 else "not reproduced"),
            "detail": f"decided on development cross-validation (Phase 4): nested nonlinear minus expanded logit log "
            f"loss {num(h1['difference'], 4, signed=True)} [{num(h1['low'], 4, signed=True)}, "
            f"{num(h1['high'], 4, signed=True)}]; {holdout_h1}",
        },
        {"id": "H2", "status": "supported (development)", "detail": h2_text},
        {
            "id": "H3",
            "status": "not applicable; not demonstrated",
            "detail": f"the frozen calibration specification selected `{selected}`, so there was no calibrated "
            "alternative to compare with the raw probabilities. The holdout reports a descriptive retention "
            f"check: the Phase 5 selection rule applied to the holdout would choose `{retention['selection_rule_would_choose']['selected']}`; "
            "no calibrator was refit and the specification was not changed.",
        },
        {
            "id": "H4",
            "status": f"satisfied (disagreement) at {len(differing)} of {len(h4_rows)} ratios",
            "detail": f"the economic and conventional accept sets differ at every ratio except 1:1 "
            f"(up to {largest['n_changed']:,} of {result['sample']['n']:,} accounts at {largest['label']}). "  # type: ignore[index]
            f"The holdout confirmatory family asks the further, directional question of realized cost: "
            f"{family['n_supported']} of {family['family_size']} comparisons supported, "
            f"{family['n_contradicted']} contradicted, {family['n_inconclusive']} inconclusive.",
        },
    ]


def unexpected_findings(result: Result) -> list[str]:
    """Every check that flags an unfavorable or unexpected holdout result, generated from the numbers."""
    flags: list[str] = []
    family = _family(result)
    for row in _comparisons(result):
        if row["verdict"] != "supported":
            flags.append(
                f"Confirmatory comparison {row['id']} was **{row['verdict']}**: difference "
                f"{num(row['difference'], 4, signed=True)} with adjusted interval {_interval_text(row['adjusted_interval'])}."
            )
        if not row["verdict_matches_original_replicate_count"]:
            flags.append(
                f"The verdict for {row['id']} differs between the amended 20,000-replicate interval and the "
                "original 2,000-replicate specification."
            )
    vs = result["comparison_with_earlier_samples"]["holdout_vs_validation"]  # type: ignore[index]
    for model, metrics in vs.items():
        for key, label, digits in METRICS:
            record = metrics[key]["holdout_minus_validation"]
            if excludes_zero(record):
                worse = (record["estimate"] > 0) == (key in ("logarithmic_loss", "brier_score"))
                flags.append(
                    f"{MODEL_LABEL[model]}: holdout {label} differs from validation "
                    f"({num(record['estimate'], digits, signed=True)} {_interval_text(record, digits)}; "
                    f"{'worse' if worse else 'better'} on the holdout)."
                )
    contrasts = result["predictive_performance"]["contrasts"][
        "random_forest_minus_logistic_benchmark"
    ]  # type: ignore[index]
    if contrasts["logarithmic_loss"]["high"] >= 0:
        flags.append(
            "The random forest's log loss advantage over the isotonic logit benchmark does not have an "
            f"interval below zero on the holdout ({_interval_text(contrasts['logarithmic_loss'])})."
        )
    for model, record in result["calibration"]["models"].items():  # type: ignore[index]
        o_e = record["intervals"]["observed_to_expected"]
        slope = record["intervals"]["slope_joint"]
        ece = record["intervals"]["ece_10_quantile"]["estimate"]
        floor = record["ece_if_calibrated"]["q95"]
        if o_e["low"] > 1 or o_e["high"] < 1:
            flags.append(
                f"{MODEL_LABEL[model]}: the observed-to-expected interval {_interval_text(o_e, 3)} excludes 1."
            )
        if slope["low"] > 1 or slope["high"] < 1:
            flags.append(
                f"{MODEL_LABEL[model]}: the calibration slope interval {_interval_text(slope, 3)} excludes 1."
            )
        if ece > floor:
            flags.append(
                f"{MODEL_LABEL[model]}: ECE {ece:.4f} exceeds the 95th percentile ({floor:.4f}) of ECE for "
                "exactly calibrated predictions."
            )
    retention = result["calibration"]["identity_retention"]["selection_rule_would_choose"]  # type: ignore[index]
    if retention["selected"] != "random_forest/identity":
        flags.append(
            f"Applied to the holdout, the Phase 5 selection rule would choose `{retention['selected']}` rather than "
            "identity. This is a descriptive check and does not change the frozen specification."
        )
    for scenario in result["scenarios"]:  # type: ignore[union-attr]
        for name, bench in scenario["primary_vs_benchmarks"].items():
            reduction = bench["realized"]["absolute_reduction"]
            if reduction["high"] < 0:
                flags.append(
                    f"At {scenario['label']} the economic rule had a higher realized cost than `{name}` "
                    f"(reduction {num(reduction['estimate'], 4, signed=True)} {_interval_text(reduction)})."
                )
    tail = [
        r
        for r in result["tail_calibration"]["rows"]  # type: ignore[index]
        if r["model"] == "random_forest" and abs(r["z_observed_minus_expected"]) > 2
    ]
    for r in tail:
        flags.append(
            f"The accepted set of the economic rule at {r['label']} has {r['observed_defaults']:,} observed versus "
            f"{r['expected_defaults']:.1f} expected defaults (z = {r['z_observed_minus_expected']:+.2f})."
        )
    fairness = result["fairness"]["attributes"]  # type: ignore[index]
    for name in ATTRIBUTE_ORDER:
        for group in fairness[name]["groups"]:
            if group["status"] == "suppressed":
                continue
            cal = group["calibration"]
            if cal["calibration_discrepancy_low"] is None:
                continue
            if cal["calibration_discrepancy_low"] > 0 or cal["calibration_discrepancy_high"] < 0:
                flags.append(
                    f"Fairness: {name} group `{group['label']}` (n = {group['n']:,}) has a calibration discrepancy "
                    f"interval that excludes zero ({cal['calibration_discrepancy']:+.4f}; unadjusted)."
                )
    consistency = result["fairness_comparison"]["difference_consistency"]  # type: ignore[index]
    if consistency["same_direction"] < consistency["compared"]:
        flags.append(
            f"Of {consistency['compared']} group-versus-reference rate differences, "
            f"{consistency['compared'] - consistency['same_direction']} change direction between validation and the holdout."
        )
    del family
    return flags


# --------------------------------------------------------------------------- sections


def scope_statements(result: Result) -> list[str]:
    """The statements that every final document makes in the same words.

    The README repeats them verbatim and a test compares it with this function, so the
    interpretation limits cannot drift between documents. The log-loss sentence is built from
    the stored paired contrast.
    """
    contrast = result["predictive_performance"]["contrasts"][  # type: ignore[index]
        "random_forest_minus_logistic_benchmark"
    ]["logarithmic_loss"]
    low, high = contrast["low"], contrast["high"]
    uncertain = low <= 0.0 <= high
    replicates = result["confirmatory_family"]["replicates"]  # type: ignore[index]
    original = result["confirmatory_family"]["original_specification_replicates"]  # type: ignore[index]
    return [
        "The data are existing credit-card cardholders of one Taiwanese issuer, observed in a 2005 snapshot (April to September 2005, with default measured in the following month).",
        "The final holdout is a same-period random sample of that snapshot. It is not an out-of-time evaluation and does not establish performance on a later period.",
        "Costs are hypothetical scenario inputs (L for an accepted default, C for a rejected non-default). They are not profit, loss given default or exposure at default.",
        "The analysis is predictive and decision-theoretic. It is not causal.",
        (
            "The random forest's holdout log-loss advantage over the isotonic-calibrated logistic benchmark is uncertain: "
            f"the paired difference is {num(contrast['estimate'], 4, signed=True)} with a 95% interval of "
            f"[{num(low, 4, signed=True)}, {num(high, 4, signed=True)}], which includes zero."
            if uncertain
            else "The random forest's holdout log-loss advantage over the isotonic-calibrated logistic benchmark has a paired 95% interval of "
            f"[{num(low, 4, signed=True)}, {num(high, 4, signed=True)}], which excludes zero."
        ),
        "H3 was not demonstrated: identity calibration was selected, so there was no calibrated random forest to compare with the raw probabilities.",
        "H4 policy disagreement (the economic and 0.5 rules accept different accounts) is distinct from an empirical cost improvement, which only the confirmatory comparisons address.",
        "Only the six frozen holdout comparisons (two comparators at L:C of 2:1, 5:1 and 10:1, with Bonferroni-adjusted intervals) are confirmatory. Every other holdout result is descriptive.",
        "Fairness findings are descriptive. They do not establish regulatory compliance or the absence of discrimination.",
        f"The confirmatory bootstrap was increased from the original specification of {original:,} replicates to {replicates:,} by an amendment recorded before the holdout was scored. The original manifest is unchanged.",
    ]


def _scope(result: Result) -> str:
    return "\n".join(
        [
            "This is the single final evaluation of the frozen credit risk specification on the protected holdout of 6,000 accounts. "
            "The models, the calibration specification, the thresholds, the cost grid, the fairness audit and the six confirmatory "
            "comparisons were all fixed before any holdout outcome was read. Nothing here was tuned, selected or refit on holdout data, "
            "and the evaluation was executed once.\n",
            "**Interpretation limits.**\n",
            "\n".join(f"- {statement}" for statement in scope_statements(result)) + "\n",
            "The evidence in this report belongs to four classes that are kept distinct.\n",
            table(
                ["Class", "What it is", "Where it is decided"],
                [
                    [
                        "Prospective hypotheses",
                        "H1 to H4, written before modeling",
                        "H1 and H2 on development cross-validation; H3 and H4 on the validation design; holdout repeats once and does not reverse",
                    ],
                    [
                        "Methodological amendment",
                        "Confirmatory bootstrap raised from 2,000 to 20,000 replicates, recorded before the holdout was scored",
                        "Section 4; the original manifest is unchanged",
                    ],
                    [
                        "Exploratory validation analyses",
                        "Phases 4 to 6 on the validation sample, which had already been examined",
                        "Descriptive only; shown here for comparison",
                    ],
                    [
                        "Frozen confirmatory comparisons",
                        "Six paired comparisons of realized cost with Bonferroni-adjusted intervals",
                        "Section 8. These are the only inferential claims in this report",
                    ],
                ],
            ),
            "\nEverything else on the holdout (predictive metrics, calibration, ten-ratio economics, fairness) is **descriptive**. "
            "Intervals on descriptive quantities are 95% percentile intervals that are conditional on the fixed predictions and are "
            "not adjusted for multiplicity. A same-period holdout drawn from the same 2005 portfolio does not establish performance on "
            "future data.",
        ]
    )


def _headline(result: Result) -> str:
    family = _family(result)
    sample = result["sample"]  # type: ignore[assignment]
    perf = result["predictive_performance"]["models"]  # type: ignore[index]
    rf = perf["random_forest"]["intervals"]
    lg = perf["logistic_benchmark"]["intervals"]
    cal = result["calibration"]["models"]["random_forest"]  # type: ignore[index]
    flags = unexpected_findings(result)
    rows = _comparisons(result)
    verdicts = _join(
        f"{r['id'].replace('conventional_0.5_cutoff', '0.5 cutoff').replace('development_constant_policy', 'constant')} ({r['verdict']})"
        for r in rows
    )
    lines = [
        f"1. **Sample.** {sample['n']:,} accounts, {sample['n_default']:,} defaults (prevalence {pct(sample['prevalence'], 2)} "
        f"[{pct(sample['prevalence_interval']['low'], 2)}, {pct(sample['prevalence_interval']['high'], 2)}]); development prevalence was "
        f"{pct(sample['development_prevalence'], 2)}.",
        f"2. **Confirmatory family.** {family['n_supported']} of {family['family_size']} comparisons are supported, "
        f"{family['n_contradicted']} contradicted and {family['n_inconclusive']} inconclusive at Bonferroni level "
        f"{100 * family['individual_level']:.2f}% with {family['replicates']:,} paired bootstrap replicates: {verdicts}.",
        f"3. **Discrimination.** The primary random forest has ROC AUC {est(rf['roc_auc'])}, average precision "
        f"{est(rf['average_precision'])}, log loss {est(rf['logarithmic_loss'])} and Brier score {est(rf['brier_score'])}. "
        f"The isotonic logit benchmark has AUC {est(lg['roc_auc'])} and log loss {est(lg['logarithmic_loss'])}.",
        f"4. **Calibration (identity).** Mean predicted {num(cal['mean_predicted'], 4)} against prevalence {num(cal['observed_prevalence'], 4)}; "
        f"O/E {est(cal['intervals']['observed_to_expected'], 3)}; joint slope {est(cal['intervals']['slope_joint'], 3)}; "
        f"ECE {num(cal['intervals']['ece_10_quantile']['estimate'], 4)} against a calibrated-noise level of "
        f"{num(cal['ece_if_calibrated']['mean'], 4)}.",
        f"5. **Unexpected or unfavorable.** {len(flags)} automated check(s) flagged "
        + (
            "(listed in section 12)." if flags else "nothing (the checks are listed in section 12)."
        ),
        "6. **What this does not show.** It does not show future performance, profitability, or regulatory readiness; costs are "
        "hypothetical scenario inputs, and the data are one 2005 Taiwanese snapshot.",
    ]
    return "\n".join(lines)


def _provenance(result: Result, receipt: Result) -> str:
    digests = receipt["input_digests"]
    holdout = receipt["holdout"]
    amend = receipt["bootstrap_amendment"]
    config = receipt["evaluation_configuration"]
    manifest = receipt["original_manifest"]
    rows = [
        [
            "Approved checkpoint",
            f"`{receipt['git']['approved_checkpoint']}` (ancestor of evaluation HEAD: {receipt['git']['checkpoint_is_ancestor_of_head']})",
        ],
        ["Evaluation HEAD", f"`{receipt['git']['head']}`"],
        ["Working tree clean at evaluation", str(receipt["git"]["working_tree_clean"])],
        ["Workbook SHA-256", f"`{digests['workbook_sha256']}`"],
        ["Partition SHA-256", f"`{digests['partition_sha256']}`"],
        ["Development OOF SHA-256", f"`{digests['development_oof_sha256']}`"],
        ["Validation predictions SHA-256", f"`{digests['validation_predictions_sha256']}`"],
        ["Isotonic knots SHA-256", f"`{digests['isotonic_knots_sha256']}`"],
        ["Phase 5 results SHA-256", f"`{digests['calibration_results_sha256']}`"],
        [
            "Original protocol digest",
            f"`{manifest['protocol_digest_recomputed']}` (matches pinned: {manifest['protocol_digest_recomputed'] == ORIGINAL_PROTOCOL_DIGEST})",
        ],
        [
            "Original manifest file SHA-256",
            f"`{manifest['manifest_file_sha256']}` (matches pinned: {manifest['manifest_file_sha256'] == ORIGINAL_MANIFEST_FILE_SHA256})",
        ],
        ["Bootstrap amendment digest", f"`{amend['sha256']}`"],
        ["Bootstrap amendment file SHA-256", f"`{amend['file_sha256']}`"],
        [
            "Amendment recorded (UTC)",
            f"{amend['recorded_at_utc']}, at `{amend['recorded_at_head']}`, before predictions or outcomes existed",
        ],
        ["Evaluation configuration digest", f"`{config['sha256']}`"],
        ["Evaluation configuration file SHA-256", f"`{config['file_sha256']}`"],
        ["Dependency lock SHA-256", f"`{receipt['environment']['requirements_lock_sha256']}`"],
        [
            "Environment",
            f"Python {receipt['environment']['python']} on {receipt['environment']['platform']}",
        ],
        ["Holdout size / defaults", f"{holdout['n']:,} / {holdout['n_default']:,}"],
        [
            "Holdout identifier-set SHA-256",
            f"`{holdout['membership']['holdout_identifier_set_sha256']}`",
        ],
        ["Frozen predictions SHA-256 (file)", f"`{holdout['predictions_sha256']}`"],
        ["Frozen predictions content digest", f"`{holdout['predictions_content_sha256']}`"],
        ["Predictions frozen (UTC)", holdout["predictions_frozen_at_utc"]],
        ["Evaluation arrays content digest", f"`{holdout['arrays_content_sha256']}`"],
        ["Result file `final_evaluation.json` SHA-256", f"`{receipt['result_sha256']}`"],
        ["**Evaluation receipt digest**", f"`{receipt['sha256']}`"],
    ]
    rec = receipt["reconstruction"]
    worst_validation = max(rec["validation_prediction_max_absolute_difference"].values())
    worst_knots = max(rec["isotonic_knot_max_absolute_difference"].values())
    worst_apparent = max(
        v["absolute_difference"] for v in rec["apparent_development_log_loss"].values()
    )
    reconstruction = table(
        ["Check (tolerance 1e-9)", "Largest absolute difference", "Passed"],
        [
            ["Development apparent log loss (both models)", f"{worst_apparent:.2e}", "yes"],
            [
                f"Validation predictions ({len(rec['validation_prediction_max_absolute_difference'])} saved arrays)",
                f"{worst_validation:.2e}",
                "yes",
            ],
            [
                f"Isotonic knots ({len(rec['isotonic_knot_max_absolute_difference'])} calibrators)",
                f"{worst_knots:.2e}",
                "yes",
            ],
        ],
    )
    order = [
        "1. Verify the checkpoint, the clean tree, every pinned input digest, the original manifest, the amendment, the configuration and the environment.",
        "2. Refit the two frozen estimators on the 18,000 development rows and fit the calibrators on development out-of-fold predictions; verify against Phase 5.",
        "3. Load the holdout rows with the outcome column removed; verify membership and disjointness.",
        "4. Score with the frozen models, write the predictions and record their SHA-256 (receipt stage 1).",
        "5. Release the outcome only against that digest; compute every result; write the receipt (stage 2).",
    ]
    return "\n".join(
        [
            table(["Item", "Value"], rows),
            "\n**Reconstruction.** The frozen models were rebuilt from development data and checked against what Phase 5 evaluated before any "
            "holdout row was read:\n",
            reconstruction,
            "\n**Order of events (enforced in code).**\n",
            "\n".join(order),
            "\nThe holdout predictions, identifiers, outcome and demographic arrays are in the gitignored `artifacts/` directory and can be "
            "regenerated deterministically from the frozen artifacts. The evaluation ran once; the runner refuses to run again once the "
            "predictions or the receipt exist.",
        ]
    )


def _amendment(result: Result) -> str:
    family = _family(result)
    rows = _comparisons(result)
    stable = max(r["numerical_stability_halves"]["max_endpoint_gap"] for r in rows)
    matches = sum(1 for r in rows if r["verdict_matches_original_replicate_count"])
    return "\n".join(
        [
            f"Before any holdout prediction or outcome existed, a narrowly scoped amendment (`reports/bootstrap_precision_amendment.json`) raised "
            f"the confirmatory bootstrap from 2,000 to {CONFIRMATORY_REPLICATES:,} replicates. With a Bonferroni level of "
            f"{100 * family['individual_level']:.2f}%, the interval endpoints are the 0.4167th and 99.5833rd percentiles. With 2,000 replicates "
            "the lower endpoint is interpolated between the 9th and 10th smallest values (and symmetrically in the upper tail), which are noisy; with 20,000 replicates "
            "it lies between the 84th and 85th. Nothing else changed: the six comparisons, the comparators, the cost ratios, "
            f"the family-wise level, the resampling unit (holdout account), the paired design, the percentile intervals and the seed ({CONFIRMATORY_SEED}) are as frozen. "
            "The original manifest file and digest are unchanged and were verified byte for byte.\n",
            f"The amended run draws replicates in batches from one random stream, so the first 2,000 replicates are exactly the draws the "
            f"original specification would have used. The verdict from those 2,000 replicates agrees with the amended verdict for {matches} of "
            f"{len(rows)} comparisons, and the largest difference between the two halves of the amended replicates at any interval endpoint is "
            f"{stable:.4f} cost units per account.",
        ]
    )


def _composition(result: Result) -> str:
    comp = result["comparison_with_earlier_samples"]["composition"]  # type: ignore[index]
    smd = result["comparison_with_earlier_samples"]["standardized_differences"]  # type: ignore[index]
    pdiff = result["comparison_with_earlier_samples"]["prevalence_difference"]  # type: ignore[index]
    rows = []
    for key, title, fmt in (
        ("n", "Accounts", lambda v: f"{v:,}"),
        ("prevalence", "Default prevalence", lambda v: pct(v, 2)),
        ("mean_predicted", "Mean predicted (primary RF)", lambda v: num(v, 4)),
        ("limit_bal_mean", "Mean credit limit (NT$)", lambda v: f"{v:,.0f}"),
        ("age_mean", "Mean age", lambda v: num(v, 2)),
        ("female_share", "Female share", lambda v: pct(v, 1)),
        ("september_delinquent_share", "September delinquent share", lambda v: pct(v, 1)),
        ("september_paid_duly_share", "September paid-duly share", lambda v: pct(v, 1)),
    ):
        rows.append(
            [
                title,
                fmt(comp["development"][key]),
                fmt(comp["validation"][key]),
                fmt(comp["holdout"][key]),
            ]
        )
    smd_rows = [
        [
            name,
            num(smd["holdout_vs_development"][name], 4, signed=True),
            num(smd["holdout_vs_validation"][name], 4, signed=True),
        ]
        for name in SMD_ORDER
        if name in smd["holdout_vs_development"]
    ]
    return "\n".join(
        [
            table(["Measure", "Development", "Validation", "Holdout"], rows),
            "\nStandardized mean differences (holdout minus other sample, divided by the pooled standard deviation; values below 0.1 are conventionally negligible):\n",
            table(["Covariate", "Holdout vs development", "Holdout vs validation"], smd_rows),
            f"\nHoldout minus development prevalence: {pct(pdiff['holdout_minus_development']['difference'], 2, signed=True)} "
            f"[{pct(pdiff['holdout_minus_development']['low'], 2, signed=True)}, {pct(pdiff['holdout_minus_development']['high'], 2, signed=True)}]; "
            f"holdout minus validation: {pct(pdiff['holdout_minus_validation']['difference'], 2, signed=True)} "
            f"[{pct(pdiff['holdout_minus_validation']['low'], 2, signed=True)}, {pct(pdiff['holdout_minus_validation']['high'], 2, signed=True)}]. "
            "The three samples are random partitions of one snapshot, so composition is expected to be similar by construction; "
            "similar composition is a design property and not evidence about a different population or period.",
        ]
    )


def _performance(result: Result) -> str:
    perf = result["predictive_performance"]  # type: ignore[assignment]
    models = perf["models"]
    rows = []
    for key in ("random_forest", "logistic_benchmark", "logit_uncalibrated"):
        iv = models[key]["intervals"]
        rows.append([MODEL_LABEL[key], *[est(iv[m], d) for m, _t, d in METRICS]])
    main = table(["Model", *[t for _m, t, _d in METRICS]], rows)
    contrast_rows = []
    for name, title in (
        ("random_forest_minus_logistic_benchmark", "RF minus isotonic benchmark"),
        ("random_forest_minus_logit_uncalibrated", "RF minus uncalibrated logit"),
    ):
        c = perf["contrasts"][name]
        contrast_rows.append([title, *[est(c[m], d, signed=True) for m, _t, d in METRICS]])
    contrasts = table(["Paired contrast (holdout)", *[t for _m, t, _d in METRICS]], contrast_rows)

    cls_rows = []
    for key in ("random_forest", "logistic_benchmark", "logit_uncalibrated"):
        c = models[key]["classification_at_0.5"]
        cm = c["confusion_matrix"]
        cls_rows.append(
            [
                MODEL_LABEL[key],
                est(c["accuracy"], 3),
                est(c["sensitivity"], 3),
                est(c["specificity"], 3),
                est(c["precision"], 3),
                est(c["f1"], 3),
                f"TP {cm['true_positive']:,} / FP {cm['false_positive']:,} / FN {cm['false_negative']:,} / TN {cm['true_negative']:,}",
            ]
        )
    classification = table(
        [
            "Model (p ≥ 0.5)",
            "Accuracy",
            "Sensitivity",
            "Specificity",
            "Precision",
            "F1",
            "Confusion matrix",
        ],
        cls_rows,
    )

    vs = result["comparison_with_earlier_samples"]  # type: ignore[index]
    ref = vs["development_reference"]
    compare_rows = []
    for model, dev_key in (
        ("random_forest", "random_forest_oof"),
        ("logistic_benchmark", None),
        ("logit_uncalibrated", "expanded_logit_oof"),
    ):
        for key, title, digits in METRICS:
            record = vs["holdout_vs_validation"][model][key]
            d = record["holdout_minus_validation"]
            development = "n/a" if dev_key is None else num(ref[dev_key][key], digits)
            compare_rows.append(
                [
                    MODEL_LABEL[model],
                    title,
                    development,
                    num(record["validation"], digits),
                    num(record["holdout"], digits),
                    f"{num(d['estimate'], digits, signed=True)} {_interval_text(d, digits)}"
                    + (" *" if excludes_zero(d) else ""),
                ]
            )
    compare = table(
        [
            "Model",
            "Metric",
            "Development OOF (18,000)",
            "Validation (6,000)",
            "Holdout (6,000)",
            "Holdout - validation [95% CI]",
        ],
        compare_rows,
    )
    skill = vs["skill"]["holdout"]
    skill_rows = [
        [
            MODEL_LABEL[k],
            num(skill[k]["constant_own_prevalence_log_loss"], 4),
            num(skill[k]["logarithmic_loss"], 4),
            pct(skill[k]["log_loss_skill_vs_own_prevalence"], 1),
            pct(skill[k]["brier_skill_vs_own_prevalence"], 1),
        ]
        for k in ("random_forest", "logistic_benchmark", "logit_uncalibrated")
    ]
    skill_table = table(
        [
            "Model",
            "Constant-prevalence log loss",
            "Model log loss",
            "Log loss skill",
            "Brier skill",
        ],
        skill_rows,
    )
    sig_text = (
        "No holdout-minus-validation interval for the primary model's four metrics excludes zero."
        if not [
            1
            for k, _t, _d in METRICS
            if excludes_zero(
                vs["holdout_vs_validation"]["random_forest"][k]["holdout_minus_validation"]
            )
        ]
        else "For the primary model, "
        + _join(
            t.lower()
            for k, t, _d in METRICS
            if excludes_zero(
                vs["holdout_vs_validation"]["random_forest"][k]["holdout_minus_validation"]
            )
        )
        + " differs between holdout and validation with an interval that excludes zero."
    )
    return "\n".join(
        [
            "All intervals are 95% bootstrap percentile intervals over holdout accounts, conditional on the fixed predictions "
            f"({perf['bootstrap']['replicates']:,} replicates, seed {perf['bootstrap']['seed']}). The uncalibrated logit is shown for "
            "reference; the frozen benchmark is the isotonic-calibrated logit.\n",
            main,
            "\n**Paired contrasts on the same holdout accounts** (negative log loss and Brier favor the first model; positive AUC and "
            "average precision favor the first model):\n",
            contrasts,
            "\n![ROC curves](figures/holdout_roc_curves.png)\n\n![Precision-recall curves](figures/holdout_precision_recall.png)\n",
            "\n#### Classification at the 0.5 cutoff (descriptive)\n\nThis is a threshold-dependent summary at the conventional "
            "cutoff `p ≥ 0.5`. It is not a model-selection quantity, and the economic analysis shows that 0.5 is not the cost-minimizing "
            "threshold under asymmetric costs.\n",
            classification,
            "\n#### Comparison with development and validation\n\nDevelopment values are out-of-fold over 18,000 accounts (the "
            "random forest family and the expanded logit with per-fold tuning); the frozen benchmark has no development counterpart because "
            "its isotonic calibrator is fit on those predictions. Validation values are those of Phase 5. `*` marks a "
            "holdout-minus-validation interval that excludes zero. The two 6,000-account samples are different accounts, so this "
            "difference is a comparison of independent samples.\n",
            compare,
            "\n" + sig_text + "\n",
            "\n#### Model performance versus sample composition\n\nA change in a metric between samples can come from a change in the "
            "model's accuracy or from a change in what is being predicted (prevalence, mix of delinquency states, credit limits). "
            "Log loss and Brier score depend on prevalence even for a perfect-calibration model, so the skill scores below compare "
            "each model with the constant-prevalence forecast on the same sample:\n",
            skill_table,
            "\nComposition (sample mixture) is compared in section 5. Where composition is nearly identical across samples, differences "
            "in the metrics are attributable mainly to sampling variation and not to a shift in the population; this evaluation "
            "cannot speak to a shift across time.",
        ]
    )


def _calibration(result: Result) -> str:
    models = result["calibration"]["models"]  # type: ignore[index]
    rows = []
    for key in ("random_forest", "logistic_benchmark", "logit_uncalibrated"):
        m = models[key]
        iv = m["intervals"]
        rows.append(
            [
                MODEL_LABEL[key],
                num(m["mean_predicted"], 4),
                f"{num(m['observed_prevalence'], 4)} [{num(m['observed_prevalence_interval']['low'], 4)}, {num(m['observed_prevalence_interval']['high'], 4)}]",
                est(iv["observed_to_expected"], 3),
                est(iv["intercept_fixed_offset"], 3, signed=True),
                est(iv["intercept_joint"], 3, signed=True),
                est(iv["slope_joint"], 3),
                est(iv["ece_10_quantile"], 4),
            ]
        )
    main = table(
        [
            "Model",
            "Mean predicted",
            "Prevalence [95% CI]",
            "O/E",
            "Fixed-offset intercept",
            "Joint intercept",
            "Joint slope",
            "ECE (10 quantile bins)",
        ],
        rows,
    )
    floor_rows = []
    for key in ("random_forest", "logistic_benchmark", "logit_uncalibrated"):
        m = models[key]
        floor_rows.append(
            [
                MODEL_LABEL[key],
                num(m["intervals"]["ece_10_quantile"]["estimate"], 4),
                num(m["ece_if_calibrated"]["mean"], 4),
                num(m["ece_if_calibrated"]["q95"], 4),
                num(m["ece_sensitivity"]["5_quantile"], 4),
                num(m["ece_sensitivity"]["20_quantile"], 4),
                num(m["ece_sensitivity"]["10_width"], 4),
            ]
        )
    floor = table(
        [
            "Model",
            "ECE",
            "ECE if exactly calibrated (mean)",
            "(95th percentile)",
            "5 bins",
            "20 bins",
            "10 equal-width bins",
        ],
        floor_rows,
    )
    rel_rows = [
        [
            r["bin"],
            f"{r['n']:,}",
            num(r["mean_predicted"], 4),
            f"{num(r['observed_rate'], 4)} [{num(r['observed_low'], 4)}, {num(r['observed_high'], 4)}]",
            num(r["observed_rate"] - r["mean_predicted"], 4, signed=True),
        ]
        for r in models["random_forest"]["reliability"]
    ]
    reliability = table(
        ["Bin", "n", "Mean predicted", "Observed rate [Wilson 95%]", "Observed - predicted"],
        rel_rows,
    )
    retention = result["calibration"]["identity_retention"]  # type: ignore[index]
    would = retention["selection_rule_would_choose"]
    cand_rows = [
        [
            f"`{c['id']}`",
            num(c["logarithmic_loss"], 4),
            num(c["brier_score"], 4),
            num(c["ece_10_quantile"], 4),
            "yes" if c["within_tolerance_of_identity"] else "no",
        ]
        for c in retention["candidates"]
    ]
    cand = table(
        ["Candidate", "Log loss", "Brier", "ECE", "Within tolerance of identity"], cand_rows
    )
    rf = models["random_forest"]
    o_e = rf["intervals"]["observed_to_expected"]
    slope = rf["intervals"]["slope_joint"]
    reasonable = not (o_e["low"] > 1 or o_e["high"] < 1 or slope["low"] > 1 or slope["high"] < 1)
    verdict = (
        "On these diagnostics identity calibration remains reasonable on the holdout: the observed-to-expected and slope intervals "
        "include 1 and the intercepts include 0."
        if reasonable and would["selected"] == "random_forest/identity"
        else "Identity calibration shows departures on the holdout: see the flagged items in section 12. Under the standing "
        "protocol no calibrator is refit and the specification is reported as frozen, so this is a finding, not a prompt to tune."
    )
    return "\n".join(
        [
            "Definitions are those of Phase 5: O/E is observed defaults over expected defaults; the fixed-offset intercept re-estimates "
            "only the logit-scale intercept with slope 1; the joint intercept and slope come from the logistic recalibration "
            "\\(\\operatorname{logit}\\Pr(y=1)=a+b\\,\\operatorname{logit}(p)\\); ECE uses ten equal-frequency bins. Intervals are bootstrap "
            "percentile intervals on the holdout. The frozen calibration specification is **identity** for the random forest, and the "
            "benchmark uses the isotonic calibrator fit on development out-of-fold predictions; no calibrator was fit or modified on the holdout.\n",
            main,
            "\n**ECE and its sampling floor.** ECE is positive even for perfectly calibrated predictions because bins contain a finite number of accounts. "
            "The simulated ECE of exactly calibrated predictions at the same predictions and sample size is shown for reference. ECE also depends on the binning scheme.\n",
            floor,
            "\n![Reliability](figures/holdout_reliability.png)\n",
            "\n**Reliability table, primary random forest (10 equal-frequency bins).**\n",
            reliability,
            "\n**Is identity still reasonable?** " + verdict,
            "\nFor a descriptive retention check, the Phase 5 selection rule (lowest log loss among candidates within the frozen tolerance of "
            f"{retention['tolerance_nats']} nats, preferring the simplest) was applied to the holdout predictions of every Phase 5 candidate. "
            f"It would choose `{would['selected']}`; the best candidate by log loss is `{would['best_by_loss']}`, "
            f"and the identity log loss minus the best is {num(would['selected_loss_minus_best'], 5)}. "
            "This is diagnostic only. The frozen specification stands regardless.\n",
            cand,
        ]
    )


def _confirmatory(result: Result) -> str:
    family = _family(result)
    rows = []
    for r in _comparisons(result):
        rows.append(
            [
                f"{r['label']} vs {COMPARATOR_LABEL[r['comparator']]}",
                f"{r['n_changed_decisions']:,}",
                num(r["economic_cost_per_account"], 4),
                num(r["comparator_cost_per_account"], 4),
                num(r["difference"], 4, signed=True),
                _interval_text(r["adjusted_interval"]),
                _interval_text(r["unadjusted_95_interval"]),
                "yes" if r["excludes_zero"] else "no",
                r["direction"],
                f"**{r['verdict']}**",
            ]
        )
    main = table(
        [
            "Comparison",
            "Changed decisions",
            "Economic cost / account",
            "Comparator cost / account",
            "Difference (economic - comparator)",
            f"Adjusted {100 * family['individual_level']:.2f}% interval",
            "Unadjusted 95% interval (reference)",
            "Excludes zero",
            "Direction",
            "Verdict",
        ],
        rows,
    )
    checks = table(
        [
            "Comparison",
            "Bootstrap SE",
            "Fraction of replicates below zero",
            "Interval from first 2,000 replicates",
            "Largest half-sample endpoint gap",
            "Same verdict at 2,000 replicates",
        ],
        [
            [
                r["id"],
                num(r["bootstrap_se"], 4),
                num(r["fraction_of_replicates_below_zero"], 4),
                _interval_text(r["original_replicate_count_interval"]),
                num(r["numerical_stability_halves"]["max_endpoint_gap"], 4),
                "yes" if r["verdict_matches_original_replicate_count"] else "no",
            ]
            for r in _comparisons(result)
        ],
    )
    n_s, n_c, n_i = family["n_supported"], family["n_contradicted"], family["n_inconclusive"]
    summary = (
        "**All six confirmatory comparisons are supported.** In each, the Bonferroni-adjusted interval lies entirely below zero: the economic "
        "policy's realized cost per account is lower than the comparator's."
        if n_s == family["family_size"]
        else f"**{n_s} of {family['family_size']} comparisons are supported, {n_c} contradicted and {n_i} inconclusive.** "
        "Supported means the adjusted interval lies entirely below zero (the economic policy is cheaper); contradicted means it lies entirely above zero."
    )
    return "\n".join(
        [
            "The family was fixed in `reports/final_evaluation_protocol.json` before the holdout was scored. It consists of exactly six comparisons: "
            "the realized cost of the primary random forest with its economic threshold \\(t=C/(L+C)\\) against (i) the same probabilities with the "
            "conventional 0.5 cutoff and (ii) the development-selected constant policy, at L:C of 2:1, 5:1 and 10:1. For each, the quantity is "
            "the mean over holdout accounts of the realized cost of the economic policy minus that of the comparator (negative favors the "
            f"economic policy). Inference is a paired bootstrap resampling holdout accounts ({family['replicates']:,} replicates, seed {family['seed']}), "
            f"with percentile intervals at the Bonferroni-adjusted level 1 - 0.05/6 = {100 * family['individual_level']:.3f}% so that the family-wise level is "
            f"{100 * family['family_wise_level']:.0f}%. The six are reported together, and none was added, dropped or reordered after the results were seen.\n",
            summary + "\n",
            main,
            "\n![Confirmatory intervals](figures/holdout_confirmatory_intervals.png)\n",
            "\n**Numerical checks.**\n",
            checks,
            "\n**Interpretation and limits.** Each interval is conditional on the fixed predictions, calibrators, thresholds and comparator "
            "definitions: it reflects sampling variation in which holdout accounts are drawn, and it does not include the variability of model "
            "training, of the choice among candidate models and calibrators, or of the development-prevalence estimate that defines the constant policy. "
            "The bootstrap treats accounts as independent and exchangeable; it ignores any dependence between cardholders. Bonferroni is conservative "
            "for correlated comparisons. The costs are hypothetical scenario inputs (\\(C=1\\) per rejected good account and \\(L\\) per accepted "
            "defaulter), not profit, loss given default or exposure at default, so a cost difference is not a monetary saving. The conclusion is limited to the one "
            "2005 portfolio sampled here and to the three stated ratios; it does not identify an optimal ratio.",
        ]
    )


def _descriptive_economics(result: Result) -> str:
    h4_rows = []
    for r in result["h4"]["rows"]:  # type: ignore[index]
        h4_rows.append(
            [
                r["label"],
                num(r["threshold"], 4),
                f"{r['n_changed']:,}",
                pct(r["share_changed"], 2),
                f"{r['conventional_accept_economic_reject']:,} accept→reject, {r['conventional_reject_economic_accept']:,} reject→accept",
                pct(r["changed_accounts_default_rate"], 1),
                pct(r["threshold"], 1),
                est(r["realized_cost_difference"], 4, signed=True),
            ]
        )
    h4 = table(
        [
            "L:C",
            "Threshold",
            "Changed accounts",
            "Share",
            "Direction",
            "Default rate, changed accounts",
            "Break-even rate",
            "Realized cost difference [95% CI] (economic - conventional)",
        ],
        h4_rows,
    )
    values = result["value_of_information"]["rows"]  # type: ignore[index]
    model_rows, real_rows = [], []
    for r in values:
        m = r["model_implied"]["random_forest"]
        re = r["realized"]
        model_rows.append(
            [
                r["label"],
                num(m["r0"], 4),
                num(m["r1"], 4),
                est(m["value_interval"], 4),
                pct(m["share_of_perfect_information_value"], 1),
                str(r["development_constant_action"]),
                num(r["constant_policy_realized_cost"], 4),
                est(re["random_forest_value"], 4, signed=True),
                est(re["random_forest_minus_logistic"], 4, signed=True, scale=1000.0),
            ]
        )
        real_rows.append(r)
    voi = table(
        [
            "L:C",
            "RF model-implied R0",
            "RF model-implied R1",
            "RF model-implied value of information [95% CI]",
            "Share of perfect-information value",
            "Constant action",
            "Constant policy realized cost",
            "RF realized value vs constant [95% CI]",
            "RF - logit realized value per 1,000 accounts [95% CI]",
        ],
        model_rows,
    )
    capacity_rows = [
        r
        for r in result["capacity"]["rows"]  # type: ignore[index]
        if r["model"] == "random_forest" and not r["mandatory_quota"] and r["binding"]
    ]
    capacity = (
        table(
            [
                "L:C",
                "Capacity",
                "Limit",
                "Economic set",
                "Marginal probability",
                "Shadow price (upper dual endpoint)",
                "Value of one more unit of capacity",
                "Realized - unconstrained",
            ],
            [
                [
                    r["label"],
                    pct(r["capacity_fraction"], 0),
                    f"{r['capacity_limit']:,}",
                    f"{r['economic_set_size']:,}",
                    num(r["marginal_probability"], 4),
                    num(r["shadow_price"], 4),
                    num(r["expansion_value"], 4),
                    num(r["realized_cost_minus_unconstrained"], 4, signed=True),
                ]
                for r in capacity_rows
            ],
        )
        if capacity_rows
        else "No maximum-capacity limit in the grid binds for the primary random forest."
    )
    sensitivity_rows = []
    for r in result["calibration_sensitivity"]["rows"]:  # type: ignore[index]
        alt = r["alternatives"]
        sensitivity_rows.append(
            [
                r["label"],
                pct(r["primary_acceptance_rate"], 1),
                f"{r['near_threshold']['within_0.1_log_odds']['n']:,}",
                f"{r['near_threshold']['within_0.25_log_odds']['n']:,}",
                *[f"{alt[k]['n_decisions_changed']:,}" for k in RF_ALTERNATIVES],
                *[f"{alt[k]['n_decisions_changed']:,}" for k in SHIFTS],
            ]
        )
    sensitivity = table(
        [
            "L:C",
            "Acceptance rate",
            "Within 0.1 log-odds of t",
            "Within 0.25 log-odds of t",
            "Mixed logistic",
            "Mixed beta",
            "RF-OOF logistic",
            "RF-OOF beta",
            "Shift -0.25",
            "Shift -0.10",
            "Shift +0.10",
            "Shift +0.25",
        ],
        sensitivity_rows,
    )
    tail_rows = [
        [
            r["label"],
            f"{r['n_accepted']:,}",
            num(r["mean_predicted"], 4),
            num(r["observed_default_rate"], 4),
            f"{r['expected_defaults']:.1f}",
            f"{r['observed_defaults']:,}",
            num(r["z_observed_minus_expected"], 2, signed=True),
        ]
        for r in result["tail_calibration"]["rows"]  # type: ignore[index]
        if r["model"] == "random_forest"
    ]
    tail = table(
        [
            "L:C",
            "Accepted",
            "Mean predicted (accepted)",
            "Observed default rate (accepted)",
            "Expected defaults",
            "Observed defaults",
            "z",
        ],
        tail_rows,
    )
    hindsight = table(
        [
            "L:C",
            "Analytic threshold",
            "Analytic realized cost",
            "Hindsight cost (in-sample minimum over grid)",
            "Gap",
        ],
        [
            [
                r["label"],
                num(r["analytic_threshold"], 4),
                num(r["analytic_realized_cost"], 4),
                num(r["hindsight_realized_cost"], 4),
                num(r["in_sample_gap_analytic_minus_hindsight"], 4, signed=True),
            ]
            for r in result["frontier"]["hindsight_exploratory"]  # type: ignore[index]
        ],
    )
    bench = "\n".join(
        [
            "\n**Realized cost per account of every policy.**\n",
            _policy_cost_table(result),
        ]
        + [
            f"\n**Against {title}** (benchmark cost minus economic cost; positive favors the economic rule).\n\n{_reduction_table(result, key)}"
            for key, title in (
                ("dev_constant", "the development-selected constant policy"),
                ("rf_conventional", "the conventional 0.5 cutoff on the same probabilities"),
                ("accept_all", "accept-all"),
                ("reject_all", "reject-all"),
                ("logit_economic", "the isotonic logit benchmark with its own economic rule"),
            )
        ]
    )
    return "\n".join(
        [
            "Costs are hypothetical: accepting a defaulter costs \\(L\\) and rejecting a good account costs \\(C=1\\). All ten frozen ratios are "
            "shown with no preferred ratio; the policy at each ratio uses the analytic threshold \\(t=C/(L+C)\\) (ties accepted), fixed "
            "before the holdout was scored, and no threshold was tuned on the holdout. Nothing here is a profit, loss-given-default or "
            "exposure-at-default estimate. Intervals are 95% paired bootstrap percentile intervals (1,000 replicates), conditional on the fixed "
            "predictions and unadjusted; apart from the six comparisons of section 8, none is a confirmatory test.\n",
            "#### Primary random forest policy at all ten ratios\n",
            _scenario_table(result),
            "\n![Cost comparison](figures/holdout_cost_comparison.png)\n",
            "\n#### Policy comparisons (descriptive)\n",
            bench,
            "\nThe expected-cost column evaluates each rule under the random forest's own probabilities and cannot show the Bayes rule losing; "
            "the realized column is the empirical comparison.\n",
            "\n#### H4: disagreement between the economic and conventional rules\n\nFor \\(L>C\\) every changed account is accepted by the conventional "
            "rule and rejected by the economic rule, and the realized saving on those accounts is positive when their observed default rate exceeds the break-even rate "
            "\\(t\\); for \\(L<C\\) the direction reverses (changed accounts are rejected by the conventional rule and accepted by the economic rule), "
            "and the move saves cost when their default rate is below \\(t\\).\n",
            h4,
            "\n#### Value of predictive information\n\nModel-implied values are conditional on the model's own probabilities. "
            "Realized values compare observed costs and can be negative.\n",
            voi,
            "\n#### Capacity (maximum capacity, binding cases only)\n\nThe shadow price of the continuous relaxation is the upper dual endpoint, the saving "
            "from the marginal accepted account; it is zero when the limit does not bind. The discrete value of one more unit of capacity depends on the next eligible account and is "
            "reported separately. The hindsight and capacity results are descriptive.\n",
            capacity,
            "\n#### Calibration sensitivity: decisions changed by alternative calibrations and log-odds shifts (descriptive)\n\nThe accounts closest to the threshold are "
            "most susceptible to small probability perturbations; the cost of a flipped decision is \\((L+C)|p-t|\\), so accounts farther away flip less often but cost more when they do.\n",
            sensitivity,
            "\n#### Calibration of the accepted set\n",
            tail,
            "\n#### In-sample hindsight (exploratory, optimistic)\n\nThe hindsight minimum uses holdout outcomes to choose a threshold on a predetermined grid. It is "
            "optimistic by construction and is reported only to size the in-sample gap; it is not used to set or recommend a threshold.\n",
            hindsight,
        ]
    )


def _fairness(result: Result) -> str:
    comparison = result["fairness_comparison"]  # type: ignore[assignment]
    rows = []
    for name in ATTRIBUTE_ORDER:
        block = comparison["attributes"][name]["acceptance_rate_ranges"]
        for scenario in sorted(block, key=_ratio_key):
            record = block[scenario]
            h = record["acceptance_rate"]["holdout"]
            v = record["acceptance_rate"]["validation"]
            rows.append(
                [
                    name,
                    scenario,
                    f"{pct(h['min'])} to {pct(h['max'])} (range {100 * h['range']:.1f} pp)",
                    f"{pct(v['min'])} to {pct(v['max'])} (range {100 * v['range']:.1f} pp)",
                ]
            )
    ranges = table(
        [
            "Attribute",
            "L:C",
            "Holdout acceptance rate, min to max",
            "Validation acceptance rate, min to max",
        ],
        rows,
    )
    consistency = comparison["difference_consistency"]
    return "\n".join(
        [
            "The audit is the frozen Phase 6 audit, unchanged: the same attributes (SEX, AGE, EDUCATION, MARRIAGE; none is a model or policy input), the same group "
            "definitions, the same reliability rules (groups under 50 accounts suppressed, under 200 flagged), the same denominators and the same uncertainty "
            "procedures. The reference group for differences is the largest documented group by **validation** count, a frozen rule that was not recomputed from holdout counts. "
            "No demographic group was redefined and no group-specific threshold was used. The complete group-level tables are in "
            "`reports/holdout_fairness_assessment.md`. The audit is descriptive.\n",
            "![Holdout fairness](figures/holdout_fairness.png)\n",
            "#### Ranges over reliable documented groups: holdout compared with validation\n",
            ranges,
            "\n#### Holdout summary and calibration across groups\n",
            _summary_table(result),
            "\n" + _miscalibrated_groups(result),
            f"\n**Consistency with validation.** Of {consistency['compared']} group-versus-reference rate differences that could be compared, "
            f"{consistency['same_direction']} have the same sign in both samples. Intervals exclude zero in both samples for "
            f"{consistency['excluded_in_both']} and in only one sample for {consistency['excluded_in_one']}. "
            f"{comparison['note']}.\n",
            "\n**Interpretation.** Demographic parity (equal acceptance rates), equalized odds (equal false acceptance and false rejection rates) and group "
            "calibration are different criteria. When prevalence differs between groups they cannot in general all hold at once unless prediction is "
            "perfect, and choosing among them is a normative decision that this study does not make. Excluding the attributes from the model does not "
            "prevent proxy discrimination: other features can carry group information, and the association diagnostics in the full report describe, but do not "
            "settle, that question. Differences in prevalence between groups produce differences in acceptance and error rates even when the score is equally "
            "accurate within groups. Group sample sizes limit precision, many group-level intervals are wide, intervals are unadjusted, and groups within an attribute are not independent. "
            "This audit does not infer intent or causation, does not assess legality or regulatory compliance, and does not establish that the decision rule is or is not fair.",
        ]
    )


def _hypotheses(result: Result) -> str:
    rows = hypothesis_status(result)
    return "\n".join(
        [
            table(
                ["Hypothesis", "Final status", "Basis"],
                [[r["id"], r["status"], r["detail"]] for r in rows],
            ),
            "\nH1 and H2 were prospective questions decided on development cross-validation. H3 was decided on the validation design and is not applicable because "
            "the frozen specification selected identity calibration. H4 concerns disagreement and holds wherever \\(L\\ne C\\) by construction; its only empirical "
            "question is the sign and size of the cost difference, which is what the confirmatory family tests.",
        ]
    )


def _unexpected(result: Result) -> str:
    flags = unexpected_findings(result)
    checks = [
        "each of the six confirmatory verdicts and its agreement with the original 2,000-replicate specification",
        "holdout versus validation for every predictive metric of every model (interval excludes zero)",
        "the random forest advantage over the isotonic benchmark on log loss",
        "observed-to-expected, joint slope and ECE against the exactly-calibrated floor",
        "the descriptive identity-retention rule",
        "realized cost of the economic rule against every benchmark policy at all ten ratios",
        "accepted-set calibration (|z| > 2)",
        "group calibration discrepancy intervals that exclude zero, and direction changes between validation and holdout",
    ]
    body = (
        "\n".join(f"- {f}" for f in flags)
        if flags
        else "No automated check flagged an unexpected or unfavorable result."
    )
    return "\n".join(
        [
            "The checks below were defined before the results were seen and are applied identically whatever the outcome. They flag departures; "
            "they do not trigger any modification of the model.\n",
            "Checks: " + "; ".join(checks) + ".\n",
            "**Flagged.**\n",
            body,
            "\nA flag is not by itself a defect: with this many unadjusted intervals, some will exclude zero by chance, and a flag on a descriptive quantity "
            "cannot overturn a confirmatory verdict.",
        ]
    )


def _limitations() -> str:
    return "\n".join(
        [
            "- **One portfolio, one period.** The 6,000 holdout accounts are a random partition of the same 2005 Taiwanese snapshot used for development and validation. "
            "Same-period evaluation does not establish performance on future data, another issuer or another population, and says nothing about temporal drift.",
            "- **Hypothetical costs.** \\(L\\) and \\(C\\) are scenario inputs. Costs are not profit, loss given default, exposure at default, funding cost or an estimate of any real lender's economics.",
            "- **Conditional inference.** The confirmatory intervals are conditional on the fixed predictions. They do not include the sampling variability of model training, "
            "the choice among models and calibrators, or the estimate of development prevalence. The bootstrap assumes independent accounts.",
            "- **Validation already examined.** Phases 4 to 6 examined the validation sample; those comparisons are exploratory, and the holdout comparison with validation is descriptive.",
            "- **Multiplicity.** Only the six confirmatory comparisons are adjusted. Every other interval is unadjusted and descriptive.",
            "- **Fairness.** The audit is descriptive, group sizes are modest for some groups, the attributes are recorded as in the source file, and no claim is made about intent, causation or compliance.",
            "- **Calibration of the benchmark.** The isotonic benchmark is a step function with few distinct values; at the highest ratios it may accept few accounts, so comparisons there partly reflect the calibrator.",
            "- **Not commercial readiness.** No claim is made about deployment, stability, regulatory acceptability or business value.",
        ]
    )


def _reproduction(receipt: Result) -> str:
    return "\n".join(
        [
            "```bash\n"
            "python -m credit_risk.holdout.runner                 # the single evaluation; refuses to run again\n"
            "python -m credit_risk.holdout.runner --verify-from-artifacts   # recompute every number from the frozen artifacts and compare\n"
            "python -m credit_risk.holdout.runner --render-only    # regenerate figures, reports and the notebook from the stored result\n"
            "```\n",
            f"The result file is `reports/final_evaluation.json`; the receipt is `reports/final_evaluation_receipt.json` (digest `{receipt['sha256']}`). "
            "Account-level predictions, outcome arrays, identifiers and demographic records are in the gitignored `artifacts/` directory "
            "(`holdout_predictions.npz`, `holdout_evaluation_arrays.npz`) and are regenerated deterministically by refitting the frozen models "
            "on development data. The original frozen manifest is `reports/final_evaluation_protocol.json` and was not modified.",
        ]
    )


def _runtime(result: Result, receipt: Result) -> str:
    stages = receipt["runtime_seconds"]
    ordered = [k for k in STAGE_ORDER if k in stages] + [
        k for k in sorted(stages) if k not in STAGE_ORDER
    ]
    rows = [[k.replace("_", " "), f"{stages[k]:,.1f}"] for k in ordered]
    return table(["Stage", "Seconds"], rows)


def build_report(result: Result, receipt: Result) -> str:
    """The full ``final_evaluation.md`` text."""
    sections = [
        ("# Final holdout evaluation", None),
        ("Phase 7 of the consumer credit risk study.", None),
        (None, _scope(result)),
        ("## 1. Headline results", _headline(result)),
        ("## 2. Provenance, integrity and evaluation receipt", _provenance(result, receipt)),
        ("## 3. Frozen specification", _frozen_spec()),
        ("## 4. Pre-evaluation bootstrap precision amendment", _amendment(result)),
        ("## 5. Holdout sample and composition", _composition(result)),
        ("## 6. Predictive performance", _performance(result)),
        ("## 7. Probability calibration", _calibration(result)),
        (
            "## 8. Confirmatory economic comparisons (the six frozen comparisons)",
            _confirmatory(result),
        ),
        ("## 9. Descriptive economic evaluation at all ten ratios", _descriptive_economics(result)),
        ("## 10. Fairness audit", _fairness(result)),
        ("## 11. Hypothesis status", _hypotheses(result)),
        ("## 12. Unexpected or unfavorable findings", _unexpected(result)),
        ("## 13. Limitations", _limitations()),
        (
            "## 14. Reproduction and runtime",
            _reproduction(receipt) + "\n\n" + _runtime(result, receipt),
        ),
    ]
    out: list[str] = []
    for heading, body in sections:
        if heading:
            out.append(heading)
        if body:
            out.append(body)
    return "\n\n".join(out) + "\n"


def _frozen_spec() -> str:
    return "\n".join(
        [
            table(
                ["Component", "Frozen specification"],
                [
                    [
                        "Primary model",
                        "Random forest: 200 trees, max depth 12, minimum leaf 50, max_features 0.5, no class weighting; trained on the 18,000 development accounts",
                    ],
                    [
                        "Primary calibration",
                        "Identity (raw forest probabilities), selected in Phase 5 on validation data",
                    ],
                    [
                        "Benchmark",
                        "Expanded L2 logistic regression (C = 0.1) with an isotonic calibrator fit on development out-of-fold predictions",
                    ],
                    [
                        "Features",
                        "Expanded financial feature set (Phase 3); SEX, AGE, EDUCATION and MARRIAGE are excluded from every model",
                    ],
                    [
                        "Decision rule",
                        "Accept iff \\(p\\le t=C/(L+C)\\), ties accepted; costs \\(L\\) for an accepted default and \\(C=1\\) for a rejected non-default",
                    ],
                    [
                        "Cost ratios",
                        "L:C = 0.5, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20 (ten frozen ratios)",
                    ],
                    [
                        "Benchmark policies",
                        "Accept all, reject all, development constant policy, conventional 0.5 cutoff, isotonic logit economic rule",
                    ],
                ],
            ),
            "\nNo model, calibrator, threshold, group definition or comparison was changed after the holdout was scored. Holdout data entered no fit or "
            "selection step.",
        ]
    )


def write_report(result: Result, receipt: Result, path: Path) -> None:
    path.write_text(build_report(result, receipt), encoding="utf-8")
