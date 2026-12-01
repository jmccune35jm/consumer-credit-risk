# Model card: random forest probability of default (research model)

## Model details

- **Type.** Random forest classifier, 200 trees, maximum depth 12, minimum leaf size 50, `max_features` 0.5, no class weighting, probabilities used as-is (identity calibration). Trained on 18,000 development accounts.
- **Benchmark.** Expanded L2 logistic regression (C = 0.1) with an isotonic calibrator fit on development out-of-fold predictions.
- **Inputs.** Credit limit, six repayment-status codes, six statement balances, six payment amounts. SEX, AGE, EDUCATION and MARRIAGE are not inputs.
- **Output.** An estimated probability that the account defaults on its payment in the following month.
- **Version.** Frozen at the Phase 5 specification; evaluation receipt digest `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`.

## Intended use

Research and teaching on probability estimation, calibration and cost-based decision rules, using one public, historical, de-identified dataset. The decision rule `accept iff p <= C / (L + C)` is a worked example under hypothetical costs.

## Prohibited and unsupported interpretations

- Not for use in any real credit, pricing, limit or collections decision.
- Costs are scenario inputs; results are not profit, loss given default, exposure at default or savings.
- Not evidence about any other portfolio, country, period or about applicants (the label is next-month default among existing cardholders).
- Not a statement that the rule or the model is fair, lawful or compliant.
- A same-period holdout does not establish future performance.

## Interpretation limits

- The data are existing credit-card cardholders of one Taiwanese issuer, observed in a 2005 snapshot (April to September 2005, with default measured in the following month).
- The final holdout is a same-period random sample of that snapshot. It is not an out-of-time evaluation and does not establish performance on a later period.
- Costs are hypothetical scenario inputs (L for an accepted default, C for a rejected non-default). They are not profit, loss given default or exposure at default.
- The analysis is predictive and decision-theoretic. It is not causal.
- The random forest's holdout log-loss advantage over the isotonic-calibrated logistic benchmark is uncertain: the paired difference is -0.0032 with a 95% interval of [-0.0071, +0.0013], which includes zero.
- H3 was not demonstrated: identity calibration was selected, so there was no calibrated random forest to compare with the raw probabilities.
- H4 policy disagreement (the economic and 0.5 rules accept different accounts) is distinct from an empirical cost improvement, which only the confirmatory comparisons address.
- Only the six frozen holdout comparisons (two comparators at L:C of 2:1, 5:1 and 10:1, with Bonferroni-adjusted intervals) are confirmatory. Every other holdout result is descriptive.
- Fairness findings are descriptive. They do not establish regulatory compliance or the absence of discrimination.
- The confirmatory bootstrap was increased from the original specification of 2,000 replicates to 20,000 by an amendment recorded before the holdout was scored. The original manifest is unchanged.

## Performance on the protected holdout (6,000 accounts; descriptive, 95% bootstrap intervals conditional on fixed predictions)

| Measure | Value |
| --- | --- |
| Log loss | 0.4338 [0.4194, 0.4482] |
| Brier score | 0.1367 [0.1309, 0.1423] |
| ROC AUC | 0.7784 [0.7632, 0.7920] |
| Average precision | 0.5421 [0.5131, 0.5720] |
| Mean predicted / prevalence | 0.2213 / 0.2225 |
| Observed / expected | 1.005 [0.962, 1.048] |
| Joint calibration slope | 1.007 [0.944, 1.076] |
| ECE (10 quantile bins) | 0.0089 [0.0088, 0.0227] |

**Economic comparisons (six frozen confirmatory comparisons, Bonferroni level 99.17%):** 6 supported, 0 contradicted, 0 inconclusive. Full results: `reports/final_evaluation.md`.

## Assumptions

- Accounts are exchangeable and independent; the holdout is a random partition of the same snapshot as training.
- Costs \(L\) and \(C\) are known scenario values; the development default rate defines the constant policy.
- Probabilities are well calibrated in the decision-relevant region; the identity-calibration retention check is reported in the final evaluation.

## Fairness limitations

The descriptive audit covers SEX, AGE band, EDUCATION and MARRIAGE at 1:1, 2:1, 5:1 and 10:1. It reports acceptance, error and calibration differences with unadjusted intervals. Group sizes are uneven, undocumented category codes exist, prevalence differs between groups, and fairness criteria conflict in general. No intent, causation or compliance inference is made and no group-specific threshold exists. See `reports/holdout_fairness_assessment.md`.

## Model risks

- Dataset shift: one 2005 snapshot; no temporal validation.
- Calibration may drift; the isotonic benchmark is a coarse step function.
- Inference is conditional on fixed predictions and ignores training and selection variability.
- 6 automated check(s) flagged unexpected or unfavorable holdout features (listed in `reports/final_evaluation.md` section 12).
- No monitoring, explanation, adverse-action or governance framework is provided.

## Data and license

UCI dataset 350 (Yeh, 2009), CC BY 4.0. Project code is MIT-licensed and does not relicense the data.
