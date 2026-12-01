# Research summary: probability of default, calibration and economic decisions

A synthesis of Phases 1 to 7 of the consumer credit risk study. Prospective hypotheses, methodological amendments, exploratory validation analyses and frozen confirmatory holdout comparisons are labeled as such. The confirmatory bootstrap used 20,000 replicates under a recorded amendment. This is a research exercise on one public 2005 dataset with hypothetical costs. It does not demonstrate commercial readiness, future performance, or regulatory compliance.

## 1. Executive summary

This project asks a narrow question of one public dataset: given a probability of next-month default for a credit-card account, does a decision threshold derived from explicit (hypothetical) costs produce lower realized cost than conventional rules, and how well do the probabilities themselves hold up out of sample? The data are 30,000 accounts from one Taiwanese issuer, observed April to September 2005. They were partitioned once into 18,000 development accounts, 6,000 validation accounts and a protected holdout of 6,000 accounts. Models were chosen on development cross-validation and validation, everything was frozen in a manifest, and the holdout was then scored once.

**Confirmatory result.** All 6 frozen confirmatory comparisons are supported: the economic threshold has a lower realized cost per account than the conventional 0.5 cutoff and the development constant policy at L:C of 2:1, 5:1 and 10:1, with Bonferroni-adjusted intervals entirely below zero. Intervals are conditional on the fixed predictions, use 20,000 paired bootstrap replicates (raised from 2,000 by an amendment recorded before the holdout was scored) and are not a statement about any real lender's profit.

**Predictive result.** The primary random forest (identity calibration) has holdout ROC AUC 0.7784 [0.7632, 0.7920], log loss 0.4338 [0.4194, 0.4482] and Brier score 0.1367 [0.1309, 0.1423]. Its mean predicted probability is 0.2213 against an observed prevalence of 0.2225 (O/E 1.005 [0.962, 1.048]).

**Unexpected findings.** 6 automated check(s) were flagged; they are listed in `reports/final_evaluation.md` section 12 and in section 15 below.

**Interpretation limits.**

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

**Not claimed.** Nothing here establishes future performance, profitability, causal effects, regulatory compliance or fairness. The costs are scenario inputs, the evidence is one snapshot of one portfolio, and the work is a research exercise, not a validated credit model.

## 2. Objectives and hypotheses

The prospective hypotheses were written before modeling and are not findings until a named sample decides them.

| ID | Hypothesis | Deciding sample |
| --- | --- | --- |
| H1 | Nonlinear ensemble models improve out-of-sample discrimination relative to logistic regression | Development cross-validation (log loss; AUC reported) |
| H2 | Repayment history, statement balances and payments add information beyond the credit limit | Development cross-validation (log loss) |
| H3 | Probability calibration improves probability-based decision quality | Validation design; holdout repeats once |
| H4 | Economic thresholds produce different decisions than a conventional classification threshold | Validation design; holdout repeats once |

**Evidence classes used throughout.**

| Class | Meaning | Examples |
| --- | --- | --- |
| Prospective hypothesis | Question fixed before modeling | H1 to H4 |
| Methodological amendment | A change recorded in a dated, checksummed record, not by editing a frozen file | Bootstrap precision amendment (20,000 replicates); Phase 6 documentation clarifications |
| Exploratory validation analysis | Phases 4 to 6 on data that were already examined | Candidate comparison, calibration selection, ten-ratio economics, fairness on validation |
| Frozen confirmatory comparison | Six pre-specified comparisons on the untouched holdout | Economic rule versus 0.5 cutoff and versus the development constant policy at 2:1, 5:1, 10:1 |

## 3. Dataset provenance and licensing

The data are the UCI *Default of Credit Card Clients* dataset (dataset 350), created by I-Cheng Yeh. Citation: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. The introductory paper named by UCI is Yeh and Lien (2009), *Expert Systems with Applications*, DOI 10.1016/j.eswa.2007.12.020.

The UCI page states that the dataset is licensed under **CC BY 4.0**; the statement was read on 30 November 2026 and is quoted in `docs/data_provenance.md`. Derived descriptions and results may be published with the citation retained. The project code is under the **MIT** license, which does not relicense the dataset. The raw workbook is not tracked; its SHA-256 is `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. Other candidate datasets were rejected because their terms or licenses were unclear (`docs/dataset_selection.md`).

## 4. Population and target

The unit is a credit-card account in a historical Taiwanese card book. The history columns cover April through September 2005 for every row; there is no origination date, application decision or calendar field that would support an out-of-time split. The target is a binary *default payment next month*. The file supports a probability of that event given September 2005 information. It does not support an empirical loss given default or exposure at default, and `LIMIT_BAL` is a credit limit, not an exposure.

| Partition | Accounts | Defaults | Prevalence | Role |
| --- | --- | --- | --- | --- |
| Development | 18,000 | 3,971 | 22.06% | Fit, cross-validate, fit calibrators on out-of-fold predictions |
| Validation | 6,000 | 1,330 | 22.17% | Select calibration, benchmark and exploratory economics (examined) |
| Holdout | 6,000 | 1,335 | 22.25% | Frozen final evaluation, scored once |

Partitions are a single seeded split (seed 20261130). The account identifier is unique but is not a person key, so folds are stratified rows and person-level dependence is not blocked.

## 5. Statistical exploratory analysis

Phase 3 analyzed the development partition only. The statements below are exploratory and descriptive.

- **Prevalence** 22.06% [21.46%, 22.67%] (Wilson).
- **Repayment status is the dominant signal.** September status `PAY_0` is associated with default (chi-square 3,266, Cramér's V 0.426); observed prevalence ranges from 12.8% (level 0) to 74.2% (level 3). The delinquency-month count has Spearman +0.384 with default, compared with -0.167 for the credit limit.
- **Collinearity.** The six monthly statement balances are highly collinear (largest variance inflation factor 26.6); the logit is regularized and the forest is insensitive to it.
- **Data quirks are recorded, not repaired.** 374 negative September statements, 1,283 accounts above 100% utilization, and the repayment codes -2 and 0 are not defined in the source documentation and are kept as separate categories.
- **Statement and payment alignment** was examined explicitly because the column naming does not guarantee which statement a payment settles; the model uses each column as named and no timing claim is made.
- No missing values were present in the source file.

## 6. Financial feature engineering

The prospective expanded feature set is the credit limit, the six repayment-status columns, the six statement balances and the six payment amounts (19 columns). Repayment status enters models as categories with *pay duly* (-1) as the reference, so the codes are not treated as a numeric scale. The baseline for H2 is the credit limit alone.

SEX, EDUCATION, MARRIAGE and AGE are **excluded from every model** (SEX, EDUCATION, MARRIAGE and AGE) and are used only in the fairness audit. A further 23 engineered candidates (utilization ratios, payment-to-statement ratios, delinquency counts, slopes) were examined as exploratory analyses and did not change the prospective feature sets: the primary models use the raw expanded columns, and engineered-feature results are labeled exploratory in `reports/model_development.md`.

Financial interpretation is limited to what the columns record: statement balances and payments are in NT dollars; utilization is September statement divided by the credit limit; none of these is an exposure at default.

## 7. Mathematical model specifications

Let \(y_i\in\{0,1\}\) indicate default and \(x_i\) the expanded features. All probabilities are estimates of \(p_i=\Pr(y_i=1\mid x_i)\).

- **Logistic regression (benchmark and baselines).** \(p_i=\sigma(\beta_0+\beta^\top x_i)\) with \(\sigma(z)=1/(1+e^{-z})\), L2-penalized for the expanded model with the frozen penalty \(C=0.1\) (inverse regularization strength); the limit-only model is unpenalized.
- **Random forest (primary).** An average of 200 trees, maximum depth 12, minimum leaf size 50, a random half of the features at each split, no class weighting: \(p_i=\frac1{200}\sum_t\hat p_t(x_i)\). Gradient boosting (histogram, scikit-learn) was a development candidate. XGBoost was not fit because its Linux wheels require a large GPU dependency.
- **Calibration.** A calibrator maps a raw probability \(q\) to \(g(q)\): *identity* \(g(q)=q\) is the frozen choice for the forest; the benchmark uses *isotonic regression*, a monotone step function fit on development out-of-fold predictions.
- **Metrics.** Log loss \(-\frac1n\sum[y\log p+(1-y)\log(1-p)]\) is the selection score; Brier \(\frac1n\sum(p-y)^2\); ROC AUC and average precision for ranking; calibration by observed-to-expected ratio, the logistic recalibration \(\operatorname{logit}\Pr(y=1)=a+b\operatorname{logit}(p)\) (joint intercept and slope; a fixed-offset intercept with slope 1) and ten-bin expected calibration error.
- **Inference.** Percentile bootstrap intervals resampling accounts, conditional on fixed predictions. The confirmatory family uses Bonferroni-adjusted levels \(1-0.05/6\).

## 8. Nested cross-validation

Phase 4 used 5-fold outer cross-validation on the 18,000 development accounts, with 3 inner folds for hyperparameter selection by log loss, so the reported out-of-fold scores are not used to tune the models they evaluate. Folds are stratified rows, not person-grouped.

| Model (development out-of-fold) | Log loss | Brier | ROC AUC | Average precision |
| --- | --- | --- | --- | --- |
| Intercept only | 0.5277 | 0.1719 | 0.4999 | 0.2206 |
| Logit, credit limit only | 0.5154 | 0.1676 | 0.6159 | 0.2980 |
| Logit, expanded (L2) | 0.4382 | 0.1367 | 0.7643 | 0.5340 |
| Random forest | 0.4280 | 0.1342 | 0.7798 | 0.5502 |
| Gradient boosting | 0.4286 | 0.1342 | 0.7777 | 0.5541 |
| Nested nonlinear procedure | 0.4285 | 0.1342 | 0.7783 | 0.5534 |

- **H2 (decided on development cross-validation).** Expanded minus limit-only logit log loss: -0.0772 [-0.0829, -0.0713].
- **H1.** Nested nonlinear minus expanded logit: -0.0096 [-0.0119, -0.0072]; the nonlinear procedure had the lower loss in every outer fold.
- The random forest, gradient boosting and the nested procedure are within a few thousandths of each other, so the choice of the forest as the primary model is a modest preference, not a finding of superiority among nonlinear learners.

## 9. Predictive performance

| Primary random forest | Development OOF | Validation | Holdout [95% CI] |
| --- | --- | --- | --- |
| Log loss | 0.4280 | 0.4276 | 0.4338 [0.4194, 0.4482] |
| Brier | 0.1342 | 0.1346 | 0.1367 [0.1309, 0.1423] |
| ROC AUC | 0.7798 | 0.7868 | 0.7784 [0.7632, 0.7920] |
| Average precision | 0.5502 | 0.5466 | 0.5421 [0.5131, 0.5720] |

Against the isotonic logit benchmark on the holdout, the paired log loss difference (forest minus benchmark) is -0.0032 [-0.0071, +0.0013] and the AUC difference is +0.0125 [+0.0046, +0.0203]. These are descriptive. Accuracy at 0.5 is reported in the final evaluation for completeness and is not a selection criterion, since 0.5 is not the cost-minimizing threshold under asymmetric costs. Differences between samples mix sampling variation with any change in composition; the three samples are random partitions of one snapshot and have nearly identical composition, so the comparison says little about shift over time.

## 10. Probability calibration

Phase 5 fit six candidate calibrators (logistic, beta and isotonic, each on mixed or out-of-fold inputs) for the forest on development predictions and compared them with identity on validation under a frozen rule: choose the simplest candidate whose validation log loss is within a pre-specified tolerance of the best. Every candidate was within tolerance, so the rule selected **identity** (no calibration). The selected calibrator is `random_forest/identity`; the benchmark is the isotonic-calibrated expanded logit.

On the holdout, the forest has mean predicted 0.2213 against prevalence 0.2225, O/E 1.005 [0.962, 1.048], joint slope 1.007 [0.944, 1.076], joint intercept +0.017 [-0.083, +0.115] and ECE 0.0089 [0.0088, 0.0227] (expected ECE for exactly calibrated predictions at this size: 0.0116). Applying the Phase 5 selection rule to the holdout, descriptively, would choose `random_forest/identity`. No calibrator was refit on the holdout. Reliability is shown in `reports/figures/holdout_reliability.png`; the holdout diagnostics are in `reports/final_evaluation.md` section 7.

## 11. Economic decision theory

Costs are hypothetical scenario inputs: accepting an account that defaults costs \(L\), and rejecting an account that would not default costs \(C\) (set to 1). For an account with default probability \(p\), accepting has expected cost \(pL\) and rejecting has expected cost \((1-p)C\). The cost-minimizing (Bayes) rule accepts if and only if \(pL\le(1-p)C\), that is

\[p\le t=\frac{C}{L+C}.\]

Ties are accepted. At \(L=C\) the threshold is 1/2, which is the conventional cutoff; at \(L>C\) it is lower. A wrong decision on an account with true probability \(p\) has excess expected cost \((L+C)|p-t|\). Accounts near the threshold are therefore the most susceptible to small perturbations of the probabilities (they flip easily), but each flip is cheap; accounts far from the threshold flip only under large errors, and the excess cost is larger when they do.

**H4.** The economic and conventional accept sets differ at every ratio except 1:1. For \(L>C\), every account on which the rules disagree is accepted by the conventional rule and rejected by the economic rule, and the realized cost falls if and only if the observed default rate among those accounts exceeds the break-even rate \(t\). For \(L<C\), the direction reverses (the disagreeing accounts are rejected by the conventional rule and accepted by the economic rule) and the realized saving requires the observed default rate to be below \(t\).

## 12. Constrained optimization

Phase 6 added a capacity constraint: accept at most \(K\) accounts. With \(\delta_i=pL-(1-p)C\) (the incremental cost of accepting account \(i\)), the optimal constrained policy accepts the \(\min(K,m)\) accounts with the smallest \(\delta_i\) among those with \(\delta_i\le0\) (the economic set has size \(m\)); when \(K\ge m\) the constraint is slack.

**Two distinct prices.** The continuous relaxation has a nonnegative **shadow price** on the capacity constraint, which is zero when the constraint is slack; at an integer \(K\) it is an interval, and the reported value is its upper endpoint, the saving from the marginal accepted account. The **discrete marginal value of capacity** is a different quantity: the cost saved by one more unit of capacity, which depends on the *next* eligible account and is reported as `expansion_value`. The two coincide only in special cases. This distinction was a documentation clarification recorded before the holdout evaluation; no numerical result changed.

A *mandatory quota* (fill exactly \(K\) accepts) is a different problem: it forces accounts with positive incremental cost into the accepted set and is never used as the maximum-capacity policy.

On the validation sample, the maximum-capacity constraint bound in 17 of 30 ratio-capacity pairs for the forest; the holdout applies the same rank rule to its own accounts, and capacity results are descriptive on both samples.

## 13. Value of predictive information

With prevalence \(\pi\), the best uninformed policy accepts everyone or no one, with expected cost \(R_0=\min(\pi L,(1-\pi)C)\). A model's policy has expected cost \(R_1\), and the value of the predictive information is \(V=R_0-R_1\ge0\) under the model's own probabilities. Perfect information has value \(R_0-0\) (every default rejected, every non-default accepted). The realized value compares observed costs against the development-selected constant policy and can be negative.

| L:C | R0 | R1 | Model-implied V [95% CI] | V / R0 | Realized value vs constant [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 2:1 | 0.4426 | 0.3103 | 0.1323 [0.1236, 0.1402] | 29.9% | +0.1372 [+0.1210, +0.1555] |
| 5:1 | 0.7787 | 0.5618 | 0.2169 [0.2110, 0.2238] | 27.9% | +0.2193 [+0.1852, +0.2523] |
| 10:1 | 0.7787 | 0.7078 | 0.0709 [0.0670, 0.0751] | 9.1% | +0.0863 [+0.0542, +0.1147] |

These are holdout values for the primary random forest (descriptive; all ten ratios are in `reports/final_evaluation.md`). They are conditional on the model's probabilities being right and on hypothetical costs.

## 14. Fairness

The audit describes how the economic rule's decisions distribute across SEX, AGE band, EDUCATION and MARRIAGE, none of which is a model input. For every group it reports size, prevalence, mean predicted probability, calibration discrepancy, AUC, acceptance rate, false acceptance rate, false rejection rate and default rate among accepted, with Wilson, DeLong and Newcombe intervals, at 1:1, 2:1, 5:1 and 10:1. Groups under 50 accounts are suppressed and groups under 200 are flagged. Undocumented codes are not merged into documented categories. The reference group is the largest documented group by validation count.

Between validation and holdout, 92 of 108 comparable group-versus-reference rate differences keep their sign. Demographic parity, equalized odds and group calibration are different criteria that cannot in general all hold when prevalence differs between groups; excluding the attributes from the model does not prevent proxy effects through correlated features; group calibration and error-rate differences are affected by sampling uncertainty and by prevalence differences. The audit is descriptive: it makes no inference about intent, no claim about legality or regulatory compliance, and no demographic-specific threshold was implemented or evaluated.

## 15. Final holdout evaluation

The holdout of 6,000 accounts (1,335 defaults) was scored once with the frozen models, after the predictions were checksummed (`707bdb1b1cefded8c2b8ad55ff975cec700b218887244843f11bf0690b4796d7`) and before the outcomes were read. Every pre-evaluation integrity check passed, and the reconstructed models agreed with Phase 5 to 1e-9 before any holdout row was touched. The evaluation receipt digest is `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`.

**Confirmatory family** (economic minus comparator realized cost per account; Bonferroni level 99.17%, 20,000 replicates, amended from 2,000 before evaluation):

| Comparison | Difference | Adjusted interval | Excludes zero | Verdict |
| --- | --- | --- | --- | --- |
| 2:1 vs conventional 0.5 cutoff | -0.0260 | [-0.0407, -0.0125] | yes | **supported** |
| 5:1 vs conventional 0.5 cutoff | -0.2212 | [-0.2767, -0.1662] | yes | **supported** |
| 10:1 vs conventional 0.5 cutoff | -0.8307 | [-0.9565, -0.7039] | yes | **supported** |
| 2:1 vs development constant policy | -0.1372 | [-0.1618, -0.1133] | yes | **supported** |
| 5:1 vs development constant policy | -0.2193 | [-0.2647, -0.1732] | yes | **supported** |
| 10:1 vs development constant policy | -0.0863 | [-0.1263, -0.0445] | yes | **supported** |

The intervals are conditional on the fixed predictions, treat accounts as independent, and concern hypothetical costs on one 2005 portfolio. 6 automated check(s) flagged unexpected or unfavorable features; they are listed in `reports/final_evaluation.md` section 12.

- The random forest's log loss advantage over the isotonic logit benchmark does not have an interval below zero on the holdout ([-0.0071, +0.0013]).
- Logit, uncalibrated (descriptive): ECE 0.0173 exceeds the 95th percentile (0.0171) of ECE for exactly calibrated predictions.
- At 1:1 the economic rule had a higher realized cost than `logit_economic` (reduction -0.0043 [-0.0085, -0.0005]).
- Fairness: EDUCATION group `2 university` (n = 2,767) has a calibration discrepancy interval that excludes zero (-0.0154; unadjusted).
- Fairness: EDUCATION group `5 (undocumented code, meaning unknown)` (n = 50) has a calibration discrepancy interval that excludes zero (+0.0921; unadjusted).
- Of 108 group-versus-reference rate differences, 16 change direction between validation and the holdout.

## 16. Hypothesis findings

| Hypothesis | Final status | Basis |
| --- | --- | --- |
| H1 | supported (development); holdout consistent | decided on development cross-validation (Phase 4): nested nonlinear minus expanded logit log loss -0.0096 [-0.0119, -0.0072]; the holdout repeated the comparison of the frozen random forest with the frozen expanded logit (descriptive, 1,000 bootstrap replicates): log loss difference -0.0063 [-0.0106, -0.0017], AUC difference +0.0119 [+0.0040, +0.0197]. The direction is the same as in development and does not reverse H1. |
| H2 | supported (development) | decided on development cross-validation (Phase 4): log loss difference -0.0772 [-0.0829, -0.0713]. The limit-only model was not a frozen holdout model, so H2 is not re-evaluated on the holdout. |
| H3 | not applicable; not demonstrated | the frozen calibration specification selected `random_forest/identity`, so there was no calibrated alternative to compare with the raw probabilities. The holdout reports a descriptive retention check: the Phase 5 selection rule applied to the holdout would choose `random_forest/identity`; no calibrator was refit and the specification was not changed. |
| H4 | satisfied (disagreement) at 9 of 10 ratios | the economic and conventional accept sets differ at every ratio except 1:1 (up to 5,035 of 6,000 accounts at 20:1). The holdout confirmatory family asks the further, directional question of realized cost: 6 of 6 comparisons supported, 0 contradicted, 0 inconclusive. |

## 17. Limitations

- One issuer, one country, one period; no out-of-time evaluation is possible because the file has no calendar field beyond the six-month window.
- Costs are hypothetical; no loss given default, exposure at default, funding cost, operating cost or approval-policy data exist. Cost differences are not profits.
- The label is next-month default among existing cardholders, not a through-the-door application outcome; reject inference and selection effects are not addressed.
- Confirmatory intervals are conditional on the fixed predictions and ignore training variability and model selection; accounts are treated as independent although cardholders may be linked.
- The validation sample was examined repeatedly; results there are exploratory. Descriptive holdout intervals are unadjusted.
- Sensitive attributes are recorded as in the source file with documentation gaps (undocumented codes); the fairness audit is descriptive and cannot support compliance conclusions.
- The isotonic benchmark is a coarse step function; the primary model was chosen among near-equal nonlinear learners.
- The study does not address model monitoring, drift, adverse-action reasons, regulatory model-risk requirements or deployment.

## 18. Reproducibility

Environment and data integrity are pinned: Python and package versions are locked (`requirements.lock`, SHA-256 `4c19082c8e666ce6f84d60d2dac80f9d8be8c0fbda34d34ed451660402369367`), the workbook, partition, development out-of-fold predictions, validation predictions and isotonic knots have recorded digests, and the frozen manifest (`reports/final_evaluation_protocol.json`) was never modified. The bootstrap amendment and evaluation configuration are separate checksummed records.

```bash
python -m pip install -r requirements.lock
python -m credit_risk.holdout.runner --verify-from-artifacts   # recompute the holdout results from the frozen artifacts
python -m credit_risk.holdout.runner --render-only             # regenerate reports, figures and the notebook
```

The single evaluation command refuses to run a second time. Account-level predictions, outcomes, identifiers and demographics stay in the gitignored `artifacts/` directory and are regenerated deterministically from the frozen artifacts. Receipt digest: `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`.

## 19. Extensions

- **Out-of-time validation** on a dataset with origination or observation dates, to test stability under drift rather than random resampling.
- **Cost realism:** replace the scenario ratios with estimated loss given default, exposure at default, interest margin and operating costs, with uncertainty over those inputs propagated to the decision.
- **Uncertainty beyond the fixed-prediction bootstrap:** nested resampling that refits models, and cluster bootstraps if a person key becomes available.
- **Monotone and interpretable alternatives** (monotone gradient boosting, scorecards) compared on the same frozen protocol.
- **Calibration refinements** such as smoother isotonic or Platt-isotonic hybrids, evaluated on fresh data without reusing the holdout.
- **Fairness extensions:** intersectional groups with adequate sample size, counterfactual and causal analyses, and a formal discussion of the trade-offs among fairness criteria with stakeholders.
- **Monitoring design:** population-stability, calibration-drift and performance monitoring plans.
