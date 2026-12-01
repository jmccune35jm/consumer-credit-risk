# Final holdout evaluation

Phase 7 of the consumer credit risk study.

This is the single final evaluation of the frozen credit risk specification on the protected holdout of 6,000 accounts. The models, the calibration specification, the thresholds, the cost grid, the fairness audit and the six confirmatory comparisons were all fixed before any holdout outcome was read. Nothing here was tuned, selected or refit on holdout data, and the evaluation was executed once.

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

The evidence in this report belongs to four classes that are kept distinct.

| Class | What it is | Where it is decided |
| --- | --- | --- |
| Prospective hypotheses | H1 to H4, written before modeling | H1 and H2 on development cross-validation; H3 and H4 on the validation design; holdout repeats once and does not reverse |
| Methodological amendment | Confirmatory bootstrap raised from 2,000 to 20,000 replicates, recorded before the holdout was scored | Section 4; the original manifest is unchanged |
| Exploratory validation analyses | Phases 4 to 6 on the validation sample, which had already been examined | Descriptive only; shown here for comparison |
| Frozen confirmatory comparisons | Six paired comparisons of realized cost with Bonferroni-adjusted intervals | Section 8. These are the only inferential claims in this report |

Everything else on the holdout (predictive metrics, calibration, ten-ratio economics, fairness) is **descriptive**. Intervals on descriptive quantities are 95% percentile intervals that are conditional on the fixed predictions and are not adjusted for multiplicity. A same-period holdout drawn from the same 2005 portfolio does not establish performance on future data.

## 1. Headline results

1. **Sample.** 6,000 accounts, 1,335 defaults (prevalence 22.25% [21.22%, 23.32%]); development prevalence was 22.06%.
2. **Confirmatory family.** 6 of 6 comparisons are supported, 0 contradicted and 0 inconclusive at Bonferroni level 99.17% with 20,000 paired bootstrap replicates: 0.5 cutoff@2:1 (supported), 0.5 cutoff@5:1 (supported), 0.5 cutoff@10:1 (supported), constant@2:1 (supported), constant@5:1 (supported) and constant@10:1 (supported).
3. **Discrimination.** The primary random forest has ROC AUC 0.7784 [0.7632, 0.7920], average precision 0.5421 [0.5131, 0.5720], log loss 0.4338 [0.4194, 0.4482] and Brier score 0.1367 [0.1309, 0.1423]. The isotonic logit benchmark has AUC 0.7659 [0.7508, 0.7803] and log loss 0.4370 [0.4226, 0.4517].
4. **Calibration (identity).** Mean predicted 0.2213 against prevalence 0.2225; O/E 1.005 [0.962, 1.048]; joint slope 1.007 [0.944, 1.076]; ECE 0.0089 against a calibrated-noise level of 0.0116.
5. **Unexpected or unfavorable.** 6 automated check(s) flagged (listed in section 12).
6. **What this does not show.** It does not show future performance, profitability, or regulatory readiness; costs are hypothetical scenario inputs, and the data are one 2005 Taiwanese snapshot.

## 2. Provenance, integrity and evaluation receipt

| Item | Value |
| --- | --- |
| Approved checkpoint | `ff71e11` (ancestor of evaluation HEAD: True) |
| Evaluation HEAD | `757731c3d32f0398538f0a80d616199947888852` |
| Working tree clean at evaluation | True |
| Workbook SHA-256 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |
| Partition SHA-256 | `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8` |
| Development OOF SHA-256 | `f56b8d99c714dbf637effac6727a36f580151c7c077be220fef4215fc638b106` |
| Validation predictions SHA-256 | `c547f65cef903ef94486c8e0fbc05095c38103414c461467f45516e9d406e368` |
| Isotonic knots SHA-256 | `772200aeba2a226710938118c9575165a43223f02224a152cb4bf6f821d492cc` |
| Phase 5 results SHA-256 | `7dc78de930360715e7ed7e8734b35eaec667abd057fe4f639669eb1cd9c504b0` |
| Original protocol digest | `ed4d50d91ea378e773675672aec461ff0f79af01c93590a041c1fc09b3926c2b` (matches pinned: True) |
| Original manifest file SHA-256 | `b9b280502daa744e92a220fd7a024bc0637941000c7561716e0bfc072eae66b0` (matches pinned: True) |
| Bootstrap amendment digest | `f6caa2ac60fa44f36715277aa75e3b20b8691dc7902de70681dc36f3460421a0` |
| Bootstrap amendment file SHA-256 | `260ee2ec865123f7215a31fe70bc2854193e1fb7c0429c05acd5834f76c9db5a` |
| Amendment recorded (UTC) | 2026-12-01T04:36:31Z, at `ff71e1140c9915119a8e5bd56d2928e6d8e4dba1`, before predictions or outcomes existed |
| Evaluation configuration digest | `53ed982b3d669d878d0800674fcc463da38a1e24ad66b0ed97d5582cfa156650` |
| Evaluation configuration file SHA-256 | `c7e4213fe4acfb7f272dd792a6a85ed0e639d829b5fed0c05bb3b033f721c8a6` |
| Dependency lock SHA-256 | `4c19082c8e666ce6f84d60d2dac80f9d8be8c0fbda34d34ed451660402369367` |
| Environment | Python 3.12.6 on macOS-12.5.1-arm64-arm-64bit |
| Holdout size / defaults | 6,000 / 1,335 |
| Holdout identifier-set SHA-256 | `8ac50cd621450df6e4cddff6e96ebddea0ca7e64f7c3533e2628929035a85b5a` |
| Frozen predictions SHA-256 (file) | `707bdb1b1cefded8c2b8ad55ff975cec700b218887244843f11bf0690b4796d7` |
| Frozen predictions content digest | `bb83dbab40ccf6649d98b0d974ad99886ecf4f479b2b13bc7d556ce23b993363` |
| Predictions frozen (UTC) | 2026-12-01T04:43:29Z |
| Evaluation arrays content digest | `7323958184661db9495fb9fd6050470ec18151732e6051a58bae9d11e1a8f838` |
| Result file `final_evaluation.json` SHA-256 | `4b3d173fe5043252a8b1dde88caeefa9b67a72f28832de6dccd2325b023f91c7` |
| **Evaluation receipt digest** | `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01` |

**Reconstruction.** The frozen models were rebuilt from development data and checked against what Phase 5 evaluated before any holdout row was read:

| Check (tolerance 1e-9) | Largest absolute difference | Passed |
| --- | --- | --- |
| Development apparent log loss (both models) | 0.00e+00 | yes |
| Validation predictions (13 saved arrays) | 2.51e-14 | yes |
| Isotonic knots (3 calibrators) | 0.00e+00 | yes |

**Order of events (enforced in code).**

1. Verify the checkpoint, the clean tree, every pinned input digest, the original manifest, the amendment, the configuration and the environment.
2. Refit the two frozen estimators on the 18,000 development rows and fit the calibrators on development out-of-fold predictions; verify against Phase 5.
3. Load the holdout rows with the outcome column removed; verify membership and disjointness.
4. Score with the frozen models, write the predictions and record their SHA-256 (receipt stage 1).
5. Release the outcome only against that digest; compute every result; write the receipt (stage 2).

The holdout predictions, identifiers, outcome and demographic arrays are in the gitignored `artifacts/` directory and can be regenerated deterministically from the frozen artifacts. The evaluation ran once; the runner refuses to run again once the predictions or the receipt exist.

## 3. Frozen specification

| Component | Frozen specification |
| --- | --- |
| Primary model | Random forest: 200 trees, max depth 12, minimum leaf 50, max_features 0.5, no class weighting; trained on the 18,000 development accounts |
| Primary calibration | Identity (raw forest probabilities), selected in Phase 5 on validation data |
| Benchmark | Expanded L2 logistic regression (C = 0.1) with an isotonic calibrator fit on development out-of-fold predictions |
| Features | Expanded financial feature set (Phase 3); SEX, AGE, EDUCATION and MARRIAGE are excluded from every model |
| Decision rule | Accept iff \(p\le t=C/(L+C)\), ties accepted; costs \(L\) for an accepted default and \(C=1\) for a rejected non-default |
| Cost ratios | L:C = 0.5, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20 (ten frozen ratios) |
| Benchmark policies | Accept all, reject all, development constant policy, conventional 0.5 cutoff, isotonic logit economic rule |

No model, calibrator, threshold, group definition or comparison was changed after the holdout was scored. Holdout data entered no fit or selection step.

## 4. Pre-evaluation bootstrap precision amendment

Before any holdout prediction or outcome existed, a narrowly scoped amendment (`reports/bootstrap_precision_amendment.json`) raised the confirmatory bootstrap from 2,000 to 20,000 replicates. With a Bonferroni level of 99.17%, the interval endpoints are the 0.4167th and 99.5833rd percentiles. With 2,000 replicates the lower endpoint is interpolated between the 9th and 10th smallest values (and symmetrically in the upper tail), which are noisy; with 20,000 replicates it lies between the 84th and 85th. Nothing else changed: the six comparisons, the comparators, the cost ratios, the family-wise level, the resampling unit (holdout account), the paired design, the percentile intervals and the seed (20261930) are as frozen. The original manifest file and digest are unchanged and were verified byte for byte.

The amended run draws replicates in batches from one random stream, so the first 2,000 replicates are exactly the draws the original specification would have used. The verdict from those 2,000 replicates agrees with the amended verdict for 6 of 6 comparisons, and the largest difference between the two halves of the amended replicates at any interval endpoint is 0.0016 cost units per account.

## 5. Holdout sample and composition

| Measure | Development | Validation | Holdout |
| --- | --- | --- | --- |
| Accounts | 18,000 | 6,000 | 6,000 |
| Default prevalence | 22.06% | 22.17% | 22.25% |
| Mean predicted (primary RF) | 0.2207 | 0.2226 | 0.2213 |
| Mean credit limit (NT$) | 168,278 | 167,046 | 165,541 |
| Mean age | 35.52 | 35.44 | 35.43 |
| Female share | 60.4% | 60.3% | 60.4% |
| September delinquent share | 22.9% | 22.9% | 22.2% |
| September paid-duly share | 18.8% | 18.8% | 19.6% |

Standardized mean differences (holdout minus other sample, divided by the pooled standard deviation; values below 0.1 are conventionally negligible):

| Covariate | Holdout vs development | Holdout vs validation |
| --- | --- | --- |
| prevalence | +0.0045 | +0.0020 |
| limit_bal | -0.0211 | -0.0116 |
| age | -0.0096 | -0.0013 |
| september_delinquent_share | -0.0165 | -0.0176 |
| female_share | +0.0014 | +0.0020 |

Holdout minus development prevalence: +0.19% [-1.01%, +1.42%]; holdout minus validation: +0.08% [-1.40%, +1.57%]. The three samples are random partitions of one snapshot, so composition is expected to be similar by construction; similar composition is a design property and not evidence about a different population or period.

## 6. Predictive performance

All intervals are 95% bootstrap percentile intervals over holdout accounts, conditional on the fixed predictions (1,000 replicates, seed 20261730). The uncalibrated logit is shown for reference; the frozen benchmark is the isotonic-calibrated logit.

| Model | Log loss | Brier | ROC AUC | Average precision |
| --- | --- | --- | --- | --- |
| Random forest (identity) | 0.4338 [0.4194, 0.4482] | 0.1367 [0.1309, 0.1423] | 0.7784 [0.7632, 0.7920] | 0.5421 [0.5131, 0.5720] |
| Logit + isotonic (benchmark) | 0.4370 [0.4226, 0.4517] | 0.1370 [0.1312, 0.1427] | 0.7659 [0.7508, 0.7803] | 0.5327 [0.5051, 0.5622] |
| Logit, uncalibrated (descriptive) | 0.4401 [0.4258, 0.4547] | 0.1376 [0.1318, 0.1434] | 0.7665 [0.7514, 0.7806] | 0.5382 [0.5099, 0.5689] |

**Paired contrasts on the same holdout accounts** (negative log loss and Brier favor the first model; positive AUC and average precision favor the first model):

| Paired contrast (holdout) | Log loss | Brier | ROC AUC | Average precision |
| --- | --- | --- | --- | --- |
| RF minus isotonic benchmark | -0.0032 [-0.0071, +0.0013] | -0.0003 [-0.0016, +0.0012] | +0.0125 [+0.0046, +0.0203] | +0.0094 [-0.0036, +0.0217] |
| RF minus uncalibrated logit | -0.0063 [-0.0106, -0.0017] | -0.0009 [-0.0023, +0.0006] | +0.0119 [+0.0040, +0.0197] | +0.0039 [-0.0109, +0.0169] |

![ROC curves](figures/holdout_roc_curves.png)

![Precision-recall curves](figures/holdout_precision_recall.png)


#### Classification at the 0.5 cutoff (descriptive)

This is a threshold-dependent summary at the conventional cutoff `p ≥ 0.5`. It is not a model-selection quantity, and the economic analysis shows that 0.5 is not the cost-minimizing threshold under asymmetric costs.

| Model (p ≥ 0.5) | Accuracy | Sensitivity | Specificity | Precision | F1 | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- |
| Random forest (identity) | 0.815 [0.805, 0.824] | 0.333 [0.308, 0.358] | 0.953 [0.946, 0.959] | 0.668 [0.633, 0.703] | 0.444 [0.418, 0.470] | TP 444 / FP 221 / FN 891 / TN 4,444 |
| Logit + isotonic (benchmark) | 0.819 [0.809, 0.829] | 0.375 [0.350, 0.400] | 0.946 [0.939, 0.953] | 0.666 [0.631, 0.701] | 0.479 [0.454, 0.505] | TP 500 / FP 251 / FN 835 / TN 4,414 |
| Logit, uncalibrated (descriptive) | 0.818 [0.807, 0.827] | 0.339 [0.314, 0.365] | 0.955 [0.948, 0.961] | 0.681 [0.647, 0.717] | 0.453 [0.426, 0.480] | TP 453 / FP 212 / FN 882 / TN 4,453 |

#### Comparison with development and validation

Development values are out-of-fold over 18,000 accounts (the random forest family and the expanded logit with per-fold tuning); the frozen benchmark has no development counterpart because its isotonic calibrator is fit on those predictions. Validation values are those of Phase 5. `*` marks a holdout-minus-validation interval that excludes zero. The two 6,000-account samples are different accounts, so this difference is a comparison of independent samples.

| Model | Metric | Development OOF (18,000) | Validation (6,000) | Holdout (6,000) | Holdout - validation [95% CI] |
| --- | --- | --- | --- | --- | --- |
| Random forest (identity) | Log loss | 0.4280 | 0.4276 | 0.4338 | +0.0062 [-0.0146, +0.0272] |
| Random forest (identity) | Brier | 0.1342 | 0.1346 | 0.1367 | +0.0020 [-0.0062, +0.0102] |
| Random forest (identity) | ROC AUC | 0.7798 | 0.7868 | 0.7784 | -0.0084 [-0.0280, +0.0129] |
| Random forest (identity) | Average precision | 0.5502 | 0.5466 | 0.5421 | -0.0045 [-0.0425, +0.0358] |
| Logit + isotonic (benchmark) | Log loss | n/a | 0.4360 | 0.4370 | +0.0010 [-0.0207, +0.0220] |
| Logit + isotonic (benchmark) | Brier | n/a | 0.1366 | 0.1370 | +0.0003 [-0.0082, +0.0087] |
| Logit + isotonic (benchmark) | ROC AUC | n/a | 0.7675 | 0.7659 | -0.0016 [-0.0229, +0.0198] |
| Logit + isotonic (benchmark) | Average precision | n/a | 0.5280 | 0.5327 | +0.0047 [-0.0325, +0.0454] |
| Logit, uncalibrated (descriptive) | Log loss | 0.4382 | 0.4387 | 0.4401 | +0.0013 [-0.0197, +0.0230] |
| Logit, uncalibrated (descriptive) | Brier | 0.1367 | 0.1368 | 0.1376 | +0.0007 [-0.0077, +0.0090] |
| Logit, uncalibrated (descriptive) | ROC AUC | 0.7643 | 0.7690 | 0.7665 | -0.0025 [-0.0234, +0.0183] |
| Logit, uncalibrated (descriptive) | Average precision | 0.5340 | 0.5354 | 0.5382 | +0.0028 [-0.0354, +0.0450] |

No holdout-minus-validation interval for the primary model's four metrics excludes zero.


#### Model performance versus sample composition

A change in a metric between samples can come from a change in the model's accuracy or from a change in what is being predicted (prevalence, mix of delinquency states, credit limits). Log loss and Brier score depend on prevalence even for a perfect-calibration model, so the skill scores below compare each model with the constant-prevalence forecast on the same sample:

| Model | Constant-prevalence log loss | Model log loss | Log loss skill | Brier skill |
| --- | --- | --- | --- | --- |
| Random forest (identity) | 0.5301 | 0.4338 | 18.2% | 21.0% |
| Logit + isotonic (benchmark) | 0.5301 | 0.4370 | 17.6% | 20.8% |
| Logit, uncalibrated (descriptive) | 0.5301 | 0.4401 | 17.0% | 20.5% |

Composition (sample mixture) is compared in section 5. Where composition is nearly identical across samples, differences in the metrics are attributable mainly to sampling variation and not to a shift in the population; this evaluation cannot speak to a shift across time.

## 7. Probability calibration

Definitions are those of Phase 5: O/E is observed defaults over expected defaults; the fixed-offset intercept re-estimates only the logit-scale intercept with slope 1; the joint intercept and slope come from the logistic recalibration \(\operatorname{logit}\Pr(y=1)=a+b\,\operatorname{logit}(p)\); ECE uses ten equal-frequency bins. Intervals are bootstrap percentile intervals on the holdout. The frozen calibration specification is **identity** for the random forest, and the benchmark uses the isotonic calibrator fit on development out-of-fold predictions; no calibrator was fit or modified on the holdout.

| Model | Mean predicted | Prevalence [95% CI] | O/E | Fixed-offset intercept | Joint intercept | Joint slope | ECE (10 quantile bins) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random forest (identity) | 0.2213 | 0.2225 [0.2122, 0.2332] | 1.005 [0.962, 1.048] | +0.009 [-0.062, +0.076] | +0.017 [-0.083, +0.115] | 1.007 [0.944, 1.076] | 0.0089 [0.0088, 0.0227] |
| Logit + isotonic (benchmark) | 0.2205 | 0.2225 [0.2122, 0.2332] | 1.009 [0.966, 1.052] | +0.014 [-0.056, +0.083] | +0.015 [-0.082, +0.120] | 1.000 [0.939, 1.066] | 0.0090 [0.0077, 0.0214] |
| Logit, uncalibrated (descriptive) | 0.2203 | 0.2225 [0.2122, 0.2332] | 1.010 [0.967, 1.053] | +0.016 [-0.053, +0.082] | +0.039 [-0.065, +0.152] | 1.020 [0.950, 1.093] | 0.0173 [0.0136, 0.0285] |

**ECE and its sampling floor.** ECE is positive even for perfectly calibrated predictions because bins contain a finite number of accounts. The simulated ECE of exactly calibrated predictions at the same predictions and sample size is shown for reference. ECE also depends on the binning scheme.

| Model | ECE | ECE if exactly calibrated (mean) | (95th percentile) | 5 bins | 20 bins | 10 equal-width bins |
| --- | --- | --- | --- | --- | --- | --- |
| Random forest (identity) | 0.0089 | 0.0116 | 0.0164 | 0.0045 | 0.0157 | 0.0069 |
| Logit + isotonic (benchmark) | 0.0090 | 0.0107 | 0.0159 | 0.0081 | 0.0124 | 0.0051 |
| Logit, uncalibrated (descriptive) | 0.0173 | 0.0119 | 0.0171 | 0.0173 | 0.0206 | 0.0111 |

![Reliability](figures/holdout_reliability.png)


**Reliability table, primary random forest (10 equal-frequency bins).**

| Bin | n | Mean predicted | Observed rate [Wilson 95%] | Observed - predicted |
| --- | --- | --- | --- | --- |
| 0 | 600 | 0.0453 | 0.0517 [0.0366, 0.0724] | +0.0063 |
| 1 | 600 | 0.0727 | 0.0550 [0.0394, 0.0762] | -0.0177 |
| 2 | 600 | 0.0969 | 0.0983 [0.0770, 0.1248] | +0.0014 |
| 3 | 600 | 0.1191 | 0.1217 [0.0979, 0.1503] | +0.0025 |
| 4 | 600 | 0.1413 | 0.1317 [0.1069, 0.1611] | -0.0096 |
| 5 | 600 | 0.1674 | 0.1717 [0.1436, 0.2039] | +0.0043 |
| 6 | 600 | 0.2021 | 0.2000 [0.1699, 0.2339] | -0.0021 |
| 7 | 600 | 0.2618 | 0.2733 [0.2392, 0.3104] | +0.0115 |
| 8 | 600 | 0.4123 | 0.4367 [0.3975, 0.4766] | +0.0243 |
| 9 | 600 | 0.6939 | 0.6850 [0.6468, 0.7209] | -0.0089 |

**Is identity still reasonable?** On these diagnostics identity calibration remains reasonable on the holdout: the observed-to-expected and slope intervals include 1 and the intercepts include 0.

For a descriptive retention check, the Phase 5 selection rule (lowest log loss among candidates within the frozen tolerance of 0.0005 nats, preferring the simplest) was applied to the holdout predictions of every Phase 5 candidate. It would choose `random_forest/identity`; the best candidate by log loss is `random_forest/mixed/beta`, and the identity log loss minus the best is 0.00007. This is diagnostic only. The frozen specification stands regardless.

| Candidate | Log loss | Brier | ECE | Within tolerance of identity |
| --- | --- | --- | --- | --- |
| `random_forest/identity` | 0.4338 | 0.1367 | 0.0089 | yes |
| `random_forest/mixed/logistic` | 0.4338 | 0.1367 | 0.0097 | yes |
| `random_forest/mixed/beta` | 0.4337 | 0.1366 | 0.0087 | yes |
| `random_forest/mixed/isotonic` | 0.4338 | 0.1365 | 0.0108 | yes |
| `random_forest/rfoof/logistic` | 0.4338 | 0.1367 | 0.0099 | yes |
| `random_forest/rfoof/beta` | 0.4338 | 0.1367 | 0.0099 | yes |
| `random_forest/rfoof/isotonic` | 0.4349 | 0.1369 | 0.0148 | no |

## 8. Confirmatory economic comparisons (the six frozen comparisons)

The family was fixed in `reports/final_evaluation_protocol.json` before the holdout was scored. It consists of exactly six comparisons: the realized cost of the primary random forest with its economic threshold \(t=C/(L+C)\) against (i) the same probabilities with the conventional 0.5 cutoff and (ii) the development-selected constant policy, at L:C of 2:1, 5:1 and 10:1. For each, the quantity is the mean over holdout accounts of the realized cost of the economic policy minus that of the comparator (negative favors the economic policy). Inference is a paired bootstrap resampling holdout accounts (20,000 replicates, seed 20261930), with percentile intervals at the Bonferroni-adjusted level 1 - 0.05/6 = 99.167% so that the family-wise level is 95%. The six are reported together, and none was added, dropped or reordered after the results were seen.

**All six confirmatory comparisons are supported.** In each, the Bonferroni-adjusted interval lies entirely below zero: the economic policy's realized cost per account is lower than the comparator's.

| Comparison | Changed decisions | Economic cost / account | Comparator cost / account | Difference (economic - comparator) | Adjusted 99.17% interval | Unadjusted 95% interval (reference) | Excludes zero | Direction | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2:1 vs conventional 0.5 cutoff | 453 | 0.3078 | 0.3338 | -0.0260 | [-0.0407, -0.0125] | [-0.0368, -0.0155] | yes | economic policy cheaper | **supported** |
| 5:1 vs conventional 0.5 cutoff | 2,045 | 0.5582 | 0.7793 | -0.2212 | [-0.2767, -0.1662] | [-0.2630, -0.1808] | yes | economic policy cheaper | **supported** |
| 10:1 vs conventional 0.5 cutoff | 3,992 | 0.6912 | 1.5218 | -0.8307 | [-0.9565, -0.7039] | [-0.9255, -0.7373] | yes | economic policy cheaper | **supported** |
| 2:1 vs development constant policy | 1,118 | 0.3078 | 0.4450 | -0.1372 | [-0.1618, -0.1133] | [-0.1548, -0.1195] | yes | economic policy cheaper | **supported** |
| 5:1 vs development constant policy | 3,290 | 0.5582 | 0.7775 | -0.2193 | [-0.2647, -0.1732] | [-0.2533, -0.1852] | yes | economic policy cheaper | **supported** |
| 10:1 vs development constant policy | 1,343 | 0.6912 | 0.7775 | -0.0863 | [-0.1263, -0.0445] | [-0.1158, -0.0558] | yes | economic policy cheaper | **supported** |

![Confirmatory intervals](figures/holdout_confirmatory_intervals.png)


**Numerical checks.**

| Comparison | Bootstrap SE | Fraction of replicates below zero | Interval from first 2,000 replicates | Largest half-sample endpoint gap | Same verdict at 2,000 replicates |
| --- | --- | --- | --- | --- | --- |
| conventional_0.5_cutoff@2:1 | 0.0054 | 1.0000 | [-0.0405, -0.0128] | 0.0005 | yes |
| conventional_0.5_cutoff@5:1 | 0.0208 | 1.0000 | [-0.2765, -0.1656] | 0.0009 | yes |
| conventional_0.5_cutoff@10:1 | 0.0477 | 1.0000 | [-0.9593, -0.7072] | 0.0014 | yes |
| development_constant_policy@2:1 | 0.0090 | 1.0000 | [-0.1618, -0.1147] | 0.0012 | yes |
| development_constant_policy@5:1 | 0.0172 | 1.0000 | [-0.2622, -0.1751] | 0.0007 | yes |
| development_constant_policy@10:1 | 0.0154 | 1.0000 | [-0.1253, -0.0452] | 0.0016 | yes |

**Interpretation and limits.** Each interval is conditional on the fixed predictions, calibrators, thresholds and comparator definitions: it reflects sampling variation in which holdout accounts are drawn, and it does not include the variability of model training, of the choice among candidate models and calibrators, or of the development-prevalence estimate that defines the constant policy. The bootstrap treats accounts as independent and exchangeable; it ignores any dependence between cardholders. Bonferroni is conservative for correlated comparisons. The costs are hypothetical scenario inputs (\(C=1\) per rejected good account and \(L\) per accepted defaulter), not profit, loss given default or exposure at default, so a cost difference is not a monetary saving. The conclusion is limited to the one 2005 portfolio sampled here and to the three stated ratios; it does not identify an optimal ratio.

## 9. Descriptive economic evaluation at all ten ratios

Costs are hypothetical: accepting a defaulter costs \(L\) and rejecting a good account costs \(C=1\). All ten frozen ratios are shown with no preferred ratio; the policy at each ratio uses the analytic threshold \(t=C/(L+C)\) (ties accepted), fixed before the holdout was scored, and no threshold was tuned on the holdout. Nothing here is a profit, loss-given-default or exposure-at-default estimate. Intervals are 95% paired bootstrap percentile intervals (1,000 replicates), conditional on the fixed predictions and unadjusted; apart from the six comparisons of section 8, none is a confirmatory test.

#### Primary random forest policy at all ten ratios

| L:C | Threshold | Accepted | Rejected | Acceptance rate | Default rate, accepted | Default rate, rejected | False accepts | False rejects | Realized cost per account [95% CI] | Expected cost per account | Expected - realized |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.6667 | 5,600 | 400 | 93.3% | 18.7% | 72.0% | 1,047 | 112 | 0.1059 [0.1001, 0.1119] | 0.1040 | -0.0019 |
| 1:1 | 0.5000 | 5,335 | 665 | 88.9% | 16.7% | 66.8% | 891 | 221 | 0.1853 [0.1755, 0.1957] | 0.1821 | -0.0032 |
| 1.5:1 | 0.4000 | 5,073 | 927 | 84.5% | 15.1% | 61.4% | 766 | 358 | 0.2512 [0.2392, 0.2646] | 0.2501 | -0.0011 |
| 2:1 | 0.3333 | 4,882 | 1,118 | 81.4% | 14.1% | 57.9% | 688 | 471 | 0.3078 [0.2917, 0.3237] | 0.3103 | +0.0025 |
| 3:1 | 0.2500 | 4,454 | 1,546 | 74.2% | 12.4% | 50.6% | 553 | 764 | 0.4038 [0.3825, 0.4253] | 0.4144 | +0.0106 |
| 5:1 | 0.1667 | 3,290 | 2,710 | 54.8% | 10.0% | 37.1% | 329 | 1,704 | 0.5582 [0.5283, 0.5878] | 0.5618 | +0.0036 |
| 7.5:1 | 0.1176 | 2,056 | 3,944 | 34.3% | 7.3% | 30.0% | 150 | 2,759 | 0.6473 [0.6176, 0.6793] | 0.6597 | +0.0124 |
| 10:1 | 0.0909 | 1,343 | 4,657 | 22.4% | 5.6% | 27.1% | 75 | 3,397 | 0.6912 [0.6628, 0.7215] | 0.7078 | +0.0167 |
| 15:1 | 0.0625 | 642 | 5,358 | 10.7% | 5.5% | 24.3% | 35 | 4,058 | 0.7638 [0.7363, 0.7955] | 0.7511 | -0.0127 |
| 20:1 | 0.0476 | 300 | 5,700 | 5.0% | 3.7% | 23.2% | 11 | 4,376 | 0.7660 [0.7430, 0.7918] | 0.7667 | +0.0007 |

![Cost comparison](figures/holdout_cost_comparison.png)


#### Policy comparisons (descriptive)


**Realized cost per account of every policy.**

| L:C | RF economic | Logit (isotonic), economic | Logit (uncalibrated), economic | RF, 0.5 cutoff | Development constant | Accept all | Reject all | Constant action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1059 | 0.1030 | 0.1032 | 0.1111 | 0.1113 | 0.1113 | 0.7775 | accept_all |
| 1:1 | 0.1853 | 0.1810 | 0.1823 | 0.1853 | 0.2225 | 0.2225 | 0.7775 | accept_all |
| 1.5:1 | 0.2512 | 0.2490 | 0.2499 | 0.2596 | 0.3337 | 0.3337 | 0.7775 | accept_all |
| 2:1 | 0.3078 | 0.3095 | 0.3123 | 0.3338 | 0.4450 | 0.4450 | 0.7775 | accept_all |
| 3:1 | 0.4038 | 0.4170 | 0.4157 | 0.4823 | 0.6675 | 0.6675 | 0.7775 | accept_all |
| 5:1 | 0.5582 | 0.5830 | 0.5828 | 0.7793 | 0.7775 | 1.1125 | 0.7775 | reject_all |
| 7.5:1 | 0.6473 | 0.6717 | 0.6904 | 1.1506 | 0.7775 | 1.6687 | 0.7775 | reject_all |
| 10:1 | 0.6912 | 0.7422 | 0.7432 | 1.5218 | 0.7775 | 2.2250 | 0.7775 | reject_all |
| 15:1 | 0.7638 | 0.7840 | 0.7847 | 2.2643 | 0.7775 | 3.3375 | 0.7775 | reject_all |
| 20:1 | 0.7660 | 0.7773 | 0.7877 | 3.0068 | 0.7775 | 4.4500 | 0.7775 | reject_all |

**Against the development-selected constant policy** (benchmark cost minus economic cost; positive favors the economic rule).

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1113 | 0.1059 | +0.0053 [+0.0013, +0.0097] | 0.0479 [0.0122, 0.0869] | +0.0066 [+0.0059, +0.0073] |
| 1:1 | 0.2225 | 0.1853 | +0.0372 [+0.0297, +0.0460] | 0.1670 [0.1355, 0.2044] | +0.0392 [+0.0361, +0.0424] |
| 1.5:1 | 0.3337 | 0.2512 | +0.0826 [+0.0705, +0.0958] | 0.2474 [0.2153, 0.2833] | +0.0819 [+0.0760, +0.0874] |
| 2:1 | 0.4450 | 0.3078 | +0.1372 [+0.1210, +0.1555] | 0.3082 [0.2782, 0.3417] | +0.1323 [+0.1236, +0.1402] |
| 3:1 | 0.6675 | 0.4038 | +0.2637 [+0.2350, +0.2918] | 0.3950 [0.3635, 0.4252] | +0.2494 [+0.2351, +0.2623] |
| 5:1 | 0.7775 | 0.5582 | +0.2193 [+0.1852, +0.2523] | 0.2821 [0.2401, 0.3229] | +0.2169 [+0.2110, +0.2238] |
| 7.5:1 | 0.7775 | 0.6473 | +0.1302 [+0.0962, +0.1606] | 0.1674 [0.1242, 0.2061] | +0.1190 [+0.1143, +0.1244] |
| 10:1 | 0.7775 | 0.6912 | +0.0863 [+0.0542, +0.1147] | 0.1110 [0.0701, 0.1469] | +0.0709 [+0.0670, +0.0751] |
| 15:1 | 0.7775 | 0.7638 | +0.0137 [-0.0168, +0.0403] | 0.0176 [-0.0217, 0.0520] | +0.0276 [+0.0251, +0.0303] |
| 20:1 | 0.7775 | 0.7660 | +0.0115 [-0.0117, +0.0338] | 0.0148 [-0.0151, 0.0433] | +0.0121 [+0.0105, +0.0138] |

**Against the conventional 0.5 cutoff on the same probabilities** (benchmark cost minus economic cost; positive favors the economic rule).

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1111 | 0.1059 | +0.0052 [+0.0010, +0.0090] | 0.0465 [0.0088, 0.0795] | +0.0049 [+0.0042, +0.0057] |
| 1:1 | 0.1853 | 0.1853 | +0.0000 [+0.0000, +0.0000] | 0.0000 [0.0000, 0.0000] | +0.0000 [+0.0000, +0.0000] |
| 1.5:1 | 0.2596 | 0.2512 | +0.0084 [+0.0015, +0.0156] | 0.0324 [0.0059, 0.0583] | +0.0052 [+0.0044, +0.0059] |
| 2:1 | 0.3338 | 0.3078 | +0.0260 [+0.0153, +0.0370] | 0.0779 [0.0471, 0.1071] | +0.0180 [+0.0162, +0.0198] |
| 3:1 | 0.4823 | 0.4038 | +0.0785 [+0.0582, +0.0985] | 0.1628 [0.1244, 0.1989] | +0.0602 [+0.0556, +0.0648] |
| 5:1 | 0.7793 | 0.5582 | +0.2212 [+0.1777, +0.2617] | 0.2838 [0.2381, 0.3252] | +0.2054 [+0.1948, +0.2161] |
| 7.5:1 | 1.1506 | 0.6473 | +0.5032 [+0.4331, +0.5752] | 0.4374 [0.3967, 0.4748] | +0.4731 [+0.4552, +0.4908] |
| 10:1 | 1.5218 | 0.6912 | +0.8307 [+0.7365, +0.9287] | 0.5458 [0.5103, 0.5784] | +0.7907 [+0.7658, +0.8158] |
| 15:1 | 2.2643 | 0.7638 | +1.5005 [+1.3591, +1.6438] | 0.6627 [0.6367, 0.6869] | +1.4788 [+1.4396, +1.5185] |
| 20:1 | 3.0068 | 0.7660 | +2.2408 [+2.0558, +2.4283] | 0.7452 [0.7249, 0.7637] | +2.1946 [+2.1416, +2.2473] |

**Against accept-all** (benchmark cost minus economic cost; positive favors the economic rule).

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1113 | 0.1059 | +0.0053 [+0.0013, +0.0097] | 0.0479 [0.0122, 0.0869] | +0.0066 [+0.0059, +0.0073] |
| 1:1 | 0.2225 | 0.1853 | +0.0372 [+0.0297, +0.0460] | 0.1670 [0.1355, 0.2044] | +0.0392 [+0.0361, +0.0424] |
| 1.5:1 | 0.3337 | 0.2512 | +0.0826 [+0.0705, +0.0958] | 0.2474 [0.2153, 0.2833] | +0.0819 [+0.0760, +0.0874] |
| 2:1 | 0.4450 | 0.3078 | +0.1372 [+0.1210, +0.1555] | 0.3082 [0.2782, 0.3417] | +0.1323 [+0.1236, +0.1402] |
| 3:1 | 0.6675 | 0.4038 | +0.2637 [+0.2350, +0.2918] | 0.3950 [0.3635, 0.4252] | +0.2494 [+0.2351, +0.2623] |
| 5:1 | 1.1125 | 0.5582 | +0.5543 [+0.5003, +0.6067] | 0.4983 [0.4680, 0.5285] | +0.5447 [+0.5181, +0.5679] |
| 7.5:1 | 1.6687 | 0.6473 | +1.0214 [+0.9369, +1.1036] | 0.6121 [0.5860, 0.6368] | +1.0000 [+0.9600, +1.0359] |
| 10:1 | 2.2250 | 0.6912 | +1.5338 [+1.4202, +1.6459] | 0.6894 [0.6682, 0.7098] | +1.5051 [+1.4520, +1.5529] |
| 15:1 | 3.3375 | 0.7638 | +2.5737 [+2.4131, +2.7423] | 0.7711 [0.7554, 0.7864] | +2.5683 [+2.4916, +2.6404] |
| 20:1 | 4.4500 | 0.7660 | +3.6840 [+3.4673, +3.8979] | 0.8279 [0.8158, 0.8385] | +3.6592 [+3.5589, +3.7550] |

**Against reject-all** (benchmark cost minus economic cost; positive favors the economic rule).

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.7775 | 0.1059 | +0.6716 [+0.6554, +0.6865] | 0.8638 [0.8546, 0.8722] | +0.6747 [+0.6682, +0.6814] |
| 1:1 | 0.7775 | 0.1853 | +0.5922 [+0.5728, +0.6102] | 0.7616 [0.7455, 0.7762] | +0.5966 [+0.5895, +0.6040] |
| 1.5:1 | 0.7775 | 0.2512 | +0.5263 [+0.5047, +0.5459] | 0.6770 [0.6560, 0.6955] | +0.5286 [+0.5213, +0.5360] |
| 2:1 | 0.7775 | 0.3078 | +0.4697 [+0.4453, +0.4927] | 0.6041 [0.5791, 0.6281] | +0.4684 [+0.4609, +0.4759] |
| 3:1 | 0.7775 | 0.4038 | +0.3737 [+0.3437, +0.4000] | 0.4806 [0.4467, 0.5105] | +0.3643 [+0.3572, +0.3719] |
| 5:1 | 0.7775 | 0.5582 | +0.2193 [+0.1852, +0.2523] | 0.2821 [0.2401, 0.3229] | +0.2169 [+0.2110, +0.2238] |
| 7.5:1 | 0.7775 | 0.6473 | +0.1302 [+0.0962, +0.1606] | 0.1674 [0.1242, 0.2061] | +0.1190 [+0.1143, +0.1244] |
| 10:1 | 0.7775 | 0.6912 | +0.0863 [+0.0542, +0.1147] | 0.1110 [0.0701, 0.1469] | +0.0709 [+0.0670, +0.0751] |
| 15:1 | 0.7775 | 0.7638 | +0.0137 [-0.0168, +0.0403] | 0.0176 [-0.0217, 0.0520] | +0.0276 [+0.0251, +0.0303] |
| 20:1 | 0.7775 | 0.7660 | +0.0115 [-0.0117, +0.0338] | 0.0148 [-0.0151, 0.0433] | +0.0121 [+0.0105, +0.0138] |

**Against the isotonic logit benchmark with its own economic rule** (benchmark cost minus economic cost; positive favors the economic rule).

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1030 | 0.1059 | -0.0029 [-0.0063, +0.0003] | -0.0283 [-0.0626, 0.0032] | +0.0026 [+0.0021, +0.0031] |
| 1:1 | 0.1810 | 0.1853 | -0.0043 [-0.0085, -0.0005] | -0.0239 [-0.0478, -0.0027] | +0.0028 [+0.0022, +0.0034] |
| 1.5:1 | 0.2490 | 0.2512 | -0.0022 [-0.0073, +0.0032] | -0.0087 [-0.0305, 0.0126] | +0.0039 [+0.0031, +0.0048] |
| 2:1 | 0.3095 | 0.3078 | +0.0017 [-0.0053, +0.0090] | 0.0054 [-0.0174, 0.0286] | +0.0059 [+0.0048, +0.0070] |
| 3:1 | 0.4170 | 0.4038 | +0.0132 [+0.0017, +0.0255] | 0.0316 [0.0039, 0.0605] | +0.0149 [+0.0131, +0.0168] |
| 5:1 | 0.5830 | 0.5582 | +0.0248 [+0.0030, +0.0480] | 0.0426 [0.0052, 0.0814] | +0.0399 [+0.0367, +0.0430] |
| 7.5:1 | 0.6717 | 0.6473 | +0.0244 [-0.0039, +0.0524] | 0.0363 [-0.0058, 0.0768] | +0.0458 [+0.0416, +0.0498] |
| 10:1 | 0.7422 | 0.6912 | +0.0510 [+0.0180, +0.0840] | 0.0687 [0.0249, 0.1099] | +0.0568 [+0.0515, +0.0619] |
| 15:1 | 0.7840 | 0.7638 | +0.0202 [-0.0127, +0.0473] | 0.0257 [-0.0162, 0.0594] | +0.0312 [+0.0277, +0.0346] |
| 20:1 | 0.7773 | 0.7660 | +0.0113 [-0.0120, +0.0337] | 0.0146 [-0.0154, 0.0433] | +0.0123 [+0.0106, +0.0141] |

The expected-cost column evaluates each rule under the random forest's own probabilities and cannot show the Bayes rule losing; the realized column is the empirical comparison.


#### H4: disagreement between the economic and conventional rules

For \(L>C\) every changed account is accepted by the conventional rule and rejected by the economic rule, and the realized saving on those accounts is positive when their observed default rate exceeds the break-even rate \(t\); for \(L<C\) the direction reverses (changed accounts are rejected by the conventional rule and accepted by the economic rule), and the move saves cost when their default rate is below \(t\).

| L:C | Threshold | Changed accounts | Share | Direction | Default rate, changed accounts | Break-even rate | Realized cost difference [95% CI] (economic - conventional) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.6667 | 265 | 4.42% | 0 accept→reject, 265 reject→accept | 58.9% | 66.7% | -0.0052 [-0.0090, -0.0010] |
| 1:1 | 0.5000 | 0 | 0.00% | 0 accept→reject, 0 reject→accept | n/a | 50.0% | +0.0000 [+0.0000, +0.0000] |
| 1.5:1 | 0.4000 | 262 | 4.37% | 262 accept→reject, 0 reject→accept | 47.7% | 40.0% | -0.0084 [-0.0156, -0.0015] |
| 2:1 | 0.3333 | 453 | 7.55% | 453 accept→reject, 0 reject→accept | 44.8% | 33.3% | -0.0260 [-0.0370, -0.0153] |
| 3:1 | 0.2500 | 881 | 14.68% | 881 accept→reject, 0 reject→accept | 38.4% | 25.0% | -0.0785 [-0.0985, -0.0582] |
| 5:1 | 0.1667 | 2,045 | 34.08% | 2,045 accept→reject, 0 reject→accept | 27.5% | 16.7% | -0.2212 [-0.2617, -0.1777] |
| 7.5:1 | 0.1176 | 3,279 | 54.65% | 3,279 accept→reject, 0 reject→accept | 22.6% | 11.8% | -0.5032 [-0.5752, -0.4331] |
| 10:1 | 0.0909 | 3,992 | 66.53% | 3,992 accept→reject, 0 reject→accept | 20.4% | 9.1% | -0.8307 [-0.9287, -0.7365] |
| 15:1 | 0.0625 | 4,693 | 78.22% | 4,693 accept→reject, 0 reject→accept | 18.2% | 6.2% | -1.5005 [-1.6438, -1.3591] |
| 20:1 | 0.0476 | 5,035 | 83.92% | 5,035 accept→reject, 0 reject→accept | 17.5% | 4.8% | -2.2408 [-2.4283, -2.0558] |

#### Value of predictive information

Model-implied values are conditional on the model's own probabilities. Realized values compare observed costs and can be negative.

| L:C | RF model-implied R0 | RF model-implied R1 | RF model-implied value of information [95% CI] | Share of perfect-information value | Constant action | Constant policy realized cost | RF realized value vs constant [95% CI] | RF - logit realized value per 1,000 accounts [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1106 | 0.1040 | 0.0066 [0.0059, 0.0073] | 6.0% | accept_all | 0.1113 | +0.0053 [+0.0013, +0.0097] | -2.9167 [-6.3333, +0.3333] |
| 1:1 | 0.2213 | 0.1821 | 0.0392 [0.0361, 0.0424] | 17.7% | accept_all | 0.2225 | +0.0372 [+0.0297, +0.0460] | -4.3333 [-8.5000, -0.4958] |
| 1.5:1 | 0.3319 | 0.2501 | 0.0819 [0.0760, 0.0874] | 24.7% | accept_all | 0.3337 | +0.0826 [+0.0705, +0.0958] | -2.1667 [-7.3375, +3.1688] |
| 2:1 | 0.4426 | 0.3103 | 0.1323 [0.1236, 0.1402] | 29.9% | accept_all | 0.4450 | +0.1372 [+0.1210, +0.1555] | +1.6667 [-5.3333, +9.0000] |
| 3:1 | 0.6639 | 0.4144 | 0.2494 [0.2351, 0.2623] | 37.6% | accept_all | 0.6675 | +0.2637 [+0.2350, +0.2918] | +13.1667 [+1.6583, +25.5042] |
| 5:1 | 0.7787 | 0.5618 | 0.2169 [0.2110, 0.2238] | 27.9% | reject_all | 0.7775 | +0.2193 [+0.1852, +0.2523] | +24.8333 [+2.9917, +48.0000] |
| 7.5:1 | 0.7787 | 0.6597 | 0.1190 [0.1143, 0.1244] | 15.3% | reject_all | 0.7775 | +0.1302 [+0.0962, +0.1606] | +24.4167 [-3.9271, +52.4167] |
| 10:1 | 0.7787 | 0.7078 | 0.0709 [0.0670, 0.0751] | 9.1% | reject_all | 0.7775 | +0.0863 [+0.0542, +0.1147] | +51.0000 [+17.9958, +84.0000] |
| 15:1 | 0.7787 | 0.7511 | 0.0276 [0.0251, 0.0303] | 3.5% | reject_all | 0.7775 | +0.0137 [-0.0168, +0.0403] | +20.1667 [-12.6750, +47.3333] |
| 20:1 | 0.7787 | 0.7667 | 0.0121 [0.0105, 0.0138] | 1.5% | reject_all | 0.7775 | +0.0115 [-0.0117, +0.0338] | +11.3333 [-12.0000, +33.6750] |

#### Capacity (maximum capacity, binding cases only)

The shadow price of the continuous relaxation is the upper dual endpoint, the saving from the marginal accepted account; it is zero when the limit does not bind. The discrete value of one more unit of capacity depends on the next eligible account and is reported separately. The hindsight and capacity results are descriptive.

| L:C | Capacity | Limit | Economic set | Marginal probability | Shadow price (upper dual endpoint) | Value of one more unit of capacity | Realized - unconstrained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 25% | 1,500 | 5,600 | 0.0971 | 0.8543 | 0.8543 | +0.4451 |
| 0.5:1 | 50% | 3,000 | 5,600 | 0.1525 | 0.7713 | 0.7712 | +0.2403 |
| 0.5:1 | 75% | 4,500 | 5,600 | 0.2561 | 0.6158 | 0.6157 | +0.0623 |
| 1:1 | 25% | 1,500 | 5,335 | 0.0971 | 0.8058 | 0.8057 | +0.3735 |
| 1:1 | 50% | 3,000 | 5,335 | 0.1525 | 0.6951 | 0.6949 | +0.1838 |
| 1:1 | 75% | 4,500 | 5,335 | 0.2561 | 0.4877 | 0.4876 | +0.0298 |
| 1.5:1 | 25% | 1,500 | 5,073 | 0.0971 | 0.7572 | 0.7572 | +0.3155 |
| 1.5:1 | 50% | 3,000 | 5,073 | 0.1525 | 0.6189 | 0.6187 | +0.1409 |
| 1.5:1 | 75% | 4,500 | 5,073 | 0.2561 | 0.3597 | 0.3596 | +0.0109 |
| 2:1 | 25% | 1,500 | 4,882 | 0.0971 | 0.7087 | 0.7086 | +0.2667 |
| 2:1 | 50% | 3,000 | 4,882 | 0.1525 | 0.5426 | 0.5424 | +0.1072 |
| 2:1 | 75% | 4,500 | 4,882 | 0.2561 | 0.2316 | 0.2315 | +0.0012 |
| 3:1 | 25% | 1,500 | 4,454 | 0.0971 | 0.6116 | 0.6115 | +0.1863 |
| 3:1 | 50% | 3,000 | 4,454 | 0.1525 | 0.3902 | 0.3899 | +0.0570 |
| 5:1 | 25% | 1,500 | 3,290 | 0.0971 | 0.4174 | 0.4172 | +0.0633 |
| 5:1 | 50% | 3,000 | 3,290 | 0.1525 | 0.0853 | 0.0848 | -0.0057 |
| 7.5:1 | 25% | 1,500 | 2,056 | 0.0971 | 0.1746 | 0.1744 | +0.0133 |

#### Calibration sensitivity: decisions changed by alternative calibrations and log-odds shifts (descriptive)

The accounts closest to the threshold are most susceptible to small probability perturbations; the cost of a flipped decision is \((L+C)|p-t|\), so accounts farther away flip less often but cost more when they do.

| L:C | Acceptance rate | Within 0.1 log-odds of t | Within 0.25 log-odds of t | Mixed logistic | Mixed beta | RF-OOF logistic | RF-OOF beta | Shift -0.25 | Shift -0.10 | Shift +0.10 | Shift +0.25 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 93.3% | 119 | 291 | 27 | 23 | 31 | 31 | 165 | 64 | 55 | 126 |
| 1:1 | 88.9% | 95 | 241 | 15 | 23 | 18 | 18 | 85 | 41 | 54 | 156 |
| 1.5:1 | 84.5% | 138 | 345 | 13 | 22 | 16 | 16 | 178 | 66 | 72 | 167 |
| 2:1 | 81.4% | 174 | 422 | 11 | 32 | 13 | 13 | 169 | 71 | 103 | 253 |
| 3:1 | 74.2% | 294 | 772 | 0 | 36 | 0 | 1 | 288 | 116 | 178 | 484 |
| 5:1 | 54.8% | 556 | 1,415 | 29 | 10 | 41 | 41 | 647 | 281 | 275 | 768 |
| 7.5:1 | 34.3% | 565 | 1,406 | 67 | 91 | 95 | 94 | 775 | 297 | 268 | 631 |
| 10:1 | 22.4% | 405 | 1,047 | 64 | 99 | 82 | 82 | 594 | 214 | 191 | 453 |
| 15:1 | 10.7% | 277 | 733 | 59 | 104 | 75 | 74 | 423 | 137 | 140 | 310 |
| 20:1 | 5.0% | 185 | 447 | 38 | 94 | 51 | 51 | 288 | 99 | 86 | 159 |

#### Calibration of the accepted set

| L:C | Accepted | Mean predicted (accepted) | Observed default rate (accepted) | Expected defaults | Observed defaults | z |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 5,600 | 0.1848 | 0.1870 | 1034.7 | 1,047 | +0.45 |
| 1:1 | 5,335 | 0.1645 | 0.1670 | 877.6 | 891 | +0.51 |
| 1.5:1 | 5,073 | 0.1499 | 0.1510 | 760.5 | 766 | +0.22 |
| 2:1 | 4,882 | 0.1415 | 0.1409 | 690.6 | 688 | -0.11 |
| 3:1 | 4,454 | 0.1273 | 0.1242 | 567.1 | 553 | -0.64 |
| 5:1 | 3,290 | 0.1007 | 0.1000 | 331.4 | 329 | -0.14 |
| 7.5:1 | 2,056 | 0.0768 | 0.0730 | 157.9 | 150 | -0.66 |
| 10:1 | 1,343 | 0.0621 | 0.0558 | 83.4 | 75 | -0.96 |
| 15:1 | 642 | 0.0464 | 0.0545 | 29.8 | 35 | +0.98 |
| 20:1 | 300 | 0.0361 | 0.0367 | 10.8 | 11 | +0.05 |

#### In-sample hindsight (exploratory, optimistic)

The hindsight minimum uses holdout outcomes to choose a threshold on a predetermined grid. It is optimistic by construction and is reported only to size the in-sample gap; it is not used to set or recommend a threshold.

| L:C | Analytic threshold | Analytic realized cost | Hindsight cost (in-sample minimum over grid) | Gap |
| --- | --- | --- | --- | --- |
| 0.5:1 | 0.6667 | 0.1059 | 0.1047 | +0.0012 |
| 1:1 | 0.5000 | 0.1853 | 0.1843 | +0.0010 |
| 1.5:1 | 0.4000 | 0.2512 | 0.2502 | +0.0009 |
| 2:1 | 0.3333 | 0.3078 | 0.3057 | +0.0022 |
| 3:1 | 0.2500 | 0.4038 | 0.4008 | +0.0030 |
| 5:1 | 0.1667 | 0.5582 | 0.5473 | +0.0108 |
| 7.5:1 | 0.1176 | 0.6473 | 0.6412 | +0.0061 |
| 10:1 | 0.0909 | 0.6912 | 0.6898 | +0.0013 |
| 15:1 | 0.0625 | 0.7638 | 0.7460 | +0.0178 |
| 20:1 | 0.0476 | 0.7660 | 0.7625 | +0.0035 |

## 10. Fairness audit

The audit is the frozen Phase 6 audit, unchanged: the same attributes (SEX, AGE, EDUCATION, MARRIAGE; none is a model or policy input), the same group definitions, the same reliability rules (groups under 50 accounts suppressed, under 200 flagged), the same denominators and the same uncertainty procedures. The reference group for differences is the largest documented group by **validation** count, a frozen rule that was not recomputed from holdout counts. No demographic group was redefined and no group-specific threshold was used. The complete group-level tables are in `reports/holdout_fairness_assessment.md`. The audit is descriptive.

![Holdout fairness](figures/holdout_fairness.png)

#### Ranges over reliable documented groups: holdout compared with validation

| Attribute | L:C | Holdout acceptance rate, min to max | Validation acceptance rate, min to max |
| --- | --- | --- | --- |
| SEX | 1:1 | 87.3% to 90.0% (range 2.6 pp) | 87.3% to 89.9% (range 2.6 pp) |
| SEX | 2:1 | 78.4% to 83.3% (range 4.9 pp) | 77.4% to 83.1% (range 5.7 pp) |
| SEX | 5:1 | 51.1% to 57.3% (range 6.3 pp) | 50.0% to 57.2% (range 7.2 pp) |
| SEX | 10:1 | 20.2% to 23.8% (range 3.6 pp) | 20.5% to 24.1% (range 3.6 pp) |
| AGE | 1:1 | 86.0% to 90.7% (range 4.7 pp) | 86.5% to 91.1% (range 4.6 pp) |
| AGE | 2:1 | 78.2% to 84.2% (range 5.9 pp) | 77.3% to 83.7% (range 6.4 pp) |
| AGE | 5:1 | 49.9% to 58.5% (range 8.6 pp) | 49.7% to 58.1% (range 8.4 pp) |
| AGE | 10:1 | 16.8% to 27.1% (range 10.4 pp) | 17.9% to 26.7% (range 8.8 pp) |
| EDUCATION | 1:1 | 85.2% to 92.2% (range 7.0 pp) | 84.7% to 92.3% (range 7.7 pp) |
| EDUCATION | 2:1 | 75.4% to 85.8% (range 10.4 pp) | 74.6% to 85.5% (range 11.0 pp) |
| EDUCATION | 5:1 | 47.7% to 59.6% (range 11.9 pp) | 47.2% to 58.6% (range 11.4 pp) |
| EDUCATION | 10:1 | 17.2% to 27.4% (range 10.2 pp) | 16.8% to 27.9% (range 11.1 pp) |
| MARRIAGE | 1:1 | 84.6% to 89.3% (range 4.6 pp) | 88.7% to 90.0% (range 1.3 pp) |
| MARRIAGE | 2:1 | 73.8% to 81.6% (range 7.7 pp) | 80.7% to 87.5% (range 6.8 pp) |
| MARRIAGE | 5:1 | 38.5% to 55.1% (range 16.6 pp) | 45.0% to 55.6% (range 10.6 pp) |
| MARRIAGE | 10:1 | 7.7% to 23.8% (range 16.1 pp) | 12.5% to 23.5% (range 11.0 pp) |

#### Holdout summary and calibration across groups

| Attribute | L:C | Acceptance rate, min to max (min / max) | FAR, min to max | FRR, min to max | Default rate among accepted, min to max |
| --- | --- | --- | --- | --- | --- |
| SEX | 1:1 | 87.3% to 90.0% (ratio 0.971) | 64.9% to 68.1% | 4.3% to 5.4% | 15.7% to 18.2% |
| SEX | 2:1 | 78.4% to 83.3% (ratio 0.942) | 48.3% to 54.1% | 9.0% to 11.8% | 13.5% to 15.1% |
| SEX | 5:1 | 51.1% to 57.3% (ratio 0.891) | 21.6% to 27.0% | 34.7% to 39.4% | 9.8% to 10.4% |
| SEX | 10:1 | 20.2% to 23.8% (ratio 0.850) | 5.0% to 6.1% | 71.6% to 74.8% | 5.3% to 6.0% |
| AGE | 1:1 | 86.0% to 90.7% (ratio 0.948) | 61.4% to 70.9% | 3.8% to 6.3% | 15.9% to 17.9% |
| AGE | 2:1 | 78.2% to 84.2% (ratio 0.929) | 46.5% to 56.3% | 8.3% to 12.4% | 13.1% to 15.0% |
| AGE | 5:1 | 49.9% to 58.5% (ratio 0.852) | 17.3% to 27.6% | 33.0% to 40.0% | 8.2% to 11.1% |
| AGE | 10:1 | 16.8% to 27.1% (ratio 0.618) | 3.9% to 7.9% | 67.7% to 79.5% | 4.6% to 6.7% |
| EDUCATION | 1:1 | 85.2% to 92.2% (ratio 0.924) | 60.3% to 70.4% | 2.6% to 7.2% | 14.7% to 18.7% |
| EDUCATION | 2:1 | 75.4% to 85.8% (ratio 0.879) | 45.9% to 55.7% | 7.0% to 15.5% | 12.5% to 15.6% |
| EDUCATION | 5:1 | 47.7% to 59.6% (ratio 0.800) | 21.5% to 25.4% | 32.3% to 44.3% | 8.2% to 11.4% |
| EDUCATION | 10:1 | 17.2% to 27.4% (ratio 0.629) | 5.4% to 5.7% | 67.4% to 79.2% | 3.8% to 7.3% |
| MARRIAGE | 1:1 | 84.6% to 89.3% (ratio 0.948) | 65.3% to 68.1% | 4.3% to 12.5% | 15.7% to 23.6% |
| MARRIAGE | 2:1 | 73.8% to 81.6% (ratio 0.905) | 51.1% to 51.9% | 9.8% to 20.8% | 13.4% to 20.8% |
| MARRIAGE | 5:1 | 38.5% to 55.1% (ratio 0.698) | 24.6% to 24.9% | 35.8% to 54.2% | 9.6% to 10.4% |
| MARRIAGE | 10:1 | 7.7% to 23.8% (ratio 0.324) | 4.4% to 7.1% | 71.2% to 89.6% | 4.4% to 6.9% |

- Of 14 groups with a computable calibration discrepancy, 2 have a 95% interval that excludes zero: EDUCATION 2 university (n = 2,767, discrepancy -0.0154; the model understates risk); EDUCATION 5 (undocumented code, meaning unknown) † (n = 50, discrepancy +0.0921; the model overstates risk). These intervals are unadjusted, and at the 95% level about 0.7 of 14 would exclude zero by chance if every group were calibrated, but groups within one attribute partition the same sample and are not independent (for example, a positive discrepancy in one MARRIAGE group tends to accompany a negative one in another). † marks a flagged small group, whose interval is wide and whose estimate is unstable. A group-level probability error matters for decisions to the extent that it moves accounts across the threshold; accounts near the threshold are the most susceptible, and a flipped decision costs more the farther the account is from it. Overstated risk raises the rejection rate relative to what correct probabilities would give, other things equal. The acceptance rates in the tables below are what the rule actually produced.

**Consistency with validation.** Of 108 group-versus-reference rate differences that could be compared, 92 have the same sign in both samples. Intervals exclude zero in both samples for 42 and in only one sample for 29. descriptive; groups within an attribute partition the same sample and are not independent, and no difference between samples is tested.


**Interpretation.** Demographic parity (equal acceptance rates), equalized odds (equal false acceptance and false rejection rates) and group calibration are different criteria. When prevalence differs between groups they cannot in general all hold at once unless prediction is perfect, and choosing among them is a normative decision that this study does not make. Excluding the attributes from the model does not prevent proxy discrimination: other features can carry group information, and the association diagnostics in the full report describe, but do not settle, that question. Differences in prevalence between groups produce differences in acceptance and error rates even when the score is equally accurate within groups. Group sample sizes limit precision, many group-level intervals are wide, intervals are unadjusted, and groups within an attribute are not independent. This audit does not infer intent or causation, does not assess legality or regulatory compliance, and does not establish that the decision rule is or is not fair.

## 11. Hypothesis status

| Hypothesis | Final status | Basis |
| --- | --- | --- |
| H1 | supported (development); holdout consistent | decided on development cross-validation (Phase 4): nested nonlinear minus expanded logit log loss -0.0096 [-0.0119, -0.0072]; the holdout repeated the comparison of the frozen random forest with the frozen expanded logit (descriptive, 1,000 bootstrap replicates): log loss difference -0.0063 [-0.0106, -0.0017], AUC difference +0.0119 [+0.0040, +0.0197]. The direction is the same as in development and does not reverse H1. |
| H2 | supported (development) | decided on development cross-validation (Phase 4): log loss difference -0.0772 [-0.0829, -0.0713]. The limit-only model was not a frozen holdout model, so H2 is not re-evaluated on the holdout. |
| H3 | not applicable; not demonstrated | the frozen calibration specification selected `random_forest/identity`, so there was no calibrated alternative to compare with the raw probabilities. The holdout reports a descriptive retention check: the Phase 5 selection rule applied to the holdout would choose `random_forest/identity`; no calibrator was refit and the specification was not changed. |
| H4 | satisfied (disagreement) at 9 of 10 ratios | the economic and conventional accept sets differ at every ratio except 1:1 (up to 5,035 of 6,000 accounts at 20:1). The holdout confirmatory family asks the further, directional question of realized cost: 6 of 6 comparisons supported, 0 contradicted, 0 inconclusive. |

H1 and H2 were prospective questions decided on development cross-validation. H3 was decided on the validation design and is not applicable because the frozen specification selected identity calibration. H4 concerns disagreement and holds wherever \(L\ne C\) by construction; its only empirical question is the sign and size of the cost difference, which is what the confirmatory family tests.

## 12. Unexpected or unfavorable findings

The checks below were defined before the results were seen and are applied identically whatever the outcome. They flag departures; they do not trigger any modification of the model.

Checks: each of the six confirmatory verdicts and its agreement with the original 2,000-replicate specification; holdout versus validation for every predictive metric of every model (interval excludes zero); the random forest advantage over the isotonic benchmark on log loss; observed-to-expected, joint slope and ECE against the exactly-calibrated floor; the descriptive identity-retention rule; realized cost of the economic rule against every benchmark policy at all ten ratios; accepted-set calibration (|z| > 2); group calibration discrepancy intervals that exclude zero, and direction changes between validation and holdout.

**Flagged.**

- The random forest's log loss advantage over the isotonic logit benchmark does not have an interval below zero on the holdout ([-0.0071, +0.0013]).
- Logit, uncalibrated (descriptive): ECE 0.0173 exceeds the 95th percentile (0.0171) of ECE for exactly calibrated predictions.
- At 1:1 the economic rule had a higher realized cost than `logit_economic` (reduction -0.0043 [-0.0085, -0.0005]).
- Fairness: EDUCATION group `2 university` (n = 2,767) has a calibration discrepancy interval that excludes zero (-0.0154; unadjusted).
- Fairness: EDUCATION group `5 (undocumented code, meaning unknown)` (n = 50) has a calibration discrepancy interval that excludes zero (+0.0921; unadjusted).
- Of 108 group-versus-reference rate differences, 16 change direction between validation and the holdout.

A flag is not by itself a defect: with this many unadjusted intervals, some will exclude zero by chance, and a flag on a descriptive quantity cannot overturn a confirmatory verdict.

## 13. Limitations

- **One portfolio, one period.** The 6,000 holdout accounts are a random partition of the same 2005 Taiwanese snapshot used for development and validation. Same-period evaluation does not establish performance on future data, another issuer or another population, and says nothing about temporal drift.
- **Hypothetical costs.** \(L\) and \(C\) are scenario inputs. Costs are not profit, loss given default, exposure at default, funding cost or an estimate of any real lender's economics.
- **Conditional inference.** The confirmatory intervals are conditional on the fixed predictions. They do not include the sampling variability of model training, the choice among models and calibrators, or the estimate of development prevalence. The bootstrap assumes independent accounts.
- **Validation already examined.** Phases 4 to 6 examined the validation sample; those comparisons are exploratory, and the holdout comparison with validation is descriptive.
- **Multiplicity.** Only the six confirmatory comparisons are adjusted. Every other interval is unadjusted and descriptive.
- **Fairness.** The audit is descriptive, group sizes are modest for some groups, the attributes are recorded as in the source file, and no claim is made about intent, causation or compliance.
- **Calibration of the benchmark.** The isotonic benchmark is a step function with few distinct values; at the highest ratios it may accept few accounts, so comparisons there partly reflect the calibrator.
- **Not commercial readiness.** No claim is made about deployment, stability, regulatory acceptability or business value.

## 14. Reproduction and runtime

```bash
python -m credit_risk.holdout.runner                 # the single evaluation; refuses to run again
python -m credit_risk.holdout.runner --verify-from-artifacts   # recompute every number from the frozen artifacts and compare
python -m credit_risk.holdout.runner --render-only    # regenerate figures, reports and the notebook from the stored result
```

The result file is `reports/final_evaluation.json`; the receipt is `reports/final_evaluation_receipt.json` (digest `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`). Account-level predictions, outcome arrays, identifiers and demographic records are in the gitignored `artifacts/` directory (`holdout_predictions.npz`, `holdout_evaluation_arrays.npz`) and are regenerated deterministically by refitting the frozen models on development data. The original frozen manifest is `reports/final_evaluation_protocol.json` and was not modified.

| Stage | Seconds |
| --- | --- |
| verify preconditions | 0.2 |
| reconstruct and verify | 6.1 |
| score and freeze predictions | 0.9 |
| reveal outcome and write arrays | 0.0 |
| analysis | 75.5 |
| total | 82.7 |
