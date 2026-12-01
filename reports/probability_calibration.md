# Probability calibration and validation-sample evaluation

Status: executed on the 6,000 validation accounts. The final holdout was not evaluated.

## 1. Provenance and data use

| Item | Value |
|---|---|
| Approved checkpoint | `c2d4d7e`, ancestor of `HEAD`: True |
| Workbook SHA-256 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |
| Partition file SHA-256 | `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8` |
| Development out-of-fold predictions SHA-256 | `f56b8d99c714dbf637effac6727a36f580151c7c077be220fef4215fc638b106` |
| Frozen protocol SHA-256 | `d79b79b10bee70f0bdfbfec2e18532bdf065c3ff5e7bb8f62f6d18139dbc2c5f` |
| Protocol frozen at | 2026-12-01T02:58:58Z (before any validation outcome was read) |
| Validation sample | 6,000 accounts, 1,330 defaults, prevalence 0.2217 |

Development outcomes fit the candidate calibrators, through the saved out-of-fold predictions. Validation outcomes evaluate calibrators that were already fit and select among them under a rule written before those outcomes were read. The holdout rows are dropped at load time. No holdout probability, count, or outcome was computed. The workbook is read whole into memory, as in earlier phases, and the holdout rows are discarded before any frame is returned. Account-level probabilities, outcomes, and isotonic knots are written under the gitignored `artifacts/` directory only. The frozen protocol is `reports/calibration_protocol.json`.

## 2. Summary of findings

- **Raw random forest probabilities are already close to calibrated on validation.** Log loss 0.4276, Brier 0.1346, AUC 0.7868. Mean prediction 0.2226 against observed prevalence 0.2217. The observed-to-expected ratio is 0.9957 with a bootstrap interval [0.9538, 1.0359]. The joint calibration slope is 1.0396 with interval [0.9751, 1.1081].
- **Selected calibrator for the random forest: RF raw.** All seven random forest candidates lie within 0.00076 nats of one another in validation log loss, and the best is within 0.0005 of the raw probabilities, the pre-specified tolerance. The frozen rule therefore prefers the simplest option, no calibration.
- **The expanded logit benchmark is the exception.** The selected benchmark calibrator is Logit isotonic. It changes validation log loss by -0.00275 [-0.00527, -0.00050] (paired 95% interval, excludes zero), and it reduces discrimination (section 8).
- **H3 is not supported for the random forest.** The selected candidate is the raw probability, so the pre-specified comparison is degenerate, and no calibrated random forest candidate lowers realized cost distinguishably in any scenario. Of the 24 descriptive random forest comparisons, 0 improve realized cost, 2 worsen it, and 22 show no distinguishable difference. For the logit benchmark, 3 of 12 descriptive comparisons improve realized cost, and section 9 lists them with the size of each change and the number of decisions it changed. Those comparisons are not pre-specified H3 tests and are uncorrected for multiplicity.
- **Family-matched calibration did not transfer measurably better than mixed-family calibration.** Differences in validation log loss are at most 0.00076 and every interval includes zero.
- The isotonic maps collapse the probability scale to 62 to 73 distinct values (the raw random forest has 5,870) and lower average precision. See section 8.

The validation metrics of the selected candidate are post-selection values. They are not an independent estimate of its performance, and they do not describe a future population.

## 3. Methodology

### 3.1 Design and amendments

The prospective design (`docs/research_protocol.md`, sections 8 to 10) fits candidate calibrators on development out-of-fold predictions and applies them to scores from the selected model refit on the whole development sample. Phase 4 selected the nested nonlinear procedure as the primary candidate. Its out-of-fold predictions come from fold-specific selection between random forest and histogram gradient boosting, while the development refit selected the random forest.

Two things were added after Phase 4. They are amendments and are not part of the prospective design.

1. **Random-forest-specific calibration source (post-Phase-4 methodological amendment).** The Phase 4 random forest out-of-fold predictions were added as a second calibration source for the final random forest, to reduce family mismatch. It is not a prospectively specified comparison. Matching the family does not remove other differences between out-of-fold predictions and the full-development refit. Each out-of-fold model trained on 14,400 rows and the refit trained on 18,000, so the refit's probabilities can differ in spread and level.
2. **Numerical conventions fixed before validation outcomes were read.** The isotonic output bound and the selection tolerance were fixed after fitting calibrators to development predictions and before loading validation outcomes. They are part of the frozen protocol, not of the prospective design.

Two descriptive diagnostics were added after the validation run: the simulated ECE of exactly calibrated predictions (section 3.5) and the H3 comparison of the logit benchmark candidates. Neither enters selection.

### 3.2 Calibrators

Let \(s\) be a raw probability, \(\epsilon = 10^{-6}\), and \(z = \operatorname{logit}\bigl(\mathrm{clip}(s,\epsilon,1-\epsilon)\bigr)\).

- **Identity.** \(g(s)=s\). It is clipped only to \([10^{-15},1-10^{-15}]\), the log-loss clip, so the raw probability is not altered.
- **Logistic calibration.** \(\operatorname{logit}\,g(s)=\alpha+\beta z\). The objective is the unpenalized mean Bernoulli negative log likelihood \(\frac1n\sum_i[\log(1+e^{\eta_i})-y_i\eta_i]\) with \(\eta_i=\alpha+\beta z_i\). The intercept \(\alpha\) and slope \(\beta\) are fit by bounded L-BFGS-B with the analytic gradient, started at the identity \((0,1)\), with \(\beta\in[0,30]\) and \(\alpha\in[-30,30]\). The lower bound on \(\beta\) keeps the map from reversing the ranking. Outputs are clipped to \([10^{-6},1-10^{-6}]\).
- **Beta calibration** (Kull, Silva Filho and Flach, 2017). \(\operatorname{logit}\,g(s)=c+a\ln s-b\ln(1-s)\), with \(s\) clipped to \([\epsilon,1-\epsilon]\). The map is the three-parameter family that nests logistic calibration (\(a=b\)) and the identity (\(c=0,a=b=1\)). Its derivative in \(s\) is \(g(1-g)\,[a/s+b/(1-s)]\), which is positive for every \(s\) when \(a\ge0\) and \(b\ge0\). Those two inequalities are the monotonicity constraints and are enforced as box bounds \([0,30]\), with \(c\in[-30,30]\). The fit is the same bounded maximum likelihood problem with design \([1,\ln s,-\ln(1-s)]\), started at \((0,1,1)\). Outputs are clipped to \([10^{-6},1-10^{-6}]\).
- **Isotonic regression.** The nondecreasing least-squares map from \(s\) to the outcome, from scikit-learn's `IsotonicRegression` with output range \([0,1]\). Training scores that are exactly tied are merged into one point with the weighted mean outcome. Between fitted knots the map interpolates linearly, which gives a flat segment where a pooled block spans several scores. A score outside the fitted range receives the value at the nearest end (`out_of_bounds='clip'`). The map is not strictly increasing, so it can introduce ties. Outputs are clipped to \([10^{-3},1-10^{-3}]\). That bound is wider than the others because unpenalized pooling on the development out-of-fold predictions ends in tiny blocks at exactly 0 or 1 (7 to 11 accounts at 0 and 2 to 6 at 1, with development default rates near 2% in the lowest scores). That is sampling noise, and a bound of \(10^{-6}\) would let one default among those accounts contribute 13.8 nats. The value \(10^{-3}\) is a convention fixed from development evidence. It is not tuned and it is not claimed optimal.

Every fit raises if its projected gradient norm exceeds \(10^{-6}\), and a fitting sample with one class is rejected. No fitted parameter sits on a bound (section 5).

### 3.3 Candidates and sources

Eleven candidates: the raw random forest, six calibrated random forest candidates (three methods on each of two calibration sources: mixed-family nested nonlinear, and random-forest-specific), the raw expanded logit, and three calibrated logit candidates using the saved expanded logit out-of-fold predictions.

### 3.4 Selection rule

Primary criterion: validation logarithmic loss. Brier score, calibration intercept and slope, ECE and reliability tables are secondary evidence. The tolerance is 0.0005 nats, about 0.12% of the baseline log loss, fixed before validation outcomes were read. Candidates whose log loss is within the tolerance of the best are eligible. The simplest eligible method is chosen in the order identity, logistic, beta, isotonic. Within one method the prospectively specified mixed-family source is preferred to the random-forest-specific amendment. A remaining tie goes to the lower validation log loss. Random forest candidates choose the calibrator for Phase 6. Logit candidates choose a benchmark calibrator by the same rule. The estimator choice is not reopened.

### 3.5 Metrics

Logarithmic loss, Brier score, ROC AUC and average precision follow `credit_risk.evaluation` (average precision is the tie-grouped step-wise definition). Two calibration intercepts are reported, and they are not interchangeable.

- **Fixed-offset intercept.** The slope is fixed at one: \(\operatorname{logit}P(y=1)=a+z\). The estimate solves \(\sum_i \operatorname{expit}(a+z_i)=\sum_i y_i\). It measures calibration in the large, the shift in log odds that equates mean prediction and observed frequency. Zero means no shift.
- **Joint intercept and slope.** \(\operatorname{logit}P(y=1)=a+bz\) with both free, by unpenalized maximum likelihood. A slope below one means the log odds are too extreme and should be shrunk. A slope above one means they are not extreme enough. When \(b\ne1\), \(a\) is the shift at \(z=0\) and is not a calibration-in-the-large statement.

The expected calibration error is \(\sum_k (n_k/n)\,|\bar y_k-\bar p_k|\) over ten equal-frequency bins. Edges are sample quantiles with duplicates merged, so tied predictions stay together. ECE depends on the binning (section 6 reports four conventions), is biased upward in finite samples because every bin mean carries sampling noise, and is a descriptive summary, not a test. To make it interpretable, each candidate's ECE is compared with the ECE that sampling noise alone produces if its predictions were exactly calibrated: outcomes are drawn as independent Bernoulli variables with the predicted probabilities, 500 times. That reference is a post-run descriptive addition.

Reliability diagrams use ten equal-frequency bins with Wilson 95% intervals for the observed frequency. The interval treats accounts as independent and ignores that the bin edges come from the same predictions.

Intervals for paired comparisons are percentile intervals from 1000 bootstrap resamples of validation accounts, with seed 20261730. The same resample scores every candidate. They are conditional on the fixed calibrators and fixed raw probabilities, assume independent accounts, and do not carry the uncertainty of the development fits or of the refit.

### 3.6 H3 decision comparison

Accept when \(p\le C/(L+C)\). \(L\) is the hypothetical cost of accepting a default and \(C\) the hypothetical cost of rejecting a non-default, with \(C=1\) cost unit. These are decision costs, not loss given default or exposure at default estimates. The scenarios were fixed before validation outcomes were read: L:C of 1:1, 2:1, 5:1 and 10:1, with accept thresholds 0.5, 0.3333, 0.1667 and 0.0909. For each scenario the study reports realized cost per account, expected cost under the probabilities that made the decision, acceptance rate, default rate among accepted accounts, and counts of false acceptances and false rejections. A calibrated candidate improves a scenario if the 95% paired bootstrap interval of the mean realized cost per account (calibrated minus raw) lies below zero, worsens it if it lies above zero, and otherwise shows no distinguishable difference. No pooled claim is made and no scenario is chosen after the results. A strictly increasing calibration map changes decisions only by moving the cutoff on the raw score, so the comparison measures the effect of that moved cutoff.

## 4. Frozen predictive models

Both estimators are refit on all 18,000 development rows with the Phase 4 design (`expanded_raw`: the credit limit, six bill amounts, six payment amounts and dummy-coded repayment status, no demographics) and the Phase 4 refit seed convention (`DEFAULT_SEED + 500`). No feature was added and no hyperparameter was reselected. Class weights are not used. Estimator parallelism is capped at 2 workers, with OpenMP and BLAS threads bounded.

- **Random forest:** 200 trees, maximum depth 12, minimum leaf size 50, `max_features` 0.5. The fitted estimator was not persisted in Phase 4, so it was refit from the stored configuration. The refit reproduces the stored Phase 4 development refit exactly: apparent in-sample log loss 0.398164932588 against the stored 0.398164932588, absolute difference 0.0e+00.
- **Expanded logit:** L2 penalty with \(C=0.1\). That value was selected in all five Phase 4 outer folds. It was not reselected on the full development sample. Apparent in-sample log loss 0.4350.
- Validation rows whose repayment category is absent from the development sample: 0 across the six repayment-status columns (a count of features only).
- Refit random forest probability quantiles on the development rows (q10, q50, q90): 0.0588, 0.1521, 0.5434.

## 5. Development-sample fits

| Source (development out-of-fold) | Log loss | Mean pred. | Prevalence | Intercept (offset) | Intercept (joint) | Slope | ECE (10) |
|---|---|---|---|---|---|---|---|
| Nested nonlinear (mixed family) | 0.4285 | 0.2206 | 0.2206 | 0.0001 | 0.0278 | 1.0251 | 0.0090 |
| Random forest only | 0.4280 | 0.2207 | 0.2206 | -0.0005 | 0.0332 | 1.0310 | 0.0064 |
| Expanded logit | 0.4382 | 0.2205 | 0.2206 | 0.0006 | 0.0079 | 1.0062 | 0.0148 |

The development out-of-fold predictions are already close to calibrated. The fixed-offset intercept is within 0.0006 of zero for every source and the slopes lie between 1.006 and 1.031. Calibrator fits are therefore small corrections.

| Candidate | Fitted parameters (development out-of-fold fit) | Parameter on a bound | Development cross-fit log loss minus raw |
|---|---|---|---|
| RF mixed logistic | intercept 0.0278, slope 1.0251 | no | +0.00014 |
| RF mixed beta | c 0.1588, a 1.0831, b 0.9133 | no | +0.00026 |
| RF mixed isotonic | 100 knots, 50 flat segments, output range [0.000, 1.000] | none | +0.00230 |
| RF matched logistic | intercept 0.0332, slope 1.0310 | no | +0.00011 |
| RF matched beta | c 0.0322, a 1.0306, b 1.0318 | no | +0.00018 |
| RF matched isotonic | 106 knots, 53 flat segments, output range [0.000, 0.875] | none | +0.00168 |
| Logit logistic | intercept 0.0079, slope 1.0062 | no | +0.00017 |
| Logit beta | c 0.4678, a 1.2173, b 0.6449 | no | +0.00002 |
| Logit isotonic | 112 knots, 56 flat segments, output range [0.000, 1.000] | none | -0.00084 |

The last column is a descriptive development check: each calibrator is fit on four outer folds of out-of-fold predictions and scored on the fifth, so no row scores itself. A positive entry means the calibrated probability scored worse than the raw one on rows it did not fit. It does not select a calibrator.

## 6. Validation results

Scores on the 6,000 validation accounts (1,330 defaults). Intervals are 95% paired bootstrap percentile intervals conditional on the fixed predictions.

| Candidate | Log loss [95% interval] | Brier | ROC AUC | Average precision | Distinct values |
|---|---|---|---|---|---|
| RF raw | 0.4276 [0.4136, 0.4420] | 0.1346 | 0.7868 | 0.5466 | 5870 |
| RF mixed logistic | 0.4275 [0.4134, 0.4421] | 0.1346 | 0.7868 | 0.5466 | 5870 |
| RF mixed beta | 0.4273 [0.4132, 0.4420] | 0.1346 | 0.7868 | 0.5466 | 5870 |
| RF mixed isotonic | 0.4273 [0.4133, 0.4420] | 0.1346 | 0.7869 | 0.5356 | 62 |
| RF matched logistic | 0.4275 [0.4133, 0.4422] | 0.1346 | 0.7868 | 0.5466 | 5870 |
| RF matched beta | 0.4275 [0.4133, 0.4422] | 0.1346 | 0.7868 | 0.5466 | 5870 |
| RF matched isotonic | 0.4281 [0.4139, 0.4427] | 0.1349 | 0.7862 | 0.5354 | 67 |
| Logit raw | 0.4387 [0.4241, 0.4534] | 0.1368 | 0.7690 | 0.5354 | 5885 |
| Logit logistic | 0.4387 [0.4240, 0.4534] | 0.1368 | 0.7690 | 0.5354 | 5885 |
| Logit beta | 0.4383 [0.4238, 0.4531] | 0.1365 | 0.7690 | 0.5354 | 5885 |
| Logit isotonic | 0.4360 [0.4216, 0.4506] | 0.1366 | 0.7675 | 0.5280 | 73 |

Calibration summaries. The last column is the ECE with, in parentheses, the mean and 95th percentile of the ECE that sampling noise alone produces if that candidate's predictions were exactly calibrated.

| Candidate | Mean predicted | Observed / expected [interval] | Intercept, fixed offset [interval] | Intercept, joint | Slope, joint [interval] | ECE (10 bins) (noise mean, q95) |
|---|---|---|---|---|---|---|
| RF raw | 0.2226 | 0.9957 [0.954, 1.036] | -0.0071 [-0.077, +0.058] | +0.0353 | 1.0396 [0.975, 1.108] | 0.0199 (0.0118, 0.0164) |
| RF mixed logistic | 0.2227 | 0.9952 [0.953, 1.035] | -0.0080 [-0.079, +0.058] | +0.0071 | 1.0142 [0.951, 1.081] | 0.0198 (0.0117, 0.0163) |
| RF mixed beta | 0.2228 | 0.9947 [0.953, 1.035] | -0.0087 [-0.079, +0.057] | +0.0058 | 1.0138 [0.951, 1.080] | 0.0185 (0.0117, 0.0160) |
| RF mixed isotonic | 0.2230 | 0.9941 [0.952, 1.034] | -0.0098 [-0.080, +0.056] | -0.0158 | 0.9942 [0.933, 1.058] | 0.0108 (0.0113, 0.0157) |
| RF matched logistic | 0.2226 | 0.9957 [0.954, 1.036] | -0.0071 [-0.078, +0.059] | +0.0019 | 1.0084 [0.946, 1.075] | 0.0198 (0.0117, 0.0160) |
| RF matched beta | 0.2226 | 0.9957 [0.954, 1.036] | -0.0071 [-0.078, +0.059] | +0.0019 | 1.0084 [0.946, 1.075] | 0.0198 (0.0117, 0.0160) |
| RF matched isotonic | 0.2228 | 0.9947 [0.952, 1.035] | -0.0088 [-0.080, +0.057] | -0.0203 | 0.9892 [0.928, 1.053] | 0.0093 (0.0108, 0.0151) |
| Logit raw | 0.2212 | 1.0020 [0.958, 1.042] | +0.0032 [-0.068, +0.067] | +0.0226 | 1.0168 [0.944, 1.086] | 0.0183 (0.0121, 0.0167) |
| Logit logistic | 0.2213 | 1.0016 [0.958, 1.042] | +0.0025 [-0.069, +0.066] | +0.0146 | 1.0105 [0.938, 1.080] | 0.0183 (0.0120, 0.0165) |
| Logit beta | 0.2215 | 1.0009 [0.958, 1.041] | +0.0014 [-0.069, +0.065] | +0.0115 | 1.0090 [0.938, 1.077] | 0.0137 (0.0120, 0.0170) |
| Logit isotonic | 0.2215 | 1.0007 [0.958, 1.041] | +0.0012 [-0.069, +0.066] | -0.0053 | 0.9942 [0.934, 1.057] | 0.0106 (0.0117, 0.0166) |

The prevalence of validation defaults is 0.2217. The model-based standard error of the raw random forest joint slope is 0.0335 and of its joint intercept 0.0502.

ECE depends on the binning. For the raw random forest it is 0.0199 with ten equal-frequency bins, 0.0067 with five, 0.0201 with twenty, and 0.0108 with ten equal-width bins.

### Calibrated minus raw (same model, paired)

| Candidate | Log loss | Brier | ROC AUC | Average precision |
|---|---|---|---|---|
| RF mixed logistic | -0.00010 [-0.00034, +0.00014] | -0.00003 [-0.00011, +0.00006] | +0.00000 [+0.00000, +0.00000] | +0.0000 [+0.0000, +0.0000] |
| RF mixed beta | -0.00025 [-0.00057, +0.00008] | -0.00008 [-0.00018, +0.00002] | +0.00000 [+0.00000, +0.00000] | +0.0000 [+0.0000, +0.0000] |
| RF mixed isotonic | -0.00026 [-0.00138, +0.00090] | -0.00005 [-0.00042, +0.00033] | +0.00015 [-0.00058, +0.00082] | -0.0110 [-0.0148, -0.0069] |
| RF matched logistic | -0.00011 [-0.00041, +0.00019] | -0.00003 [-0.00013, +0.00007] | +0.00000 [+0.00000, +0.00000] | +0.0000 [+0.0000, +0.0000] |
| RF matched beta | -0.00011 [-0.00041, +0.00019] | -0.00003 [-0.00013, +0.00008] | +0.00000 [+0.00000, +0.00000] | +0.0000 [+0.0000, +0.0000] |
| RF matched isotonic | +0.00050 [-0.00046, +0.00142] | +0.00024 [-0.00011, +0.00056] | -0.00056 [-0.00150, +0.00032] | -0.0112 [-0.0157, -0.0065] |
| Logit logistic | -0.00001 [-0.00007, +0.00005] | -0.00001 [-0.00003, +0.00001] | +0.00000 [+0.00000, +0.00000] | +0.0000 [+0.0000, +0.0000] |
| Logit beta | -0.00038 [-0.00119, +0.00041] | -0.00032 [-0.00053, -0.00012] | +0.00000 [+0.00000, +0.00000] | +0.0000 [+0.0000, +0.0000] |
| Logit isotonic | -0.00275 [-0.00527, -0.00050] | -0.00021 [-0.00074, +0.00030] | -0.00154 [-0.00285, -0.00037] | -0.0073 [-0.0120, -0.0032] |

### Mixed-family minus family-matched calibration source (random forest)

| Method | Log loss | Brier |
|---|---|---|
| logistic | +0.00001 [-0.00005, +0.00007] | +0.00000 [-0.00002, +0.00002] |
| beta | -0.00014 [-0.00035, +0.00005] | -0.00005 [-0.00012, +0.00002] |
| isotonic | -0.00076 [-0.00191, +0.00051] | -0.00029 [-0.00069, +0.00013] |

![Reliability on the validation sample](figures/validation_reliability.png)

![Calibrated versus raw probabilities](figures/validation_calibration_comparison.png)

![Predicted probability distributions and calibration maps](figures/validation_probability_distributions.png)

## 7. Selection

Random forest candidates, validation log loss and its distance from the best:

| Candidate | Validation log loss | Minus best |
|---|---|---|
| RF raw | 0.42757 | +0.00026 |
| RF mixed logistic | 0.42747 | +0.00015 |
| RF mixed beta | 0.42732 | +0.00001 |
| RF mixed isotonic | 0.42731 | +0.00000 |
| RF matched logistic | 0.42746 | +0.00014 |
| RF matched beta | 0.42746 | +0.00014 |
| RF matched isotonic | 0.42807 | +0.00076 |

Best by loss: RF mixed isotonic. Eligible within 0.0005 nats: RF mixed isotonic, RF mixed beta, RF matched logistic, RF matched beta, RF mixed logistic, RF raw. **Selected under the frozen rule: RF raw.** The selected candidate is 0.00026 nats above the best, and that gap is below the tolerance.

Expanded logit benchmark candidates:

| Candidate | Validation log loss | Minus best |
|---|---|---|
| Logit raw | 0.43871 | +0.00275 |
| Logit logistic | 0.43870 | +0.00274 |
| Logit beta | 0.43834 | +0.00238 |
| Logit isotonic | 0.43596 | +0.00000 |

**Selected benchmark calibrator: Logit isotonic** (eligible: Logit isotonic).

The selection used these validation rows. The selected candidate's validation metrics are optimistic and are not an independent performance estimate. The tolerance of 0.0005 nats is a convention, and the selection depends on it. With the raw random forest and the best random forest candidate only 0.00026 nats apart, a smaller tolerance would have chosen a calibrated candidate. The paired intervals show that gap is not distinguishable from zero (section 6).

## 8. Interpretation

**Over- or underestimation.** The mean raw prediction is 0.2226 and the observed prevalence 0.2217. The observed-to-expected ratio is 0.9957 [0.954, 1.036] and the fixed-offset intercept is -0.0071 [-0.077, +0.058]. Both intervals include the calibrated value, so there is no evidence of systematic over- or underestimation of the default frequency at the portfolio level. The point estimate is a very small overestimate.

**Dispersion.** The joint calibration slope of the raw random forest is 1.040 (model-based standard error 0.034, bootstrap interval [0.975, 1.108]). The point estimate is above one, which would mean probabilities that are slightly not extreme enough, but the interval includes one. The validation data do not distinguish the probabilities from correctly dispersed ones.

**Reliability by bin.** The ten-bin ECE of 0.0199 is above the simulated mean of 0.0118 for exactly calibrated predictions and above its 95th percentile of 0.0164. 1 of 10 bins has a Wilson interval that excludes the mean prediction: the bin with mean prediction 0.205 (observed 0.165, interval [0.137, 0.197]). With 10 bins and 95% intervals, about 0.5 such exclusions are expected by chance alone, so this is a descriptive pattern and not a finding about that probability range. ECE is not used to select.

**Family-matched versus mixed-family calibration.** The two sources give nearly the same calibrators. The logistic fits are intercept 0.0278, slope 1.0251 for the mixed source and intercept 0.0332, slope 1.0310 for the random-forest-specific source, and the random-forest-specific beta fit has \(a\approx b\), the logistic case. On validation the largest absolute difference in log loss between a method fit on the mixed source and the same method fit on the random-forest-specific source is 0.00076 nats, and every paired interval includes zero. There is no evidence that family-matched calibration transfers better. This is a post-Phase-4 amendment and is reported as such. Matching the family does not remove the difference between out-of-fold models trained on 14,400 rows and the refit trained on 18,000.

**Discrimination.** The logistic and beta maps are strictly increasing, so they cannot change the ranking: the paired AUC difference for the mixed-source logistic map is +0.00000 [+0.00000, +0.00000]. Isotonic regression is the only method that can trade ranking for accuracy. For the random forest, the isotonic AUC difference is +0.00015 [-0.00058, +0.00082], which is not distinguishable from zero, but average precision changes by -0.0110 [-0.0148, -0.0069] (mixed source) and -0.0112 [-0.0157, -0.0065] (matched source), intervals that exclude zero. For the expanded logit, isotonic calibration changes AUC by -0.00154 [-0.00285, -0.00037] and average precision by -0.0073 [-0.0120, -0.0032], both intervals excluding zero. The benchmark's log loss improvement therefore comes with a measurable loss of discrimination.

**Ties from isotonic regression.** Yes, and the effect is material. The raw random forest has 5,870 distinct probabilities on the validation rows. After isotonic calibration it has 62 (mixed source) or 67 (matched source), the largest tied group holds 9.6% and 11.1% of the rows, and more than 99% of rows sit in tied groups. For the logit the count is 73 with 16.5% in the largest group. A decision rule or ranking that needs a strict order cannot separate those accounts. The ties lower average precision, which depends on the order inside tied groups.

**Calibration, discrimination, classification, and economic utility.** Calibration concerns whether predicted frequencies match observed ones. Discrimination concerns the ranking, measured by AUC and average precision. Classification is a decision at a threshold, and economic utility is the realized cost under stated costs. A model can improve one without the others: here the parametric calibrators change calibration slightly and leave discrimination exactly unchanged, and isotonic regression improves binned reliability while degrading ranking summaries. Better log loss does not by itself produce a lower realized cost, as the next section shows.

**Consistency across scenarios.** For the random forest, of 24 descriptive scenario comparisons 0 show a cost improvement, 2 a worsening, and 22 no distinguishable difference, and the signs of the point estimates change across scenarios and candidates (section 9). The data do not show that calibration improves decisions for the random forest. For the logit benchmark, 3 of 12 show an improvement. All of them are parametric (logistic or beta) maps, and the selected benchmark calibrator, isotonic, shows no distinguishable cost change in any scenario.

**Scope.** Calibration on this development-and-validation split establishes how well probabilities match frequencies in a similar sample of this book. It does not establish performance in a future population. The data have no timestamp, so there is no out-of-time check.

## 9. H3: calibration and decision quality under hypothetical costs

The decision rule is accept when \(p\le C/(L+C)\) with \(C=1\) cost unit. The four scenarios were fixed before validation outcomes were read. The costs are hypothetical decision costs, not estimates of loss given default or exposure at default.

The selected random forest candidate is RF raw. The selected candidate is the raw probability, so the pre-specified comparison of the selected calibrated candidate with the raw probabilities is not applicable in any of the four scenarios. H3 is not supported, because no calibrated candidate was selected. Nothing below is evidence that calibration improves decisions.

Raw random forest decisions. The last two columns are the cost per account of accepting everyone and of rejecting everyone, for scale.

| L:C | Threshold | Acceptance rate | Default rate among accepted | False accepts | False rejects | Realized cost | Expected cost (own probabilities) | Accept all | Reject all |
|---|---|---|---|---|---|---|---|---|---|
| 1:1 | 0.5000 | 0.8885 | 0.1656 | 883 | 222 | 0.1842 | 0.1841 | 0.2217 | 0.7783 |
| 2:1 | 0.3333 | 0.8083 | 0.1371 | 665 | 485 | 0.3025 | 0.3114 | 0.4433 | 0.7783 |
| 5:1 | 0.1667 | 0.5432 | 0.0942 | 307 | 1,718 | 0.5422 | 0.5599 | 1.1083 | 0.7783 |
| 10:1 | 0.0909 | 0.2265 | 0.0508 | 69 | 3,380 | 0.6783 | 0.7033 | 2.2167 | 0.7783 |

The raw probabilities' expected cost matches the realized cost at 1:1 and over-states it by 0.025 cost units per account at 10:1, and the over-statement grows as the threshold falls. At 10:1 the gap comes from the 1,359 accepted accounts. Their mean predicted probability is 0.0612 against an observed default rate of 0.0508: 83 defaults expected and 69 observed, a difference of 1.6 binomial standard deviations under the predicted probabilities. The multiplier \(L\) magnifies a small difference in a low-probability group into a cost difference.

Descriptive comparison of every other random forest candidate with the raw probabilities. These comparisons are for information. They were not the pre-specified H3 comparison, no multiplicity adjustment is applied, and with 36 comparisons a few intervals that exclude zero are expected by chance.

| Candidate | L:C | Cost minus raw [95% interval] | Verdict | Decisions changed | Acceptance rate | False accepts / rejects | Expected minus realized |
|---|---|---|---|---|---|---|---|
| RF mixed logistic | 1:1 | +0.0002 [-0.0012, +0.0015] | no distinguishable difference | 17 | 0.8857 | 875 / 231 | -0.0023 |
| RF mixed logistic | 2:1 | +0.0003 [-0.0008, +0.0015] | no distinguishable difference | 8 | 0.8070 | 663 / 491 | +0.0045 |
| RF mixed logistic | 5:1 | +0.0043 [-0.0005, +0.0102] | no distinguishable difference | 34 | 0.5488 | 317 / 1,694 | +0.0060 |
| RF mixed logistic | 10:1 | -0.0013 [-0.0082, +0.0068] | no distinguishable difference | 63 | 0.2370 | 74 / 3,322 | +0.0205 |
| RF mixed beta | 1:1 | -0.0002 [-0.0018, +0.0013] | no distinguishable difference | 23 | 0.8847 | 871 / 233 | -0.0011 |
| RF mixed beta | 2:1 | -0.0003 [-0.0028, +0.0020] | no distinguishable difference | 25 | 0.8042 | 656 / 501 | +0.0055 |
| RF mixed beta | 5:1 | +0.0020 [-0.0013, +0.0062] | no distinguishable difference | 18 | 0.5462 | 312 / 1,705 | +0.0049 |
| RF mixed beta | 10:1 | +0.0067 [-0.0048, +0.0188] | no distinguishable difference | 92 | 0.2418 | 81 / 3,300 | +0.0073 |
| RF mixed isotonic | 1:1 | +0.0000 [-0.0020, +0.0020] | no distinguishable difference | 36 | 0.8825 | 865 / 240 | -0.0010 |
| RF mixed isotonic | 2:1 | -0.0032 [-0.0088, +0.0018] | no distinguishable difference | 143 | 0.7845 | 611 / 574 | +0.0018 |
| RF mixed isotonic | 5:1 | +0.0073 [-0.0017, +0.0152] | no distinguishable difference | 164 | 0.5158 | 287 / 1,862 | +0.0001 |
| RF mixed isotonic | 10:1 | +0.0020 [-0.0090, +0.0117] | no distinguishable difference | 111 | 0.2080 | 60 / 3,482 | +0.0041 |
| RF matched logistic | 1:1 | +0.0000 [-0.0015, +0.0013] | no distinguishable difference | 18 | 0.8855 | 874 / 231 | -0.0027 |
| RF matched logistic | 2:1 | +0.0002 [-0.0013, +0.0015] | no distinguishable difference | 10 | 0.8067 | 662 / 492 | +0.0035 |
| RF matched logistic | 5:1 | +0.0073 [+0.0007, +0.0147] | worsens | 46 | 0.5508 | 322 / 1,687 | +0.0011 |
| RF matched logistic | 10:1 | -0.0002 [-0.0082, +0.0095] | no distinguishable difference | 78 | 0.2395 | 76 / 3,309 | +0.0179 |
| RF matched beta | 1:1 | +0.0000 [-0.0015, +0.0013] | no distinguishable difference | 18 | 0.8855 | 874 / 231 | -0.0027 |
| RF matched beta | 2:1 | +0.0002 [-0.0013, +0.0015] | no distinguishable difference | 10 | 0.8067 | 662 / 492 | +0.0035 |
| RF matched beta | 5:1 | +0.0073 [+0.0007, +0.0147] | worsens | 46 | 0.5508 | 322 / 1,687 | +0.0012 |
| RF matched beta | 10:1 | -0.0002 [-0.0082, +0.0095] | no distinguishable difference | 78 | 0.2395 | 76 / 3,309 | +0.0180 |
| RF matched isotonic | 1:1 | +0.0008 [-0.0032, +0.0050] | no distinguishable difference | 149 | 0.8637 | 811 / 299 | -0.0042 |
| RF matched isotonic | 2:1 | +0.0020 [+0.0000, +0.0043] | no distinguishable difference | 15 | 0.8108 | 674 / 479 | -0.0029 |
| RF matched isotonic | 5:1 | +0.0033 [-0.0103, +0.0183] | no distinguishable difference | 358 | 0.6028 | 370 / 1,423 | +0.0044 |
| RF matched isotonic | 10:1 | -0.0002 [-0.0130, +0.0117] | no distinguishable difference | 142 | 0.2028 | 56 / 3,509 | +0.0187 |

Expanded logit benchmark, calibrated versus raw, same procedure:

| Candidate | L:C | Cost minus raw [95% interval] | Verdict | Decisions changed | Acceptance rate | False accepts / rejects | Expected minus realized |
|---|---|---|---|---|---|---|---|
| Logit logistic | 1:1 | -0.0002 [-0.0005, +0.0000] | no distinguishable difference | 1 | 0.8865 | 870 / 221 | -0.0020 |
| Logit logistic | 2:1 | +0.0003 [-0.0007, +0.0012] | no distinguishable difference | 5 | 0.8362 | 728 / 381 | +0.0064 |
| Logit logistic | 5:1 | -0.0010 [-0.0018, -0.0003] | improves | 6 | 0.5988 | 397 / 1,474 | +0.0263 |
| Logit logistic | 10:1 | -0.0017 [-0.0028, -0.0008] | improves | 10 | 0.1090 | 38 / 4,054 | +0.0070 |
| Logit beta | 1:1 | -0.0015 [-0.0030, +0.0000] | no distinguishable difference | 23 | 0.8828 | 855 / 228 | +0.0013 |
| Logit beta | 2:1 | -0.0012 [-0.0057, +0.0030] | no distinguishable difference | 89 | 0.8222 | 697 / 434 | +0.0078 |
| Logit beta | 5:1 | -0.0030 [-0.0092, +0.0025] | no distinguishable difference | 48 | 0.5898 | 386 / 1,517 | +0.0167 |
| Logit beta | 10:1 | -0.0133 [-0.0198, -0.0052] | improves | 124 | 0.1280 | 42 / 3,944 | +0.0092 |
| Logit isotonic | 1:1 | -0.0002 [-0.0033, +0.0030] | no distinguishable difference | 89 | 0.8718 | 826 / 265 | -0.0032 |
| Logit isotonic | 2:1 | -0.0008 [-0.0052, +0.0032] | no distinguishable difference | 82 | 0.8233 | 700 / 430 | +0.0005 |
| Logit isotonic | 5:1 | +0.0003 [+0.0000, +0.0008] | no distinguishable difference | 2 | 0.5975 | 397 / 1,482 | +0.0004 |
| Logit isotonic | 10:1 | -0.0127 [-0.0428, +0.0190] | no distinguishable difference | 1,022 | 0.2777 | 124 / 3,128 | +0.0042 |

Raw expanded logit decisions, for reference:

| L:C | Acceptance rate | False accepts / rejects | Realized cost | Expected cost |
|---|---|---|---|---|
| 1:1 | 0.8867 | 871 / 221 | 0.1820 | 0.1803 |
| 2:1 | 0.8370 | 729 / 377 | 0.3058 | 0.3134 |
| 5:1 | 0.5978 | 397 / 1,480 | 0.5775 | 0.6045 |
| 10:1 | 0.1073 | 38 / 4,064 | 0.7407 | 0.7467 |

**Reading.** No calibrated random forest candidate lowers the realized cost in a way the intervals distinguish from zero, in any scenario. The random forest cost differences are at most about 0.0073 cost units per account and their signs change across scenarios, so there is no consistent direction. The descriptive random forest comparisons that the intervals mark as worse are RF matched logistic at 5:1; RF matched beta at 5:1. With 24 uncorrected comparisons that is not a reliable pattern. For the logit benchmark, the intervals mark these as improvements: Logit logistic at 5:1 (-0.0010 cost units per account, 0.2% of the raw logit's cost, 6 decisions changed); Logit logistic at 10:1 (-0.0017 cost units per account, 0.2% of the raw logit's cost, 10 decisions changed); Logit beta at 10:1 (-0.0133 cost units per account, 1.8% of the raw logit's cost, 124 decisions changed). The logit is the secondary benchmark and not the estimator carried to Phase 6, and none of these is the pre-specified H3 comparison. The selected benchmark calibrator, Logit isotonic, does not lower the realized cost in any scenario by an amount the intervals distinguish from zero, although its accept set differs from the raw logit's by up to 1,022 accounts. The expected-minus-realized column shows how far the probabilities that drove each decision are from the observed frequencies at the decision boundary.

## 10. Uncertainty and limitations

- The intervals are conditional on the fixed predictions and calibrators. They treat the 6,000 accounts as independent, which the data cannot verify because the account identifier is not a verified person key. They do not carry the uncertainty of the development fits, of the refit, or of the hyperparameter choice, and their coverage is not claimed.
- The selection used the validation rows. The selected candidate's validation metrics are post-selection and are not an independent performance estimate. The holdout remains unevaluated for that purpose.
- The selection rule depends on a tolerance of 0.0005 nats. It is a convention fixed in advance, not an optimum. The raw probability was chosen because the candidates are not distinguishable, and that is a statement about this sample size, not proof that calibration is useless.
- The random-forest-specific source is a post-Phase-4 amendment, reported as such. The validation sample is one partition with one realization of the refit, so differences between sources of a few thousandths are within sampling noise.
- Out-of-fold probabilities come from models trained on 14,400 rows and the final estimator from 18,000. The mixed source additionally mixes random forest and boosting folds. The calibrators were fit on one distribution of scores and applied to another.
- The isotonic output bound of 1e-3 is a convention fixed from development evidence. A different bound would change the isotonic log loss. The ECE depends on binning and has a positive noise floor, shown beside each value.
- The cost scenarios are four hypothetical ratios. They are not LGD or EAD estimates, and they were not chosen by their results. The H3 comparisons across candidates are uncorrected for multiplicity.
- The data have no timestamp and cover one calendar window, so there is no out-of-time validation and no claim about a future population or through-the-cycle probabilities.
- The workbook is read whole into memory, as in earlier phases, and the holdout rows are discarded before any frame is returned. The separation is enforced after the read, not by reading less.

## 11. Record for Phase 6

- **Frozen model:** random forest, 200 trees, maximum depth 12, minimum leaf size 50, `max_features` 0.5, no class weighting, refit on the 18,000 development rows with the `DEFAULT_SEED + 500` convention and the `expanded_raw` design.
- **Selected calibrator:** RF raw (`random_forest/identity`). No calibration: the raw random forest probability. All candidate calibrators were within the pre-specified tolerance of the best, so the frozen rule chose the simplest.
- **Secondary benchmark:** expanded L2 logit, `C = 0.1`, with Logit isotonic as the benchmark calibrator under the same rule.
- **Calibrator fitting:** development out-of-fold predictions only. The holdout will be scored by the same procedure: refit on development, then the same calibrator, with no refit on validation.
- **Sensitivity worth carrying forward:** the parametric recalibrations (logistic, beta) are not distinguishable from the raw probabilities on validation, so Phase 6 can use them as a threshold-sensitivity check rather than as alternatives.
- **Recommended Phase 6 strategy:** Use the raw random forest probability with the constant-cost rule p <= C / (L + C) across a grid of hypothetical L:C ratios, not a single scenario. Fix each scenario's threshold on the development-fitted score before the holdout, and report realized and expected cost with bootstrap intervals and against accept-all, reject-all and the 0.5 cutoff (H4). Treat logistic and beta recalibration as a threshold-sensitivity check, pay particular attention to the high-L region where the accepted group is a low-probability tail and expected cost overstates realized cost, and do not use isotonic probabilities for threshold decisions because they create large ties.

## 12. Reproduction and execution

```
python -m credit_risk.calibration.runner
```

The command verifies the checkpoint and digests, checks the frozen protocol, fits the calibrators on the development out-of-fold predictions, refits the two frozen estimators, evaluates the validation sample, and rewrites the JSON, figures, report and notebook. `--from-artifacts` rebuilds the aggregates from the saved validation predictions without refitting. `--freeze-only` writes the protocol. The bootstrap seed is 20261730 and results reproduce exactly from the saved predictions. A complete rerun, which refits the random forest with parallel workers, reproduced every reported aggregate to within 1e-12 and the stored probabilities to within about 1e-13. That is floating-point rounding, not bit-for-bit identity.

Runtime of the recorded run: 77.4 seconds in total (verify and load development 0.1s, fit calibrators and development diagnostics 1.6s, load authorized partitions 0.9s, refit frozen models and score validation 5.2s, validation metrics 0.1s, paired bootstrap 64.9s, summaries 0.0s). Estimator workers were capped at 2 (`CREDIT_RISK_MAX_WORKERS` overrides the default of 2), with OpenMP and BLAS threads bounded.

Post-run additions, disclosed: ece_if_calibrated: simulated ECE of exactly calibrated predictions, descriptive; h3.descriptive_expanded_logit_candidates: the H3 comparison for benchmark candidates; scenario fields mean_predicted_among_accepted and expected_false_accept: descriptive decomposition of the expected-versus-realized cost gap.

Machine-readable results are in `reports/calibration_comparison.json`.
