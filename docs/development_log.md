# Development log

This is the chronological record of the design, the per-phase results, the amendments to the prospective design and the integrity records for Phases 1 to 7. It was previously the body of `README.md` and is preserved here unchanged in substance, so that the README can serve as a short landing page. Every number below is also in a machine-readable file under `reports/`, and the frozen protocol records are described in `docs/research_protocol.md`. Where this log and a machine-readable result disagree, the machine-readable result governs.

The sections run in the order the work was done: the prospective methodology, the Phase 1 decisions, a suggested review order, and then results, amendments and integrity records for Phases 4 to 7.

## Planned methodology

The steps below are the prospective methodology. The development-sample exploration in `reports/exploratory_analysis.md` and the development cross-validation in `reports/model_development.md` have been run. The calibrators were fit and evaluated in Phase 5, and the economic decision study was run on the validation sample in Phase 6 (see below). Where Phase 4 departed from the prospective design, the departure is listed under Phase 4 amendments below and in `docs/research_protocol.md` section 13. This section is left as the design that was written first.

**Target and sample.** `Y` is `default payment next month` on the UCI workbook. The history columns run from April through September 2005, and the horizon is the following month. The rows are existing cardholders. The UCI page does not state a days-past-due cutoff inside that month, and this project does not invent one.

**Validation design.** The development sample is `IndexSplit.train`. Model selection is cross-validation inside it. Out-of-fold predictions from that cross-validation fit candidate calibrators. The calibration sample is `IndexSplit.validation`. It selects the calibrator and the economic threshold from scores produced by a development-sample refit. The holdout is `IndexSplit.test`. It is scored once by that same refit and the same calibrator. The workbook has no decision date, so the study does not claim an out-of-time split. Accounts are assigned with `grouped_split` on `ID`. The full design is in `docs/research_protocol.md`.

**Parameters and leakage.** Any map estimated from the sample is a parameter. That includes imputation constants, rare-level collapsing, standardization, weight of evidence, regression coefficients, and calibrators. Parameters are fit on development rows only. `assert_training_indices` rejects every other row. The calibration partition and the holdout are not fitting samples.

**Baseline model.** The objective is the Bernoulli log likelihood. The baseline is the intercept-only model, then the canonical logit GLM

    logit p(x) = beta_0 + beta' x.

Coefficients are changes in log odds. Class reweighting is not part of the baseline: it would change the probability being estimated. The sample is expected to be unbalanced. Asymmetric costs belong in the threshold. A more flexible model is admissible later only if it improves a strictly proper validation score relative to this GLM. The statement and payment slopes in the exploratory report are descriptions of the six-month path. They are not the logit. The logits that Phase 4 fit are reported in `reports/model_development.md`.

**Evaluation.** Selection uses logarithmic loss inside the development cross-validation. The Brier score is reported with it. ROC AUC may be reported as a rank summary. It is invariant to monotone recalibration, so it cannot certify the probabilities. The Gini coefficient `2 * AUC - 1` is the same rank information. Accuracy at a cutoff of one half is not a selection criterion.

**Calibration.** A calibrator is a second model. It is fit on out-of-fold development probabilities. Validation then chooses among those calibrators, and chooses the economic threshold, using scores from the model refit on the whole development sample. The holdout repeats that scoring procedure once. A calibrator fit on validation is not the calibrator applied to the holdout.

**Decision.** For a constant loss `L > 0` on an accepted default and a constant opportunity cost `C >= 0` of rejecting a non-default, accept when

    p(x) <= C / (L + C).

The threshold is a function of the costs. Expected loss is `PD * LGD * EAD` only when loss given default and exposure are separately defined. They will not be set to 1 to make the product computable.

**Reproducibility.** Stochastic routines take an explicit integer seed. The project seed is `20261130`, the initialization date, not a tuned value. Index permutation uses a local NumPy generator. Reproducing a permutation requires the NumPy version in `requirements.lock`.

## Phase 1 decisions

- Development uses CPython 3.12.6 in a virtual environment created from that interpreter. The project does not take its packages from a shared conda environment.
- Runtime dependencies are NumPy, pandas, xlrd, SciPy, statsmodels, matplotlib, scikit-learn, and threadpoolctl. The spreadsheet reader is the reason pandas and xlrd are present. SciPy, statsmodels, and matplotlib support the development-sample tests, variance inflation factors, and figures. scikit-learn, added in Phase 4, supplies the logistic, random-forest, and histogram gradient-boosting estimators and the fold splitter. threadpoolctl, already a scikit-learn dependency, is declared directly because the project uses it to bound thread pools.
- Installs are hash-pinned. Continuous integration installs `requirements.lock` with `--require-hashes`.
- Development, calibration, and holdout are index sets. Fitting outside the development set raises `LeakageError`.
- The cardholder file has no decision date. `grouped_split` on `ID` keeps one account identifier in one partition. That choice is not a claim that accounts are exchangeable, and a unique identifier is not a unique person.
- Research notebooks, when they exist, are not on the import path. Calculations that the project stands behind live in `src/credit_risk` and are tested.

## Review order

1. `README.md`, `docs/roadmap.md` and this log.
2. `src/credit_risk/splits.py` and `src/credit_risk/preprocessing/pipeline.py`.
3. The module docstrings under `features`, `statistics`, `models`, `evaluation`, `calibration`, and `economics`.
4. `src/credit_risk/models/study.py` and `src/credit_risk/models/cross_validation.py`.
5. `src/credit_risk/calibration/calibrators.py`, `study.py` and `reports/calibration_protocol.json`.
6. `src/credit_risk/economics/decisions.py`, `protocol.py`, `study.py` and `reports/final_evaluation_protocol.json`.
7. `src/credit_risk/holdout/protocol.py`, `scoring.py`, `analysis.py` and `runner.py`, with `reports/bootstrap_precision_amendment.json` and `reports/final_evaluation_receipt.json`.
8. `tests/test_acceptance.py`, `tests/test_phase4.py`, `tests/test_phase4_closeout.py`, `tests/test_phase5.py`, `tests/test_phase6.py`, and `tests/test_phase7.py`.

The final holdout was scored once, in Phase 7 (`docs/research_protocol.md` section 16, `reports/final_evaluation.md`). Publication is covered separately in `docs/roadmap.md`.

## Phase 4 results

These are empirical results on the development partition only (18,000 accounts, 3,971 defaults, prevalence 22.06%). Every probability is an outer-fold prediction from stratified 5-fold cross-validation with a 3-fold inner search. Calibration and holdout outcomes were not read, and no calibrator was fit.

| Procedure | Log loss | Brier | ROC AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Intercept only | 0.5277 | 0.1719 | 0.4999 | 0.2206 |
| Limit-only logit | 0.5154 | 0.1676 | 0.6159 | 0.2980 |
| Expanded logit, L2 | 0.4382 | 0.1367 | 0.7643 | 0.5340 |
| Random forest | 0.4280 | 0.1342 | 0.7798 | 0.5502 |
| Histogram gradient boosting | 0.4286 | 0.1342 | 0.7777 | 0.5541 |
| Nested nonlinear procedure | 0.4285 | 0.1342 | 0.7783 | 0.5534 |

- H2: the expanded logit lowers log loss by 0.0772 relative to the limit-only logit (percentile interval 0.0713 to 0.0829).
- H1: the nested nonlinear procedure lowers log loss by 0.0096 relative to the expanded logit (percentile interval 0.0072 to 0.0119). The nonlinear procedure has the lower loss in each of the five outer folds.
- These intervals resample accounts with the predictions held fixed. They are conditional on those predictions and may understate the full uncertainty. Their coverage is not known.
- The pooled intercept-only AUC is 0.4999, not exactly 0.5. Each outer fold predicts its own training-fold prevalence, so the constant score differs slightly between folds. Within a fold the AUC is exactly 0.5.
- Average precision is the step-wise definition used by scikit-learn. Tied scores enter the ranking together. An earlier version broke ties by row order, and the values above were recomputed from the saved out-of-fold probabilities. Log loss, Brier score, and ROC AUC did not change.

**Carried into Phase 5.** The nested nonlinear procedure is the primary candidate, and the expanded L2 logit is the secondary benchmark. The out-of-fold probabilities of the nested procedure come from fold-specific family selection (random forest in folds 0 and 2, gradient boosting in folds 1, 3, and 4). The development refit selected one family, the random forest with 200 trees, depth 12, minimum leaf 50, and `max_features` 0.5. A calibrator fit on the first set of probabilities is applied to the second, and Phase 5 has to account for that difference.

## Phase 4 amendments to the prospective design

These were made after the design in `docs/research_protocol.md` sections 1 to 12 was written. They are not part of the prospective design.

- The prospective protocol called for one nonlinear ensemble. Phase 4 fit a random forest and a histogram gradient-boosting model, and a nested procedure that chooses between them inside each training fold.
- XGBoost was not fit. Releases that support this macOS and the Ubuntu CI interpreter require the 336 MB NVIDIA collective library `nvidia-nccl-cu12` on Linux. scikit-learn's `HistGradientBoostingClassifier` is used instead.
- Outer and inner folds are stratified on the outcome. The protocol said folds would be grouped by `ID`. The identifiers are unique, so grouped folds would be row folds, and stratification is an addition.
- The final choice between the expanded logit and the nested procedure compared pooled outer-fold log loss. The outer folds that evaluate the procedures therefore also informed that choice. The nested search does not protect that last comparison.
- The boosting L2 regularization value of 10 was the largest value offered in all five outer folds. The random-forest minimum leaf of 50 and the 200-tree setting were also at the edge of the values offered. A setting beyond those edges was not evaluated. The grids were not widened.
- Permutation importance, a September-exclusion sensitivity, and an engineered-feature comparison were added as separate, labeled analyses. They are not H1 or H2.

## Phase 4 integrity record

- Workbook SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.
- Partition file SHA-256 `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8`. The membership was regenerated from the Phase 2 rule (`grouped_split` on the identifier column, seed 20261130, NumPy 2.5.5) and matches the stored file. The file was not rewritten.
- The workbook loader reads the whole source workbook into memory and then keeps the development rows. Calibration and holdout rows are in memory briefly and are not returned, summarized, or analyzed. The partitions are separated after the read.
- The saturated unpenalized logit has a rank-deficient design (rank 68 of 71 columns) and a singular matrix. Sparse repayment categories make quasi-separation plausible, but no diagnostic that establishes separation was run, so separation is not reported.


## Phase 5 results

These are empirical results on the 6,000 validation accounts (1,330 defaults, prevalence 22.17%). The two frozen estimators (a random forest with 200 trees, depth 12, minimum leaf 50 and `max_features` 0.5, and an L2 expanded logit with `C = 0.1`) were refit on the 18,000 development rows. Every calibrator was fit on development out-of-fold predictions only. The selection rule, the tolerance and the cost scenarios were frozen before validation outcomes were read (`reports/calibration_protocol.json`, SHA-256 `d79b79b10bee70f0bdfbfec2e18532bdf065c3ff5e7bb8f62f6d18139dbc2c5f`).

| Candidate | Log loss | Brier | ROC AUC | Average precision | Intercept (offset) | Slope | ECE (10) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random forest, raw (selected) | 0.4276 | 0.1346 | 0.7868 | 0.5466 | -0.007 | 1.040 | 0.0199 |
| RF + logistic, mixed source | 0.4275 | 0.1346 | 0.7868 | 0.5466 | -0.008 | 1.014 | 0.0198 |
| RF + beta, mixed source | 0.4273 | 0.1346 | 0.7868 | 0.5466 | -0.009 | 1.014 | 0.0185 |
| RF + isotonic, mixed source | 0.4273 | 0.1346 | 0.7869 | 0.5356 | -0.010 | 0.994 | 0.0108 |
| RF + logistic, RF-specific source | 0.4275 | 0.1346 | 0.7868 | 0.5466 | -0.007 | 1.008 | 0.0198 |
| RF + beta, RF-specific source | 0.4275 | 0.1346 | 0.7868 | 0.5466 | -0.007 | 1.008 | 0.0198 |
| RF + isotonic, RF-specific source | 0.4281 | 0.1349 | 0.7862 | 0.5354 | -0.009 | 0.989 | 0.0093 |
| Expanded logit, raw | 0.4387 | 0.1368 | 0.7690 | 0.5354 | +0.003 | 1.017 | 0.0183 |
| Logit + logistic | 0.4387 | 0.1368 | 0.7690 | 0.5354 | +0.003 | 1.011 | 0.0183 |
| Logit + beta | 0.4383 | 0.1365 | 0.7690 | 0.5354 | +0.001 | 1.009 | 0.0137 |
| Logit + isotonic (benchmark selection) | 0.4360 | 0.1366 | 0.7675 | 0.5280 | +0.001 | 0.994 | 0.0106 |

- **Selection.** The criterion is validation log loss with a pre-specified tolerance of 0.0005 nats, preferring the simplest method inside it. All seven random forest candidates lie within 0.00076 nats of one another. The rule selects **no calibration** for the random forest. For the expanded logit benchmark it selects isotonic regression (log loss 0.4360 against 0.4387).
- **Raw random forest calibration.** Mean prediction 0.2226 against prevalence 0.2217. Observed-to-expected 0.996 (interval 0.954 to 1.036). The fixed-offset intercept is -0.007 and the joint slope 1.040 (interval 0.975 to 1.108), which includes one. There is no evidence of systematic over- or underestimation or of mis-dispersion. The ten-bin ECE of 0.0199 sits above the 0.0118 that sampling noise alone produces for exactly calibrated predictions, and it depends on the binning.
- **Family-matched versus mixed-family source.** No measurable difference. The random-forest-specific source is a post-Phase-4 amendment and is not a prospectively specified comparison.
- **Discrimination.** The logistic and beta maps are strictly increasing and leave AUC unchanged. Isotonic regression collapses the probabilities to 62 to 73 distinct values and lowers average precision. For the logit it lowers AUC by 0.0015 (interval excludes zero).
- **H3.** The selected random forest candidate is the raw probability, so the pre-specified comparison is not applicable and H3 was not demonstrated. No calibrated random forest candidate lowers realized cost distinguishably in any of the four hypothetical cost scenarios (L:C of 1:1, 2:1, 5:1, 10:1). The costs are hypothetical decision costs, not LGD or EAD estimates.
- Intervals are paired bootstrap percentile intervals conditional on the fixed predictions. The selected candidate's validation metrics are post-selection and are not an independent performance estimate. See `reports/probability_calibration.md`.

## Phase 5 amendments to the prospective design

- A second calibration source, the Phase 4 random forest out-of-fold predictions, was added after Phase 4 to reduce family mismatch with the final random forest. It is a post-Phase-4 methodological amendment and is not a prospectively specified comparison. Matching the family does not remove the difference between out-of-fold models trained on 14,400 rows and the refit trained on 18,000.
- The isotonic output bound (`1e-3`), the logistic and beta bounds and the selection tolerance (0.0005 nats) are numerical conventions fixed before validation outcomes were read. They are not optimized.
- Three descriptive additions were made after the validation run and do not enter selection: the simulated ECE of exactly calibrated predictions, the H3 comparison for the logit benchmark candidates, and a decomposition of the expected-versus-realized cost gap.
- The H3 comparison across non-selected candidates is descriptive and uncorrected for multiplicity.

## Phase 5 integrity record

- Approved checkpoint `c2d4d7e`, workbook SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`, partition SHA-256 `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8` and out-of-fold predictions SHA-256 `f56b8d99c714dbf637effac6727a36f580151c7c077be220fef4215fc638b106` were verified before the study ran. The partition file and the out-of-fold artifact were not modified.
- The random forest refit reproduces the stored Phase 4 development refit exactly (apparent log loss difference 0.0). The fitted estimators are not persisted.
- Holdout rows are dropped when the workbook is loaded and are never indexed by any analytical function. The workbook is read whole into memory before the rows are dropped, as in earlier phases.
- Account-level validation probabilities, outcomes and isotonic knots are under the gitignored `artifacts/` directory.

## Phase 6 results

These are exploratory, descriptive results on the 6,000 validation accounts, computed from the predictions saved in Phase 5 (no refit, no reselection). The evaluation protocol was frozen before any economic result was computed (`reports/final_evaluation_protocol.json`, SHA-256 `ed4d50d91ea378e773675672aec461ff0f79af01c93590a041c1fc09b3926c2b`). Costs are hypothetical scenario inputs: L is the cost of accepting an account that defaults and C is the cost of rejecting one that would not, with C = 1. The data contain no loss given default or exposure at default.

- **Decision rule.** Accepting minimizes expected cost exactly when `p <= C / (L + C)`. At L = C the threshold is 1/2. The threshold falls from 0.667 at 0.5:1 to 0.048 at 20:1, and the primary random forest accepts 93.3% and 5.7% of validation accounts at those ratios.
- **H4.** The economic rule and the 0.5 cutoff coincide at 1:1 (zero changed decisions) and differ for 266 (0.5:1) to 4,992 (20:1) of 6,000 accounts at the other ratios. Disagreement is a different question from cost: the realized cost of the economic rule is below that of the 0.5 cutoff, with a paired 95% interval above zero, at the nine ratios other than 1:1.
- **Benchmarks.** The economic rule has a lower realized cost than accept-all, reject-all and the development-selected constant policy at all ten ratios (the interval against the constant policy is above zero at every ratio).
- **Value of information.** The model-implied value is nonnegative by construction and largest at 3:1 among the ten ratios. The realized value against the constant policy is reported separately and is not forced to be nonnegative.
- **Random forest versus logit.** The random forest is cheaper than the isotonic logit benchmark at 3:1 and above (interval above zero) and indistinguishable at 0.5:1 to 2:1. The isotonic benchmark accepts no accounts at 20:1.
- **Capacity.** A maximum capacity of 25%, 50% or 75% binds in 17 of 30 ratio-capacity pairs. A mandatory quota is reported separately because it can force accounts with positive incremental cost.
- **Calibration sensitivity.** The four existing recalibrators change at most 107 of 6,000 decisions at any ratio. Log-odds shifts of up to 0.25 change up to 758. A shift is exactly a rescaling of the cost ratio.
- **Fairness.** A descriptive audit by SEX, AGE, EDUCATION and MARRIAGE (`reports/fairness_assessment.md`). It makes no claim about intent or compliance and implements no group-specific threshold. Acceptance rates, error rates and calibration are reported by group with intervals. Five of 14 reportable groups have a group calibration-discrepancy interval that excludes zero (the two small undocumented-code EDUCATION groups, where the model overstates risk by about 11 to 15 percentage points on 63 and 75 accounts; AGE 30-39; and MARRIAGE married and single). These intervals are unadjusted and the groups within an attribute are not independent.
- Intervals are paired account bootstrap percentile intervals (1,000 replicates), conditional on fixed predictions, unadjusted for multiplicity. The only pre-specified inferential comparisons are the six holdout comparisons in the manifest. See `reports/economic_decisions.md`.

## Phase 6 amendments to the prospective design

- Thresholds are fixed analytically from the cost ratio. No single ratio and no validation-estimated threshold is selected. Validation cost-minimizing cutoffs are reported only as exploratory hindsight comparisons.
- Every analysis on the validation sample is exploratory because the validation outcomes and four scenarios were examined in Phase 5. The original H4 is preserved verbatim in the manifest.
- Added after the freeze (descriptive): the default rate among the accounts that change under H4 against the break-even rate, and the capacity shadow price and marginal account. A sign error in a field recording the cost ratio equivalent to a log-odds shift was corrected before any report was generated.
- Details: `docs/research_protocol.md` section 15.

## Phase 6 integrity record

- Approved checkpoint `a020008`. All input digests (workbook, partition, development out-of-fold predictions, validation predictions, isotonic knots, Phase 5 results) were verified before the study ran, and the frozen protocol digest is verified on every run.
- Phase 6 reproduces the stored Phase 5 scenario costs exactly (maximum absolute difference 0.0), and the saved validation outcome vector equals the authorized validation frame.
- The holdout was not scored or read in Phase 6 (it was scored once, afterwards, in Phase 7). Account-level predictions, outcomes and demographic values are not written to any tracked file.

## Phase 7 results

The headline results are in the research overview above. Details are in `reports/final_evaluation.md`, `reports/research_summary.md` and `reports/model_card.md`.

- **Evidence classes.** Only the six confirmatory comparisons are inferential. Predictive intervals, calibration, ten-ratio economics and the fairness audit on the holdout are descriptive. Development cross-validation decided H1 and H2, and the validation sample was already examined.
- **Descriptive economics.** At all ten frozen ratios (0.5:1 to 20:1) the report gives the threshold, acceptance rate, accepted and rejected counts, accepted-set default rate, false accepts and rejects, realized and expected cost, and cost against accept-all, reject-all, the constant policy, the 0.5 cutoff and the isotonic logit rule. No ratio is preferred and no threshold was tuned. The economic rule has a lower realized cost than the 0.5 cutoff at every ratio except 1:1, where the rules coincide (every paired interval excludes zero). Its point estimate is also below the development constant policy (which is reject-all from 5:1 upward) at every ratio, but those intervals include zero at 15:1 and 20:1, where the saving is small.
- **Fairness.** The frozen audit was applied unchanged, with the validation-count reference rule, and compared with validation. The audit is descriptive. It does not infer intent, assess compliance, or use a group-specific threshold.
- **Calibration.** Mean predicted 0.2213 against prevalence 0.2225. ECE 0.0089 is below the 0.0116 that exactly calibrated predictions would show from sampling noise alone.

## Phase 7 amendments and clarifications

- **Bootstrap precision.** The confirmatory bootstrap was raised from 2,000 to 20,000 replicates before the holdout was scored (`reports/bootstrap_precision_amendment.json`, digest `f6caa2ac60fa44f36715277aa75e3b20b8691dc7902de70681dc36f3460421a0`). The six comparisons, comparators, ratios, family-wise level, resampling unit, interval type and seed are unchanged. The first 2,000 replicates reproduce the original specification, and all six verdicts agree with it.
- **Phase 6 clarifications.** Three documentation points were corrected before the holdout was touched, none an implementation error: where the cost of an error falls (near-threshold accounts flip most often, far accounts cost more when wrong), the capacity shadow price as the upper end of a dual interval with a separate discrete expansion value, and the reversal of the H4 saving direction when L < C (`docs/research_protocol.md` section 16.1).
- The original manifest `reports/final_evaluation_protocol.json` is unchanged (file SHA-256 `b9b280502daa744e92a220fd7a024bc0637941000c7561716e0bfc072eae66b0`).

## Phase 7 integrity record

- Approved checkpoint `ff71e11`, evaluated at `757731c` with a clean working tree. Every pinned input digest, the manifest, the amendment and the dependency lock were verified before predictions were made. The frozen models reproduced the apparent development log loss, the validation predictions (largest difference 2.5e-14) and the isotonic knots to the 1e-9 tolerance.
- Predictions were checksummed before the outcomes were read. The evaluation receipt digest is `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`.
- Regenerating the predictions from the frozen artifacts agrees to 2.2e-16, and recomputing the result from the stored arrays equals the stored result.
- Account-level predictions, identifiers, demographic records and outcome arrays are gitignored. No model was changed in response to the holdout results.

## Execution environment note

Under the command sandbox of the development environment, the nested-study pytest test first crashed with a segmentation fault. The same test and the full suite passed when run outside that sandbox. After the worker cap was added, the sandboxed run instead failed because joblib's loky backend could not count physical cores and its warning was raised as an error by pytest. With the core count taken from the worker limit (`LOKY_MAX_CPU_COUNT`, set for the process only when unset), the full suite passed both inside and outside the sandbox. These observations do not establish the root cause of the original segmentation fault. No operating-system setting was changed. The estimators cap workers at two, and the stored out-of-fold probabilities were reproduced under that cap for one outer fold of each family.
