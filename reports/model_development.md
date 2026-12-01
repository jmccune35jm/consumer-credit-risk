# Development-sample model comparison

Development partition only. Validation and holdout outcomes were not read. No calibrator was fit.

## 1. Executive summary

The development partition has 18,000 accounts and a default prevalence of 22.1%. Every probability below is an outer-fold prediction: the row was excluded from preprocessing, from the estimator, and from the inner search that chose that fold's hyperparameters.

Out-of-fold logarithmic loss is 0.5277 for the intercept, 0.5154 for the limit-only logit, 0.4382 for the expanded logit, 0.4280 for the random forest, 0.4286 for gradient boosting, and 0.4285 for the nested nonlinear procedure. H2, expanded minus limit, changes logarithmic loss by -0.0772 (percentile interval -0.0829 to -0.0713). H1, nested procedure minus expanded logit, changes logarithmic loss by -0.0096 (percentile interval -0.0119 to -0.0072).

The procedure carried forward for calibration is `nested_nonlinear`, the primary candidate for Phase 5. The expanded regularized logit stays as a secondary benchmark. The final choice between those two compares pooled outer-fold logarithmic loss. The nested search protects the family and hyperparameter choice inside each training fold, but it does not protect this last comparison, so the outer folds that evaluate the procedures also informed which one was carried forward. The nested procedure has the lower fold loss in 5 of 5 outer folds. A tie would keep the expanded logit.

## 2. Specifications

The Bernoulli contribution of one account is `y ln p + (1 - y) ln(1 - p)`. The sample is not reweighted, and no synthetic minority rows are added. The intercept-only maximum likelihood estimate on a training fold is the fold prevalence: the score `k / p - (n - k) / (1 - p)` is zero at `p = k / n`.

Model 1 is an unpenalized logit on `LIMIT_BAL` alone. The out-of-fold fit standardizes the limit with the training-fold mean and population standard deviation. Standardization does not change the unpenalized fitted probabilities. The reported odds ratio uses a separate development-sample fit in units of NT$100,000.

Model 2, the H2 expanded logit, uses the credit limit, the six repayment-status codes, the six statement balances, and the six payment amounts. Status codes are indicators. The reference category is documented pay duly, code -1, when that code is in the fitting fold. A code that is absent from the fitting fold and present in the prediction fold stays in the sample and is coded as the reference. The predictive specification is L2-penalized. `C` is chosen by inner logarithmic loss from 0.01, 0.1, 1, 10, and 100. Penalized coefficients are not given Wald intervals.

Model 3 is a random forest on the same expanded design. The grid has eight entries covering 200 or 400 trees, depth 4, 8, 12, or unrestricted, minimum leaf size 20 or 50, and feature subsampling `sqrt` or one half.

XGBoost was not fit. The PyPI releases that support macOS 12 arm64 and Ubuntu's manylinux x86_64 interpreter require nvidia-nccl-cu12 on Linux. That dependency is an NVIDIA GPU collective library of about 336 MB. The gradient-boosting specification uses scikit-learn histogram gradient boosting. The prospective protocol called for one nonlinear ensemble and did not name an implementation. Fitting two families and a nested procedure that chooses between them, and using histogram gradient boosting in place of XGBoost, are methodological amendments made after the prospective design. They are not part of it. The boosting grid has eight entries covering depth 3 or 5, learning rate 0.05 or 0.1, 100 or 200 rounds, L2 regularization 1 or 10, and column subsampling 0.8 or 1. Early stopping is off, so the inner search, rather than an internal validation slice, chooses the number of rounds. The minimum leaf size is fixed at 20.

H1 compares the expanded logit with each pre-specified nonlinear family and with the nested procedure that picks the family inside the outer training fold. The family-specific out-of-fold scores are honest for those pre-specified families. Picking the family with the better out-of-fold score after seeing both scores would reuse the evaluation rows. The nested score does the selection inside the training fold. Equal inner losses keep the random forest.

## 3. Cross-validation

Outer cross-validation is stratified 5-fold, shuffled with seed 20261130. Inner selection is stratified 3-fold. The same outer folds are used for every specification. Folds are stratified rows. The account identifier is unique and is not a person key, so person-level dependence is not blocked. The fold losses are not treated as independent draws and are not entered in a t-test.

## 4. Out-of-fold performance

| Model | Log loss | Brier | ROC AUC | Average precision | Fold log-loss SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| `intercept` | 0.5277 | 0.1719 | 0.4999 | 0.2206 | 0.0002 |
| `limit_logit` | 0.5154 | 0.1676 | 0.6159 | 0.2980 | 0.0043 |
| `expanded_logit` | 0.4382 | 0.1367 | 0.7643 | 0.5340 | 0.0082 |
| `random_forest` | 0.4280 | 0.1342 | 0.7798 | 0.5502 | 0.0078 |
| `gradient_boosting` | 0.4286 | 0.1342 | 0.7777 | 0.5541 | 0.0077 |
| `nested_nonlinear` | 0.4285 | 0.1342 | 0.7783 | 0.5534 | 0.0079 |

Average precision is the step-wise sum of `(R_k - R_{k-1}) P_k` over distinct score thresholds, as in scikit-learn. Accounts with the same score enter the ranking together. An earlier version of the average-precision function broke ties by row order. The pooled and per-fold values were recomputed from the saved out-of-fold probabilities, and the logarithmic loss, Brier score, ROC AUC, and cutoff counts reproduced to within 1e-12. Pooled average precision, earlier value to corrected value: `intercept` 0.221224 to 0.220567, `limit_logit` 0.298093 to 0.297951, `expanded_logit` 0.534044 to 0.534044, `random_forest` 0.550213 to 0.550212, `gradient_boosting` 0.554119 to 0.554101, `nested_nonlinear` 0.553442 to 0.553432. The sensitivity analyses did not save their predictions, so their average precision is withheld (4 blocks) rather than reported under the earlier tie handling. The pooled intercept-only ROC AUC can differ slightly from 0.5. Each outer fold predicts its own training-fold prevalence, so the constant score differs a little between folds. Within one fold the scores are tied and the AUC is exactly 0.5. After pooling, accounts from folds with a higher constant score rank above accounts from folds with a lower one, and that ordering carries only the small differences between fold prevalences. It is not information about individual accounts.

Fold logarithmic losses.

| Fold | `intercept` | `limit_logit` | `expanded_logit` | `random_forest` | `gradient_boosting` | `nested_nonlinear` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5280 | 0.5209 | 0.4470 | 0.4378 | 0.4374 | 0.4378 |
| 1 | 0.5276 | 0.5130 | 0.4340 | 0.4213 | 0.4212 | 0.4212 |
| 2 | 0.5276 | 0.5125 | 0.4262 | 0.4200 | 0.4205 | 0.4200 |
| 3 | 0.5276 | 0.5190 | 0.4436 | 0.4342 | 0.4345 | 0.4345 |
| 4 | 0.5276 | 0.5114 | 0.4400 | 0.4266 | 0.4293 | 0.4293 |

At a cutoff of 0.5 the following counts are descriptive. The cutoff is not a selection rule and is not an economic threshold. `expanded_logit` predicts 2,026 defaults, accuracy 82.1%, sensitivity 34.9%, specificity 95.4%, precision 68.4%, F1 0.4622. `random_forest` predicts 2,014 defaults, accuracy 82.0%, sensitivity 34.6%, specificity 95.4%, precision 68.2%, F1 0.4591. `gradient_boosting` predicts 2,057 defaults, accuracy 82.1%, sensitivity 35.3%, specificity 95.3%, precision 68.2%, F1 0.4652. `nested_nonlinear` predicts 2,048 defaults, accuracy 82.1%, sensitivity 35.1%, specificity 95.3%, precision 68.1%, F1 0.4635.

## 5. H2. History beyond the credit limit

### The expanded logit minus the limit-only logit

A negative loss difference means the expanded logit assigns higher Bernoulli likelihood.

- logarithmic_loss: difference -0.0772, percentile interval -0.0829 to -0.0713, relative to the reference score -15.0%.
- brier_score: difference -0.0309, percentile interval -0.0333 to -0.0285, relative to the reference score -18.4%.
- roc_auc: difference +0.1484, percentile interval +0.1380 to +0.1581, relative to the reference score 24.1%.

## 6. H1. Nonlinear ensembles against the expanded logit

### Random forest minus expanded logit

A negative loss difference means the forest assigns higher Bernoulli likelihood.

- logarithmic_loss: difference -0.0102, percentile interval -0.0128 to -0.0076, relative to the reference score -2.3%.
- brier_score: difference -0.0025, percentile interval -0.0033 to -0.0017, relative to the reference score -1.8%.
- roc_auc: difference +0.0156, percentile interval +0.0106 to +0.0206, relative to the reference score 2.0%.

### Gradient boosting minus expanded logit

A negative loss difference means the boosting model assigns higher Bernoulli likelihood.

- logarithmic_loss: difference -0.0096, percentile interval -0.0118 to -0.0073, relative to the reference score -2.2%.
- brier_score: difference -0.0025, percentile interval -0.0032 to -0.0017, relative to the reference score -1.8%.
- roc_auc: difference +0.0134, percentile interval +0.0089 to +0.0178, relative to the reference score 1.8%.

### Nested nonlinear procedure minus expanded logit

This is the comparison that includes family selection inside each training fold.

- logarithmic_loss: difference -0.0096, percentile interval -0.0119 to -0.0072, relative to the reference score -2.2%.
- brier_score: difference -0.0024, percentile interval -0.0032 to -0.0017, relative to the reference score -1.8%.
- roc_auc: difference +0.0140, percentile interval +0.0095 to +0.0185, relative to the reference score 1.8%.

Folds selecting each family, by inner logarithmic loss: random_forest 2, gradient_boosting 3. Tie break: random_forest when the inner losses are equal.

These intervals resample accounts while holding the generated probabilities fixed, so they are conditional on those predictions. They do not repeat training or hyperparameter search, and they do not widen the interval for person-level or calendar dependence. They may therefore understate the full uncertainty, and their actual coverage is not known. Development cross-validation does not establish performance on a later book.

## 7. Unpenalized coefficients

Maximum likelihood estimates below use the whole development sample. They are a reading of the fitted logit, not the out-of-fold score. A Wald interval is reported only when the fit converged, every coefficient and standard error is finite, no coefficient exceeds 15 in absolute value, no standard error exceeds 10, and the design condition number is below 1e8. Those rules guard against a singular design and against very large coefficients. They do not test for separation. A large coefficient is a heuristic flag, and a singular matrix is a statement about the rank of the design. None of this is a claim that the retained coefficients are causal.

Limit-only logit: converged True, design rank 2 of 2 columns, rank deficient False, condition number 4.0, large-coefficient flag False, separation not established (no formal test was run), Wald intervals reported True. LIMIT_BAL per NT$100,000: odds ratio 0.7231 (interval 0.7004 to 0.7465).

Saturated expanded logit: converged False, design rank 68 of 71 columns, rank deficient True, condition number 1115394536529524352.0, large-coefficient flag not available, separation not established (no formal test was run), Wald intervals reported False. The design is rank deficient, so the unpenalized maximum likelihood estimate is not identified. Sparse repayment categories make quasi-separation plausible, but no diagnostic that establishes it was run. The optimizer reported: Singular matrix.

Reduced financial logit: converged True, design rank 14 of 14 columns, rank deficient False, condition number 440.4, large-coefficient flag False, separation not established (no formal test was run), Wald intervals reported True. LIMIT_BAL per NT$100,000: odds ratio 0.7984 (interval 0.7670 to 0.8311); mean statement per NT$10,000: odds ratio 1.0313 (interval 1.0227 to 1.0401); mean payment per NT$10,000: odds ratio 0.7043 (interval 0.6468 to 0.7669); PAY_0=-2 versus -1: odds ratio 0.8756 (interval 0.7385 to 1.0381); PAY_0=0 versus -1: odds ratio 0.5479 (interval 0.4840 to 0.6202); PAY_0=1 versus -1: odds ratio 1.9060 (interval 1.6706 to 2.1747); PAY_0=2 versus -1: odds ratio 8.0007 (interval 6.8568 to 9.3354); PAY_0=3 versus -1: odds ratio 9.4405 (interval 6.8149 to 13.0778). The remaining terms are in the machine-readable result.

Exploratory financial logit: converged True, design rank 6 of 6 columns, rank deficient False, condition number 25.0, large-coefficient flag False, separation not established (no formal test was run), Wald intervals reported True. LIMIT_BAL per NT$100,000: odds ratio 0.8485 (interval 0.8183 to 0.8798); documented delay months: odds ratio 1.6383 (interval 1.6001 to 1.6774); average utilization per 10 percentage points: odds ratio 0.9995 (interval 0.9873 to 1.0119); statement slope per NT$1,000 per month: odds ratio 1.0069 (interval 1.0022 to 1.0116); payment slope per NT$1,000 per month: odds ratio 0.9816 (interval 0.9699 to 0.9934).

In the exploratory logit, the estimated conditional association of average utilization with the log odds of default is close to zero (odds ratio 0.9995, interval 0.9873 to 1.0119), and the interval includes the null value of 1. That describes this specification and sample. It does not show that utilization is unrelated to default.

Credit limit per NT$100,000, six-month mean statement and mean payment per NT$10,000, and September repayment-status indicators against pay duly. This specification is an interpretation aid. It is not the H2 feature set.

Credit limit per NT$100,000, documented delay months, average utilization per 10 percentage points, and statement and payment slopes per NT$1,000 per month. The prior-statement ratio is omitted here because some denominators are not positive. The predictive exploratory specification handles that ratio inside each training fold.

## 8. Permutation importance

Importance is the increase in outer-test logarithmic loss after permuting one raw column. Dummy columns that belong to one status variable are moved together because the raw code is permuted before the training-fold design is applied. Adjacent statement balances are highly correlated, so a modest increase can mean the signal is shared rather than absent.

| Column | Mean log-loss increase | SD |
| --- | ---: | ---: |
| `PAY_0` | 0.0712 | 0.0106 |
| `PAY_2` | 0.0105 | 0.0046 |
| `LIMIT_BAL` | 0.0074 | 0.0022 |
| `PAY_AMT1` | 0.0050 | 0.0021 |
| `BILL_AMT1` | 0.0039 | 0.0007 |
| `PAY_3` | 0.0039 | 0.0015 |
| `PAY_AMT2` | 0.0033 | 0.0011 |
| `PAY_AMT3` | 0.0021 | 0.0012 |
| `PAY_4` | 0.0016 | 0.0012 |
| `PAY_AMT4` | 0.0014 | 0.0009 |
| `PAY_5` | 0.0011 | 0.0007 |
| `PAY_6` | 0.0011 | 0.0009 |

## 9. Temporal sensitivity

September repayment status, September statement balance, and the September payment are removed. The outer folds stay the same. The nonlinear family in each fold is the family the primary inner search selected; its hyperparameters are retuned on the reduced columns. This does not identify whether the September status is fixed before the label. Out-of-fold logarithmic loss is 0.4631 for the retuned logit and 0.4551 for the frozen-family nonlinear model. The primary expanded logit, which keeps the September columns, has logarithmic loss 0.4382. The logit difference, sensitivity minus primary, is +0.0250.

## 10. Exploratory financial features

This specification is not H1 or H2. It uses the limit, September status, documented delay months, average utilization, statement and payment slopes, the six-month mean payment, and the September-over-August payment ratio. Undefined ratios are median-imputed from the training fold and marked with a missing indicator. Average utilization is the only utilization summary, so the mean, the maximum, and the September ratio are not entered together. Raw monthly statements and payments are not in this specification. Out-of-fold logarithmic loss is 0.4382 for the retuned logit and 0.4273 for the frozen-family nonlinear model. The primary expanded logit, which keeps the September columns, has logarithmic loss 0.4382. The logit difference, sensitivity minus primary, is +0.0000.

## 11. Calibration handoff

`nested_nonlinear` is the primary candidate for Phase 5, and `expanded_logit` is retained as a secondary benchmark. Phase 5 should fit candidate calibrators on the out-of-fold probabilities of `nested_nonlinear` and apply them to a development-sample refit. The refit selected by a fresh inner search is `random_forest` with parameters `{'n_estimators': 200, 'max_depth': 12, 'min_samples_leaf': 50, 'max_features': 0.5}`. The out-of-fold probabilities of the nested procedure come from fold-specific family selection (fold 0 random_forest, fold 1 gradient_boosting, fold 2 random_forest, fold 3 gradient_boosting, fold 4 gradient_boosting), whereas the development refit selected `random_forest` once. A calibrator is fit on the former and applied to the latter, so the two probability distributions are not produced by one fixed estimator. Phase 5 must account for that difference when it fits and evaluates calibrators. Its apparent in-sample logarithmic loss is 0.3982. The out-of-fold logarithmic loss of the same procedure is 0.4285. Out-of-fold probability deciles are q10 0.0653, q25 0.0975, q50 0.1504, q75 0.2569, q90 0.5610. In-sample probability deciles are q10 0.0588, q25 0.0950, q50 0.1521, q75 0.2555, q90 0.5434. The apparent in-sample loss is the fit of the development refit to the same rows. It is not a selection score. Candidate calibrators use the out-of-fold probabilities. Validation scores, when they are produced, come from this development refit.

## 12. Limitations

The accounts are a 2005 Taiwanese extract with an unknown sampling fraction. A unique account identifier is not a unique person. Every account shares the same calendar window, so the holdout that a later phase will score is not an out-of-time test. The outcome is next-month default, and the source page does not define a days-past-due cutoff inside that month. September fields are the history closest to the label.

Codes -2 and 0 remain unverified. They are separate indicators, not points on a delay scale. The credit limit is not exposure at default. No loss given default is estimated. Demographic columns and the identifier are not in any primary design. Associations in the coefficients are conditional on the other included columns. They are not causal effects.

The bootstrap and the fold ranges understate uncertainty from retraining, from the hyperparameter grid, and from dependence across accounts. The grids are a documented modest design, not an exhaustive search. Histogram gradient boosting does not subsample rows.

Grid boundary. random_forest `min_samples_leaf` = 50 was the largest offered value (20, 50) in all 5 outer folds; random_forest `n_estimators` = 200 was the smallest offered value (200, 400) in all 5 outer folds; gradient_boosting `l2_regularization` = 10.0 was the largest offered value (1.0, 10.0) in all 5 outer folds. Each of these choices sits at an edge of the grid that was offered, so a setting beyond that edge was not evaluated and might have scored better. The grids were not widened after this was observed, and the grids are partial designs, not full factorials.

## 13. Integrity and execution notes

Workbook SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. Partition file SHA-256 `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8`. The partition membership was regenerated from the Phase 2 rule (`grouped_split` on the identifiers 1 through 30,000, seed 20261130) and matches the stored file exactly. The partition file was not rewritten.

The workbook loader reads the whole source workbook into memory and then keeps only the development rows. Rows of the calibration and holdout partitions are present in memory for that moment, are not returned, and are not summarized, scored, or analyzed. The separation of partitions is enforced after the read, not by reading less.

The stored study ran before a worker limit existed. Its random forest used `n_jobs=-1`, which uses every available core, and its OpenMP threads were not bounded. Estimators now cap workers at two, and `CREDIT_RISK_MAX_WORKERS` overrides that. A refit of outer fold 0 for the expanded logit, the random forest, and gradient boosting under the two-worker limit reproduced the stored out-of-fold probabilities to within 2.3e-16. Under the command sandbox of the development environment, the nested-study pytest test first crashed with a segmentation fault. The same test and the full suite passed when run outside that sandbox. After the worker cap was added, the sandboxed run instead failed because the joblib loky backend could not count physical cores and its warning was raised as an error by pytest. With the core count taken from the worker limit (`LOKY_MAX_CPU_COUNT`, set for the process only when unset), the full suite passed both inside and outside the sandbox. These observations do not establish the root cause of the original segmentation fault. No operating-system setting was changed.

## Reproduce

```bash
python -m credit_risk.models.report
```
