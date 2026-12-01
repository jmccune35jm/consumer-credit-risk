# Research protocol

Status: sections 1 to 12 are the prospective design. They were written after the switch to UCI dataset 350 and before any model was fit, and they are kept as written. Structural checks of the workbook are recorded in `docs/data_dictionary.md`. Section 13 records the Phase 4 execution and the amendments made after the design, section 14 records the Phase 5 execution and its amendments, and section 15 records the Phase 6 execution and its amendments. The statements in sections 1 to 12 are the design. They are not findings, and a later amendment does not rewrite them.

## 1. Research question and business objective

Among existing Taiwanese credit-card customers observed from April through September 2005, how should a probability of next-month default be built and then turned into a credit decision?

The statistical object is

    p(x) = P(Y = 1 | X = x)

at the September 2005 observation cutoff, for an account already in the book. The business object is a hypothetical decision to extend or maintain credit at that cutoff. The two are different. A model is selected for its out-of-sample probability score. A decision is selected by a stated cost. The holdout is not used for either choice.

The probability is not a claim about contemporary US lending, and it is not a probability for a new applicant.

## 2. Target variable and prediction horizon

`Y` is the workbook column `default payment next month`. The UCI record defines it as a binary default payment, with 1 for yes and 0 for no. The page does not state a days-past-due threshold inside that month. This protocol does not supply one.

The history used as inputs ends in September 2005. The horizon is the next month after that record. The file has no October date column. Defaults after that next month are outside the target, so the probability is not a lifetime probability of default.

The observed full-file codes are 0 and 1 only. That check is a schema fact. It is not a default rate for any partition, and it is not an estimated `p(x)`.

## 3. Unit of observation

The unit is one row of the workbook, an account identified by `ID`. Bureau trades, applications, and household members are not in the file. There is one row per identifier. The identifier runs through the integers 1 to 30,000 in that order. That sequence is a key. It is not a decision clock, and it is not evidence that each key is a distinct person.

## 4. Eligible population and sampling limitations

The eligible population is the 30,000 credit-card clients in this UCI extract. They are existing cardholders, not new applicants. Declined applicants are not a class in the file, and no reject-inference model will be added.

The UCI record describes customers' default payments in Taiwan and does not state how the 30,000 accounts were drawn from an issuer's book. A probability from this file is a probability for this extract. It is not a probability for Taiwanese cardholders as a national population, and it is not a probability for a later year or another market.

Every account carries the same April-September 2005 window. Accounts do not have distinct origination dates in the file.

## 5. Information available at the observation cutoff

The hypothetical decision is dated at the September 2005 statement cutoff, because the published history ends in that month and the target is the following month. Fields from April through September are treated as known at that cutoff. The file does not record the day on which each monthly status became known.

There is no column that is explicitly a post-cutoff measurement other than the target itself. September repayment status, the September bill, and the September payment are the latest inputs. They sit against the next-month label. The protocol keeps them in the history block because the UCI text places them in the history that precedes "next month." Their proximity to the outcome is a limitation in section 12. It is not a reason to drop them before a model exists.

## 6. Candidate predictors and prohibited variables

Demographics are excluded from every primary model. They are retained on the file for a later fairness audit. The audit attributes are `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE`. An audit that changes the primary predictors after seeing holdout outcomes is out of scope.

Primary models use one of two sets, both fixed before any fit.

Baseline, the static account characteristic:

- `LIMIT_BAL`, the credit limit in NT dollars.

Expanded, the baseline plus the six-month history:

- `LIMIT_BAL`
- repayment status `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`
- statement balances `BILL_AMT1` through `BILL_AMT6`
- payment amounts `PAY_AMT1` through `PAY_AMT6`

The published names skip `PAY_1`. That skip is in the file. It is not a column this project removed. The month attached to each history column is in `docs/data_dictionary.md`.

`LIMIT_BAL` is assigned by the issuer. It can already summarize underwriting information from before April 2005, including demographics and earlier behavior. The baseline is therefore "the limit, without the six observed months," not "the entire past of the account."

Prohibited as predictors in the primary models:

- `default payment next month` and any function of it
- `ID`, except as the grouping key for the partition
- `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE`

No other column is screened in or out in this phase. Associations with the target are not computed here. Undocumented codes in education, marriage, and repayment status stay as observed integers. They are not recoded and they are not treated as missing.

## 7. Data partitioning strategy

The workbook has no decision timestamp and no origination date. A chronological split is not identified by the file, and this study does not claim out-of-time validation. The shared calendar window also means a shock in 2005 is common to every partition. An absent timestamp is not treated as proof that accounts are exchangeable.

The assignment is `grouped_split` on `ID`, seed `20261130`, with the default 60/20/20 budgets. Every row of one identifier stays in one partition. The observed identifiers are unique, so each group has one row and the budgets fall on 18,000 development rows, 6,000 calibration rows, and 6,000 holdout rows. The permutation is reproducible at NumPy 2.5.5. It does not use the default indicator.

What the split does not do:

- It does not order accounts in time. File order and identifier order are the same, and neither is a clock.
- It does not establish that two rows are two people. One person with two account identifiers can land in two partitions. The file has no person key that would prevent that.
- It does not block dependence from the common month, from a shared household, or from a shared issuer policy.

The membership file is `artifacts/uci350_partition_indices.json`. It was written from the identifier column before any outcome count by partition. It is gitignored. It will not be redrawn in order to improve a metric.

Inside the development partition, model selection uses cross-validation. Folds of that cross-validation are grouped by `ID`. With unique identifiers, a grouped fold and a row fold coincide. The grouping rule stays in case a duplicate identifier appears in a later extract.

## 8. Model selection and calibration protocol

Four activities use four different products of the sample.

**Development cross-validation** selects the model and any hyperparameter. The score is logarithmic loss. The Brier score is reported with it. ROC AUC is reported and does not decide the selection. The candidates are an intercept-only Bernoulli model, a logit GLM, and one nonlinear ensemble. Hyperparameters of the ensemble, if it has any, are chosen inside this cross-validation. The calibration partition and the holdout are not read.

**Out-of-fold development predictions** are the fitting sample for candidate calibrators. Each prediction comes from a score that did not train on that development row. A calibrator fit on in-sample development scores is not a candidate. The candidate maps are a logistic recalibration and a monotone recalibration. Neither has been fit.

**Validation** selects the calibration approach and the economic policy. Scores on the validation rows are produced by refitting the selected model on the entire development sample and applying each candidate calibrator. The calibrators are not refit on validation. Model hyperparameters are not reopened. The comparison for the calibrator is probability-based decision quality under the stated hypothetical costs. The economic threshold is chosen on these same validation scores.

**Holdout** is used once, after the score, the calibrator, and the threshold are frozen. Its scores are produced by the same procedure used on the validation rows: the selected model refit on the entire development sample, then the calibrator that was fit on the development out-of-fold predictions. The holdout does not receive a model that was refit on validation, and it does not receive a calibrator that was fit on validation. It does not revise the hypotheses.

The development sample remains the fitting sample for the score. Development and validation are not pooled.

## 9. Evaluation metrics

Discrimination and the accuracy of probabilities are reported separately.

- Logarithmic loss, the selection score.
- Brier score.
- ROC AUC as a rank summary. Gini, defined as `2 * AUC - 1`, is the same information and will not be presented as a second result.
- A calibration intercept and slope, or a reliability table, on rows that did not fit the calibrator.

Accuracy at one half is not a selection metric.

## 10. Prospective hypotheses

These are questions. They are not findings. Each one names the sample that decides it. The holdout repeats the frozen comparison once and does not reverse it.

### H1. Nonlinear ensemble models improve out-of-sample discrimination relative to logistic regression

Both models use the expanded feature set from section 6. Demographics are in neither model.

Evaluation: inside the development cross-validation, compare the ensemble with the logit GLM on logarithmic loss. AUC is reported beside that comparison and does not decide it.

### H2. Historical repayment behavior, statement balances, and payment amounts add information beyond the credit limit

The baseline logit uses `LIMIT_BAL` only. The expanded logit uses the expanded set in section 6. Both exclude demographics. The history columns are already one row per account, so this comparison does not estimate a fold-wise aggregate.

Evaluation: development cross-validated logarithmic loss of the two logits. The comparison is the difference in that score. AUC may be reported and does not decide the hypothesis.

### H3. Probability calibration improves probability-based decision quality

Evaluation: on the validation partition, compare decisions from the uncalibrated development-refit probabilities with decisions from those probabilities after a calibrator fit on development out-of-fold predictions. The scoring procedure is the one in section 8, so the validation comparison is the comparison the holdout will repeat. Decision quality is the expected cost under the stated hypothetical loss and opportunity cost. Accuracy at one half is not the criterion.

### H4. Economic decision thresholds produce different credit decisions than a conventional classification threshold

Evaluation: on the validation partition, using the selected calibrated probability, compare the accept set under `p(x) <= C / (L + C)` with the accept set under `p(x) <= 1/2`. The result is the size of the symmetric difference of those sets, at more than one stated cost ratio. The threshold chosen for the reported decision is frozen before the holdout. `L` and `C` are scenario inputs. They are not estimated parameters, and they are not a loss given default.

## 11. Expected economic decision framework

Expected loss on a funded exposure is

    Expected loss = PD x LGD x EAD

when the three factors are separately defined.

This workbook identifies a binary next-month default indicator. That indicator is the only factor that can be modeled, and the model is a probability of the indicator conditional on the September 2005 information. It is not a through-the-cycle probability of default.

No recovery, charge-off amount, or loss-given-default field is in the file. `LIMIT_BAL` is the credit limit, not exposure at default. LGD and EAD will not be estimated. Later calculations that need them will take explicitly labeled hypothetical scenario inputs. Setting either factor to 1 is allowed only when the write-up names that choice as a scenario.

The constant-cost accept rule, for a loss `L > 0` on an accepted default and an opportunity cost `C >= 0` of declining a non-default, is

    p(x) <= C / (L + C).

The decision this rule represents is a hypothetical extension or maintenance of credit for an existing cardholder. It is not a reconstruction of the issuer's 2005 policy. Costs that vary with the account are a different problem. The project does not compute a regulatory capital ratio.

## 12. Known limitations and sources of bias

- The sample is a 2005 Taiwanese card extract. Market, product, and legal conditions have changed, and the file does not represent a contemporary US book.
- The sampling rule inside the issuer's portfolio is not stated on the UCI page. Selection into the 30,000 is unidentified.
- Cardholders who already have an account are a selected population relative to applicants.
- The outcome window is one month. Later defaults are labeled as non-defaults. There is no survival time and no censoring indicator to separate those cases from accounts that never default.
- There is no origination date. The holdout is not an out-of-time test. A change in 2005 that is common to all accounts is shared by every partition.
- Identifier uniqueness does not prove person uniqueness. The same person can appear under two keys and fall on both sides of the cut.
- `LIMIT_BAL` can embed demographics and behavior from before the observed window. Excluding `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` from the primary models does not remove that channel. Repayment status, bills, payments, and the limit can still proxy for those attributes. That residual proxy risk is a reason for a later audit. It is not a reason to put the demographic columns back into the primary score without a new protocol.
- September status is the closest history to the next-month label. The file does not say whether that status is fixed before the label is assigned.
- Repayment codes `-2` and `0`, education codes `0`, `5`, and `6`, and marriage code `0` are present and are not defined on the UCI page. Leaving them as integers avoids an invented legend. It also leaves their meaning unresolved.
- The documented repayment scale includes `9`, and the value `1` is in the legend, but `9` is absent from every status column and `1` is absent from `PAY_5` and `PAY_6`. Those are observed supports, not corrections.
- No empirical LGD or EAD will be reported. A hypothetical scenario is not an estimate.
- Class imbalance is visible in the full-file coding counts. Reweighting the Bernoulli likelihood would change the probability being estimated and is not part of the protocol. Costs belong in the threshold.

## 13. Phase 4 execution record and amendments

This section was added after Phase 4 ran. It is separate from the prospective design above. Everything in it is either an observed fact about the executed work or a recorded departure from sections 1 to 12.

### 13.1 What was executed

Development cross-validation on the 18,000 development accounts: an intercept-only model, an unpenalized limit-only logit, an L2 expanded logit, a random forest, histogram gradient boosting, and a nested procedure that chooses the nonlinear family inside each outer training fold. The selection score was logarithmic loss. The calibration and holdout partitions were not read by the fitting code, and no calibrator was fit. H3 and H4 are untested, and sections 8, 10, and 11 still describe the design for them.

### 13.2 Outcomes of H1 and H2 on development cross-validation

These are outcomes of the prospective comparisons, and they do not change the hypotheses.

- H2: out-of-fold log loss was 0.5154 for the limit-only logit and 0.4382 for the expanded logit, a difference of -0.0772 (percentile interval -0.0829 to -0.0713).
- H1: out-of-fold log loss was 0.4382 for the expanded logit and 0.4285 for the nested nonlinear procedure, a difference of -0.0096 (percentile interval -0.0119 to -0.0072). The nonlinear procedure had the lower loss in each of the five outer folds.
- The percentile intervals resample accounts with the predictions held fixed. They are conditional on those predictions and may understate the full uncertainty. Their coverage is not known.

### 13.3 Amendments to the design

1. Section 8 calls for one nonlinear ensemble. Phase 4 fit a random forest and a histogram gradient-boosting model and a nested selection procedure.
2. XGBoost was not fit. The releases that support macOS 12 arm64 and the Ubuntu manylinux x86_64 interpreter require `nvidia-nccl-cu12` on Linux, a 336 MB NVIDIA collective library. Histogram gradient boosting from scikit-learn replaced it.
3. Section 7 says folds are grouped by `ID`. The folds are stratified on the outcome. Identifiers are unique, so a grouped fold and a row fold coincide, and stratification is an addition that the protocol did not specify. Stratification is not a person-level grouping, and person-level dependence is not blocked.
4. Section 9 lists average precision among the reported rank summaries without a tie rule. The step-wise definition used by scikit-learn is the rule. A first implementation that broke ties by row order was corrected, and the affected aggregates were recomputed from the saved out-of-fold probabilities.
5. Permutation importance, a September-exclusion sensitivity, and an engineered-feature comparison were added as labeled analyses. They are not H1 or H2, and they did not change the prospective feature sets.
6. Estimators default to at most two workers, set by `credit_risk.resources`. The stored run used an unbounded random-forest worker count.

### 13.4 Reuse of outer-fold performance in the final choice

The nested search chooses the nonlinear family and its hyperparameters inside each outer training fold, so the outer test rows do not influence those choices. The final choice between the expanded logit and the nested procedure is a different step. It compared pooled outer-fold log loss, so the outer folds that evaluate the procedures also informed which one was carried forward. The nested procedure had the lower loss in each outer fold and the final choice is between two candidates, but the reuse is not removed and it is a source of optimism in the carried-forward score.

### 13.5 Grid boundary

The gradient-boosting L2 regularization value of 10 was the largest value offered in all five outer folds. The random-forest minimum leaf of 50 and 200 trees were also at the edge of the values offered in all five folds. A setting beyond those edges was not evaluated and might have scored better. The grids were not widened. They are partial designs, not full factorials.

### 13.6 Carried into Phase 5

The nested nonlinear procedure is the primary candidate. The expanded L2 logit is a secondary benchmark. The out-of-fold probabilities of the nested procedure come from fold-specific family selection: random forest in folds 0 and 2, gradient boosting in folds 1, 3, and 4. The full-development refit selected the random forest with 200 trees, maximum depth 12, minimum leaf 50, and `max_features` 0.5. Section 8 fits candidate calibrators on the out-of-fold probabilities and applies them to the refit. Those two sets of probabilities do not come from one fixed estimator, and Phase 5 has to consider that difference when it fits and evaluates the calibrators.

### 13.7 Integrity record

- Workbook SHA-256: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.
- Partition file SHA-256: `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8`, recorded here after Phase 4. No digest of this file was recorded before. The file's modification time precedes every Phase 4 artifact, its embedded workbook digest matches, and its membership was regenerated from the Phase 2 rule and matches exactly. The rule is `grouped_split` on the identifier column with seed 20261130 at NumPy 2.5.5. The file was not rewritten.
- The workbook loader reads the whole source workbook into memory and then restricts every analytical operation to the development rows. Calibration and holdout rows, including their outcome column, are in memory for that moment. They are not returned, summarized, scored, or analyzed. The separation is enforced after the read.
- The saturated unpenalized logit has a rank-deficient design (rank 68 of 71 columns) and a singular matrix. Sparse repayment categories make quasi-separation plausible, and it has not been established. The Wald intervals for that fit are withheld.
- In the exploratory logit, the estimated conditional association of average utilization with the log odds of default is close to zero (odds ratio 0.9995, interval 0.9873 to 1.0119), and the interval includes 1. That describes that specification and sample.
- The pooled intercept-only ROC AUC of 0.4999 differs slightly from 0.5 because each outer fold predicts its own training-fold prevalence. The constant score therefore differs between folds, and pooling orders accounts across folds by those small differences.
- Under the command sandbox of the development environment, the nested-study pytest test first crashed with a segmentation fault. The same test and the full suite passed when run outside that sandbox. After the worker cap was added, the sandboxed run instead failed because joblib's loky backend could not count physical cores and its warning was raised as an error by pytest. With the core count taken from the worker limit (`LOKY_MAX_CPU_COUNT`, set for the process only when unset), the full suite passed both inside and outside the sandbox. These observations do not establish the root cause of the original segmentation fault. No operating-system setting was changed.


## 14. Phase 5 execution record and amendments

This section was added after Phase 5 ran. It is separate from the prospective design in sections 1 to 12 and from the Phase 4 record in section 13. Everything in it is either an observed fact about the executed work or a recorded departure from sections 1 to 12.

### 14.1 What was executed

The two frozen estimators were refit on the 18,000 development rows: the random forest (200 trees, maximum depth 12, minimum leaf 50, `max_features` 0.5, no class weighting) and the expanded L2 logit (`C = 0.1`, selected in all five Phase 4 outer folds and not reselected). Candidate calibrators (identity, logistic on clipped log odds, isotonic regression, and monotone beta calibration) were fit on development out-of-fold predictions only. They were applied to scores of the 6,000 validation accounts, and the validation sample selected among them by logarithmic loss. The holdout was not evaluated and no holdout probability or outcome was computed.

The protocol (candidates, fitting methods, clipping conventions, selection criterion, tie-breaking rules, tolerance, bootstrap design and the four cost scenarios) was written to `reports/calibration_protocol.json` with its SHA-256 `d79b79b10bee70f0bdfbfec2e18532bdf065c3ff5e7bb8f62f6d18139dbc2c5f` before validation outcomes were read, and a later run refuses to proceed if the code no longer reproduces that digest.

### 14.2 Selection outcome

The selection tolerance of 0.0005 nats, fixed in advance, left all seven random forest candidates eligible, and the rule selected the identity (no calibration). For the expanded logit benchmark only isotonic regression was eligible. The selected random forest candidate's validation log loss is 0.4276, Brier 0.1346, AUC 0.7868. These are post-selection values and are not an independent estimate.

### 14.3 H3

H3 compares decisions from raw and calibrated probabilities under hypothetical costs. The selected random forest candidate is the raw probability, so the pre-specified comparison is not applicable in any of the four scenarios (L:C of 1:1, 2:1, 5:1 and 10:1), and H3 was not demonstrated. In a descriptive comparison of the 24 other random forest scenario comparisons, none lowers realized cost by an amount the 95% paired bootstrap interval distinguishes from zero. H4 is untested.

### 14.4 Amendments to the design

1. **Second calibration source (post-Phase-4 methodological amendment).** Section 8 fits candidate calibrators on the out-of-fold predictions of the selected model. Phase 4 selected the nested nonlinear procedure, whose out-of-fold predictions mix random forest and boosting folds, while the refit is a random forest. The Phase 4 random forest out-of-fold predictions were therefore added as a second source. It is not a prospectively specified comparison. Matching the family does not eliminate other differences between out-of-fold predictions (models trained on 14,400 rows) and the full-development refit (18,000 rows).
2. **Candidate maps.** Section 8 names "a logistic recalibration and a monotone recalibration". The monotone recalibration was implemented two ways, isotonic regression and monotone beta calibration (Kull et al., 2017), and the identity map was added as the no-calibration candidate. Which implementations to include was decided before validation outcomes were read, and the set was not changed afterward.
3. **Numerical conventions** fixed before validation outcomes were read: input clip 1e-6 for the log-odds maps, output clips of 1e-15 (identity), 1e-6 (logistic, beta) and 1e-3 (isotonic), parameter bounds of 30 (with non-negative slope and beta parameters), and a selection tolerance of 0.0005 nats. The isotonic bound follows development evidence: pooling of the development out-of-fold predictions ends in blocks of 7 to 11 accounts at exactly 0 and 2 to 6 at exactly 1.
4. **Descriptive additions after the validation run**, not used for selection: the simulated ECE of exactly calibrated predictions, the H3 comparison for the logit benchmark candidates, and a decomposition of the expected-versus-realized cost gap.

Section 8 requires that calibrators are not refit on validation and that the holdout is scored by the same procedure. Both were respected: no calibrator was fit on validation outcomes, and the holdout was not scored.

### 14.5 Limitations

- Bootstrap intervals are conditional on the fixed predictions and calibrators, assume independent accounts, and do not carry the uncertainty of the development fits or of the refit. Their coverage is not known.
- The selected candidate was chosen on the validation rows, so its validation metrics are optimistic. The tolerance is a convention, and the choice of no calibration reflects that the candidates are not distinguishable at this sample size.
- ECE depends on binning and has a positive noise floor.
- Cross-candidate H3 comparisons are descriptive and uncorrected for multiplicity. The costs are hypothetical decision costs, not estimates of loss given default or exposure at default.
- The data have no timestamp. Nothing here is an out-of-time validation or a statement about a future population.

### 14.6 Carried into Phase 6

The frozen model is the random forest above with no calibration. The expanded L2 logit is the secondary benchmark, with isotonic calibration as the benchmark calibrator under the same rule. The holdout is to be scored once, by refitting on the development sample and applying the selected calibrator that was fit on development out-of-fold predictions, after Phase 6 freezes the decision threshold.

### 14.7 Integrity record

- Approved checkpoint `c2d4d7e`. Workbook SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. Partition file SHA-256 `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8`. Development out-of-fold predictions SHA-256 `f56b8d99c714dbf637effac6727a36f580151c7c077be220fef4215fc638b106`. All were verified before the study ran and none was modified.
- The refit random forest reproduces the stored Phase 4 development refit exactly (apparent in-sample log loss difference 0.0).
- The workbook is read whole into memory, as in earlier phases. Holdout rows are dropped before any frame is returned and are never indexed by an analytical function.
- Account-level validation probabilities, outcomes and isotonic knots are under the gitignored `artifacts/` directory. No fitted estimator is serialized.

## 15. Phase 6 execution record and amendments

This section was added after Phase 6 ran. It is separate from the prospective design in sections 1 to 12 and from the records in sections 13 and 14. Section 10 (including the original H4) and section 11 are not rewritten. Everything below is either an observed fact about the executed work or a recorded departure from, or addition to, the design.

### 15.1 What was executed

The Phase 6 study uses the 6,000 validation accounts and the predictions that Phase 5 saved. No model was refit, no calibrator was refit or reselected, and the holdout was not scored or read. The primary model is the frozen uncalibrated random forest. The secondary benchmark is the expanded logit with its isotonic calibrator.

The evaluation protocol was frozen in `reports/final_evaluation_protocol.json` (SHA-256 `ed4d50d91ea378e773675672aec461ff0f79af01c93590a041c1fc09b3926c2b`, frozen 2026-12-01T03:32:38Z) before any economic result was computed. It records the cost grid, the dense grid, the threshold convention (accept when `p <= C / (L + C)`, ties accepted), the benchmark policies, the measures, the bootstrap design, the fairness definitions and groups, the capacity rule, the original H4 text and the holdout plan. A later run recomputes the digest and stops if it differs. Phase 6 also refuses to run if any input digest (workbook, partition, development out-of-fold predictions, validation predictions, isotonic knots, Phase 5 results and Phase 5 protocol) differs from the pinned value. The validation outcomes and the four Phase 5 scenarios had already been examined, so every Phase 6 analysis on the validation sample is exploratory and descriptive.

The cost ratios are L:C of 0.5, 1, 1.5, 2, 3, 5, 7.5, 10, 15 and 20 with C = 1, plus a geometric dense grid of 81 ratios from 0.5 to 20. The paired account bootstrap uses 1,000 replicates, percentile 95% intervals and seed `DEFAULT_SEED + 700`. Execution time was about 2 seconds after the inputs were loaded.

### 15.2 H4

Original H4 asks whether economic thresholds produce different decisions than a conventional threshold, judged by the size of the symmetric difference of the accept sets at more than one cost ratio. The two rules coincide at 1:1 (mathematically, since the threshold is exactly 1/2, and empirically, with zero changed decisions and zero cost difference). At the other nine ratios they differ for 266 (0.5:1) to 4,992 (20:1) of the 6,000 accounts. For L > C every changed account is accepted by the conventional rule and rejected by the economic rule, and for L < C the direction reverses. The realized-cost difference is a separate question. The paired interval for the realized reduction of the economic rule against the 0.5 cutoff lies above zero at all nine ratios other than 1:1. Those intervals are descriptive, unadjusted for multiplicity, conditional on fixed predictions, and computed on a sample that was already examined. The expected-cost difference is nonpositive by construction of the Bayes rule under the model's own probabilities and is not evidence about the model.

### 15.3 Other results

- The economic rule has a lower realized cost than accept-all and than reject-all at all ten ratios, and a lower realized cost than the development-selected constant policy at all ten, with the paired interval above zero at every ratio.
- The model-implied value of predictive information, `V = R0 - R1`, is nonnegative by construction (Jensen's inequality, with the model's mean probability as the prevalence). It is largest among the ten ratios at 3:1. The realized value against the development-selected constant policy is not forced to be nonnegative and is reported separately.
- The random forest has a lower realized cost than the isotonic logit benchmark, with an interval above zero, at 3:1 and every larger ratio in the grid, and the paired intervals include zero at 0.5:1 to 2:1. The benchmark's isotonic calibrator accepts no account at 20:1, and the uncalibrated logit under the same rule gives the same set of ratios.
- A maximum capacity of 25%, 50% or 75% binds in 17 of the 30 ratio-capacity pairs for the random forest. A binding maximum never adds an account with positive incremental expected cost. A mandatory quota is reported separately because it can force such accounts. Ties are ordered by a stable ascending sort, and the tie-neutral cost is reported where a capacity boundary splits a tied group.
- The four existing logistic and beta recalibrators change at most 107 of 6,000 decisions at any ratio. Log-odds shifts of up to 0.25 change up to 758. A shift is exactly equivalent to rescaling the cost ratio by its exponential. In accepted sets the random forest's observed default count is below its expected count at all ten ratios.
- The fairness audit (SEX, AGE, EDUCATION, MARRIAGE at 1:1, 2:1, 5:1 and 10:1) is reported in `reports/fairness_assessment.md`. It is descriptive, makes no claim about intent or compliance, and implements no group-specific threshold. Five of the 14 reportable groups have a calibration-discrepancy interval that excludes zero: the two small undocumented-code EDUCATION groups (63 and 75 accounts, risk overstated), AGE 30-39 (overstated), MARRIAGE married (understated) and MARRIAGE single (overstated). These intervals are unadjusted for multiplicity, and groups within an attribute partition one sample and are not independent.

### 15.4 Amendments and additions

1. **Threshold selection.** The roadmap text for Phase 6 said to choose the reported threshold on the validation partition. Phase 6 instead fixes the thresholds analytically from the cost ratio, `t = C / (L + C)`, and does not select a single ratio or threshold. Validation-estimated cost-minimizing cutoffs, and capacity thresholds, are reported only as exploratory hindsight comparisons and are not carried to the holdout. This departure was decided before any economic result was computed.
2. **Evidence status of the validation analyses.** Every economic analysis on the validation sample is exploratory. The only pre-specified inferential comparisons are the holdout family recorded in the manifest: the realized cost of the primary economic policy minus each of the 0.5 cutoff and the development-selected constant policy at 2:1, 5:1 and 10:1, with Bonferroni-adjusted 95% bootstrap intervals (2,000 replicates, seed `DEFAULT_SEED + 800`).
3. **Additions after the freeze.** Most of what the reports contain was specified in the frozen protocol, including the dense grid, the accepted-set calibration diagnostics, the near-threshold counts, the tie handling and tie-neutral cost, the mandatory quota, the in-sample hindsight labeling, the log-odds-shift equivalence and the score-association diagnostics. The following were added after the freeze. They are descriptive, were not used for any decision, and do not change a frozen element (the protocol digest is unchanged): (a) the observed default rate among the accounts whose decision changes under H4, compared with the break-even rate `C / (L + C)`; (b) the capacity shadow price, the marginal accepted probability and the cost ratio at which the marginal account is indifferent; and (c) sentences in the reports that summarize agreement between model-implied and realized comparisons, the expected-versus-realized cost check, and the uncalibrated-logit comparison, all generated from the stored results.
4. **Correction before reporting.** A field that records the cost ratio equivalent to a log-odds shift was first computed with the wrong sign (the shift scales the ratio by the exponential of the shift, not its reciprocal). It was found while drafting the report, before any report was generated, and a test now checks the equivalence against an independent recomputation.

### 15.5 Limitations

- The costs are hypothetical scenario inputs. The data contain no loss given default, exposure at default, income or profit, and no result is a profit, a loss rate or a recommended policy.
- The actions are hypothetical account-level actions on existing cardholders and the study makes no causal claim.
- The Bayes rule is optimal only for correct probabilities, constant costs and no portfolio dependence. Estimated probabilities are approximately calibrated. Accounts near the threshold are the most susceptible to small probability errors, while an incorrect decision farther from the threshold has a larger excess expected cost, \((L+C)|p-t|\).
- Intervals are conditional on fixed predictions, treat cardholders as independent, ignore post-selection effects of Phase 5 and are unadjusted for multiplicity.
- The isotonic benchmark is a step function, so comparisons with it at high ratios partly reflect the calibrator.
- The data are one 2005 snapshot of Taiwanese cardholders. Nothing here is an out-of-time validation.

### 15.6 Carried into Phase 7

The holdout is to be scored once, using the procedure recorded in `reports/final_evaluation_protocol.json`: verify digests, refit the frozen random forest and logit on the development rows, check agreement with the saved validation predictions to 1e-9 before touching the holdout, apply analytic thresholds only, and evaluate once without revising any frozen element.

### 15.7 Integrity record

- Approved checkpoint `a020008`, an ancestor of HEAD when the study ran. Workbook SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. Partition file SHA-256 `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8`. Development out-of-fold predictions SHA-256 `f56b8d99c714dbf637effac6727a36f580151c7c077be220fef4215fc638b106`. Validation predictions SHA-256 `c547f65cef903ef94486c8e0fbc05095c38103414c461467f45516e9d406e368`. Isotonic knots SHA-256 `772200aeba2a226710938118c9575165a43223f02224a152cb4bf6f821d492cc`. Phase 5 results SHA-256 `7dc78de930360715e7ed7e8734b35eaec667abd057fe4f639669eb1cd9c504b0`. All were verified before the study ran and none was modified.
- Phase 6 reproduces the stored Phase 5 realized and expected costs at the four Phase 5 scenarios exactly (maximum absolute difference 0.0). The saved validation outcome vector equals the authorized validation frame, and the Spearman correlation between the September repayment status and the primary probability is 0.444, which a misaligned row order would destroy.
- Re-running the Phase 5 runner rewrites the Phase 5 artifacts at the 1e-13 level, so Phase 6 pins the digests and does not re-run it.
- Account-level predictions, outcomes and demographic values stay under the gitignored `artifacts/` directory or in memory. The Phase 6 reports and the JSON contain aggregates only.

## 16. Phase 7 pre-evaluation record, clarifications and amendment

This section is written before the holdout is scored. It records everything that was fixed before any holdout prediction or outcome existed. The execution record of the evaluation is added below it afterwards (section 16.6). Sections 1 to 15 and `reports/final_evaluation_protocol.json` are not rewritten. A second, separate record file holds each change, so the frozen manifest keeps its original digest.

### 16.1 Erratum: three mathematical clarifications to Phase 6

Each item was checked against the implementation before the holdout was touched. All three were wording problems in the Phase 6 documentation and in two generated sentences. None was an implementation error, no decision, cost or interval changed, and the regenerated Phase 6 reports differ from the originals only in the corrected wording, the additive fields listed below and run metadata (timings and the recorded HEAD).

1. **Where the cost of an error falls.** The Phase 6 limitations said the cost of error was "concentrated near the threshold". That conflates two things. Accounts near the threshold are the most susceptible to small probability perturbations, because a small change flips their decision. A decision that is wrong at probability `p` costs `(L + C)|p - t|` in excess expected cost, so each flip near the threshold is cheap and a wrong decision far from it is expensive.
2. **Capacity shadow price.** For the maximum-capacity constraint the continuous relaxation has the optimal value `V(K)`, the sum of the `min(K, m)` smallest `delta_i = p_i(L + C) - C`, where `m` is the number of accounts with `delta_i <= 0`. Its dual price is nonnegative, is zero when the constraint is slack, and at an integer `K` is an interval `[max(0, -delta_(K+1)), -delta_(K)]`. The field `shadow_price` is the upper endpoint, the saving of the marginal accepted account. The discrete value of one more unit of capacity depends on the next eligible account and is a different number. Two additive fields now report it, `expansion_value` and `next_eligible_probability`. Existing fields are unchanged, and a test compares the reported price with the linear program and with brute force on constructed arrays.
3. **H4 direction.** Among accounts whose decision changes between the 0.5 cutoff and the economic rule, the realized saving has a direction that depends on the cost ratio. For `L > C` the threshold is below 0.5 and the changed accounts move from accept to reject, which saves cost when their observed default rate exceeds `t`. For `L < C` the changed accounts move from reject to accept, which saves cost when the rate is below `t`. The Phase 6 sentence stated only the first case.

Additive code change: `fairness_block` accepts a fixed reference-group mapping, which the holdout audit uses to apply the frozen reference rule (largest documented group by validation count) without using any holdout count. The default behavior is unchanged and the regenerated Phase 6 fairness report is identical to the earlier one except for the corrected sentences.

### 16.2 Integrity verification

The runner verifies, and refuses to run if any check fails: the approved checkpoint `ff71e11` is an ancestor of HEAD; the working tree is clean; the workbook, partition, development out-of-fold, validation prediction and isotonic knot digests equal the pinned values; the dependency lock and the major package versions match the recorded environment; the original manifest recomputes to the protocol digest `ed4d50d91ea378e773675672aec461ff0f79af01c93590a041c1fc09b3926c2b` and its file SHA-256 is `b9b280502daa744e92a220fd7a024bc0637941000c7561716e0bfc072eae66b0`. The refit models must reproduce the apparent development log loss, the saved validation predictions and the isotonic knots to 1e-9, and the holdout is not touched if they do not.

### 16.3 Bootstrap precision amendment

Recorded in `reports/bootstrap_precision_amendment.json` (digest `f6caa2ac60fa44f36715277aa75e3b20b8691dc7902de70681dc36f3460421a0`, file SHA-256 `260ee2ec865123f7215a31fe70bc2854193e1fb7c0429c05acd5834f76c9db5a`) before any holdout prediction existed. It changes one number: the confirmatory bootstrap uses 20,000 replicates instead of the 2,000 in the manifest. Everything else is preserved: the six comparisons and their comparators, the cost ratios 2:1, 5:1 and 10:1, the Bonferroni level `1 - 0.05/6`, the account resampling unit, the paired design, the percentile interval and the seed `DEFAULT_SEED + 800`. The replicates are drawn from one generator stream in batches, so the result does not depend on the batch size and the first 2,000 replicates equal the original specification. The reason is precision: the adjusted interval uses the 0.4167th and 99.5833rd percentiles, which at 2,000 replicates rest on about eight draws per tail.

### 16.4 Evaluation configuration and evidence classes

`reports/final_evaluation_configuration.json` (digest `53ed982b3d669d878d0800674fcc463da38a1e24ad66b0ed97d5582cfa156650`, file SHA-256 `c7e4213fe4acfb7f272dd792a6a85ed0e639d829b5fed0c05bb3b033f721c8a6`) fixes the frozen models, the metrics, the descriptive procedures and their seeds, the outputs and the order of operations (verify, predict, freeze and checksum predictions, only then reveal outcomes). The runner has a sealed outcome object that releases the holdout outcomes only for the frozen prediction file's SHA-256, and a guard that refuses a second evaluation. The receipt is written in two stages and carries its own digest.

Only the six frozen comparisons are inferential. Everything else on the holdout, including predictive intervals, calibration, ten-ratio economics and the fairness audit, is descriptive. Development cross-validation decided H1 and H2. H3 does not apply because the identity calibration was selected. A holdout result does not establish performance on a future period, because the holdout is a same-period random sample of the same snapshot.

### 16.5 Order of events

1. Pre-evaluation records and code committed at `757731c` (clean tree), after a rehearsal on the validation sample as a stand-in for the holdout. The rehearsal exercised the runner, the evaluate-once guard and artifact verification, and its results were discarded.
2. The runner verified every item in section 16.2. The frozen models reproduced the apparent development log loss exactly, the validation predictions to 2.5e-14 and the isotonic knots exactly.
3. The holdout features were loaded with the outcome column removed. Membership was verified. Predictions were written and their SHA-256 recorded in receipt stage 1.
4. The outcomes were released only against that digest and every result was computed. The receipt was completed in stage 2.

### 16.6 Execution record

Executed once on 2026-12-01 (UTC), 82.7 seconds. Receipt digest `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`. Results are in `reports/final_evaluation.md` and `reports/final_evaluation.json`. Recomputing every result from the frozen arrays equals the stored result, and regenerating the predictions from the frozen specification agrees to 2.2e-16.

- The holdout has 6,000 accounts and 1,335 defaults (prevalence 22.25%). It is a random partition of the same snapshot, and its composition is close to development and validation.
- Primary random forest (identity): ROC AUC 0.7784, log loss 0.4338, Brier 0.1367, average precision 0.5421. No holdout-minus-validation interval excludes zero. Identity calibration remains reasonable (O/E 1.005 [0.962, 1.048], slope 1.007 [0.944, 1.076], ECE 0.0089 against a sampling floor of 0.0116).
- All six confirmatory comparisons are supported at the Bonferroni level 1 - 0.05/6 with 20,000 replicates, and all agree with the verdicts the original 2,000-replicate specification would give.
- Unfavorable or unexpected, all descriptive: the random forest's log-loss advantage over the isotonic benchmark has an interval that includes zero; at 1:1 the isotonic logit's own economic rule had a slightly lower realized cost (0.0043, interval excluding zero); two EDUCATION groups have calibration intervals excluding zero; 16 of 108 fairness differences changed sign between validation and holdout. None changed the model, a threshold or a group definition.
- Hypotheses: H1 and H2 supported on development cross-validation, with the holdout repeat of H1 in the same direction. H3 was not demonstrated (identity calibration was selected, so no calibrated random forest exists to compare). H4 holds at 9 of 10 ratios by construction, and the family shows lower realized cost.

### 16.7 Phase 7 limitations

Same-period evaluation on one 2005 snapshot, hypothetical costs, intervals conditional on fixed predictions, an already examined validation sample, unadjusted descriptive intervals outside the family, and a fairness audit that is descriptive. No claim about future performance, profitability, causality, compliance or commercial readiness.

### 16.8 Presentation correction after the run

After the evaluation, the fairness figure was found to share its y axis across the four attribute panels, which put one attribute's group labels on all four. The report and the summary also depended on dictionary order in three tables. Both were presentation-only fixes made without changing any computed value: the figure no longer shares the axis, the tables use explicit orders, and the renderer normalizes its inputs through a JSON round trip so a full run and `--render-only` write identical text. The stored result and receipt were not modified.

## 17. Phase 7B engineering and reproducibility closeout

Phase 7B changed no model, no methodology and no computed empirical value. It did not score the holdout again and did not refit or reselect any model. It started from commit `6054c80`, which the human review approved.

### 17.1 Integrity

Before and after the work, the tracked frozen records were unchanged: `reports/final_evaluation_protocol.json`, `reports/bootstrap_precision_amendment.json`, `reports/final_evaluation_configuration.json`, `reports/final_evaluation_receipt.json` and `reports/final_evaluation.json`. The receipt body digest remains `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`. The stored holdout predictions kept their SHA-256 `707bdb1b…796d7`. The bootstrap amendment increased the original confirmatory specification from 2,000 to 20,000 replicates, and the original manifest was never edited.

### 17.2 Closing the Phase 7 roadmap criteria

Existing tests already covered the cost threshold, the partition and most of the leakage controls. Phase 7B added `tests/test_closeout.py` (19 tests) for what was missing, without repeating existing tests:

- The unpenalized logit solves the Bernoulli score equations, attains the independently computed log likelihood, and no perturbation of its coefficients improves it.
- The L2 logit satisfies the penalized stationarity conditions and uses no class weights. The frozen forest uses no class weights and the frozen parameters.
- Each calibrator is fit only on its own development out-of-fold source. Applying a calibrator to new scores does not refit it. The calibration fit code (checked by syntax tree) never names validation or holdout objects, and the stored fit sample is the 18,000 development rows.
- Every documented entry point answers `--help` and rejects an unknown option without starting a run. Every documented `python -m` command resolves to a module with `main`.
- The notebooks are structurally valid and carry no bulk output. Relative links, figure paths and repository paths named in the documents resolve.
- The README, model card, protocol and roadmap quote the machine-readable results, and the ten interpretation-limit statements are identical in every final document.

Two defects found in the process were fixed. The five entry points ignored `--help` and unknown options and started a full run, so each now parses its arguments first and keeps its existing flag logic. The notebook generators declared nbformat 4.5, which requires cell ids that the cells do not have, so they now declare 4.4. Neither change touches a computed value.

### 17.3 Reproducibility checks performed

The checks fall into four categories.

1. **Clean-environment installation: verified.** A temporary virtual environment on python.org CPython 3.12.6 (the version in `.python-version`) was installed with `pip install --require-hashes -r requirements.lock`, then `pip install --no-deps --no-build-isolation -e .`. `pip check` passed, every package module imported, Ruff check and format check passed, the documented entry points were available, and the five notebooks passed `nbformat` validation. Worker and numerical thread counts were bounded. The environment lived outside the repository, and the project environment was not modified.
2. **Automated tests: verified.** The full suite passes with 354 tests in the project environment. In a clean checkout with no data, the tests that need gitignored artifacts skip with an explicit reason and the rest pass. After the documented acquisition command, the zip and workbook checksums verified and the partition digest `9bd58387…89a8` was reproduced exactly. With the stored artifacts present, the full suite passed in the clean environment.
3. **Existing empirical artifacts: verified.** Recomputing from the stored artifacts reproduced the stored results: the Phase 3 statistics report (floating-point noise near 1e-15 in the variance inflation factors), the Phase 4 report refresh (no change), the Phase 5 calibration comparison (numerically identical, with only timing and git-head metadata differing), the Phase 6 economics (same), and the Phase 7 verification (largest difference 2.2e-16, receipt `85bd0337…` verified, and the rendered reports and figures byte-identical). The holdout arrays were read only by those existing tests and verification commands, for no new analysis.
4. **Full end-to-end research rerun: not performed.** The roughly 54-minute Phase 4 nested cross-validation was not rerun, the holdout was not scored again, and the Phase 5 and Phase 6 stages were not rerun from raw data in a clean environment. This record does not claim clean-environment empirical reproduction. Rerunning calibration rewrites its timing and git-head metadata, which breaks the digest that Phase 6 pins, so a full rerun produces new metadata and would need its own review.

### 17.4 Documentation

The README, roadmap, protocol, `reports/research_summary.md`, `reports/final_evaluation.md` and `reports/model_card.md` now state the interpretation limits identically. The reports are generated from the ten shared statements, and a test checks them against the machine-readable result. The README gained a definitions, assumptions and results section and the data acquisition command. Wording that read "H3 not applicable" now reads "H3 was not demonstrated".

## 18. Phase 8A publication readiness record

Phase 8A prepared the repository for publication. It changed no model, methodology, threshold, calibrator, demographic definition or computed result, did not score the holdout again, did not rerun the nested cross-validation, and created no remote. It started from commit `66e770b`, which the human review approved.

### 18.1 Phase 7 closure

The clean-environment criterion of the Phase 7 roadmap was closed through a human-approved scope amendment (`docs/roadmap.md`, Phase 7). Verified: clean-environment installation, automated tests, dataset acquisition and partition reconstruction, empirical artifact integrity, and report regeneration from stored artifacts. Not performed: a full clean-environment empirical rerun. The project does not claim that the complete empirical pipeline was independently reproduced in a clean environment.

### 18.2 Integrity

The frozen protocol, the bootstrap amendment, the evaluation configuration, the receipt and the final result are unchanged from `66e770b`. The receipt digest remains `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`.

### 18.3 Git history review

The review covered every reachable object (one branch, no tags or other refs, no stash, no unreachable objects) and the contents of every historical blob, not only the working tree.

- No private keys, credentials, authentication tokens or secret-like assignments in any commit. No personal filesystem paths and no email address other than the GitHub noreply address in any file or commit message.
- No raw data, spreadsheet, archive, array, serialized model, database or other binary file. The only binary blobs are the 26 report figures, which are aggregate plots.
- No account-level content: the longest list in any tracked JSON or notebook has 169 elements (a correlation table), and no tracked file has per-account keys. Notebook outputs are short summaries.
- The largest blob is 1.1 MB (`reports/final_evaluation.json`, aggregates only). The repository is about 5 MB.
- All eight commits have the same author and committer, `Joseph McCune` with the GitHub noreply address already configured in the repository. No identity was created or changed.
- The words "employer" and "proprietary" appear only in statements that the project does not use employer or proprietary data.

The review must be repeated on the exact commits that will be pushed, and the history was not rewritten.

### 18.4 Licensing and attribution

`LICENSE` is the MIT License for original code and documentation and states that it does not cover the dataset. The dataset (UCI id 350, creator I-Cheng Yeh, DOI 10.24432/C55S3H, 30,000 instances) is licensed by its creator under CC BY 4.0, which the official UCI dataset page states. These facts were re-checked against the official UCI page and API on 1 December 2026 (`docs/data_provenance.md`). The dataset is not tracked and is not redistributed, and the README says the project is independent of the dataset creator and UCI.

### 18.5 Hosted continuous integration readiness

The workflow (`.github/workflows/ci.yml`) targeted `ubuntu-latest` with CPython 3.12.6 when this section was written (section 20 records the failure of that choice and the pinned runner that replaced it). It installs `requirements.lock` with `--require-hashes`, runs `pip check`, Ruff check, Ruff format check and pytest, uses no credentials or external services, bounds workers and threads to two, pins both actions to commits, and writes the skip reasons of the artifact-dependent tests to the job summary. It does not download data, score the holdout or rerun any experiment, and a test forbids those commands. A download of every locked package for Linux x86-64 and CPython 3.12 with hash checking succeeded from a macOS machine, which shows that hash-matched Linux wheels exist for all 34 locked packages and that no source build is needed. It does not show that the code runs on Linux, and the workflow has not yet executed. Whether it passes is not claimed until it has run on GitHub. The numerical results were produced on macOS.

### 18.6 Recommended publication metadata

These were recommendations in Phase 8A. The human review changed the description and the version, which are recorded in section 19.1. No repository or release was created.

- Repository name: `consumer-credit-risk`, which matches the package and the checkout directory.
- Topics (not yet approved): `credit-risk`, `probability-of-default`, `machine-learning`, `model-calibration`, `scikit-learn`, `random-forest`, `statistics`, `bootstrap`, `decision-theory`, `reproducible-research`, `fairness`, `python`.

## 19. Phase 8B.1 release preparation record

Phase 8B.1 prepared the release. It changed no model, methodology, threshold, calibrator, demographic definition or computed result, did not refit a model, score the holdout, regenerate predictions or repeat an experiment, and created no remote, tag or release. It started from commit `8f1e7c4`, which the human review approved.

### 19.1 Approved publication decisions

- Repository name: `consumer-credit-risk`.
- Repository description: "Reproducible quantitative credit risk research combining econometrics, machine learning, probability calibration assessment, and cost-sensitive decision optimization."
- Initial release version: `v1.0.0`. The version represents the completed research release, not production readiness. The tag is planned for the commit on which hosted continuous integration first passes, and it does not exist yet.
- The repository is created private first, and made public only after human approval.
- The Git history and the author metadata are preserved.

### 19.2 Package metadata

`pyproject.toml` now declares version 1.0.0 (agreeing with `credit_risk.__version__`), the approved description, the MIT license as an SPDX expression with `LICENSE` as the license file, and the author name that already appears in `LICENSE`. The Pre-Alpha classifier was removed and no other maturity classifier was added. The build requires setuptools 77 or newer, which the SPDX form needs, and the lockfile already pins setuptools 84.2.1. Re-resolving the dependencies against the existing lock gives the same 34 packages and the same 737 hashes, and `requirements.lock` is unchanged. A wheel and a source distribution built in a throwaway environment carry the MIT license metadata, contain no data or artifacts, and install with `pip check` clean. The CC BY 4.0 dataset attribution remains in `README.md`, `docs/data_provenance.md` and the `LICENSE` scope note.

### 19.3 Documentation

The README names the planned release version without a hosted-CI badge or any claim that hosted CI has run, and `docs/release_notes_v1.0.0.md` holds the release notes with the unchanged interpretation limits and the verification status, including the checks that were not performed.

## 20. Phase 8B.2 hosted CI record

### 20.1 First hosted run

The repository was uploaded to a private GitHub repository at commit `8cc2247` (main only, no tags). The first hosted workflow run failed during the CPython setup step with: "The version '3.12.6' with architecture 'x64' was not found for Ubuntu 26.04." The repository checkout step had succeeded. Dependency installation, `pip check`, Ruff and pytest were never executed, so this run says nothing about the code, the lockfile or the tests on Linux.

### 20.2 Cause and correction

`runs-on: ubuntu-latest` had moved to Ubuntu 26.04. The official `actions/python-versions` manifest has a prebuilt CPython 3.12.6 for Ubuntu 24.04 x64 (release `3.12.6-10765725458`) and offers only later 3.12 patch releases for 26.04. The workflow now sets `runs-on: ubuntu-24.04`. Python 3.12.6, the hash-pinned dependencies, the action commit pins, the test commands, the worker and thread limits and the artifact-dependent skip behavior are unchanged, and `tests/test_acceptance.py` now requires the pinned runner and forbids `ubuntu-latest`. A pinned image will eventually be retired by GitHub, and the workflow will then need a new pinned image or an explicit decision about the Python and dependency versions.

### 20.3 Scope

The correction changed the workflow, one test, and documentation. It changed no research record, empirical result, model, dependency or lockfile entry. Whether the corrected workflow passes is not claimed until it has run on GitHub.

## 21. Phase 8B.2 second hosted CI record

### 21.1 Second hosted run

The second hosted run, at commit `a7294ad` on the pinned Ubuntu 24.04 image, completed CPython 3.12.6 setup, the hash-pinned installation, `pip check`, Ruff and the format check. Pytest reported 338 passed, 16 skipped and 1 failed. The failure was `tests/test_phase7.py::test_a_dirty_working_tree_stops_the_evaluation`, which expected the message "not clean" and received "checkpoint ff71e11 is not an ancestor of HEAD".

### 21.2 Confirmed cause

The cause was checked in the code and reproduced, not assumed.

- The workflow's checkout step had no options, so it used the default depth of one commit.
- `verify_preconditions` in `src/credit_risk/holdout/scoring.py` runs the checkpoint ancestry check first (`git merge-base --is-ancestor ff71e11 HEAD`) and reads the working-tree state second.
- The test stubbed only the working-tree state, so it also depended on the real repository containing `ff71e11`. In a full clone it does, so the test passed locally. In a depth-one clone the commit is absent, `git merge-base` exits with status 128, the ancestry check fails first, and the dirty-tree branch is never reached.
- Reproduction: a depth-one clone of `a7294ad` with the locked dependencies failed this test with exactly the hosted message. No other test failed in the hosted run.

This was a test-isolation defect and a checkout-depth gap. It was not a defect in the evaluation logic, and the production code is unchanged.

### 21.3 Correction

- The pinned checkout action (same commit) now sets `fetch-depth: 0`, because the integrity checks verify historical checkpoints and the repository is small. The runner, Python version, lockfile, action pins and test commands are unchanged, and the acceptance test requires the setting.
- The dirty-working-tree test now stubs the unrelated ancestry boundary, so it exercises the dirty-tree rejection and no longer depends on repository depth. Its assertion is unchanged.
- Two tests were added so the ancestry check stays covered on its own: an invalid checkpoint refuses the evaluation even with a clean tree and before any later check runs, and `git_checkpoint` distinguishes an ancestor, a commit that is not an ancestor and an unknown commit on a constructed throwaway repository.
- The ancestry verification remains in the production code and no test is skipped.

No research record, empirical result, report, notebook, prediction or dependency changed. Whether the corrected workflow passes is not claimed until it has run on GitHub.

## 22. Phase 8B.3 final release preparation record

Phase 8B.3 changed no model, methodology, threshold, calibrator, demographic definition or computed result, did not refit a model, score the holdout, regenerate predictions or repeat an experiment, and did not change a dependency. It started from commit `80ac6bb`, which the human review approved.

### 22.1 Hosted CI success

The hosted workflow completed successfully at commit `80ac6bb` (workflow run 3, Ubuntu 24.04, CPython 3.12.6, job `ruff and pytest`). The success was confirmed from the GitHub Actions page and its screenshot, which shows the workflow and job status, the durations and the presence of the skip report, but not the full pytest totals. The exact hosted totals are therefore not recorded as verified. The totals expected for an artifact-free checkout at that commit, and measured in artifact-free local clones, were 341 passed and 16 skipped, and the full suite with the stored artifacts was 357 tests. The release-preparation commit adds one test (358 in total, 342 passed and 16 skipped without artifacts). The two earlier failures (sections 20 and 21) stay on record as written. The hosted run checks lint, formatting and the tests. It did not rerun the empirical pipeline, and no claim is made that the empirical pipeline was reproduced on Linux.

### 22.2 Changes

- The README carries the GitHub Actions status badge for `ci.yml` on `main`, linked to the workflow. The badge may not render for visitors until the repository is public.
- `pyproject.toml` declares the repository and issues URLs. The version (1.0.0), the MIT license metadata and the dependencies are unchanged, and the CC BY 4.0 dataset attribution remains separate.
- The README and the release notes use version wording that is accurate before and after tagging. They state that version 1.0.0 describes the completed research study and is not a claim of production readiness, and they do not say that a tag or release exists. All ten interpretation limits are unchanged.
- The release gate stays as agreed: the tag goes on a commit that has passed hosted CI, so the commit that carries these changes must pass hosted CI before it is tagged.

