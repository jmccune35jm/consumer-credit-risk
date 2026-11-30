# Research protocol

Status: revised after the switch to UCI dataset 350, and before any model is fit. Structural checks of the workbook are recorded in `docs/data_dictionary.md`. No partition-level default rate has been computed, and no coefficient has been estimated. The statements below are the design. They are not findings.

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
