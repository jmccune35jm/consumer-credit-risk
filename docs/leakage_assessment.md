# Leakage assessment

Status: written from the UCI column definitions, the acquired workbook's schema, and the Phase 3 development-sample analysis. Associations with the target in `reports/exploratory_analysis.md` use development rows only. Calibration and holdout outcomes were not tabulated.

## Partition leakage

The holdout membership was written by `grouped_split` on `ID` with seed `20261130` before any outcome tabulation by partition. The default indicator is not an argument of that function. Using it to redraw the split would leak the evaluation design.

`IndexSplit.train` is the development sample and is the only sample that may fit a score. `IndexSplit.validation` selects a calibrator and an economic threshold from scores produced by a development-sample refit. `IndexSplit.test` is the holdout and is scored once by that same procedure. A calibrator fit on validation, and then applied to the holdout as if it had been fit on out-of-fold development predictions, would not match the validation procedure. That mismatch is a leak of the validation outcomes into the reported map.

`assert_training_indices` rejects a fit on rows outside the development partition. It does not, by itself, stop a person from reading the holdout and changing a feature list. The protocol forbids that use. The membership artifact is gitignored so it is not published as a table of row numbers without the accompanying rule.

## Time leakage

The file has no decision timestamp. Identifier order is 1 through 30,000 and matches the row order. Treating that order as time, and cutting it with `chronological_split`, would pretend that a key is a clock. This study does not do that, and it does not claim the grouped assignment is an out-of-time test.

`time_separated_split` remains the required tool if a real decision timestamp is later attached to these rows. Equal timestamps would stay in one partition. No such column is in the workbook.

## Target and post-cutoff fields

`default payment next month` is the target. It is not a predictor. The other 23 fields are described by UCI as explanatory variables known on the April-September 2005 history. None of them is labeled as a measurement taken after the next-month outcome.

September's repayment status, bill, and payment are the latest of those fields. They are eligible history under the published timing. They are also the fields closest to the label. A later phase that ranks variable importance must not quietly drop them because of a holdout association, and it must not describe them as innocent distant lags.

## Identifier and person overlap

`ID` is prohibited as a predictor. A model that receives the identifier can memorize accounts. The partition keeps one identifier on one side of each cut. It cannot keep one person on one side when that person has two identifiers. No column in the file detects that overlap. Duplicate-account leakage of that form is untestable here and remains a limitation of every later metric.

## Underwriting already inside the limit

`LIMIT_BAL` is the issuer's credit limit. It can be a function of demographics and of behavior before April 2005. Using it as the baseline asks whether the six observed months add information beyond that limit. It does not ask whether they add information beyond a raw application. Describing the baseline as an application-only model would overstate what the column is.

## Demographics and proxies

`SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` are excluded from the primary predictors and kept for a fairness audit. Exclusion removes the direct path. It does not remove indirect paths through the limit, the bills, the payments, or the repayment codes. The development-sample audit is in the exploratory report. It did not add these fields to the prospective feature sets. An audit that is used to change the primary feature set after seeing the holdout would leak.

## Codes that could be mistaken for missing data

Education values 0, 5, and 6, marriage value 0, and repayment values -2 and 0 are in the file and are not in the UCI legend. Replacing them with a missing-value code, or with the modal legitimate code, would be a transformation estimated from the sample. That transformation is not applied. If a later phase encodes them, the encoder is fit on development rows only.

## Development-sample screening

Phase 3 computed default prevalence, rank and mean comparisons, chi-square tests, correlations, variance inflation factors, and information values on the development indices. The partition file was read and its bytes were checked after the run. It was not rewritten. The screening did not revise the prospective H1 or H2 sets. Weight-of-evidence tables from the full development sample are not to be reused inside a later cross-validation fold.

## What was not found

There is no second table to join, so there is no future-balance table of the sort a relational credit file can contain. There is no column whose name places it after the outcome. Blank cells, duplicate identifiers, and exact duplicate rows were counted and are zero. Those zeros are integrity results. They are not a claim that the labels are free of issuer-policy effects or of a common 2005 shock.
