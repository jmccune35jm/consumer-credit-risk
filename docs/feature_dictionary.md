# Feature dictionary

Status: formulas for the Phase 3 exploratory candidates. The prospectively specified H1 and H2 sets are unchanged. An engineered column is not added to those sets by appearing here.

The input columns are the UCI names in `docs/data_dictionary.md`. April 2005 is the oldest month in the file and September 2005 is the cutoff month. `BILL_AMT6` and `PAY_AMT6` are April. `BILL_AMT1`, `PAY_AMT1`, and `PAY_0` are September. There is no `PAY_1`.

No formula uses `ID`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, or `default payment next month`. A non-positive denominator leaves the ratio missing. A negative statement balance stays negative. No row is dropped.

## Prospective sets

H2 baseline: `LIMIT_BAL`.

H1 and the H2 expanded comparison: `LIMIT_BAL`, `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`, `BILL_AMT1` through `BILL_AMT6`, and `PAY_AMT1` through `PAY_AMT6`.

Repayment codes are categories. The integer is not a verified interval scale. Codes -2 and 0 are unverified.

## Utilization

For each statement month `t`,

    utilization_t = BILL_AMTt / LIMIT_BAL

when `LIMIT_BAL > 0`. Otherwise the ratio is undefined. The column names are `utilization_bill_amt1` through `utilization_bill_amt6`.

`utilization_mean`, `utilization_max`, and `utilization_sd` are the mean, maximum, and sample standard deviation of the six monthly ratios on the account. If every monthly ratio is undefined, all three are undefined. The standard deviation uses divisor 5 when all six ratios exist, and `count - 1` when some are undefined, provided at least two exist.

Economic reading: the ratio is the statement balance as a fraction of the credit limit. It is not exposure at default, and the limit is not exposure at default. A ratio above 1 means the statement exceeds the limit. A negative ratio means the statement balance is negative. Negative balances are retained.

Limitation: the limit can already embed underwriting from before April 2005.

## Statement and payment levels and trends

`bill_mean_ntd` and `payment_mean_ntd` are the arithmetic means of the six statement balances and the six payment amounts.

`bill_slope_ntd_per_month` is the ordinary-least-squares slope of the statement balance on a month index that equals 0 in April and 5 in September. `payment_slope_ntd_per_month` is the same slope for the payment amounts. A positive slope is an increase toward the September cutoff, in NT dollars per month. The time index is fixed, so the slope does not use the default indicator.

Limitation: a six-point line is a summary of a short window. It is not a forecast.

## Repayment summaries

These counts treat the codes as labels.

`delinquency_months` counts months whose code is at least 1. The UCI legend defines those codes as months of delay. `duly_months` counts code -1, the UCI legend for payment duly. `unverified_status_months` counts codes -2 and 0. Those two codes are not defined on the UCI page, so they are not counted as current and they are not counted as delinquent.

`distinct_status_count` is the number of distinct codes across the six months. `status_change_count` is the number of times the code changes between consecutive months in calendar order, from April through September. `most_recent_status` is the September code, `PAY_0`, stored for tabular display. It is the same integer as `PAY_0` and is not a new measurement.

Limitation: a count of documented delays is silent about the unverified codes. An account with six months of code 0 has zero documented delay months and six unverified months.

## Payment ratios

`payment_ratio_prior_sep` is the September payment divided by the August statement, `PAY_AMT1 / BILL_AMT2`, when the August statement is strictly positive. `payment_ratio_prior_mean` is the mean of the five ratios that have a previous statement in the file:

- September payment / August statement
- August payment / July statement
- July payment / June statement
- June payment / May statement
- May payment / April statement

The April payment has no March statement in the file, so it has no prior-statement ratio.

`payment_ratio_same_sep` is `PAY_AMT1 / BILL_AMT1` when the September statement is strictly positive. `payment_ratio_same_mean` averages the six same-named-month ratios, omitting months whose statement is not strictly positive.

A non-positive denominator is undefined, not zero. The UCI text gives the payment and the statement the same month name and does not say which statement the payment settles. The prior-statement version is the ordinary billing-cycle reading. The same-month version matches the published month names. The development-sample rank correlations of the September payment with the two statements are in the exploratory report. They do not identify the cycle.

## Weight of evidence

For an exploratory encoding, with non-default count `g_j` and default count `b_j` after adding the smoothing constant to both,

    WoE_j = ln((g_j / g) / (b_j / b))
    IV = sum (g_j / g - b_j / b) * WoE_j

The primary smoothing constant is 0.5. A positive weight of evidence means the level holds a larger share of non-defaults than of defaults. Pre-specified utilization bins are: negative balance, 0 to under 30% of the limit, 30% to under 70%, 70% to 100%, above the limit, and undefined. Delinquency bins are 0, 1, 2, and 3 or more documented delay months. Payment-ratio bins are negative, zero, above 0 to under 0.5, 0.5 to under 1, at least 1, and undefined. Credit-limit and age quintiles use the development marginal quantiles at 0, 20, 40, 60, 80, and 100 percent.

These tables are full-development screening tables. A later model that uses a weight-of-evidence map or a quantile edge refits that map inside each cross-validation training fold. The map in this report is not applied to the calibration or holdout rows.

## What is not a feature

`ID` is the partition key. Sex, education, marriage, and age are audit attributes. The default indicator is the target. None of these enters the primary predictive set.
