# Exploratory analysis of next-month card default

Development sample only. Validation and holdout outcomes were not read. No classifier was fit.

## 1. Executive summary

The development partition contains 18,000 credit-card accounts from the UCI Default of Credit Card Clients extract. 3,971 of them, 22.1%, have the next-month default indicator equal to 1. The Wilson 95% interval is 21.5% to 22.7%. That interval treats the development accounts as independent Bernoulli draws from this extract. It is not a confidence interval for a national Taiwanese population, and it is not a probability for a contemporary US portfolio.

On Cliff's delta, default accounts tend to have smaller credit limits (delta -0.232, 95% bootstrap interval -0.252 to -0.212), higher average utilization (delta 0.136, 0.114 to 0.157), and more documented delay months (delta 0.448, 0.429 to 0.465). These are associations inside the development extract.

The largest exploratory information value among the pre-specified primary encodings is 0.887 for `most_recent_repayment_status`, using additive smoothing of one half. Information value is an in-sample screening number. It is not an out-of-sample performance measure, and it was not used to change the prospectively specified H1 or H2 feature sets.

In the raw continuous design of the limit, six statements, and six payments, the largest VIF is 26.6 for `BILL_AMT5` (18,000 complete development rows). No VIF in that design is infinite. No column was dropped because of its VIF.

Repayment codes -2 and 0, education codes 0, 5, and 6, and marriage code 0 remain explicitly unverified. The UCI dataset page does not define them. Secondary accounts of a personal communication with the data author were not treated as a legend. The codes were not placed on a continuous severity scale, and no account was deleted.

## 2. Research objective

The question for this phase is descriptive and associational. How is next-month default distributed across the development accounts, and which decision-time financial quantities move with it strongly enough to matter for a later probability model?

Two hypotheses were specified before this file was modeled, and they are not tested here. H1 asks whether a nonlinear ensemble improves development cross-validated logarithmic loss relative to a logit on the expanded raw feature set. H2 asks whether the six-month history improves that score relative to a logit that uses only the credit limit. H3 and H4 concern calibration and economic thresholds. Those comparisons require fitted scores. This phase stops before any score is fit.

Associations estimated below are exploratory. A small multiplicity-adjusted p-value, in a sample of 18,000, is evidence against an exact null of no difference. It is not evidence that the difference is large, and it is not evidence that the variable causes default.

## 3. Dataset and population

The source is UCI dataset 350, Yeh (2009), DOI 10.24432/C55S3H, licensed CC BY 4.0. The workbook checksum was checked against the Phase 2 record before any summary. The unit is one account identifier in a historical Taiwanese card book observed from April through September 2005. The target is the binary default payment in the following month. The UCI page does not state a days-past-due cutoff inside that month and does not state the sampling fraction.

The Phase 2 `grouped_split` on `ID`, seed 20261130, assigns 18,000 development rows, 6,000 calibration rows, and 6,000 holdout rows. Membership was not redrawn. Identifier order matches the row order and is not a clock, so the development sample is not an earlier vintage. A unique identifier is not proof of a unique person. Demographic fields are summarized for a later fairness audit and are excluded from the primary predictive set.

## 4. Statistical methodology

Let `Y = 1` denote next-month default. The development prevalence is `k / n`, where `k` is 3,971 and `n` is 18,000. The Wilson interval uses the 0.975 standard-normal quantile and no continuity correction.

Continuous summaries use the finite values of each variable. The standard deviation is the sample standard deviation with divisor `n - 1`. Skewness is the bias-adjusted Fisher-Pearson coefficient. Quantiles use the linear method. Undefined ratios, created by a non-positive denominator, are excluded from that variable's moments and are counted. They are not imputed, and negative statement balances are not recoded as missing.

Categorical association uses Pearson's chi-square without Yates's correction. Levels with a development count below 5 are pooled into one analysis category. Pooling uses the marginal count, not the default rate. The frequency tables themselves are unpooled. Cramér's V is the classical transformation `sqrt(chi-square / (n * (min(r, c) - 1)))`, not the bias-corrected version. Expected cell counts are reported because the chi-square approximation is poor when many cells have expectation below 5.

For a financial variable, the primary comparison is the two-sided Mann-Whitney test of the default rows against the non-default rows. The effect size is Cliff's delta, `2U / (n1 n0) - 1`, which is positive when default accounts tend to have larger values. The 95% interval is a percentile interval from 1,000 bootstrap resamples with seed `20261130` plus the variable's position in the pre-specified list. The resample draws the two outcome groups separately.

Welch's test is reported only for the credit limit, the mean statement, and the mean payment, where the difference in means is an amount of NT dollars. The interval uses Welch-Satterthwaite degrees of freedom. Skewness in these amounts is large, so the rank comparison is the more appropriate description of the whole distribution. The mean difference remains the right description of the average dollar gap. Neither test assumes that the accounts are a simple random sample of a larger nation.

Benjamini-Hochberg q-values are computed inside five families that were fixed before the p-values were read: six repayment-status tables; three audit categoricals (sex, education, marriage); ten financial rank comparisons; three financial mean comparisons; and the age rank comparison. A q-value at or below 0.05 is a rejection inside that family. Families are not pooled.

Pearson and Spearman correlations describe redundancy among the limit, the six statement balances, and the six payment amounts. Variance inflation factors come from the regression of each column on the others with an intercept. Rows with a non-finite value are omitted from that VIF calculation only. An infinite VIF is reported as exact linear collinearity. No variable is removed because its VIF exceeds a cutoff.

Weight of evidence for a level is `ln((g_j / g) / (b_j / b))`, with non-default as the reference class. A positive value means the level contains a larger share of non-defaults than of defaults. Information value sums `(g_j / g - b_j / b)` times that weight. Every observed level receives an additive count of 0.5 in both classes before the shares are formed. A sensitivity repeats the most recent repayment status with smoothing 1, and repeats September utilization with marginal quintiles instead of the pre-specified bins. Quintile edges are functions of the development marginal distribution. They do not use a supervised search. Any of these target-informed tables, if used in a later model, has to be refit inside each cross-validation training fold. The tables in this report are full-development screening tables and will not be applied to the calibration or holdout rows.

## 5. Empirical findings

### Default prevalence

Development prevalence is 22.1% (3,971 defaults and 14,029 non-defaults). Wilson 95% interval: 21.5% to 22.7%.

### Repayment status

September repayment status is associated with next-month default in the development sample. Cramér's V is 0.426, the chi-square statistic is 3265.6 on 10 degrees of freedom, and the family q-value is <1e-300. The smallest expected cell count in the analysis table is 1.3; 7 of 22 cells fall below 5. Those sparse delay codes make the chi-square tail probability a rough approximation. The Wilson intervals are the description of codes 4 through 8. Pooled rare codes: none. Unpooled September prevalences: unverified code -2 (code -2): 13.6% of 1,642 accounts, Wilson 12.0% to 15.3%; pay duly (code -1): 16.6% of 3,387 accounts, Wilson 15.3% to 17.9%; unverified code 0 (code 0): 12.8% of 8,857 accounts, Wilson 12.1% to 13.5%; delay 1 month (code 1): 32.8% of 2,235 accounts, Wilson 30.9% to 34.8%; delay 2 months (code 2): 70.4% of 1,588 accounts, Wilson 68.1% to 72.6%; delay 3 months (code 3): 74.2% of 213 accounts, Wilson 67.9% to 79.6%; delay 4 months (code 4): 58.7% of 46 accounts, Wilson 44.3% to 71.7%; delay 5 months (code 5): 50.0% of 14 accounts, Wilson 26.8% to 73.2%; delay 6 months (code 6): 50.0% of 6 accounts, Wilson 18.8% to 81.2%; delay 7 months (code 7): 66.7% of 6 accounts, Wilson 30.0% to 90.3%; delay 8 months (code 8): 33.3% of 6 accounts, Wilson 9.7% to 70.0%.

| Variable | Chi-square | df | Cramér's V | Minimum expected cell | Cells below 5 | q-value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PAY_0` | 3265.6 | 10 | 0.426 | 1.3 | 7 | <1e-300 |
| `PAY_2` | 2142.0 | 10 | 0.345 | 0.2 | 6 | <1e-300 |
| `PAY_3` | 1582.5 | 9 | 0.297 | 0.7 | 5 | <1e-300 |
| `PAY_4` | 1352.7 | 8 | 0.274 | 1.1 | 3 | 1.45e-286 |
| `PAY_5` | 1313.9 | 8 | 0.270 | 0.4 | 3 | 2.78e-278 |
| `PAY_6` | 1123.5 | 9 | 0.250 | 0.4 | 4 | 4.01e-236 |

### Financial levels

The development credit limit has median NT$140,000, mean NT$168,278, and skewness 0.983. Default accounts have median limit NT$90,000; non-default accounts have median NT$150,000. The September statement has median NT$22,866 and skewness 2.637. The September payment has median NT$2,139 and skewness 15.920. September utilization, where the limit is positive, has median 0.319 (0 undefined).

| Variable | n default | n non-default | Cliff's delta | 95% interval | q-value |
| --- | ---: | ---: | ---: | --- | ---: |
| `LIMIT_BAL` | 3,971 | 14,029 | -0.232 | -0.252 to -0.212 | 7.00e-111 |
| `bill_mean_ntd` | 3,971 | 14,029 | -0.027 | -0.047 to -0.005 | 0.009 |
| `payment_mean_ntd` | 3,971 | 14,029 | -0.234 | -0.254 to -0.217 | 3.07e-112 |
| `utilization_bill_amt1` | 3,971 | 14,029 | 0.113 | 0.093 to 0.134 | 3.32e-27 |
| `utilization_mean` | 3,971 | 14,029 | 0.136 | 0.114 to 0.157 | 1.14e-38 |
| `utilization_max` | 3,971 | 14,029 | 0.107 | 0.085 to 0.128 | 1.03e-24 |
| `delinquency_months` | 3,971 | 14,029 | 0.448 | 0.429 to 0.465 | <1e-300 |
| `payment_ratio_prior_sep` | 3,534 | 12,555 | -0.226 | -0.247 to -0.206 | 3.09e-94 |
| `bill_slope_ntd_per_month` | 3,971 | 14,029 | -0.098 | -0.118 to -0.078 | 3.21e-21 |
| `payment_slope_ntd_per_month` | 3,971 | 14,029 | -0.082 | -0.102 to -0.064 | 2.71e-15 |

The mean credit limit is NT$47,300 lower among default accounts (Welch 95% interval -NT$51,517 to -NT$43,083, q-value 3.06e-103). The development skewness of this variable is 0.983. The mean of the six-month average statement is NT$1,364 lower among default accounts (Welch 95% interval -NT$3,634 to NT$905, q-value 0.239). The development skewness of this variable is 2.706. The mean of the six-month average payment is NT$2,486 lower among default accounts (Welch 95% interval -NT$2,759 to -NT$2,213, q-value 2.98e-70). The development skewness of this variable is 17.966.

### Audit attributes

Sex, education, marriage, and age are not candidate predictors. The associations below are recorded so a later audit has a development-sample baseline. They are not a reason to add these fields to the primary score.

Sex: male 23.8% (n=7,134); female 20.9% (n=10,866). Cramér's V is 0.035 and the audit-family q-value is 5.32e-06. Education: unverified code 0 0.0% (n=9); graduate school 19.1% (n=6,350); university 23.5% (n=8,438); high school 25.8% (n=2,924); others 7.3% (n=82); unverified code 5 5.4% (n=167); unverified code 6 20.0% (n=30). Cramér's V is 0.077, q-value 3.53e-20. Marriage: unverified code 0 5.3% (n=38); married 23.5% (n=8,251); single 20.8% (n=9,533); others 27.0% (n=178). Cramér's V is 0.038, q-value 6.88e-06. Age has Cliff's delta 0.011 (-0.008 to 0.031), q-value 0.276. A detectable demographic association does not identify a permissible pricing variable.

### Correlation and variance inflation

September payments have Spearman correlation 0.502 with the September statement and 0.634 with the August statement (n = 18,000 for the same-month pair and 18,000 for the prior-statement pair). The UCI text assigns both the payment and the statement a month name and does not say which statement the payment settles. The rank tests use the prior-statement ratio because that is the ordinary billing cycle, and the same-month ratio is retained as a sensitivity. The correlations do not identify the cycle.

Raw continuous set. n used = 18,000 of 18,000; matrix rank including the intercept = 14. `LIMIT_BAL`: 1.2 (finite); `BILL_AMT1`: 13.6 (finite); `BILL_AMT2`: 25.4 (finite); `BILL_AMT3`: 20.8 (finite); `BILL_AMT4`: 21.6 (finite); `BILL_AMT5`: 26.6 (finite); `BILL_AMT6`: 15.7 (finite); `PAY_AMT1`: 1.7 (finite); `PAY_AMT2`: 2.5 (finite); `PAY_AMT3`: 1.8 (finite); `PAY_AMT4`: 1.6 (finite); `PAY_AMT5`: 1.7 (finite); `PAY_AMT6`: 1.2 (finite). Exploratory candidate set, which replaces the six raw statements and payments with summaries and ratios. n used = 16,089 of 18,000; matrix rank including the intercept = 12. `LIMIT_BAL`: 2.5 (finite); `utilization_bill_amt1`: 13.7 (finite); `utilization_mean`: 30.0 (finite); `utilization_max`: 42.7 (finite); `utilization_sd`: 6.7 (finite); `bill_slope_ntd_per_month`: 2.0 (finite); `payment_slope_ntd_per_month`: 1.1 (finite); `delinquency_months`: 1.2 (finite); `payment_ratio_prior_sep`: 1.1 (finite); `bill_mean_ntd`: 3.0 (finite); `payment_mean_ntd`: 1.6 (finite).

### Information value

Primary encodings, smoothing 0.5, ordered by information value: `most_recent_repayment_status` 0.887, `documented_delinquency_months` 0.820, `PAY_2` 0.564, `PAY_3` 0.420, `PAY_4` 0.356, `PAY_5` 0.342, `PAY_6` 0.294, `prior_statement_payment_ratio_september` 0.251, `credit_limit_quintiles` 0.153, `september_utilization_prespecified` 0.064. Smoothing of 1.0 changes the most recent repayment status from 0.887 to 0.886. September utilization on marginal quintiles has information value 0.074, against the pre-specified utilization bins in the primary list. Audit encodings, which are excluded from predictor selection: `SEX` 0.007, `EDUCATION` 0.041, `MARRIAGE` 0.009, `AGE_quintiles` 0.013. A larger audit information value would still not admit the demographic column to the primary model.

## 6. Financial interpretation

Default accounts carry smaller limits in the rank comparison, and the mean limit is NT$47,300 lower. A lower limit among accounts that later default is consistent with the issuer having already priced or constrained risk, and it is also consistent with a tighter limit causing distress. The extract cannot separate those readings. The limit is not treated as exposure at default. Average utilization is higher among default accounts (Cliff's delta 0.136). Documented delay months are more common (delta 0.448). The Welch interval for the six-month mean statement includes zero, and the rank delta for that mean is only -0.027. Statement level is a weak separator next to the limit, the payment amount, and the repayment record. The prior-statement payment ratio uses 16,089 accounts whose August statement is positive; the remaining accounts stay in the file with an undefined ratio. 66.5% of development accounts have no documented delay month; their next-month default prevalence is 11.8%. Negative September statements: 374. September utilization above the limit: 1,283. September utilization above five times the limit: 0. Non-positive credit limits: 0. Negative payment-amount cells across six months: 0. Zero payment-amount cells: 22,019. Unverified repayment-code cells: 72,245, of which code -2 accounts for 14,649 and code 0 for 57,596. Undocumented education rows: 206. Undocumented marriage rows: 38. These rows stay in the sample. The median September payment is NT$2,139, so a large mass of small payments is part of the distribution rather than a data error that has been demonstrated.

## 7. Effect sizes and uncertainty

The intervals in this report are conditional on treating the development accounts as independent observations from the extract. The sampling mechanism inside the issuer's book is unknown. Two identifiers can belong to one person, and every account shares the 2005 calendar. Dependence of either kind makes the reported intervals too narrow for a population beyond this extract. The historical book is also not a contemporary US book.

With 18,000 rows, a rank shift that is small on Cliff's scale can still produce a q-value far below 0.05. The tables above therefore lead with the effect size and its interval. The q-value answers a different question: whether a zero difference is plausible inside this extract under the independence calculation.

## 8. Limitations

The outcome window is one month, and the page does not define the delinquency threshold inside it. September repayment status is the closest history to that label. The file does not say whether the September code is fixed before the label is assigned.

Codes -2 and 0 are common and undefined on the official page. Counting only codes of 1 or more as documented delinquency is a consequence of the UCI legend, not a finding that -2 and 0 are current. Education codes 0, 5, and 6 and marriage code 0 are likewise unlabeled. Leaving them as their own categories avoids an invented translation. It also leaves their economic meaning unresolved.

Payment ratios are undefined when the chosen statement is not strictly positive. The prior-statement alignment is an assumption about the billing cycle. The same-month alignment matches the month names in the UCI text and does not, by itself, identify which bill was being paid. Neither ratio is exposure at default, and the credit limit is not exposure at default. No loss given default is observed.

Statement balances are strongly associated across adjacent months. A logit coefficient on one month, with the other months in the same equation, will not have a clean partial interpretation. That is a reason to plan an exploratory specification with summaries. It is not a reason to delete the prospectively listed history columns before H2 is estimated.

No account was removed, clipped, or imputed. The histograms display the central 98% of each plotted variable so the shape is readable; the moments and tests use the unclipped development values, aside from ratios that are undefined.

## 9. Implications for subsequent modeling

Phase 4 can fit the intercept-only Bernoulli model and the logit GLM on the development rows. H2 compares `LIMIT_BAL` alone with the expanded raw set: the limit, the six repayment codes, the six statements, and the six payments. Demographics and `ID` stay out. Repayment codes enter as categories. A linear score in the integer code would treat unverified codes as points on a delay scale, which the legend does not support. The development information values rank the September status and the count of documented delays well above utilization and the limit quintiles. That ranking is a reason to keep the status codes in the pre-specified logit. It is not an out-of-sample test of H2.

H1 compares one nonlinear ensemble with that logit on the same expanded set, using development cross-validated logarithmic loss. The ensemble's hyperparameters, if it has any, are chosen inside that cross-validation. The calibration partition is not a model-selection sample.

The engineered utilization, trend, delinquency-count, and payment-ratio features are an exploratory specification. They are not part of H1 or H2. If a later comparison adds them, the write-up has to label the comparison as exploratory. Quintile edges and weight-of-evidence maps are refit on each cross-validation training fold. The full-development tables in this report are not those maps.

Class imbalance stays in the Bernoulli likelihood. Reweighting would change the probability being estimated. Costs belong in the later threshold. Loss given default and exposure at default remain hypothetical scenario inputs. The holdout stays unread until the score, the calibrator, and the threshold are frozen.

## Reproduce

```bash
python -m credit_risk.statistics.report
```

The command checks the workbook SHA-256, reads `artifacts/uci350_partition_indices.json` without modifying it, and rewrites this report, `reports/exploratory_statistics.json`, the figures under `reports/figures/`, and `notebooks/01_exploratory_analysis.ipynb`.
