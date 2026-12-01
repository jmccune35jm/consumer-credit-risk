# Fairness assessment of the economic decision rule on the final holdout

Phase 7 of the consumer credit risk study, **final holdout sample** (6,000 accounts, scored once). SEX, AGE, EDUCATION and MARRIAGE are excluded from the models. This audit describes how the primary random forest (identity calibration) applied at the analytic threshold \(t=C/(L+C)\) is distributed across those groups at 1:1, 2:1, 5:1 and 10:1. It describes, and does not certify. It makes no claim about intent, legality or regulatory compliance, and implements no group-specific threshold. The audit definitions, groups and reliability rules are those frozen in Phase 6 and were not changed after the holdout was scored. The audit is descriptive and is not one of the six confirmatory comparisons. Intervals are conditional on fixed predictions, are unadjusted for multiplicity and do not allow for dependence between cardholders.

## 1. Definitions


Let \(a_i=1\) if account \(i\) is accepted by the economic rule \(p_i\le t\), \(y_i=1\) if it defaulted
and \(g_i\) its group. Every rate is a count divided by a stated denominator.

| Measure | Definition | Denominator |
| --- | --- | --- |
| Sample size | accounts in the group | n |
| Prevalence | defaults / accounts | accounts in the group |
| Mean predicted | mean of \(p\) | accounts in the group |
| Calibration discrepancy | mean of \((p-y)\) | accounts in the group |
| Observed to expected | defaults / sum of \(p\) | |
| AUC | probability a random defaulter outranks a random non-defaulter | needs at least one of each; undefined otherwise |
| Acceptance rate | accepted / accounts | accounts in the group |
| False acceptance rate (FAR) | accepted defaults / defaults | defaulting accounts in the group |
| False rejection rate (FRR) | rejected non-defaulters / non-defaulters | non-defaulting accounts in the group |
| Default rate among accepted | accepted defaults / accepted | accepted accounts in the group |

Intervals: Wilson (95%) for proportions, a normal interval for the mean residual, DeLong for the AUC,
and the Newcombe hybrid-score interval for a difference of two proportions against the reference group.
All are conditional on the fixed predictions and thresholds, ignore dependence between cardholders and are
descriptive; none is adjusted for multiplicity.


## 2. Groups and reliability rules

Groups were fixed in advance. SEX, EDUCATION and MARRIAGE use the documented codes. AGE uses the bands 21-29, 30-39, 40-49 and 50+ (ages below 21 would receive their own label rather than be dropped). The reference group for differences is the largest documented group by validation account count (the frozen rule, not recomputed from holdout counts). Undocumented codes keep their own row, and are also pooled. Reliability rules, defined before the results: groups with fewer than 50 accounts are suppressed (no rate is shown); groups below 200 accounts are flagged †; a rate with a denominator below 30 is suppressed and below 100 is flagged †; an AUC needs both outcome classes and is undefined otherwise. Suppressed or undefined values are never printed as zero.

## 3. Summary across groups

Minimum and maximum over reliable documented groups (the documented groups that are neither suppressed nor flagged small). These are descriptive ranges, not tests.


- The largest acceptance-rate range across reliable documented groups is 16.6 percentage points (MARRIAGE, 5:1).
- Prevalence ranges across reliable documented groups: SEX 20.8% to 24.5%; AGE 21.4% to 23.6%; EDUCATION 19.2% to 24.6%; MARRIAGE 21.4% to 26.2%.
- Calibration discrepancy ranges (mean of predicted minus observed): SEX -0.0107 to +0.0050; AGE -0.0096 to +0.0114; EDUCATION -0.0154 to +0.0176; MARRIAGE -0.0119 to +0.0079.
- Of 14 groups with a computable calibration discrepancy, 2 have a 95% interval that excludes zero: EDUCATION 2 university (n = 2,767, discrepancy -0.0154; the model understates risk); EDUCATION 5 (undocumented code, meaning unknown) † (n = 50, discrepancy +0.0921; the model overstates risk). These intervals are unadjusted, and at the 95% level about 0.7 of 14 would exclude zero by chance if every group were calibrated, but groups within one attribute partition the same sample and are not independent (for example, a positive discrepancy in one MARRIAGE group tends to accompany a negative one in another). † marks a flagged small group, whose interval is wide and whose estimate is unstable. A group-level probability error matters for decisions to the extent that it moves accounts across the threshold; accounts near the threshold are the most susceptible, and a flipped decision costs more the farther the account is from it. Overstated risk raises the rejection rate relative to what correct probabilities would give, other things equal. The acceptance rates in the tables below are what the rule actually produced.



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


![Holdout fairness](figures/holdout_fairness.png)

## 4. SEX

Reference group: **2 female**. Differences (Δ) are in percentage points against the reference group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.


#### Prevalence, calibration and discrimination


| Group | n | Prevalence [95% CI] | Mean predicted | Calibration discrepancy, mean(p - y) [95% CI] | Observed / expected | AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 male | 2,374 | 24.5% [22.8, 26.3] | 0.2345 | -0.0107 [-0.0260, +0.0046] | 1.046 | 0.781 [0.759, 0.803] |
| 2 female | 3,626 | 20.8% [19.5, 22.1] | 0.2127 | +0.0050 [-0.0068, +0.0168] | 0.976 | 0.775 [0.755, 0.794] |


#### Decisions at 1:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 male | 2,073 | 87.3% [85.9, 88.6] (Δ -2.6 [-4.3, -1.0]) | 64.9% [61.0, 68.7] (Δ -3.2 [-8.3, +1.9]) | 5.4% [4.5, 6.6] (Δ +1.1 [-0.2, +2.4]) | 18.2% [16.6, 20.0] (Δ +2.5 [+0.5, +4.6]) |
| 2 female | 3,262 | 90.0% [88.9, 90.9] (reference) | 68.1% [64.7, 71.4] (reference) | 4.3% [3.6, 5.1] (reference) | 15.7% [14.5, 17.0] (reference) |


#### Decisions at 2:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 male | 1,862 | 78.4% [76.7, 80.0] (Δ -4.9 [-6.9, -2.8]) | 48.3% [44.2, 52.3] (Δ -5.8 [-11.1, -0.4]) | 11.8% [10.4, 13.3] (Δ +2.7 [+0.9, +4.6]) | 15.1% [13.5, 16.8] (Δ +1.6 [-0.4, +3.7]) |
| 2 female | 3,020 | 83.3% [82.0, 84.5] (reference) | 54.1% [50.5, 57.6] (reference) | 9.0% [8.1, 10.2] (reference) | 13.5% [12.3, 14.7] (reference) |


#### Decisions at 5:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 male | 1,212 | 51.1% [49.0, 53.1] (Δ -6.3 [-8.8, -3.7]) | 21.6% [18.5, 25.2] (Δ -5.3 [-9.9, -0.6]) | 39.4% [37.2, 41.7] (Δ +4.7 [+1.8, +7.5]) | 10.4% [8.8, 12.2] (Δ +0.6 [-1.5, +2.8]) |
| 2 female | 2,078 | 57.3% [55.7, 58.9] (reference) | 27.0% [23.9, 30.2] (reference) | 34.7% [33.0, 36.5] (reference) | 9.8% [8.6, 11.1] (reference) |


#### Decisions at 10:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 male | 480 | 20.2% [18.7, 21.9] (Δ -3.6 [-5.7, -1.4]) | 5.0% [3.5, 7.1] (Δ -1.1 [-3.6, +1.4]) | 74.8% [72.8, 76.8] (Δ +3.3 [+0.6, +5.8]) | 6.0% [4.2, 8.5] (Δ +0.7 [-1.8, +3.5]) |
| 2 female | 863 | 23.8% [22.4, 25.2] (reference) | 6.1% [4.6, 8.1] (reference) | 71.6% [69.9, 73.2] (reference) | 5.3% [4.0, 7.0] (reference) |

## 5. AGE

Reference group: **30-39**. Differences (Δ) are in percentage points against the reference group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.


#### Prevalence, calibration and discrimination


| Group | n | Prevalence [95% CI] | Mean predicted | Calibration discrepancy, mean(p - y) [95% CI] | Observed / expected | AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 21-29 | 1,972 | 22.4% [20.6, 24.3] | 0.2351 | +0.0114 [-0.0048, +0.0277] | 0.951 | 0.782 [0.757, 0.807] |
| 30-39 | 2,183 | 21.4% [19.7, 23.2] | 0.2045 | -0.0094 [-0.0248, +0.0060] | 1.046 | 0.774 [0.749, 0.799] |
| 40-49 | 1,308 | 22.9% [20.7, 25.3] | 0.2198 | -0.0096 [-0.0299, +0.0107] | 1.044 | 0.775 [0.744, 0.806] |
| 50+ | 537 | 23.6% [20.3, 27.4] | 0.2426 | +0.0061 [-0.0256, +0.0377] | 0.975 | 0.795 [0.748, 0.842] |


#### Decisions at 1:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 21-29 | 1,722 | 87.3% [85.8, 88.7] (Δ -3.4 [-5.3, -1.5]) | 61.9% [57.3, 66.3] (Δ -9.0 [-15.0, -2.8]) | 5.4% [4.3, 6.6] (Δ +1.5 [+0.1, +3.0]) | 15.9% [14.2, 17.7] (Δ -0.9 [-3.2, +1.5]) |
| 30-39 | 1,981 | 90.7% [89.5, 91.9] (reference) | 70.9% [66.6, 74.8] (reference) | 3.8% [3.0, 4.9] (reference) | 16.7% [15.1, 18.4] (reference) |
| 40-49 | 1,170 | 89.4% [87.7, 91.0] (Δ -1.3 [-3.4, +0.7]) | 69.7% [64.2, 74.6] (Δ -1.2 [-7.9, +5.3]) | 4.7% [3.5, 6.1] (Δ +0.8 [-0.7, +2.5]) | 17.9% [15.8, 20.2] (Δ +1.2 [-1.5, +3.9]) |
| 50+ | 462 | 86.0% [82.8, 88.7] (Δ -4.7 [-8.1, -1.7]) | 61.4% [52.7, 69.4] (Δ -9.5 [-19.0, -0.4]) | 6.3% [4.4, 9.1] (Δ +2.5 [+0.3, +5.4]) | 16.9% [13.7, 20.6] (Δ +0.2 [-3.4, +4.2]) |


#### Decisions at 2:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 21-29 | 1,563 | 79.3% [77.4, 81.0] (Δ -4.9 [-7.3, -2.5]) | 46.5% [41.9, 51.2] (Δ -9.8 [-16.2, -3.3]) | 11.3% [9.8, 13.0] (Δ +3.0 [+1.0, +5.1]) | 13.1% [11.5, 14.9] (Δ -1.2 [-3.5, +1.1]) |
| 30-39 | 1,837 | 84.2% [82.6, 85.6] (reference) | 56.3% [51.8, 60.7] (reference) | 8.3% [7.1, 9.7] (reference) | 14.3% [12.8, 16.0] (reference) |
| 40-49 | 1,062 | 81.2% [79.0, 83.2] (Δ -3.0 [-5.6, -0.4]) | 53.0% [47.4, 58.6] (Δ -3.3 [-10.5, +3.9]) | 10.4% [8.7, 12.5] (Δ +2.1 [-0.1, +4.5]) | 15.0% [13.0, 17.2] (Δ +0.7 [-2.0, +3.4]) |
| 50+ | 420 | 78.2% [74.5, 81.5] (Δ -5.9 [-9.9, -2.3]) | 48.0% [39.5, 56.7] (Δ -8.3 [-17.9, +1.5]) | 12.4% [9.6, 16.0] (Δ +4.2 [+1.0, +7.9]) | 14.5% [11.5, 18.2] (Δ +0.2 [-3.3, +4.2]) |


#### Decisions at 5:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 21-29 | 1,021 | 51.8% [49.6, 54.0] (Δ -6.8 [-9.8, -3.7]) | 22.2% [18.6, 26.3] (Δ -5.4 [-11.0, +0.2]) | 39.7% [37.3, 42.2] (Δ +6.7 [+3.4, +10.0]) | 9.6% [7.9, 11.6] (Δ -0.5 [-2.9, +2.0]) |
| 30-39 | 1,278 | 58.5% [56.5, 60.6] (reference) | 27.6% [23.8, 31.8] (reference) | 33.0% [30.9, 35.3] (reference) | 10.1% [8.6, 11.9] (reference) |
| 40-49 | 723 | 55.3% [52.6, 58.0] (Δ -3.3 [-6.7, +0.1]) | 26.7% [22.0, 31.9] (Δ -1.0 [-7.3, +5.6]) | 36.2% [33.3, 39.2] (Δ +3.2 [-0.5, +6.9]) | 11.1% [9.0, 13.6] (Δ +1.0 [-1.8, +3.9]) |
| 50+ | 268 | 49.9% [45.7, 54.1] (Δ -8.6 [-13.3, -3.9]) | 17.3% [11.7, 24.8] (Δ -10.3 [-17.3, -1.9]) | 40.0% [35.4, 44.8] (Δ +7.0 [+1.8, +12.2]) | 8.2% [5.5, 12.1] (Δ -1.9 [-5.1, +2.3]) |


#### Decisions at 10:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 21-29 | 366 | 18.6% [16.9, 20.3] (Δ -8.6 [-11.1, -6.0]) | 3.9% [2.4, 6.1] (Δ -4.1 [-7.2, -1.0]) | 77.2% [75.0, 79.2] (Δ +9.5 [+6.5, +12.6]) | 4.6% [2.9, 7.3] (Δ -1.6 [-4.4, +1.5]) |
| 30-39 | 592 | 27.1% [25.3, 29.0] (reference) | 7.9% [5.8, 10.7] (reference) | 67.7% [65.4, 69.8] (reference) | 6.2% [4.6, 8.5] (reference) |
| 40-49 | 295 | 22.6% [20.4, 24.9] (Δ -4.6 [-7.5, -1.6]) | 5.0% [3.1, 8.1] (Δ -2.9 [-6.3, +0.8]) | 72.2% [69.4, 74.9] (Δ +4.6 [+1.0, +8.1]) | 5.1% [3.1, 8.2] (Δ -1.2 [-4.2, +2.4]) |
| 50+ | 90 | 16.8% [13.8, 20.2] (Δ -10.4 [-13.8, -6.5]) | 4.7% [2.2, 9.9] (Δ -3.2 [-7.0, +2.4]) | 79.5% [75.3, 83.1] (Δ +11.9 [+7.2, +16.1]) | 6.7% [3.1, 13.8] † (Δ +0.4 [-3.8, +7.7]) |

## 6. EDUCATION

Reference group: **2 university**. Differences (Δ) are in percentage points against the reference group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.


#### Prevalence, calibration and discrimination


| Group | n | Prevalence [95% CI] | Mean predicted | Calibration discrepancy, mean(p - y) [95% CI] | Observed / expected | AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 graduate school | 2,112 | 19.2% [17.6, 21.0] | 0.1963 | +0.0041 [-0.0107, +0.0188] | 0.979 | 0.797 [0.771, 0.822] |
| 2 university | 2,767 | 24.6% [23.0, 26.3] | 0.2307 | -0.0154 [-0.0297, -0.0011] | 1.067 | 0.773 [0.752, 0.794] |
| 3 high school | 1,034 | 23.4% [20.9, 26.1] | 0.2517 | +0.0176 [-0.0057, +0.0409] | 0.930 | 0.759 [0.723, 0.795] |
| 4 others | 23 | suppressed |  |  |  |  |
| 0 (undocumented code, meaning unknown) | 3 | suppressed |  |  |  |  |
| 5 (undocumented code, meaning unknown) † | 50 | 8.0% [3.2, 18.8] † | 0.1721 | +0.0921 [+0.0077, +0.1766] | 0.465 | undefined (4 defaults, 46 non-defaults) |
| 6 (undocumented code, meaning unknown) | 11 | suppressed |  |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 64 | 9.4% [4.4, 19.0] † | 0.1633 | +0.0696 [-0.0083, +0.1474] | 0.574 | undefined (6 defaults, 58 non-defaults) |


#### Decisions at 1:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 graduate school | 1,947 | 92.2% [91.0, 93.3] (Δ +4.5 [+2.8, +6.2]) | 70.4% [65.8, 74.7] (Δ +3.8 [-2.0, +9.3]) | 2.6% [2.0, 3.5] (Δ -2.8 [-4.1, -1.6]) | 14.7% [13.2, 16.3] (Δ -4.0 [-6.2, -1.8]) |
| 2 university | 2,426 | 87.7% [86.4, 88.8] (reference) | 66.7% [63.0, 70.1] (reference) | 5.5% [4.6, 6.5] (reference) | 18.7% [17.2, 20.3] (reference) |
| 3 high school | 881 | 85.2% [82.9, 87.2] (Δ -2.5 [-5.0, -0.1]) | 60.3% [54.1, 66.3] (Δ -6.3 [-13.5, +0.6]) | 7.2% [5.6, 9.2] (Δ +1.7 [-0.2, +3.9]) | 16.6% [14.3, 19.2] (Δ -2.1 [-5.0, +0.9]) |
| 4 others |  | suppressed (group below 50 accounts) |  |  |  |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| 5 (undocumented code, meaning unknown) † | 46 | 92.0% [81.2, 96.8] † (Δ +4.3 [-6.6, +9.3]) | suppressed (denominator 4) (Δ n/a) | 6.5% [2.2, 17.5] † (Δ +1.1 [-3.4, +12.1]) | 6.5% [2.2, 17.5] † (Δ -12.2 [-16.8, -1.1]) |
| 6 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 60 | 93.8% [85.0, 97.5] † (Δ +6.1 [-2.8, +10.1]) | suppressed (denominator 6) (Δ n/a) | 5.2% [1.8, 14.1] † (Δ -0.3 [-3.9, +8.7]) | 8.3% [3.6, 18.1] † (Δ -10.4 [-15.4, -0.5]) |


#### Decisions at 2:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 graduate school | 1,812 | 85.8% [84.2, 87.2] (Δ +5.9 [+3.8, +8.0]) | 55.7% [50.8, 60.4] (Δ +4.9 [-1.3, +10.9]) | 7.0% [5.9, 8.3] (Δ -3.6 [-5.3, -1.7]) | 12.5% [11.0, 14.1] (Δ -3.2 [-5.3, -1.0]) |
| 2 university | 2,211 | 79.9% [78.4, 81.4] (reference) | 50.8% [47.1, 54.5] (reference) | 10.6% [9.3, 12.0] (reference) | 15.6% [14.2, 17.2] (reference) |
| 3 high school | 780 | 75.4% [72.7, 78.0] (Δ -4.5 [-7.5, -1.5]) | 45.9% [39.7, 52.2] (Δ -4.9 [-12.2, +2.4]) | 15.5% [13.2, 18.2] (Δ +4.9 [+2.2, +7.9]) | 14.2% [12.0, 16.9] (Δ -1.4 [-4.2, +1.6]) |
| 4 others |  | suppressed (group below 50 accounts) |  |  |  |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| 5 (undocumented code, meaning unknown) † | 44 | 88.0% [76.2, 94.4] † (Δ +8.1 [-3.8, +14.7]) | suppressed (denominator 4) (Δ n/a) | 10.9% [4.7, 23.0] † (Δ +0.3 [-6.0, +12.5]) | 6.8% [2.3, 18.2] † (Δ -8.8 [-13.6, +2.7]) |
| 6 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 58 | 90.6% [81.0, 95.6] † (Δ +10.7 [+1.0, +16.0]) | suppressed (denominator 6) (Δ n/a) | 8.6% [3.7, 18.6] † (Δ -2.0 [-7.1, +8.1]) | 8.6% [3.7, 18.6] † (Δ -7.0 [-12.2, +3.1]) |


#### Decisions at 5:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 graduate school | 1,258 | 59.6% [57.5, 61.6] (Δ +6.2 [+3.4, +9.0]) | 25.4% [21.4, 29.8] (Δ +0.6 [-4.7, +6.0]) | 32.3% [30.1, 34.6] (Δ -5.0 [-8.1, -2.0]) | 8.2% [6.8, 9.8] (Δ -3.3 [-5.5, -1.0]) |
| 2 university | 1,476 | 53.3% [51.5, 55.2] (reference) | 24.8% [21.7, 28.2] (reference) | 37.3% [35.3, 39.4] (reference) | 11.4% [9.9, 13.2] (reference) |
| 3 high school | 493 | 47.7% [44.6, 50.7] (Δ -5.7 [-9.2, -2.1]) | 21.5% [16.8, 27.1] (Δ -3.3 [-9.1, +3.1]) | 44.3% [40.9, 47.8] (Δ +7.0 [+3.0, +11.0]) | 10.5% [8.1, 13.6] (Δ -0.9 [-3.9, +2.5]) |
| 4 others |  | suppressed (group below 50 accounts) |  |  |  |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| 5 (undocumented code, meaning unknown) † | 39 | 78.0% [64.8, 87.2] † (Δ +24.7 [+11.3, +34.1]) | suppressed (denominator 4) (Δ n/a) | 21.7% [12.3, 35.6] † (Δ -15.6 [-25.3, -1.6]) | 7.7% [2.7, 20.3] † (Δ -3.8 [-9.1, +9.0]) |
| 6 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 49 | 76.6% [64.9, 85.3] † (Δ +23.2 [+11.4, +32.1]) | suppressed (denominator 6) (Δ n/a) | 24.1% [15.0, 36.5] † (Δ -13.2 [-22.6, -0.6]) | 10.2% [4.4, 21.8] † (Δ -1.2 [-7.3, +10.4]) |


#### Decisions at 10:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 graduate school | 578 | 27.4% [25.5, 29.3] (Δ +6.9 [+4.5, +9.3]) | 5.4% [3.6, 8.1] (Δ -0.3 [-3.0, +2.7]) | 67.4% [65.1, 69.6] (Δ -7.3 [-10.2, -4.4]) | 3.8% [2.5, 5.7] (Δ -3.1 [-5.8, -0.5]) |
| 2 university | 566 | 20.5% [19.0, 22.0] (reference) | 5.7% [4.2, 7.7] (reference) | 74.7% [72.8, 76.6] (reference) | 6.9% [5.1, 9.3] (reference) |
| 3 high school | 178 | 17.2% [15.0, 19.6] (Δ -3.2 [-5.9, -0.4]) | 5.4% [3.2, 9.0] (Δ -0.4 [-3.3, +3.5]) | 79.2% [76.2, 81.9] (Δ +4.4 [+1.0, +7.7]) | 7.3% [4.3, 12.1] (Δ +0.4 [-3.4, +5.5]) |
| 4 others |  | suppressed (group below 50 accounts) |  |  |  |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| 5 (undocumented code, meaning unknown) † | 14 | 28.0% [17.5, 41.7] † (Δ +7.5 [-3.1, +21.3]) | suppressed (denominator 4) (Δ n/a) | 71.7% [57.5, 82.7] † (Δ -3.0 [-17.4, +8.1]) | suppressed (denominator 14) (Δ n/a) |
| 6 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 17 | 26.6% [17.3, 38.5] † (Δ +6.1 [-3.3, +18.1]) | suppressed (denominator 6) (Δ n/a) | 72.4% [59.8, 82.2] † (Δ -2.3 [-15.1, +7.7]) | suppressed (denominator 17) (Δ n/a) |

## 7. MARRIAGE

Reference group: **2 single**. Differences (Δ) are in percentage points against the reference group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.


#### Prevalence, calibration and discrimination


| Group | n | Prevalence [95% CI] | Mean predicted | Calibration discrepancy, mean(p - y) [95% CI] | Observed / expected | AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 married | 2,728 | 23.2% [21.7, 24.9] | 0.2205 | -0.0119 [-0.0260, +0.0022] | 1.054 | 0.776 [0.754, 0.797] |
| 2 single | 3,199 | 21.4% [20.0, 22.8] | 0.2209 | +0.0073 [-0.0053, +0.0199] | 0.967 | 0.782 [0.762, 0.802] |
| 3 others † | 65 | 26.2% [17.0, 38.0] † | 0.2694 | +0.0079 [-0.0989, +0.1146] | 0.971 | undefined (17 defaults, 48 non-defaults) |
| 0 (undocumented code, meaning unknown) | 8 | suppressed |  |  |  |  |
| pooled undocumented codes (0) | 8 | suppressed |  |  |  |  |


#### Decisions at 1:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 married | 2,435 | 89.3% [88.0, 90.4] (Δ +0.5 [-1.1, +2.1]) | 68.1% [64.4, 71.6] (Δ +2.8 [-2.3, +7.9]) | 4.3% [3.6, 5.3] (Δ -0.6 [-1.8, +0.7]) | 17.7% [16.3, 19.3] (Δ +2.0 [+0.0, +4.1]) |
| 2 single | 2,838 | 88.7% [87.6, 89.8] (reference) | 65.3% [61.7, 68.8] (reference) | 4.9% [4.1, 5.8] (reference) | 15.7% [14.4, 17.1] (reference) |
| 3 others † | 55 | 84.6% [73.9, 91.4] † (Δ -4.1 [-14.8, +2.8]) | suppressed (denominator 17) (Δ n/a) | 12.5% [5.9, 24.7] † (Δ +7.6 [+0.9, +19.8]) | 23.6% [14.4, 36.3] † (Δ +7.9 [-1.5, +20.7]) |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0) |  | suppressed (group below 50 accounts) |  |  |  |


#### Decisions at 2:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 married | 2,218 | 81.3% [79.8, 82.7] (Δ -0.3 [-2.2, +1.7]) | 51.9% [48.0, 55.8] (Δ +0.8 [-4.6, +6.2]) | 9.8% [8.6, 11.1] (Δ -0.4 [-2.1, +1.4]) | 14.8% [13.4, 16.4] (Δ +1.5 [-0.5, +3.4]) |
| 2 single | 2,609 | 81.6% [80.2, 82.9] (reference) | 51.1% [47.4, 54.8] (reference) | 10.2% [9.1, 11.4] (reference) | 13.4% [12.1, 14.7] (reference) |
| 3 others † | 48 | 73.8% [62.0, 83.0] † (Δ -7.7 [-19.6, +1.5]) | suppressed (denominator 17) (Δ n/a) | 20.8% [11.7, 34.3] † (Δ +10.7 [+1.5, +24.1]) | 20.8% [11.7, 34.3] † (Δ +7.5 [-1.7, +20.9]) |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0) |  | suppressed (group below 50 accounts) |  |  |  |


#### Decisions at 5:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 married | 1,501 | 55.0% [53.1, 56.9] (Δ -0.1 [-2.6, +2.5]) | 24.6% [21.4, 28.1] (Δ -0.3 [-4.9, +4.4]) | 35.8% [33.7, 37.8] (Δ -1.0 [-3.7, +1.8]) | 10.4% [8.9, 12.0] (Δ +0.7 [-1.3, +2.8]) |
| 2 single | 1,762 | 55.1% [53.4, 56.8] (reference) | 24.9% [21.8, 28.3] (reference) | 36.7% [34.9, 38.6] (reference) | 9.6% [8.4, 11.1] (reference) |
| 3 others † | 25 | 38.5% [27.6, 50.6] † (Δ -16.6 [-27.6, -4.3]) | suppressed (denominator 17) (Δ n/a) | 54.2% [40.3, 67.4] † (Δ +17.4 [+3.4, +30.8]) | suppressed (denominator 25) (Δ n/a) |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0) |  | suppressed (group below 50 accounts) |  |  |  |


#### Decisions at 10:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 married | 648 | 23.8% [22.2, 25.4] (Δ +2.2 [+0.1, +4.4]) | 7.1% [5.3, 9.4] (Δ +2.7 [+0.2, +5.3]) | 71.2% [69.2, 73.1] (Δ -2.6 [-5.2, -0.0]) | 6.9% [5.2, 9.2] (Δ +2.6 [+0.1, +5.2]) |
| 2 single | 689 | 21.5% [20.1, 23.0] (reference) | 4.4% [3.1, 6.2] (reference) | 73.8% [72.1, 75.5] (reference) | 4.4% [3.1, 6.1] (reference) |
| 3 others † | 5 | 7.7% [3.3, 16.8] † (Δ -13.8 [-18.4, -4.7]) | suppressed (denominator 17) (Δ n/a) | 89.6% [77.8, 95.5] † (Δ +15.8 [+3.9, +21.9]) | suppressed (denominator 5) (Δ n/a) |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0) |  | suppressed (group below 50 accounts) |  |  |  |

## 8. Is the score associated with the attributes? (proxy diagnostics)

These diagnostics measure how strongly the score is associated with each attribute. For SEX, the value below 0.5 means females tend to have lower scores than males.


| Attribute | Statistic | Value [95% CI] | Accounts |
| --- | --- | --- | --- |
| SEX | P(score of a random female account > score of a random male account) | 0.462 [0.447, 0.477] | 3,626 female, 2,374 male |
| AGE | Spearman correlation of age with the score | -0.026 [-0.051, -0.001] | 6,000 |
| EDUCATION | share of score log-odds variance between documented levels (eta squared) | 0.0150 | 5,936 |
| MARRIAGE | share of score log-odds variance between documented levels (eta squared) | 0.00121 | 5,992 |

## 9. Discussion


**Demographic parity** asks that the acceptance rate be equal across groups. The economic rule has no
reason to satisfy it: if groups differ in their default risk the cost-minimizing rule accepts them at different
rates. The acceptance-rate ranges above measure how far the rule is from parity; they do not say
whether the difference is justified.

**Equalized odds** asks for equal false acceptance and false rejection rates across groups. The
rates above are the quantities to compare. Differences in FAR and FRR arise whenever score distributions differ
across groups, which happens when base rates differ even if the score is equally accurate. An interval for a
difference that includes zero is consistent with equality but is not a demonstration of it, and these intervals
are not adjusted for the number of comparisons.

**Group calibration** asks that a predicted probability mean the same thing in every group. The table of
calibration discrepancies and observed-to-expected ratios is the descriptive check. Good group calibration of the score does not imply that the
decisions at a common threshold have equal error rates across groups.

**Base rates and the incompatibility of criteria.** When prevalence differs between groups, a score
that is calibrated within groups cannot in general also equalize false acceptance and false rejection rates, unless
prediction is perfect (Kleinberg, Mullainathan and Raghavan, 2016; Chouldechova, 2017). The three criteria therefore
cannot all be satisfied simultaneously here, and choosing among them is a normative decision, not a statistical one.
The report does not choose, and it does not adjust the rule to approach any criterion.

**Proxy discrimination.** The models do not use SEX, AGE, EDUCATION or MARRIAGE, but exclusion does not guarantee that
the score is unrelated to them: other features (payment history, bill and payment amounts, credit limit) may carry
group information. The association diagnostics show how strongly the score is related to each attribute. A
weak association does not rule out disparity in group error rates, and a strong one would not by itself show that
a group is treated differently for a prohibited reason.

**Tradeoffs.** Imposing parity or equalized error rates through group-specific thresholds would raise expected
cost under the model, would use the attribute directly in the decision, and might itself be restricted. No such
threshold is implemented or evaluated, and the frozen protocol prohibits them.

**Undocumented codes.** The source documentation defines SEX as 1 and 2, EDUCATION as 1 to 4 and MARRIAGE as 1 to 3.
Codes that appear in the data but not in the documentation (EDUCATION 0, 5 and 6, MARRIAGE 0) are not recoded or merged
into documented categories. They are reported as separate and pooled "unknown" rows, flagged or
suppressed according to size, and are excluded from the comparisons among documented groups.

**What this analysis does not do.** It does not infer intent or causation, does not assess legality or regulatory
compliance, and does not establish that the rule is or is not fair. It describes how a hypothetical decision rule, whose costs
are scenario inputs, would be distributed across groups in one 2005 Taiwanese holdout sample.


## 10. Limitations

- One snapshot of one issuer in 2005, in one country. The attributes are recorded as in the source file, and their coding was not verified beyond the published documentation.
- Group sample sizes are modest for some groups, and many group-level intervals are wide. A difference with an interval that includes zero is not evidence of equality.
- The costs are scenario inputs, and the decisions are hypothetical. The audit says nothing about actual lending practice.
- The holdout audit is descriptive and is not one of the pre-specified confirmatory comparisons. Its groups were not redefined after the results were seen.
- Intersectional groups (for example SEX by AGE) are not examined because of sample size.
- Proxy diagnostics are marginal associations and do not identify which features carry group information.
