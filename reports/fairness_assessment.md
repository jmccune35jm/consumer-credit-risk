# Fairness assessment of the economic decision rule

Phase 6 of the consumer credit risk study, **validation sample only**. SEX, AGE, EDUCATION and MARRIAGE are excluded from the models. This audit describes how the primary random forest (identity calibration) applied at the analytic threshold \(t=C/(L+C)\) is distributed across those groups at 1:1, 2:1, 5:1 and 10:1. It describes, and does not certify. It makes no claim about intent, legality or regulatory compliance, and implements no group-specific threshold. All results are exploratory and descriptive and are conditional on fixed predictions; intervals are unadjusted for multiplicity and do not allow for dependence between cardholders.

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

Groups were fixed in advance. SEX, EDUCATION and MARRIAGE use the documented codes. AGE uses the bands 21-29, 30-39, 40-49 and 50+ (ages below 21 would receive their own label rather than be dropped). The reference group for differences is the largest documented group. Undocumented codes keep their own row, and are also pooled. Reliability rules, defined before the results: groups with fewer than 50 accounts are suppressed (no rate is shown); groups below 200 accounts are flagged †; a rate with a denominator below 30 is suppressed and below 100 is flagged †; an AUC needs both outcome classes and is undefined otherwise. Suppressed or undefined values are never printed as zero.

## 3. Summary across groups

Minimum and maximum over reliable documented groups (the documented groups that are neither suppressed nor flagged small). These are descriptive ranges, not tests.


- The largest acceptance-rate range across reliable documented groups is 11.4 percentage points (EDUCATION, 5:1).
- Prevalence ranges across reliable documented groups: SEX 20.4% to 24.8%; AGE 19.0% to 26.8%; EDUCATION 19.6% to 25.0%; MARRIAGE 20.8% to 23.8%.
- Calibration discrepancy ranges (mean of predicted minus observed): SEX -0.0092 to +0.0076; AGE -0.0260 to +0.0150; EDUCATION -0.0040 to +0.0053; MARRIAGE -0.0143 to +0.0141.
- Of 14 groups with a computable calibration discrepancy, 5 have a 95% interval that excludes zero: AGE 30-39 (n = 2,350, discrepancy +0.0150; the model overstates risk); EDUCATION 5 (undocumented code, meaning unknown) † (n = 63, discrepancy +0.1118; the model overstates risk); EDUCATION pooled undocumented codes (0, 5, 6) † (n = 75, discrepancy +0.1479; the model overstates risk); MARRIAGE 1 married (n = 2,680, discrepancy -0.0143; the model understates risk); MARRIAGE 2 single (n = 3,232, discrepancy +0.0141; the model overstates risk). These intervals are unadjusted, and at the 95% level about 0.7 of 14 would exclude zero by chance if every group were calibrated, but groups within one attribute partition the same sample and are not independent (for example, a positive discrepancy in one MARRIAGE group tends to accompany a negative one in another). † marks a flagged small group, whose interval is wide and whose estimate is unstable. A group-level probability error matters for decisions to the extent that it moves accounts across the threshold; accounts near the threshold are the most susceptible, and a flipped decision costs more the farther the account is from it. Overstated risk raises the rejection rate relative to what correct probabilities would give, other things equal. The acceptance rates in the tables below are what the rule actually produced.



| Attribute | L:C | Acceptance rate, min to max (min / max) | FAR, min to max | FRR, min to max | Default rate among accepted, min to max |
| --- | --- | --- | --- | --- | --- |
| SEX | 1:1 | 87.3% to 89.9% (ratio 0.972) | 66.0% to 66.7% | 4.2% to 5.6% | 15.2% to 18.8% |
| SEX | 2:1 | 77.4% to 83.1% (ratio 0.931) | 47.5% to 52.0% | 8.9% to 12.7% | 12.8% to 15.3% |
| SEX | 5:1 | 50.0% to 57.2% (ratio 0.875) | 21.3% to 24.5% | 34.5% to 40.5% | 8.7% to 10.6% |
| SEX | 10:1 | 20.5% to 24.1% (ratio 0.852) | 5.0% to 5.4% | 71.1% to 74.5% | 4.2% to 6.6% |
| AGE | 1:1 | 86.5% to 91.1% (ratio 0.949) | 62.2% to 70.9% | 4.1% to 5.7% | 14.8% to 20.6% |
| AGE | 2:1 | 77.3% to 83.7% (ratio 0.923) | 45.6% to 53.7% | 9.2% to 11.7% | 12.2% to 16.2% |
| AGE | 5:1 | 49.7% to 58.1% (ratio 0.856) | 17.9% to 27.3% | 34.2% to 40.3% | 8.3% to 12.9% |
| AGE | 10:1 | 17.9% to 26.7% (ratio 0.671) | 2.4% to 8.3% | 69.0% to 77.1% | 2.5% to 6.2% |
| EDUCATION | 1:1 | 84.7% to 92.3% (ratio 0.917) | 59.6% to 74.3% | 3.3% to 7.0% | 15.8% to 17.6% |
| EDUCATION | 2:1 | 74.6% to 85.5% (ratio 0.872) | 42.5% to 57.3% | 7.6% to 14.7% | 13.2% to 14.3% |
| EDUCATION | 5:1 | 47.2% to 58.6% (ratio 0.806) | 18.3% to 25.2% | 33.2% to 43.1% | 8.4% to 10.4% |
| EDUCATION | 10:1 | 16.8% to 27.9% (ratio 0.601) | 4.2% to 6.2% | 66.8% to 79.0% | 4.4% to 6.2% |
| MARRIAGE | 1:1 | 88.7% to 90.0% (ratio 0.985) | 66.2% to 66.4% | 3.3% to 5.1% | 15.5% to 18.1% |
| MARRIAGE | 2:1 | 80.7% to 87.5% (ratio 0.922) | 47.8% to 51.9% | 3.3% to 10.6% | 12.3% to 15.7% |
| MARRIAGE | 5:1 | 45.0% to 55.6% (ratio 0.810) | 21.0% to 25.3% | 35.0% to 49.2% | 8.1% to 13.9% |
| MARRIAGE | 10:1 | 12.5% to 23.5% (ratio 0.533) | 5.1% to 5.5% | 70.9% to 83.6% | 4.7% to 5.6% |


![Validation fairness](figures/validation_fairness.png)

## 4. SEX

Reference group: **2 female**. Differences (Δ) are in percentage points against the reference group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.


#### Prevalence, calibration and discrimination


| Group | n | Prevalence [95% CI] | Mean predicted | Calibration discrepancy, mean(p - y) [95% CI] | Observed / expected | AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 male | 2,380 | 24.8% [23.1, 26.6] | 0.2391 | -0.0092 [-0.0246, +0.0062] | 1.038 | 0.781 [0.759, 0.803] |
| 2 female | 3,620 | 20.4% [19.1, 21.8] | 0.2118 | +0.0076 [-0.0040, +0.0192] | 0.964 | 0.789 [0.770, 0.808] |


#### Decisions at 1:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 male | 2,078 | 87.3% [85.9, 88.6] (Δ -2.6 [-4.2, -0.9]) | 66.0% [62.1, 69.7] (Δ -0.7 [-5.8, +4.4]) | 5.6% [4.7, 6.8] (Δ +1.4 [+0.2, +2.8]) | 18.8% [17.1, 20.5] (Δ +3.6 [+1.6, +5.7]) |
| 2 female | 3,253 | 89.9% [88.8, 90.8] (reference) | 66.7% [63.2, 70.0] (reference) | 4.2% [3.5, 5.0] (reference) | 15.2% [14.0, 16.4] (reference) |


#### Decisions at 2:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 male | 1,842 | 77.4% [75.7, 79.0] (Δ -5.7 [-7.8, -3.6]) | 47.5% [43.5, 51.6] (Δ -4.4 [-9.8, +1.0]) | 12.7% [11.3, 14.4] (Δ +3.8 [+2.0, +5.7]) | 15.3% [13.7, 17.0] (Δ +2.5 [+0.5, +4.6]) |
| 2 female | 3,008 | 83.1% [81.8, 84.3] (reference) | 52.0% [48.4, 55.5] (reference) | 8.9% [7.9, 10.0] (reference) | 12.8% [11.6, 14.0] (reference) |


#### Decisions at 5:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 male | 1,190 | 50.0% [48.0, 52.0] (Δ -7.2 [-9.7, -4.6]) | 21.3% [18.2, 24.8] (Δ -3.2 [-7.7, +1.4]) | 40.5% [38.3, 42.8] (Δ +6.1 [+3.2, +8.9]) | 10.6% [9.0, 12.5] (Δ +1.8 [-0.2, +4.0]) |
| 2 female | 2,069 | 57.2% [55.5, 58.8] (reference) | 24.5% [21.5, 27.7] (reference) | 34.5% [32.8, 36.2] (reference) | 8.7% [7.6, 10.0] (reference) |


#### Decisions at 10:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 male | 488 | 20.5% [18.9, 22.2] (Δ -3.6 [-5.7, -1.4]) | 5.4% [3.9, 7.5] (Δ +0.4 [-2.0, +2.9]) | 74.5% [72.4, 76.5] (Δ +3.5 [+0.8, +6.0]) | 6.6% [4.7, 9.1] (Δ +2.3 [-0.1, +5.1]) |
| 2 female | 871 | 24.1% [22.7, 25.5] (reference) | 5.0% [3.7, 6.8] (reference) | 71.1% [69.4, 72.7] (reference) | 4.2% [3.1, 5.8] (reference) |

## 5. AGE

Reference group: **30-39**. Differences (Δ) are in percentage points against the reference group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.


#### Prevalence, calibration and discrimination


| Group | n | Prevalence [95% CI] | Mean predicted | Calibration discrepancy, mean(p - y) [95% CI] | Observed / expected | AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 21-29 | 1,872 | 24.1% [22.3, 26.1] | 0.2406 | -0.0008 [-0.0177, +0.0161] | 1.003 | 0.800 [0.775, 0.824] |
| 30-39 | 2,350 | 19.0% [17.5, 20.7] | 0.2052 | +0.0150 [+0.0007, +0.0292] | 0.927 | 0.773 [0.747, 0.798] |
| 40-49 | 1,236 | 23.1% [20.9, 25.6] | 0.2203 | -0.0111 [-0.0319, +0.0097] | 1.050 | 0.785 [0.755, 0.814] |
| 50+ | 542 | 26.8% [23.2, 30.6] | 0.2415 | -0.0260 [-0.0589, +0.0069] | 1.108 | 0.789 [0.745, 0.832] |


#### Decisions at 1:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 21-29 | 1,620 | 86.5% [84.9, 88.0] (Δ -4.6 [-6.6, -2.7]) | 62.2% [57.6, 66.5] (Δ -8.7 [-14.8, -2.6]) | 5.7% [4.6, 7.0] (Δ +1.6 [+0.1, +3.2]) | 17.3% [15.6, 19.3] (Δ +2.5 [+0.2, +4.9]) |
| 30-39 | 2,142 | 91.1% [89.9, 92.2] (reference) | 70.9% [66.5, 74.9] (reference) | 4.1% [3.3, 5.1] (reference) | 14.8% [13.4, 16.4] (reference) |
| 40-49 | 1,097 | 88.8% [86.9, 90.4] (Δ -2.4 [-4.6, -0.4]) | 65.7% [60.1, 71.0] (Δ -5.2 [-12.1, +1.7]) | 4.3% [3.2, 5.8] (Δ +0.2 [-1.3, +1.9]) | 17.1% [15.0, 19.5] (Δ +2.3 [-0.3, +5.1]) |
| 50+ | 472 | 87.1% [84.0, 89.6] (Δ -4.1 [-7.3, -1.2]) | 66.9% [58.9, 74.0] (Δ -4.0 [-13.0, +4.3]) | 5.5% [3.7, 8.2] (Δ +1.4 [-0.7, +4.3]) | 20.6% [17.2, 24.4] (Δ +5.8 [+2.0, +9.9]) |


#### Decisions at 2:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 21-29 | 1,460 | 78.0% [76.1, 79.8] (Δ -5.8 [-8.2, -3.4]) | 45.6% [41.0, 50.2] (Δ -8.1 [-14.6, -1.6]) | 11.7% [10.1, 13.5] (Δ +2.5 [+0.4, +4.6]) | 14.1% [12.4, 16.0] (Δ +1.9 [-0.4, +4.2]) |
| 30-39 | 1,968 | 83.7% [82.2, 85.2] (reference) | 53.7% [49.1, 58.3] (reference) | 9.2% [8.0, 10.6] (reference) | 12.2% [10.8, 13.7] (reference) |
| 40-49 | 1,003 | 81.1% [78.9, 83.2] (Δ -2.6 [-5.3, -0.0]) | 52.8% [47.0, 58.5] (Δ -0.9 [-8.3, +6.5]) | 10.3% [8.5, 12.4] (Δ +1.1 [-1.1, +3.5]) | 15.1% [13.0, 17.4] (Δ +2.9 [+0.3, +5.6]) |
| 50+ | 419 | 77.3% [73.6, 80.6] (Δ -6.4 [-10.4, -2.8]) | 46.9% [39.0, 55.0] (Δ -6.8 [-16.0, +2.5]) | 11.6% [8.8, 15.1] (Δ +2.4 [-0.7, +6.1]) | 16.2% [13.0, 20.1] (Δ +4.0 [+0.5, +8.1]) |


#### Decisions at 5:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 21-29 | 931 | 49.7% [47.5, 52.0] (Δ -8.4 [-11.4, -5.4]) | 17.9% [14.7, 21.7] (Δ -7.4 [-12.7, -2.0]) | 40.1% [37.6, 42.7] (Δ +6.0 [+2.7, +9.3]) | 8.7% [7.1, 10.7] (Δ +0.4 [-1.9, +2.8]) |
| 30-39 | 1,366 | 58.1% [56.1, 60.1] (reference) | 25.3% [21.5, 29.5] (reference) | 34.2% [32.1, 36.3] (reference) | 8.3% [6.9, 9.9] (reference) |
| 40-49 | 690 | 55.8% [53.0, 58.6] (Δ -2.3 [-5.7, +1.1]) | 27.3% [22.4, 32.7] (Δ +2.0 [-4.4, +8.6]) | 35.6% [32.6, 38.7] (Δ +1.4 [-2.3, +5.2]) | 11.3% [9.2, 13.9] (Δ +3.0 [+0.4, +5.9]) |
| 50+ | 272 | 50.2% [46.0, 54.4] (Δ -7.9 [-12.6, -3.3]) | 24.1% [17.9, 31.7] (Δ -1.1 [-8.7, +7.3]) | 40.3% [35.6, 45.2] (Δ +6.1 [+1.0, +11.5]) | 12.9% [9.4, 17.4] (Δ +4.6 [+0.8, +9.3]) |


#### Decisions at 10:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 21-29 | 352 | 18.8% [17.1, 20.6] (Δ -7.9 [-10.4, -5.3]) | 4.2% [2.7, 6.5] (Δ -4.1 [-7.4, -0.9]) | 76.5% [74.3, 78.7] (Δ +7.6 [+4.5, +10.6]) | 5.4% [3.5, 8.3] (Δ -0.5 [-3.4, +2.8]) |
| 30-39 | 627 | 26.7% [24.9, 28.5] (reference) | 8.3% [6.1, 11.2] (reference) | 69.0% [66.9, 71.0] (reference) | 5.9% [4.3, 8.0] (reference) |
| 40-49 | 283 | 22.9% [20.6, 25.3] (Δ -3.8 [-6.7, -0.8]) | 2.4% [1.2, 5.0] (Δ -5.8 [-9.0, -2.5]) | 70.9% [68.0, 73.7] (Δ +2.0 [-1.6, +5.5]) | 2.5% [1.2, 5.0] (Δ -3.4 [-5.9, -0.4]) |
| 50+ | 97 | 17.9% [14.9, 21.3] (Δ -8.8 [-12.3, -4.9]) | 4.1% [1.9, 8.7] (Δ -4.1 [-7.8, +1.0]) | 77.1% [72.7, 80.9] (Δ +8.1 [+3.2, +12.5]) | 6.2% [2.9, 12.8] † (Δ +0.3 [-3.7, +7.1]) |

## 6. EDUCATION

Reference group: **2 university**. Differences (Δ) are in percentage points against the reference group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.


#### Prevalence, calibration and discrimination


| Group | n | Prevalence [95% CI] | Mean predicted | Calibration discrepancy, mean(p - y) [95% CI] | Observed / expected | AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 graduate school | 2,123 | 19.6% [18.0, 21.4] | 0.1963 | -0.0002 [-0.0152, +0.0148] | 1.001 | 0.793 [0.769, 0.818] |
| 2 university | 2,825 | 23.6% [22.1, 25.2] | 0.2321 | -0.0040 [-0.0178, +0.0098] | 1.017 | 0.782 [0.761, 0.803] |
| 3 high school | 959 | 25.0% [22.4, 27.9] | 0.2556 | +0.0053 [-0.0189, +0.0296] | 0.979 | 0.783 [0.748, 0.817] |
| 4 others | 18 | suppressed |  |  |  |  |
| 0 (undocumented code, meaning unknown) | 2 | suppressed |  |  |  |  |
| 5 (undocumented code, meaning unknown) † | 63 | 7.9% [3.4, 17.3] † | 0.1912 | +0.1118 [+0.0380, +0.1856] | 0.415 | undefined (5 defaults, 58 non-defaults) |
| 6 (undocumented code, meaning unknown) | 10 | suppressed |  |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 75 | 6.7% [2.9, 14.7] † | 0.2146 | +0.1479 [+0.0787, +0.2172] | 0.311 | undefined (5 defaults, 70 non-defaults) |


#### Decisions at 1:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 graduate school | 1,960 | 92.3% [91.1, 93.4] (Δ +4.7 [+3.0, +6.4]) | 74.3% [69.9, 78.3] (Δ +10.6 [+5.0, +16.1]) | 3.3% [2.5, 4.2] (Δ -1.7 [-3.0, -0.4]) | 15.8% [14.3, 17.5] (Δ -1.4 [-3.5, +0.9]) |
| 2 university | 2,475 | 87.6% [86.3, 88.8] (reference) | 63.7% [60.0, 67.3] (reference) | 5.0% [4.2, 6.0] (reference) | 17.2% [15.7, 18.7] (reference) |
| 3 high school | 812 | 84.7% [82.3, 86.8] (Δ -2.9 [-5.6, -0.5]) | 59.6% [53.3, 65.6] (Δ -4.1 [-11.4, +2.9]) | 7.0% [5.3, 9.1] (Δ +1.9 [+0.0, +4.2]) | 17.6% [15.1, 20.4] (Δ +0.4 [-2.5, +3.6]) |
| 4 others |  | suppressed (group below 50 accounts) |  |  |  |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| 5 (undocumented code, meaning unknown) † | 58 | 92.1% [82.7, 96.6] † (Δ +4.5 [-5.0, +9.1]) | suppressed (denominator 5) (Δ n/a) | 6.9% [2.7, 16.4] † (Δ +1.9 [-2.4, +11.5]) | 6.9% [2.7, 16.4] † (Δ -10.3 [-14.7, -0.6]) |
| 6 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 66 | 88.0% [78.7, 93.6] † (Δ +0.4 [-8.9, +6.1]) | suppressed (denominator 5) (Δ n/a) | 11.4% [5.9, 21.0] † (Δ +6.4 [+0.8, +16.0]) | 6.1% [2.4, 14.6] † (Δ -11.1 [-15.1, -2.5]) |


#### Decisions at 2:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 graduate school | 1,816 | 85.5% [84.0, 87.0] (Δ +6.4 [+4.2, +8.5]) | 57.3% [52.5, 62.0] (Δ +9.5 [+3.4, +15.5]) | 7.6% [6.4, 8.9] (Δ -3.6 [-5.4, -1.7]) | 13.2% [11.7, 14.8] (Δ -1.1 [-3.2, +1.0]) |
| 2 university | 2,237 | 79.2% [77.6, 80.6] (reference) | 47.8% [44.1, 51.6] (reference) | 11.1% [9.9, 12.5] (reference) | 14.3% [12.9, 15.8] (reference) |
| 3 high school | 715 | 74.6% [71.7, 77.2] (Δ -4.6 [-7.8, -1.6]) | 42.5% [36.4, 48.8] (Δ -5.3 [-12.5, +2.0]) | 14.7% [12.3, 17.5] (Δ +3.6 [+0.8, +6.7]) | 14.3% [11.9, 17.0] (Δ +0.0 [-2.8, +3.1]) |
| 4 others |  | suppressed (group below 50 accounts) |  |  |  |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| 5 (undocumented code, meaning unknown) † | 56 | 88.9% [78.8, 94.5] † (Δ +9.7 [-0.5, +15.5]) | suppressed (denominator 5) (Δ n/a) | 10.3% [4.8, 20.8] † (Δ -0.8 [-6.5, +9.7]) | 7.1% [2.8, 17.0] † (Δ -7.1 [-11.7, +2.8]) |
| 6 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 64 | 85.3% [75.6, 91.6] † (Δ +6.1 [-3.7, +12.6]) | suppressed (denominator 5) (Δ n/a) | 14.3% [7.9, 24.3] † (Δ +3.2 [-3.3, +13.3]) | 6.2% [2.5, 15.0] † (Δ -8.0 [-12.1, +0.8]) |


#### Decisions at 5:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 graduate school | 1,244 | 58.6% [56.5, 60.7] (Δ +5.4 [+2.6, +8.2]) | 25.2% [21.3, 29.6] (Δ +1.8 [-3.4, +7.1]) | 33.2% [31.0, 35.5] (Δ -4.3 [-7.4, -1.3]) | 8.4% [7.0, 10.1] (Δ -1.9 [-4.1, +0.3]) |
| 2 university | 1,503 | 53.2% [51.4, 55.0] (reference) | 23.4% [20.3, 26.7] (reference) | 37.6% [35.6, 39.6] (reference) | 10.4% [8.9, 12.0] (reference) |
| 3 high school | 453 | 47.2% [44.1, 50.4] (Δ -6.0 [-9.6, -2.3]) | 18.3% [13.9, 23.7] (Δ -5.1 [-10.6, +1.1]) | 43.1% [39.5, 46.8] (Δ +5.5 [+1.4, +9.7]) | 9.7% [7.3, 12.8] (Δ -0.7 [-3.6, +2.7]) |
| 4 others |  | suppressed (group below 50 accounts) |  |  |  |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| 5 (undocumented code, meaning unknown) † | 39 | 61.9% [49.6, 72.9] † (Δ +8.7 [-3.8, +19.8]) | suppressed (denominator 5) (Δ n/a) | 36.2% [25.1, 49.1] † (Δ -1.4 [-12.7, +11.6]) | 5.1% [1.4, 16.9] † (Δ -5.3 [-9.3, +6.6]) |
| 6 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 45 | 60.0% [48.7, 70.3] † (Δ +6.8 [-4.7, +17.3]) | suppressed (denominator 5) (Δ n/a) | 38.6% [28.0, 50.3] † (Δ +1.0 [-9.7, +12.9]) | 4.4% [1.2, 14.8] † (Δ -5.9 [-9.5, +4.5]) |


#### Decisions at 10:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 graduate school | 593 | 27.9% [26.1, 29.9] (Δ +7.4 [+5.0, +9.9]) | 6.2% [4.3, 9.0] (Δ +1.3 [-1.4, +4.4]) | 66.8% [64.5, 69.0] (Δ -7.9 [-10.8, -5.0]) | 4.4% [3.0, 6.3] (Δ -1.3 [-3.9, +1.2]) |
| 2 university | 579 | 20.5% [19.0, 22.0] (reference) | 4.9% [3.5, 6.9] (reference) | 74.7% [72.8, 76.5] (reference) | 5.7% [4.1, 7.9] (reference) |
| 3 high school | 161 | 16.8% [14.6, 19.3] (Δ -3.7 [-6.4, -0.8]) | 4.2% [2.3, 7.5] (Δ -0.8 [-3.5, +2.8]) | 79.0% [75.9, 81.8] (Δ +4.3 [+0.7, +7.7]) | 6.2% [3.4, 11.1] (Δ +0.5 [-3.0, +5.6]) |
| 4 others |  | suppressed (group below 50 accounts) |  |  |  |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| 5 (undocumented code, meaning unknown) † | 16 | 25.4% [16.3, 37.3] † (Δ +4.9 [-4.3, +16.9]) | suppressed (denominator 5) (Δ n/a) | 72.4% [59.8, 82.2] † (Δ -2.3 [-15.0, +7.7]) | suppressed (denominator 16) (Δ n/a) |
| 6 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0, 5, 6) † | 17 | 22.7% [14.7, 33.3] † (Δ +2.2 [-6.0, +12.9]) | suppressed (denominator 5) (Δ n/a) | 75.7% [64.5, 84.2] † (Δ +1.0 [-10.3, +9.8]) | suppressed (denominator 17) (Δ n/a) |

## 7. MARRIAGE

Reference group: **2 single**. Differences (Δ) are in percentage points against the reference group with a 95% Newcombe interval; † marks a flagged small group or low-precision rate.


#### Prevalence, calibration and discrimination


| Group | n | Prevalence [95% CI] | Mean predicted | Calibration discrepancy, mean(p - y) [95% CI] | Observed / expected | AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 married | 2,680 | 23.7% [22.2, 25.4] | 0.2230 | -0.0143 [-0.0285, -0.0001] | 1.064 | 0.784 [0.763, 0.805] |
| 2 single | 3,232 | 20.8% [19.5, 22.3] | 0.2223 | +0.0141 [+0.0017, +0.0265] | 0.937 | 0.792 [0.772, 0.812] |
| 3 others † | 80 | 23.8% [15.8, 34.1] † | 0.2235 | -0.0140 [-0.0981, +0.0702] | 1.062 | undefined (19 defaults, 61 non-defaults) |
| 0 (undocumented code, meaning unknown) | 8 | suppressed |  |  |  |  |
| pooled undocumented codes (0) | 8 | suppressed |  |  |  |  |


#### Decisions at 1:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 married | 2,376 | 88.7% [87.4, 89.8] (Δ -0.3 [-1.9, +1.3]) | 66.2% [62.4, 69.8] (Δ -0.2 [-5.3, +4.9]) | 4.4% [3.6, 5.3] (Δ -0.8 [-2.0, +0.5]) | 17.7% [16.2, 19.3] (Δ +2.2 [+0.2, +4.2]) |
| 2 single | 2,875 | 89.0% [87.8, 90.0] (reference) | 66.4% [62.8, 69.9] (reference) | 5.1% [4.3, 6.0] (reference) | 15.5% [14.3, 16.9] (reference) |
| 3 others † | 72 | 90.0% [81.5, 94.8] † (Δ +1.0 [-7.5, +6.0]) | suppressed (denominator 19) (Δ n/a) | 3.3% [0.9, 11.2] † (Δ -1.8 [-4.4, +6.1]) | 18.1% [10.9, 28.5] † (Δ +2.5 [-4.8, +13.0]) |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0) |  | suppressed (group below 50 accounts) |  |  |  |


#### Decisions at 2:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 married | 2,162 | 80.7% [79.1, 82.1] (Δ -0.1 [-2.1, +1.9]) | 51.9% [48.0, 55.7] (Δ +4.0 [-1.4, +9.4]) | 10.4% [9.1, 11.8] (Δ -0.2 [-2.0, +1.6]) | 15.3% [13.8, 16.8] (Δ +2.9 [+1.0, +4.9]) |
| 2 single | 2,610 | 80.8% [79.4, 82.1] (reference) | 47.8% [44.1, 51.6] (reference) | 10.6% [9.5, 11.8] (reference) | 12.3% [11.1, 13.7] (reference) |
| 3 others † | 70 | 87.5% [78.5, 93.1] † (Δ +6.7 [-2.4, +12.5]) | suppressed (denominator 19) (Δ n/a) | 3.3% [0.9, 11.2] † (Δ -7.3 [-10.0, +0.7]) | 15.7% [9.0, 26.0] † (Δ +3.4 [-3.5, +13.7]) |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0) |  | suppressed (group below 50 accounts) |  |  |  |


#### Decisions at 5:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 married | 1,489 | 55.6% [53.7, 57.4] (Δ +2.0 [-0.5, +4.5]) | 25.3% [22.1, 28.8] (Δ +4.4 [-0.2, +8.9]) | 35.0% [33.0, 37.1] (Δ -2.8 [-5.6, -0.0]) | 10.8% [9.3, 12.5] (Δ +2.7 [+0.6, +4.7]) |
| 2 single | 1,731 | 53.6% [51.8, 55.3] (reference) | 21.0% [18.0, 24.2] (reference) | 37.9% [36.0, 39.8] (reference) | 8.1% [6.9, 9.5] (reference) |
| 3 others † | 36 | 45.0% [34.6, 55.9] † (Δ -8.6 [-19.1, +2.5]) | suppressed (denominator 19) (Δ n/a) | 49.2% [37.1, 61.4] † (Δ +11.3 [-1.0, +23.7]) | 13.9% [6.1, 28.7] † (Δ +5.7 [-2.2, +20.6]) |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0) |  | suppressed (group below 50 accounts) |  |  |  |


#### Decisions at 10:1


| Group | Accepted | Acceptance rate | False acceptance rate | False rejection rate | Default rate among accepted |
| --- | --- | --- | --- | --- | --- |
| 1 married | 629 | 23.5% [21.9, 25.1] (Δ +1.2 [-0.9, +3.4]) | 5.5% [4.0, 7.6] (Δ +0.5 [-2.0, +2.9]) | 70.9% [68.9, 72.9] (Δ -2.3 [-4.9, +0.3]) | 5.6% [4.0, 7.6] (Δ +0.8 [-1.5, +3.3]) |
| 2 single | 719 | 22.2% [20.8, 23.7] (reference) | 5.1% [3.6, 7.0] (reference) | 73.2% [71.5, 74.9] (reference) | 4.7% [3.4, 6.5] (reference) |
| 3 others † | 10 | 12.5% [6.9, 21.5] † (Δ -9.7 [-15.5, -0.6]) | suppressed (denominator 19) (Δ n/a) | 83.6% [72.4, 90.8] † (Δ +10.4 [-1.0, +17.8]) | suppressed (denominator 10) (Δ n/a) |
| 0 (undocumented code, meaning unknown) |  | suppressed (group below 50 accounts) |  |  |  |
| pooled undocumented codes (0) |  | suppressed (group below 50 accounts) |  |  |  |

## 8. Is the score associated with the attributes? (proxy diagnostics)

These diagnostics measure how strongly the score is associated with each attribute. For SEX, the value below 0.5 means females tend to have lower scores than males.


| Attribute | Statistic | Value [95% CI] | Accounts |
| --- | --- | --- | --- |
| SEX | P(score of a random female account > score of a random male account) | 0.455 [0.440, 0.470] | 3,620 female, 2,380 male |
| AGE | Spearman correlation of age with the score | -0.050 [-0.076, -0.025] | 6,000 |
| EDUCATION | share of score log-odds variance between documented levels (eta squared) | 0.0170 | 5,925 |
| MARRIAGE | share of score log-odds variance between documented levels (eta squared) | 0.00014 | 5,992 |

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
are scenario inputs, would be distributed across groups in one 2005 Taiwanese validation sample.


## 10. Limitations

- One snapshot of one issuer in 2005, in one country. The attributes are recorded as in the source file, and their coding was not verified beyond the published documentation.
- Group sample sizes are modest for some groups, and many group-level intervals are wide. A difference with an interval that includes zero is not evidence of equality.
- The costs are scenario inputs, and the decisions are hypothetical. The audit says nothing about actual lending practice.
- Comparisons are on the same validation sample that was already used in Phases 4 and 5, so none of these results is confirmatory.
- Intersectional groups (for example SEX by AGE) are not examined because of sample size.
- Proxy diagnostics are marginal associations and do not identify which features carry group information.
