# Economic decision optimization, policy sensitivity and value of predictive information

Phase 6 of the consumer credit risk study. All results use the **validation sample only** (the final holdout is untouched) and the predictions, calibrators and model configuration fixed in Phases 4 and 5. The text and tables are generated from `reports/economic_decisions.json` by `python -m credit_risk.economics.runner`.

## 1. Provenance and status of the evidence

| Item | Value |
| --- | --- |
| Approved checkpoint | `a020008` (ancestor of HEAD: True) |
| Workbook SHA-256 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |
| Partition SHA-256 | `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8` |
| Development out-of-fold predictions SHA-256 | `f56b8d99c714dbf637effac6727a36f580151c7c077be220fef4215fc638b106` |
| Validation predictions SHA-256 | `c547f65cef903ef94486c8e0fbc05095c38103414c461467f45516e9d406e368` |
| Isotonic knots SHA-256 | `772200aeba2a226710938118c9575165a43223f02224a152cb4bf6f821d492cc` |
| Phase 5 results SHA-256 | `7dc78de930360715e7ed7e8734b35eaec667abd057fe4f639669eb1cd9c504b0` |
| Final evaluation protocol digest (SHA-256 of the canonical protocol block) | `ed4d50d91ea378e773675672aec461ff0f79af01c93590a041c1fc09b3926c2b` |
| Protocol frozen (UTC) | 2026-12-01T03:32:38Z |
| Economic results computed before the freeze | False |
| Validation accounts | 6,000 (1,330 defaults, 22.17%) |
| Development accounts | 18,000 (default rate 22.06%) |
| Outcome vector matches the authorized frames | True |
| Spearman, PAY_0 versus primary probability | 0.444 |
| Phase 5 scenario costs reproduced | 4 scenarios, maximum absolute difference 0.0 |


The validation outcomes and the four Phase 5 scenarios (1:1, 2:1, 5:1 and 10:1) had been examined before this phase. The evaluation protocol was frozen before any new economic result was computed. Every Phase 6 analysis on the validation sample is exploratory and descriptive. Newly specified analyses are not independent confirmatory evidence. Intervals are conditional on fixed predictions and are not adjusted for multiplicity. The only pre-specified inferential comparisons are the holdout family below.

## 2. Summary of findings

1. **Decision rule.** The Bayes threshold \(t=C/(L+C)\) falls from 0.667 at 0.5:1 to 0.048 at 20:1, and the primary random forest accepts 93.3% and 5.7% of validation accounts at those ratios. Realized cost per account is reported with the expected cost kept separate.
2. **Benchmarks.** The economic rule has a lower realized cost than both accept-all and reject-all at 10 of 10 ratios (the point estimate). Against the 0.5 cutoff, the paired interval for the realized reduction lies above zero at 0.5:1, 1.5:1, 2:1, 3:1, 5:1, 7.5:1, 10:1, 15:1 and 20:1; against the development-selected constant policy, at 0.5:1, 1:1, 1.5:1, 2:1, 3:1, 5:1, 7.5:1, 10:1, 15:1 and 20:1. These intervals are descriptive and unadjusted for multiplicity.
3. **H4.** The two rules coincide at 1:1 (mathematically and empirically, 0 changed decisions). At the other ratios they differ for between 266 and 4,992 of 6,000 accounts (up to 83.2% at 20:1). Whether that difference lowers cost is a separate question, answered in section 7.
4. **Value of information.** The model-implied value \(V=R_0-R_1\) of the random forest is largest, among the ten ratios, at 3:1 (0.2532 per account, 37.9% of the cost of the best constant policy). It is nonnegative by construction (Jensen) and is not a test of the model.
5. **Random forest versus logit.** On realized cost (paired interval excluding zero): the random forest is cheaper than the isotonic logit benchmark at 3:1, 5:1, 7.5:1, 10:1, 15:1 and 20:1. At the other ratios the difference is not distinguishable from zero in this sample.
6. **Capacity, calibration and fairness.** Capacity constraints bind only when the capacity is below the number of accounts the unconstrained rule accepts (section 9). Applying the four fitted recalibrators changes at most 107 of 6,000 decisions at any ratio (realized-cost intervals exclude zero in 3 of 40 comparisons); log-odds shifts of up to 0.25 change up to 758 (section 10). The fairness audit is in `fairness_assessment.md`.
7. **Status.** Every number is validation-sample, exploratory and descriptive, computed with predictions and calibrators that were fixed before this phase. The only pre-specified inferential comparisons are the holdout family in the frozen manifest, which was not evaluated.

## 3. Decision-theoretic framework


### 3.1 Cost matrix and the conditional expected cost

Each account receives one of two hypothetical policy actions, **accept** (leave the account
open on current terms) or **reject** (close or decline to extend it). Costs are scenario inputs,
not estimates. They are not a loss given default, an exposure at default, an income, or a profit,
because the data contain none of those quantities.

| | Does not default (\(Y=0\)) | Defaults (\(Y=1\)) |
| --- | --- | --- |
| Accept | \(0\) | \(L\) |
| Reject | \(C\) | \(0\) |

\(L>0\) is the cost of accepting an account that defaults and \(C>0\) the cost of rejecting an
account that would not have defaulted. Only the ratio \(L:C\) matters for the decision. Costs in
this report use \(C=1\), so a policy's cost per account is in units of \(C\).

For an account with default probability \(p=P(Y=1\mid x)\):

\[
E[\text{cost}\mid \text{accept},x]=pL,\qquad E[\text{cost}\mid \text{reject},x]=(1-p)C .
\]

### 3.2 The Bayes rule

Accepting has the smaller expected cost exactly when \(pL\le(1-p)C\), that is, when

\[
p \le t=\frac{C}{L+C}.
\]

The incremental expected cost of accepting instead of rejecting is \(\delta(p)=pL-(1-p)C=p(L+C)-C\).
It is strictly increasing in \(p\) and equals zero at \(p=t\). The rule therefore minimizes
expected cost account by account, and hence in total, for any set of accounts. Ties
(\(p=t\) exactly) are accepted in this study, a convention that was fixed in advance and affects
no result unless an account sits exactly on the threshold. At \(L=C\) the threshold is exactly
\(1/2\), the conventional classification cutoff. For \(L>C\) the threshold falls below one half
(the rule is more cautious) and for \(L<C\) it rises above one half.

**Assumptions.** The rule is optimal under: (i) risk neutrality, so only expected cost matters;
(ii) correct probabilities, \(p\) is the true conditional default probability; (iii) constant
costs, \(L\) and \(C\) do not vary by account; (iv) no portfolio dependence, accounts do not
interact through capacity, concentration, correlation or funding; (v) the action does not change
the account's outcome, which is why the realized cost of an action on an existing cardholder can
be evaluated from the observed outcome. None of these holds exactly. In particular the
probabilities are estimates (Phase 5 showed they are approximately but not exactly calibrated),
and the 2005 Taiwanese data contain no information on balances, recoveries or revenue. No causal
claim is made: the actions are hypothetical and the study evaluates how a decision rule would
have scored against observed outcomes, not what would have happened had the action been taken.

### 3.3 Estimated probabilities and the cost of error

If the rule is applied to an estimate \(\hat p\) instead of \(p\), a decision is wrong only when
\(\hat p\) and \(p\) lie on opposite sides of \(t\), and the excess expected cost of such a
decision is \(|\delta(p)|=(L+C)\,|p-t|\). The total excess cost is therefore

\[
\text{regret}=(L+C)\;E\!\left[\,|p-t|\;\mathbf 1\{\hat p\le t<p\ \text{or}\ p\le t<\hat p\}\right].
\]

Two effects pull in opposite directions, and neither one alone locates the cost of error.

- **Susceptibility.** An account is misclassified only if the error is large enough to carry
  \(\hat p\) across \(t\). Accounts near \(t\) are therefore the most susceptible to small probability
  perturbations: a small error flips them, while an account far from \(t\) is unaffected unless the error
  is large.
- **Severity.** Each wrong decision costs \((L+C)\,|p-t|\), so an incorrect decision far from \(t\) has a
  larger excess expected cost than one near \(t\). A flip of an account that sits exactly at \(t\) costs
  nothing.

Which accounts dominate the total depends on the distribution of the errors \(\hat p-p\) and on the density of
\(p\) around \(t\). If the errors are small, only near-threshold accounts can flip and each flip is cheap. If
the errors are large or biased in some region (a tail, a subgroup), accounts farther from \(t\) flip and cost
more each. A calibration error that does not move any account across \(t\) costs nothing. This is why global
calibration is not enough, and why the report examines calibration in the accepted set, near the threshold and in
the tails.

A shift of the log odds by \(\Delta\) is exactly equivalent to rescaling the cost ratio. Accept
if \(\operatorname{odds}(p)\,e^{\Delta}\le C/L\), which is the same as
\(\operatorname{odds}(p)\le C/(Le^{\Delta})\), the Bayes rule for a loss \(Le^{\Delta}\). The
shift sensitivity in section 10 can therefore be read as sensitivity to the unobservable cost ratio.


## 4. Frozen protocol

The protocol (the full record is in `reports/final_evaluation_protocol.json`) fixed, before any economic result, the following. **Models:** the primary is the frozen uncalibrated random forest (identity calibration) and the benchmark is the expanded logit with its isotonic calibrator; the uncalibrated logit and the Phase 5 logistic and beta recalibrators are sensitivity checks. **Costs:** \(C=1\) and \(L/C\in\{0.5,1,1.5,2,3,5,7.5,10,15,20\}\), plus a geometric dense grid of 81 ratios from 0.5 to 20. **Thresholds:** analytic, accept if \(p\le C/(L+C)\). **Benchmarks:** accept all, reject all, the 0.5 cutoff, the best constant policy chosen from development prevalence, and the logit under the same rule. **Capacity:** 25%, 50% and 75% of accounts. **Bootstrap:** 1,000 paired account replicates, percentile 95% intervals, seed `DEFAULT_SEED + 700`. **Fairness:** SEX, AGE, EDUCATION and MARRIAGE at 1:1, 2:1, 5:1 and 10:1, with the age bands and handling of undocumented codes defined in advance. **Original H4** is preserved verbatim in the manifest. **Prospective versus exploratory:** the holdout comparison family is prospective. Everything computed here is exploratory.

## 5. Results across the ten cost scenarios

Primary model: random forest, identity calibration, accept if \(p\le C/(L+C)\). Realized cost is the observed mean cost per account (\(C=1\)) with a paired bootstrap interval. Expected cost is the mean of \(\min(pL,(1-p)C)\) when each account takes the action the rule selected, evaluated with the model's probabilities, and is reported separately. Rates with an empty group are reported as undefined, never as zero.


| L:C | Threshold | Accepted | Rejected | Acceptance rate | Default rate, accepted | Default rate, rejected | False accepts | False rejects | Realized cost per account [95% CI] | Expected cost per account | Expected - realized |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.6667 | 5,597 | 403 | 93.3% | 18.6% | 71.7% | 1,041 | 114 | 0.1057 [0.0997, 0.1118] | 0.1049 | -0.0009 |
| 1:1 | 0.5000 | 5,331 | 669 | 88.8% | 16.6% | 66.8% | 883 | 222 | 0.1842 [0.1743, 0.1947] | 0.1841 | -0.0001 |
| 1.5:1 | 0.4000 | 5,031 | 969 | 83.9% | 14.7% | 60.7% | 742 | 381 | 0.2490 [0.2345, 0.2625] | 0.2519 | +0.0029 |
| 2:1 | 0.3333 | 4,850 | 1,150 | 80.8% | 13.7% | 57.8% | 665 | 485 | 0.3025 [0.2857, 0.3205] | 0.3114 | +0.0089 |
| 3:1 | 0.2500 | 4,414 | 1,586 | 73.6% | 11.7% | 51.3% | 516 | 772 | 0.3867 [0.3647, 0.4108] | 0.4147 | +0.0280 |
| 5:1 | 0.1667 | 3,259 | 2,741 | 54.3% | 9.4% | 37.3% | 307 | 1,718 | 0.5422 [0.5140, 0.5710] | 0.5599 | +0.0177 |
| 7.5:1 | 0.1176 | 2,067 | 3,933 | 34.4% | 7.1% | 30.1% | 146 | 2,749 | 0.6407 [0.6132, 0.6717] | 0.6554 | +0.0147 |
| 10:1 | 0.0909 | 1,359 | 4,641 | 22.7% | 5.1% | 27.2% | 69 | 3,380 | 0.6783 [0.6515, 0.7078] | 0.7033 | +0.0249 |
| 15:1 | 0.0625 | 687 | 5,313 | 11.5% | 4.2% | 24.5% | 29 | 4,012 | 0.7412 [0.7158, 0.7703] | 0.7471 | +0.0060 |
| 20:1 | 0.0476 | 339 | 5,661 | 5.7% | 2.7% | 23.3% | 9 | 4,340 | 0.7533 [0.7330, 0.7772] | 0.7639 | +0.0106 |


![Validation cost curves](figures/validation_cost_curves.png)


The expected cost is the model's own prediction of the realized cost, and the last column is expected minus realized. The model's expected cost lies inside the realized-cost interval at 9 of 10 ratios (outside at 3:1). Expected-versus-realized agreement is a check on calibration in the accepted set, not a test of the policy.

## 6. Benchmark comparisons

All reductions are benchmark cost minus the cost of the primary random forest economic rule, so a positive value favors the primary policy. Relative reductions are reduction divided by the benchmark cost. They are computed on each bootstrap replicate and are reported as undefined, not as zero, when the benchmark cost is zero. The development-selected constant policy is the accept-all or reject-all action with the smaller expected cost at the development default rate, chosen before any validation outcome enters the choice.

**Realized cost per account of every policy.**

| L:C | RF economic | Logit (isotonic), economic | Logit (uncalibrated), economic | RF, 0.5 cutoff | Development constant | Accept all | Reject all | Constant action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1057 | 0.1031 | 0.1043 | 0.1106 | 0.1108 | 0.1108 | 0.7783 | accept_all |
| 1:1 | 0.1842 | 0.1818 | 0.1820 | 0.1842 | 0.2217 | 0.2217 | 0.7783 | accept_all |
| 1.5:1 | 0.2490 | 0.2467 | 0.2481 | 0.2577 | 0.3325 | 0.3325 | 0.7783 | accept_all |
| 2:1 | 0.3025 | 0.3050 | 0.3058 | 0.3313 | 0.4433 | 0.4433 | 0.7783 | accept_all |
| 3:1 | 0.3867 | 0.4080 | 0.4105 | 0.4785 | 0.6650 | 0.6650 | 0.7783 | accept_all |
| 5:1 | 0.5422 | 0.5778 | 0.5775 | 0.7728 | 0.7783 | 1.1083 | 0.7783 | reject_all |
| 7.5:1 | 0.6407 | 0.6807 | 0.6817 | 1.1407 | 0.7783 | 1.6625 | 0.7783 | reject_all |
| 10:1 | 0.6783 | 0.7280 | 0.7407 | 1.5087 | 0.7783 | 2.2167 | 0.7783 | reject_all |
| 15:1 | 0.7412 | 0.7880 | 0.7862 | 2.2445 | 0.7783 | 3.3250 | 0.7783 | reject_all |
| 20:1 | 0.7533 | 0.7783 | 0.7957 | 2.9803 | 0.7783 | 4.4333 | 0.7783 | reject_all |

**Against the development-selected constant policy.**

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1108 | 0.1057 | +0.0051 [+0.0003, +0.0094] | 0.0459 [0.0023, 0.0840] | +0.0064 [+0.0057, +0.0071] |
| 1:1 | 0.2217 | 0.1842 | +0.0375 [+0.0287, +0.0463] | 0.1692 [0.1308, 0.2082] | +0.0386 [+0.0353, +0.0415] |
| 1.5:1 | 0.3325 | 0.2490 | +0.0835 [+0.0697, +0.0973] | 0.2511 [0.2141, 0.2853] | +0.0821 [+0.0763, +0.0875] |
| 2:1 | 0.4433 | 0.3025 | +0.1408 [+0.1220, +0.1580] | 0.3177 [0.2828, 0.3508] | +0.1339 [+0.1252, +0.1426] |
| 3:1 | 0.6650 | 0.3867 | +0.2783 [+0.2505, +0.3075] | 0.4185 [0.3876, 0.4508] | +0.2532 [+0.2389, +0.2678] |
| 5:1 | 0.7783 | 0.5422 | +0.2362 [+0.2038, +0.2677] | 0.3034 [0.2629, 0.3419] | +0.2175 [+0.2112, +0.2242] |
| 7.5:1 | 0.7783 | 0.6407 | +0.1377 [+0.1029, +0.1688] | 0.1769 [0.1342, 0.2150] | +0.1220 [+0.1167, +0.1274] |
| 10:1 | 0.7783 | 0.6783 | +0.1000 [+0.0675, +0.1293] | 0.1285 [0.0870, 0.1644] | +0.0741 [+0.0699, +0.0784] |
| 15:1 | 0.7783 | 0.7412 | +0.0372 [+0.0073, +0.0628] | 0.0478 [0.0094, 0.0804] | +0.0302 [+0.0276, +0.0331] |
| 20:1 | 0.7783 | 0.7533 | +0.0250 [+0.0030, +0.0435] | 0.0321 [0.0038, 0.0559] | +0.0135 [+0.0118, +0.0153] |

**Against accept-all.**

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1108 | 0.1057 | +0.0051 [+0.0003, +0.0094] | 0.0459 [0.0023, 0.0840] | +0.0064 [+0.0057, +0.0071] |
| 1:1 | 0.2217 | 0.1842 | +0.0375 [+0.0287, +0.0463] | 0.1692 [0.1308, 0.2082] | +0.0386 [+0.0353, +0.0415] |
| 1.5:1 | 0.3325 | 0.2490 | +0.0835 [+0.0697, +0.0973] | 0.2511 [0.2141, 0.2853] | +0.0821 [+0.0763, +0.0875] |
| 2:1 | 0.4433 | 0.3025 | +0.1408 [+0.1220, +0.1580] | 0.3177 [0.2828, 0.3508] | +0.1339 [+0.1252, +0.1426] |
| 3:1 | 0.6650 | 0.3867 | +0.2783 [+0.2505, +0.3075] | 0.4185 [0.3876, 0.4508] | +0.2532 [+0.2389, +0.2678] |
| 5:1 | 1.1083 | 0.5422 | +0.5662 [+0.5140, +0.6160] | 0.5108 [0.4817, 0.5396] | +0.5533 [+0.5272, +0.5790] |
| 7.5:1 | 1.6625 | 0.6407 | +1.0218 [+0.9403, +1.1041] | 0.6146 [0.5892, 0.6379] | +1.0143 [+0.9737, +1.0524] |
| 10:1 | 2.2167 | 0.6783 | +1.5383 [+1.4235, +1.6478] | 0.6940 [0.6729, 0.7130] | +1.5231 [+1.4694, +1.5742] |
| 15:1 | 3.3250 | 0.7412 | +2.5838 [+2.4122, +2.7494] | 0.7771 [0.7611, 0.7906] | +2.5923 [+2.5129, +2.6664] |
| 20:1 | 4.4333 | 0.7533 | +3.6800 [+3.4502, +3.8968] | 0.8301 [0.8184, 0.8405] | +3.6887 [+3.5841, +3.7867] |

**Against reject-all.**

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.7783 | 0.1057 | +0.6726 [+0.6577, +0.6881] | 0.8641 [0.8550, 0.8731] | +0.6725 [+0.6659, +0.6795] |
| 1:1 | 0.7783 | 0.1842 | +0.5942 [+0.5755, +0.6135] | 0.7634 [0.7475, 0.7787] | +0.5933 [+0.5860, +0.6007] |
| 1.5:1 | 0.7783 | 0.2490 | +0.5293 [+0.5078, +0.5513] | 0.6801 [0.6599, 0.7009] | +0.5255 [+0.5182, +0.5332] |
| 2:1 | 0.7783 | 0.3025 | +0.4758 [+0.4513, +0.5003] | 0.6113 [0.5864, 0.6356] | +0.4660 [+0.4584, +0.4736] |
| 3:1 | 0.7783 | 0.3867 | +0.3917 [+0.3630, +0.4198] | 0.5032 [0.4703, 0.5339] | +0.3627 [+0.3553, +0.3704] |
| 5:1 | 0.7783 | 0.5422 | +0.2362 [+0.2038, +0.2677] | 0.3034 [0.2629, 0.3419] | +0.2175 [+0.2112, +0.2242] |
| 7.5:1 | 0.7783 | 0.6407 | +0.1377 [+0.1029, +0.1688] | 0.1769 [0.1342, 0.2150] | +0.1220 [+0.1167, +0.1274] |
| 10:1 | 0.7783 | 0.6783 | +0.1000 [+0.0675, +0.1293] | 0.1285 [0.0870, 0.1644] | +0.0741 [+0.0699, +0.0784] |
| 15:1 | 0.7783 | 0.7412 | +0.0372 [+0.0073, +0.0628] | 0.0478 [0.0094, 0.0804] | +0.0302 [+0.0276, +0.0331] |
| 20:1 | 0.7783 | 0.7533 | +0.0250 [+0.0030, +0.0435] | 0.0321 [0.0038, 0.0559] | +0.0135 [+0.0118, +0.0153] |

**Against the conventional 0.5 cutoff applied to the same probabilities.**

| L:C | Benchmark realized cost | RF economic realized cost | Absolute realized reduction [95% CI] | Relative realized reduction [95% CI] | Expected-cost reduction under RF probabilities [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1106 | 0.1057 | +0.0048 [+0.0008, +0.0087] | 0.0437 [0.0069, 0.0772] | +0.0054 [+0.0046, +0.0061] |
| 1:1 | 0.1842 | 0.1842 | +0.0000 [+0.0000, +0.0000] | 0.0000 [0.0000, 0.0000] | +0.0000 [+0.0000, +0.0000] |
| 1.5:1 | 0.2577 | 0.2490 | +0.0087 [+0.0018, +0.0163] | 0.0339 [0.0070, 0.0612] | +0.0060 [+0.0052, +0.0068] |
| 2:1 | 0.3313 | 0.3025 | +0.0288 [+0.0178, +0.0398] | 0.0870 [0.0549, 0.1164] | +0.0202 [+0.0182, +0.0223] |
| 3:1 | 0.4785 | 0.3867 | +0.0918 [+0.0712, +0.1127] | 0.1919 [0.1545, 0.2273] | +0.0645 [+0.0595, +0.0695] |
| 5:1 | 0.7728 | 0.5422 | +0.2307 [+0.1907, +0.2725] | 0.2985 [0.2559, 0.3399] | +0.2145 [+0.2030, +0.2259] |
| 7.5:1 | 1.1407 | 0.6407 | +0.5001 [+0.4319, +0.5669] | 0.4384 [0.3982, 0.4738] | +0.4880 [+0.4687, +0.5073] |
| 10:1 | 1.5087 | 0.6783 | +0.8303 [+0.7325, +0.9245] | 0.5504 [0.5152, 0.5797] | +0.8091 [+0.7828, +0.8362] |
| 15:1 | 2.2445 | 0.7412 | +1.5033 [+1.3606, +1.6417] | 0.6698 [0.6438, 0.6921] | +1.5032 [+1.4628, +1.5448] |
| 20:1 | 2.9803 | 0.7533 | +2.2270 [+2.0398, +2.4199] | 0.7472 [0.7270, 0.7645] | +2.2244 [+2.1694, +2.2814] |

The last column evaluates every policy under the random forest's own probabilities. It is not comparable with the realized column: it is an expected cost under the model, so the Bayes rule cannot lose to any other rule on it (a non-positive expected difference to any rival is a mathematical property, not a finding).

## 7. H4: policy disagreement with the conventional cutoff

Original H4: economic decision thresholds produce different credit decisions than a conventional classification threshold, judged by the size of the symmetric difference of the two accept sets at more than one cost ratio.



**Mathematical statement.** The conventional rule accepts \(A_{1/2}=\{p\le 1/2\}\) and the
economic rule accepts \(A_t=\{p\le t\}\). Their symmetric difference is

\[
A_{1/2}\,\triangle\,A_t=\{\min(t,\tfrac12)<p\le\max(t,\tfrac12)\},
\]

so one set contains the other and the number of changed decisions is the number of accounts whose
probability lies between \(t\) and \(1/2\). The difference is empty if and only if \(t=1/2\), that
is \(L=C\). For \(L>C\) every changed account is accepted by the conventional rule and rejected by
the economic rule. For \(L<C\) the direction reverses.

The direction of the realized saving depends on the direction of the move, and it reverses when
\(L<C\). Let the changed set contain \(m\) accounts of which \(d\) default, so the observed default rate
is \(d/m\).

- **\(L>C\) (\(t<\tfrac12\)): accept to reject.** One account changes cost by \(C\,(1-y)-L\,y\), which is a
  saving exactly when the account defaults. Over the set the change is \(C(m-d)-Ld\), a saving if and only if
  \(d/m>t\).
- **\(L<C\) (\(t>\tfrac12\)): reject to accept.** One account changes cost by \(L\,y-C\,(1-y)\), which is a
  saving exactly when the account does not default. Over the set the change is \(Ld-C(m-d)\), a saving if and
  only if \(d/m<t\).
- **\(L=C\):** the set is empty.

The break-even rate is \(t=C/(L+C)\) in both cases. Comparing the observed default rate among the changed
accounts with \(t\) is a direct empirical check of whether the realized saving is plausible given the
outcomes of the accounts that change, and the comparison points the other way at \(L<C\).


**Empirical symmetric difference and cost differences** (economic minus conventional, negative means the economic rule is cheaper per account).

| L:C | Threshold | Changed accounts | Share | Direction | Observed default rate, changed accounts | Break-even rate | Realized cost difference [95% CI] | Expected cost difference [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.6667 | 266 | 4.43% | 0 accept→reject, 266 reject→accept | 59.4% | 66.7% | -0.0048 [-0.0087, -0.0008] | -0.0054 [-0.0061, -0.0046] |
| 1:1 | 0.5000 | 0 | 0.00% | 0 accept→reject, 0 reject→accept | n/a | 50.0% | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| 1.5:1 | 0.4000 | 300 | 5.00% | 300 accept→reject, 0 reject→accept | 47.0% | 40.0% | -0.0087 [-0.0163, -0.0018] | -0.0060 [-0.0068, -0.0052] |
| 2:1 | 0.3333 | 481 | 8.02% | 481 accept→reject, 0 reject→accept | 45.3% | 33.3% | -0.0288 [-0.0398, -0.0178] | -0.0202 [-0.0223, -0.0182] |
| 3:1 | 0.2500 | 917 | 15.28% | 917 accept→reject, 0 reject→accept | 40.0% | 25.0% | -0.0918 [-0.1127, -0.0712] | -0.0645 [-0.0695, -0.0595] |
| 5:1 | 0.1667 | 2,072 | 34.53% | 2,072 accept→reject, 0 reject→accept | 27.8% | 16.7% | -0.2307 [-0.2725, -0.1907] | -0.2145 [-0.2259, -0.2030] |
| 7.5:1 | 0.1176 | 3,264 | 54.40% | 3,264 accept→reject, 0 reject→accept | 22.6% | 11.8% | -0.5001 [-0.5669, -0.4319] | -0.4880 [-0.5073, -0.4687] |
| 10:1 | 0.0909 | 3,972 | 66.20% | 3,972 accept→reject, 0 reject→accept | 20.5% | 9.1% | -0.8303 [-0.9245, -0.7325] | -0.8091 [-0.8362, -0.7828] |
| 15:1 | 0.0625 | 4,644 | 77.40% | 4,644 accept→reject, 0 reject→accept | 18.4% | 6.2% | -1.5033 [-1.6417, -1.3606] | -1.5032 [-1.5448, -1.4628] |
| 20:1 | 0.0476 | 4,992 | 83.20% | 4,992 accept→reject, 0 reject→accept | 17.5% | 4.8% | -2.2270 [-2.4199, -2.0398] | -2.2244 [-2.2814, -2.1694] |

An observed default rate among the changed accounts above the break-even rate means the move lowered realized cost. At L > C the changed accounts are moved from accept to reject, so a default rate above t is a saving; at L < C they are moved the other way and a rate below t is a saving. Cost differences are per account over all validation accounts, so the cost impact is the number of changed accounts times the per-account gap, divided by the number of accounts.

**Equal-cost verification.** At L = C the threshold is 0.5, it equals the conventional cutoff: True; the number of accounts whose decision changes is 0, and the realized and expected cost differences are 0.0 and 0.0.

**Interpretation.** H4 is a statement about disagreement and is satisfied by construction wherever \(L\ne C\): the rules cannot pick the same accounts when the thresholds differ and some account lies between them. The size of the disagreement depends on how many predicted probabilities fall in the interval between \(t\) and \(1/2\). The sign of the expected-cost difference is nonpositive by construction. The realized-cost difference is the empirical question and is judged by its interval.

## 8. Value of predictive information


Let \(\pi\) denote the default rate used by the uninformed policy. With no account-level
information the best policy accepts everyone or rejects everyone, so the expected cost of the
best constant policy is

\[
R_0=\min(\pi L,\,(1-\pi)C).
\]

With the probabilities, the expected cost of the Bayes policy is

\[
R_1=E\big[\min(pL,\,(1-p)C)\big],
\]

and the value of the predictive information is \(V=R_0-R_1\).

**Nonnegativity.** The function \(q\mapsto\min(qL,(1-q)C)\) is concave. If the probabilities are
coherent, \(E[p]=\pi\), Jensen's inequality gives \(R_1\le R_0\), so \(V\ge0\). The model-implied
value computed here uses the model's own mean probability as \(\pi\), so it is nonnegative by
construction and is not evidence that the model helps. Information cannot be worth more than
removing the whole constant-policy cost, \(V\le R_0\), because a perfect predictor would cost
zero. \(V\) is zero at extreme cost ratios, where the best action is the same for every account,
and largest near the ratio at which the constant policy is indifferent, \(L/C=(1-\pi)/\pi\).

The **realized** value is different. It is the observed cost of the development-selected constant
policy minus the observed cost of the model policy on the validation accounts. It uses real
outcomes, it is not forced to be nonnegative, and it can be negative when the model's decisions
are worse than the constant policy on this sample. The two quantities answer different questions
and are reported separately.


#### Model-implied value

\(R_0\) uses each model's own mean predicted probability as \(\pi\), so \(E[p]=\pi\) and \(V\ge0\) holds. Model-implied quantities are conditional on the model's probabilities being right.

| L:C | RF R0 | RF R1 | RF V [95% CI] | RF V / R0 | Logit R0 | Logit R1 | Logit V [95% CI] | Logit V / R0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.1113 | 0.1049 | 0.0064 [0.0057, 0.0071] | 5.8% | 0.1108 | 0.1048 | 0.0059 [0.0051, 0.0066] | 5.3% |
| 1:1 | 0.2226 | 0.1841 | 0.0386 [0.0353, 0.0415] | 17.3% | 0.2215 | 0.1786 | 0.0429 [0.0396, 0.0460] | 19.4% |
| 1.5:1 | 0.3339 | 0.2519 | 0.0821 [0.0763, 0.0875] | 24.6% | 0.3323 | 0.2454 | 0.0868 [0.0807, 0.0926] | 26.1% |
| 2:1 | 0.4453 | 0.3114 | 0.1339 [0.1252, 0.1426] | 30.1% | 0.4430 | 0.3055 | 0.1375 [0.1288, 0.1462] | 31.0% |
| 3:1 | 0.6679 | 0.4147 | 0.2532 [0.2389, 0.2678] | 37.9% | 0.6645 | 0.4130 | 0.2515 [0.2371, 0.2658] | 37.8% |
| 5:1 | 0.7774 | 0.5599 | 0.2175 [0.2112, 0.2242] | 28.0% | 0.7785 | 0.5782 | 0.2003 [0.1944, 0.2065] | 25.7% |
| 7.5:1 | 0.7774 | 0.6554 | 0.1220 [0.1167, 0.1274] | 15.7% | 0.7785 | 0.6728 | 0.1056 [0.1013, 0.1100] | 13.6% |
| 10:1 | 0.7774 | 0.7033 | 0.0741 [0.0699, 0.0784] | 9.5% | 0.7785 | 0.7322 | 0.0463 [0.0438, 0.0489] | 6.0% |
| 15:1 | 0.7774 | 0.7471 | 0.0302 [0.0276, 0.0331] | 3.9% | 0.7785 | 0.7774 | 0.0011 [0.0008, 0.0014] | 0.1% |
| 20:1 | 0.7774 | 0.7639 | 0.0135 [0.0118, 0.0153] | 1.7% | 0.7785 | 0.7785 | 0.0000 [0.0000, 0.0000] | 0.0% |

#### Realized value against the development-selected constant policy

Realized value is the observed cost of the constant policy minus the observed cost of the model policy. It can be negative and is not forced to be nonnegative.

| L:C | Constant action | Constant policy realized cost | RF realized value [95% CI] | RF value / constant cost | Logit (isotonic) realized value [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | accept_all | 0.1108 | +0.0051 [+0.0003, +0.0094] | 4.6% | +0.0078 [+0.0032, +0.0118] |
| 1:1 | accept_all | 0.2217 | +0.0375 [+0.0287, +0.0463] | 16.9% | +0.0398 [+0.0307, +0.0490] |
| 1.5:1 | accept_all | 0.3325 | +0.0835 [+0.0697, +0.0973] | 25.1% | +0.0858 [+0.0724, +0.0987] |
| 2:1 | accept_all | 0.4433 | +0.1408 [+0.1220, +0.1580] | 31.8% | +0.1383 [+0.1202, +0.1555] |
| 3:1 | accept_all | 0.6650 | +0.2783 [+0.2505, +0.3075] | 41.9% | +0.2570 [+0.2295, +0.2835] |
| 5:1 | reject_all | 0.7783 | +0.2362 [+0.2038, +0.2677] | 30.3% | +0.2005 [+0.1648, +0.2370] |
| 7.5:1 | reject_all | 0.7783 | +0.1377 [+0.1029, +0.1688] | 17.7% | +0.0976 [+0.0625, +0.1282] |
| 10:1 | reject_all | 0.7783 | +0.1000 [+0.0675, +0.1293] | 12.8% | +0.0503 [+0.0107, +0.0857] |
| 15:1 | reject_all | 0.7783 | +0.0372 [+0.0073, +0.0628] | 4.8% | -0.0097 [-0.0235, +0.0017] |
| 20:1 | reject_all | 0.7783 | +0.0250 [+0.0030, +0.0435] | 3.2% | +0.0000 [+0.0000, +0.0000] |

#### Is the difference between the random forest and the logit economically meaningful?

Phase 5 found small differences in discrimination and proper scoring rules between the two models. The table converts the gap to cost units per 1,000 accounts, with C = 1 per account. Positive favors the random forest.

| L:C | Realized RF - logit value, per 1,000 accounts [95% CI] | Model-implied RF - logit value, per 1,000 accounts [95% CI] | Realized difference as share of constant-policy cost |
| --- | --- | --- | --- |
| 0.5:1 | -2.6667 [-6.0833, +0.5021] | +0.5155 [-0.0143, +1.0381] | -2.41% |
| 1:1 | -2.3333 [-6.6667, +1.6667] | -4.3229 [-5.6509, -2.9281] | -1.05% |
| 1.5:1 | -2.3333 [-7.7521, +3.1688] | -4.7634 [-6.7636, -2.7691] | -0.70% |
| 2:1 | +2.5000 [-4.1708, +9.3375] | -3.6376 [-6.2230, -0.9762] | +0.56% |
| 3:1 | +21.3333 [+9.5000, +32.8333] | +1.6938 [-2.6150, +5.8676] | +3.21% |
| 5:1 | +35.6667 [+13.3333, +59.1667] | +17.2046 [+12.6425, +21.6409] | +4.58% |
| 7.5:1 | +40.0833 [+12.0708, +69.0083] | +16.3263 [+12.2020, +20.4704] | +5.15% |
| 10:1 | +49.6667 [+17.1292, +86.3375] | +27.7736 [+24.4947, +31.5638] | +6.38% |
| 15:1 | +46.8333 [+18.0000, +74.1708] | +29.1491 [+26.5790, +31.8613] | +6.02% |
| 20:1 | +25.0000 [+2.9958, +43.5042] | +13.4611 [+11.7515, +15.2768] | +3.21% |

The realized difference is distinguishable from zero (interval excludes zero) at 3:1, 5:1, 7.5:1, 10:1, 15:1 and 20:1. The largest point estimate is 49.7 cost units per 1,000 accounts at 10:1. A cost unit is \(C\), the cost of rejecting a good account, so a difference of \(d\) units per 1,000 accounts equals the cost of wrongly rejecting \(d\) good accounts per 1,000. Whether such a difference matters depends on the actual costs, which this study does not have. Under their own probabilities the logit looks better at 1:1, 1.5:1 and 2:1 (interval excludes zero), but the realized difference there is not distinguishable from zero; at 5:1, 7.5:1, 10:1, 15:1 and 20:1 both the model-implied and the realized differences favor the random forest. Against the uncalibrated logit under the same rule, the realized interval favors the random forest at 3:1, 5:1, 7.5:1, 10:1, 15:1 and 20:1. The isotonic calibrator is a step function that accepts few or no accounts at the highest ratios, so the realized comparison there partly reflects the calibrator and not only the underlying logit. All of this is exploratory.


![Validation value of information](figures/validation_value_of_information.png)


## 9. Frontiers and constrained optimization

The policy curves evaluate the primary random forest and the benchmark at a predetermined grid of 80 thresholds (0.01 to 0.80), for each of the ten cost ratios. They show the acceptance rate against the observed and expected default rate among accepted accounts, against realized and expected cost, and the cost ratio against the optimal threshold. The curves are descriptive. No single "optimal" threshold or ratio is selected.

![Validation cost curves](figures/validation_cost_curves.png)

![Validation policy frontier](figures/validation_policy_frontier.png)

**Hindsight check (exploratory).** The table lists, for each ratio, the realized cost at the analytic threshold and the lowest realized cost over the predetermined grid chosen using validation outcomes. The hindsight minimum is optimistic because the validation outcomes select it, and it is not used to set any threshold for the holdout. The gap is the in-sample cost that the analytic threshold gives up relative to the best grid threshold.

| L:C | Analytic threshold | Analytic acceptance rate | Analytic realized cost | Hindsight threshold | Hindsight acceptance rate | Hindsight realized cost | Analytic - hindsight (in-sample) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.6667 | 93.3% | 0.1057 | 0.6231 | 91.8% | 0.1043 | +0.0014 |
| 1:1 | 0.5000 | 88.8% | 0.1842 | 0.4629 | 87.1% | 0.1823 | +0.0018 |
| 1.5:1 | 0.4000 | 83.9% | 0.2490 | 0.3351 | 80.9% | 0.2466 | +0.0024 |
| 2:1 | 0.3333 | 80.8% | 0.3025 | 0.2902 | 77.7% | 0.2967 | +0.0058 |
| 3:1 | 0.2500 | 73.6% | 0.3867 | 0.2449 | 72.8% | 0.3835 | +0.0032 |
| 5:1 | 0.1667 | 54.3% | 0.5422 | 0.1928 | 62.4% | 0.5378 | +0.0043 |
| 7.5:1 | 0.1176 | 34.4% | 0.6407 | 0.1324 | 40.5% | 0.6345 | +0.0062 |
| 10:1 | 0.0909 | 22.7% | 0.6783 | 0.0936 | 23.8% | 0.6762 | +0.0022 |
| 15:1 | 0.0625 | 11.5% | 0.7412 | 0.0841 | 20.0% | 0.7220 | +0.0192 |
| 20:1 | 0.0476 | 5.7% | 0.7533 | 0.0558 | 8.7% | 0.7403 | +0.0130 |


Suppose at most \(K\) accounts can be accepted (a **maximum capacity**). Because accepting account
\(i\) adds the separable cost \(\delta_i=p_i(L+C)-C\) relative to rejecting it, the problem

\[
\min_{a\in\{0,1\}^n}\sum_i a_i\,\delta_i\quad\text{subject to}\quad \sum_i a_i\le K
\]

is solved by accepting the \(\min(K,m)\) accounts with the smallest probability, where
\(m=\#\{p_i\le t\}\) is the number with \(\delta_i\le0\). Accounts with \(\delta_i>0\) are never
accepted to fill capacity, so a maximum is never filled with accounts that increase expected cost.
Ascending-probability order is optimal under four conditions: an additive objective, constant
costs, one unit of capacity per account, and probabilities taken as given. If any fails (for
example, balances differ so accounts use different capacity, or defaults are correlated), the
optimal ranking would be different, for instance by \(\delta_i\) per unit of capacity used.

**Shadow price of the continuous relaxation.** Relax \(a_i\in\{0,1\}\) to \(0\le a_i\le1\) and let
\(\delta_{(1)}\le\delta_{(2)}\le\cdots\) be the sorted incremental costs. The optimal value is
\(V(K)=\sum_{j\le\min(K,m)}\delta_{(j)}\), a convex piecewise-linear function of \(K\) whose slope changes at
each integer. The dual price of the capacity constraint is nonnegative. It is zero when the constraint is slack
(\(K>m\)), and at an integer \(K\le m\) it is an interval,

\[
\mu\in\big[\max(0,\,-\delta_{(K+1)}),\;-\delta_{(K)}\big],\qquad -\delta_{(K)}=C-p_{(K)}(L+C),
\]

where every \(\mu\) in the interval gives the same accepted set, through the stricter cutoff
\(p\le t-\mu/(L+C)\). The table reports the upper endpoint \(-\delta_{(K)}\) as the "shadow price". That is the
cost saved by the marginal *accepted* account, and equivalently what is lost if the capacity shrinks by one. It
is **not** the discrete value of *expanding* capacity.

**Discrete marginal value of capacity.** Adding one unit of capacity admits the next eligible account, with
probability \(p_{(K+1)}\), and changes the expected cost by \(\delta_{(K+1)}\). The value of the expansion is
\(\max(0,-\delta_{(K+1)})=\max(0,\,C-p_{(K+1)}(L+C))\), which depends on the next account, is at most the
shadow price above, and is zero once no further account has \(p\le t\). The two quantities coincide only when
\(p_{(K+1)}=p_{(K)}\). The marginal accepted account has probability \(p_{(K)}\), and the cost ratio at which it
would be indifferent is \((1-p_{(K)})/p_{(K)}\).

A **mandatory quota** (exactly \(K\) accounts accepted) is a different problem. If \(K>m\), the
quota forces accounts with \(\delta_i>0\) into the accepted set and expected cost rises. Both are
reported, and are labeled, in section 9.

**Ties and determinism.** Equal probabilities, which are common for the isotonic benchmark
(a step function), are ordered by a stable ascending sort on the probability with ties broken by
row position, a rule that depends only on the data order and not on outcomes. If the capacity
boundary splits a tied group, which members are accepted is arbitrary. The report therefore
gives both the cost under the deterministic rule and the cost under random filling of the split
group (the tie-neutral expected cost).


#### Maximum capacity, primary random forest

The capacity binds in 17 of 30 ratio-capacity pairs. When it does not bind, the constrained and unconstrained policies are identical and the cost difference is zero. The cost increase from a binding maximum is the price of the capacity limit. Expected cost can only rise under a binding maximum, but realized cost can fall in this sample: it does so at 2:1 at 75%, where the accounts the constraint removes had a higher observed default rate than their break-even rate. Capacity is a fraction of the validation accounts, \(K=\lfloor f\,n\rfloor\).

| L:C | Capacity | Limit | Economic set | Accepted | Binds | Marginal probability | Shadow price (upper dual endpoint) | Value of one more unit of capacity | Marginal implied L:C | Realized cost [95% CI] | Realized - unconstrained | Expected cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5:1 | 25% | 1,500 | 5,597 | 1,500 | yes | 0.0968 | 0.8548 | 0.8548 | 9.33 | 0.5498 [0.5370, 0.5628] | +0.4441 | 0.5515 |
| 0.5:1 | 50% | 3,000 | 5,597 | 3,000 | yes | 0.1544 | 0.7683 | 0.7683 | 5.47 | 0.3463 [0.3347, 0.3582] | +0.2406 | 0.3484 |
| 0.5:1 | 75% | 4,500 | 5,597 | 4,500 | yes | 0.2634 | 0.6048 | 0.6047 | 2.80 | 0.1628 [0.1542, 0.1719] | +0.0571 | 0.1728 |
| 1:1 | 25% | 1,500 | 5,331 | 1,500 | yes | 0.0968 | 0.8064 | 0.8064 | 9.33 | 0.5570 [0.5445, 0.5698] | +0.3728 | 0.5595 |
| 1:1 | 50% | 3,000 | 5,331 | 3,000 | yes | 0.1544 | 0.6911 | 0.6911 | 5.47 | 0.3690 [0.3565, 0.3817] | +0.1848 | 0.3721 |
| 1:1 | 75% | 4,500 | 5,331 | 4,500 | yes | 0.2634 | 0.4731 | 0.4729 | 2.80 | 0.2077 [0.1972, 0.2185] | +0.0235 | 0.2212 |
| 1.5:1 | 25% | 1,500 | 5,031 | 1,500 | yes | 0.0968 | 0.7580 | 0.7580 | 9.33 | 0.5642 [0.5510, 0.5772] | +0.3152 | 0.5675 |
| 1.5:1 | 50% | 3,000 | 5,031 | 3,000 | yes | 0.1544 | 0.6139 | 0.6139 | 5.47 | 0.3917 [0.3782, 0.4053] | +0.1427 | 0.3958 |
| 1.5:1 | 75% | 4,500 | 5,031 | 4,500 | yes | 0.2634 | 0.3414 | 0.3411 | 2.80 | 0.2525 [0.2401, 0.2665] | +0.0035 | 0.2697 |
| 2:1 | 25% | 1,500 | 4,850 | 1,500 | yes | 0.0968 | 0.7096 | 0.7096 | 9.33 | 0.5713 [0.5578, 0.5847] | +0.2688 | 0.5755 |
| 2:1 | 50% | 3,000 | 4,850 | 3,000 | yes | 0.1544 | 0.5367 | 0.5366 | 5.47 | 0.4143 [0.3993, 0.4295] | +0.1118 | 0.4194 |
| 2:1 | 75% | 4,500 | 4,850 | 4,500 | yes | 0.2634 | 0.2097 | 0.2094 | 2.80 | 0.2973 [0.2813, 0.3143] | -0.0052 | 0.3182 |
| 3:1 | 25% | 1,500 | 4,414 | 1,500 | yes | 0.0968 | 0.6128 | 0.6128 | 9.33 | 0.5857 [0.5715, 0.6008] | +0.1990 | 0.5916 |
| 3:1 | 50% | 3,000 | 4,414 | 3,000 | yes | 0.1544 | 0.3822 | 0.3822 | 5.47 | 0.4597 [0.4415, 0.4783] | +0.0730 | 0.4668 |
| 3:1 | 75% | 4,500 | 4,414 | 4,414 | no | 0.2500 | 0.0000 | 0.0000 | 3.00 | 0.3867 [0.3647, 0.4108] | +0.0000 | 0.4147 |
| 5:1 | 25% | 1,500 | 3,259 | 1,500 | yes | 0.0968 | 0.4192 | 0.4191 | 9.33 | 0.6143 [0.5968, 0.6335] | +0.0722 | 0.6237 |
| 5:1 | 50% | 3,000 | 3,259 | 3,000 | yes | 0.1544 | 0.0733 | 0.0733 | 5.47 | 0.5503 [0.5232, 0.5777] | +0.0082 | 0.5615 |
| 5:1 | 75% | 4,500 | 3,259 | 3,259 | no | 0.1666 | 0.0000 | 0.0000 | 5.00 | 0.5422 [0.5140, 0.5710] | +0.0000 | 0.5599 |
| 7.5:1 | 25% | 1,500 | 2,067 | 1,500 | yes | 0.0968 | 0.1773 | 0.1771 | 9.33 | 0.6502 [0.6269, 0.6759] | +0.0095 | 0.6639 |
| 7.5:1 | 50% | 3,000 | 2,067 | 2,067 | no | 0.1176 | 0.0000 | 0.0000 | 7.50 | 0.6407 [0.6132, 0.6717] | +0.0000 | 0.6554 |
| 7.5:1 | 75% | 4,500 | 2,067 | 2,067 | no | 0.1176 | 0.0000 | 0.0000 | 7.50 | 0.6407 [0.6132, 0.6717] | +0.0000 | 0.6554 |
| 10:1 | 25% | 1,500 | 1,359 | 1,359 | no | 0.0909 | 0.0000 | 0.0000 | 10.00 | 0.6783 [0.6515, 0.7078] | +0.0000 | 0.7033 |
| 10:1 | 50% | 3,000 | 1,359 | 1,359 | no | 0.0909 | 0.0000 | 0.0000 | 10.00 | 0.6783 [0.6515, 0.7078] | +0.0000 | 0.7033 |
| 10:1 | 75% | 4,500 | 1,359 | 1,359 | no | 0.0909 | 0.0000 | 0.0000 | 10.00 | 0.6783 [0.6515, 0.7078] | +0.0000 | 0.7033 |
| 15:1 | 25% | 1,500 | 687 | 687 | no | 0.0625 | 0.0000 | 0.0000 | 15.01 | 0.7412 [0.7158, 0.7703] | +0.0000 | 0.7471 |
| 15:1 | 50% | 3,000 | 687 | 687 | no | 0.0625 | 0.0000 | 0.0000 | 15.01 | 0.7412 [0.7158, 0.7703] | +0.0000 | 0.7471 |
| 15:1 | 75% | 4,500 | 687 | 687 | no | 0.0625 | 0.0000 | 0.0000 | 15.01 | 0.7412 [0.7158, 0.7703] | +0.0000 | 0.7471 |
| 20:1 | 25% | 1,500 | 339 | 339 | no | 0.0476 | 0.0000 | 0.0000 | 20.01 | 0.7533 [0.7330, 0.7772] | +0.0000 | 0.7639 |
| 20:1 | 50% | 3,000 | 339 | 339 | no | 0.0476 | 0.0000 | 0.0000 | 20.01 | 0.7533 [0.7330, 0.7772] | +0.0000 | 0.7639 |
| 20:1 | 75% | 4,500 | 339 | 339 | no | 0.0476 | 0.0000 | 0.0000 | 20.01 | 0.7533 [0.7330, 0.7772] | +0.0000 | 0.7639 |

#### Mandatory quota (a different problem)

A quota that fills exactly K accepted accounts forces accounts with positive incremental cost into the accepted set when K exceeds the economic set. It is shown separately and never used as the maximum-capacity policy.

| L:C | Quota | Accounts forced above the threshold | Realized cost [95% CI] | Realized - unconstrained | Expected - unconstrained |
| --- | --- | --- | --- | --- | --- |
| 3:1 | 75% | 86 | 0.3870 [0.3645, 0.4102] | +0.0003 | +0.0004 |
| 5:1 | 75% | 1,241 | 0.5663 [0.5312, 0.6042] | +0.0242 | +0.0491 |
| 7.5:1 | 50% | 933 | 0.6637 [0.6237, 0.7048] | +0.0230 | +0.0245 |
| 7.5:1 | 75% | 2,433 | 0.7905 [0.7394, 0.8465] | +0.1498 | +0.1959 |
| 10:1 | 25% | 141 | 0.6860 [0.6570, 0.7184] | +0.0077 | +0.0008 |
| 10:1 | 50% | 1,641 | 0.7770 [0.7248, 0.8310] | +0.0987 | +0.0951 |
| 10:1 | 75% | 3,141 | 1.0147 [0.9455, 1.0887] | +0.3363 | +0.3903 |
| 15:1 | 25% | 813 | 0.7577 [0.7152, 0.8065] | +0.0165 | +0.0372 |
| 15:1 | 50% | 2,313 | 1.0037 [0.9275, 1.0834] | +0.2625 | +0.2880 |
| 15:1 | 75% | 3,813 | 1.4630 [1.3584, 1.5727] | +0.7218 | +0.8311 |
| 20:1 | 25% | 1,161 | 0.8293 [0.7728, 0.8955] | +0.0760 | +0.1007 |
| 20:1 | 50% | 2,661 | 1.2303 [1.1307, 1.3343] | +0.4770 | +0.5080 |
| 20:1 | 75% | 4,161 | 1.9113 [1.7709, 2.0562] | +1.1580 | +1.2990 |

#### Ties

The random forest has 0 split boundary tie groups in the maximum-capacity grid. For the isotonic benchmark, the table lists every split tie, with the deterministic and tie-neutral cost.

| Model | L:C | Capacity | Tied group size | Selected | Deterministic realized cost | Tie-neutral realized cost |
| --- | --- | --- | --- | --- | --- | --- |
| Logit (isotonic) | 0.5:1 | 25% | 623 | 457 | 0.5551 | 0.5552 |
| Logit (isotonic) | 0.5:1 | 50% | 989 | 404 | 0.3551 | 0.3553 |
| Logit (isotonic) | 0.5:1 | 75% | 167 | 34 | 0.1708 | 0.1709 |
| Logit (isotonic) | 1:1 | 25% | 623 | 457 | 0.5640 | 0.5642 |
| Logit (isotonic) | 1:1 | 50% | 989 | 404 | 0.3807 | 0.3809 |
| Logit (isotonic) | 1:1 | 75% | 167 | 34 | 0.2183 | 0.2185 |
| Logit (isotonic) | 1.5:1 | 25% | 623 | 457 | 0.5729 | 0.5731 |
| Logit (isotonic) | 1.5:1 | 50% | 989 | 404 | 0.4062 | 0.4065 |
| Logit (isotonic) | 1.5:1 | 75% | 167 | 34 | 0.2658 | 0.2660 |
| Logit (isotonic) | 2:1 | 25% | 623 | 457 | 0.5818 | 0.5821 |
| Logit (isotonic) | 2:1 | 50% | 989 | 404 | 0.4318 | 0.4322 |
| Logit (isotonic) | 2:1 | 75% | 167 | 34 | 0.3133 | 0.3135 |
| Logit (isotonic) | 3:1 | 25% | 623 | 457 | 0.5997 | 0.6000 |
| Logit (isotonic) | 3:1 | 50% | 989 | 404 | 0.4830 | 0.4835 |
| Logit (isotonic) | 5:1 | 25% | 623 | 457 | 0.6353 | 0.6358 |
| Logit (isotonic) | 5:1 | 50% | 989 | 404 | 0.5853 | 0.5860 |
| Logit (isotonic) | 7.5:1 | 25% | 623 | 457 | 0.6799 | 0.6806 |
| Logit (isotonic) | 10:1 | 25% | 623 | 457 | 0.7245 | 0.7254 |

The hindsight analysis and the capacity results are exploratory. A capacity threshold that is estimated on the validation sample is exploratory and is not carried to the holdout; the holdout would apply the rank rule to its own accounts.

## 10. Calibration sensitivity

The primary model is not reselected. The existing logistic and beta recalibrators (Phase 5) and a set of log-odds shifts are applied descriptively. Each alternative changes the probabilities and therefore the accept set at the same analytic threshold. The comparison is paired: decisions are evaluated on the same accounts and the same outcomes.

![Validation acceptance sensitivity](figures/validation_acceptance_sensitivity.png)

#### Fitted logistic and beta alternatives (random forest)

Four existing recalibrators of the random forest: logistic and beta, each fitted either on the Phase 4 nested nonlinear out-of-fold probabilities ("mixed", the prospectively designed source) or on the random forest's own out-of-fold probabilities ("rfoof"). Cells give the range across the four. The figure plots three of the four for legibility (mixed logistic, mixed beta and rfoof logistic).

| L:C | Primary acceptance rate | Decisions changed | Acceptance rate change (pp) | Realized cost change, point estimates | Intervals excluding zero |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 93.3% | 19 to 27 | -0.45 to -0.32 | +0.0000 to +0.0003 | 0 of 4 |
| 1:1 | 88.8% | 17 to 23 | -0.38 to -0.28 | -0.0002 to +0.0002 | 0 of 4 |
| 1.5:1 | 83.9% | 7 to 18 | -0.30 to -0.12 | -0.0008 to +0.0003 | 0 of 4 |
| 2:1 | 80.8% | 8 to 25 | -0.42 to -0.13 | -0.0003 to +0.0003 | 0 of 4 |
| 3:1 | 73.6% | 1 to 33 | -0.55 to +0.02 | -0.0018 to -0.0002 | 0 of 4 |
| 5:1 | 54.3% | 18 to 46 | +0.30 to +0.77 | +0.0020 to +0.0073 | 2 of 4 |
| 7.5:1 | 34.4% | 65 to 80 | +1.08 to +1.33 | +0.0005 to +0.0008 | 0 of 4 |
| 10:1 | 22.7% | 63 to 92 | +1.05 to +1.53 | -0.0013 to +0.0067 | 0 of 4 |
| 15:1 | 11.5% | 61 to 107 | +1.02 to +1.78 | -0.0048 to -0.0017 | 0 of 4 |
| 20:1 | 5.7% | 38 to 79 | +0.63 to +1.32 | -0.0063 to -0.0047 | 1 of 4 |

#### Log-odds shifts of the primary probabilities

A shift of \(\Delta\) in the log odds equals scaling the cost ratio by \(e^{\Delta}\) at fixed probabilities (section 3.3), so the columns can be read as the cost of misjudging the cost ratio by roughly ±10% or ±28%. Cells: decisions changed (acceptance rate change), realized cost change with a 95% paired interval (negative is cheaper than the primary).

| L:C | -0.25 | -0.10 | +0.10 | +0.25 |
| --- | --- | --- | --- | --- |
| 0.5:1 | 185 changed (+3.08 pp); +0.0007 [-0.0029, +0.0038] | 80 changed (+1.33 pp); -0.0003 [-0.0025, +0.0015] | 49 changed (-0.82 pp); -0.0003 [-0.0019, +0.0013] | 108 changed (-1.80 pp); -0.0005 [-0.0028, +0.0019] |
| 1:1 | 103 changed (+1.72 pp); +0.0015 [-0.0017, +0.0047] | 52 changed (+0.87 pp); +0.0003 [-0.0020, +0.0027] | 63 changed (-1.05 pp); -0.0005 [-0.0032, +0.0022] | 181 changed (-3.02 pp); +0.0018 [-0.0028, +0.0065] |
| 1.5:1 | 193 changed (+3.22 pp); +0.0028 [-0.0028, +0.0087] | 84 changed (+1.40 pp); +0.0031 [-0.0008, +0.0069] | 68 changed (-1.13 pp); -0.0012 [-0.0047, +0.0022] | 161 changed (-2.68 pp); +0.0002 [-0.0051, +0.0054] |
| 2:1 | 163 changed (+2.72 pp); +0.0068 [+0.0007, +0.0130] | 52 changed (+0.87 pp); +0.0033 [-0.0002, +0.0072] | 93 changed (-1.55 pp); -0.0015 [-0.0058, +0.0032] | 251 changed (-4.18 pp); -0.0042 [-0.0115, +0.0028] |
| 3:1 | 301 changed (+5.02 pp); +0.0152 [+0.0052, +0.0258] | 117 changed (+1.95 pp); +0.0025 [-0.0037, +0.0088] | 187 changed (-3.12 pp); +0.0012 [-0.0060, +0.0085] | 477 changed (-7.95 pp); +0.0168 [+0.0052, +0.0278] |
| 5:1 | 643 changed (+10.72 pp); +0.0018 [-0.0158, +0.0195] | 281 changed (+4.68 pp); +0.0042 [-0.0075, +0.0170] | 284 changed (-4.73 pp); +0.0073 [-0.0047, +0.0183] | 758 changed (-12.63 pp); +0.0143 [-0.0040, +0.0315] |
| 7.5:1 | 722 changed (+12.03 pp); +0.0057 [-0.0183, +0.0311] | 255 changed (+4.25 pp); -0.0014 [-0.0148, +0.0142] | 260 changed (-4.33 pp); +0.0122 [-0.0007, +0.0239] | 629 changed (-10.48 pp); +0.0057 [-0.0157, +0.0266] |
| 10:1 | 601 changed (+10.02 pp); +0.0208 [-0.0065, +0.0477] | 220 changed (+3.67 pp); +0.0202 [+0.0023, +0.0397] | 182 changed (-3.03 pp); +0.0028 [-0.0110, +0.0158] | 451 changed (-7.52 pp); +0.0238 [+0.0037, +0.0425] |
| 15:1 | 396 changed (+6.60 pp); -0.0073 [-0.0307, +0.0185] | 135 changed (+2.25 pp); -0.0038 [-0.0165, +0.0120] | 139 changed (-2.32 pp); -0.0115 [-0.0308, +0.0053] | 319 changed (-5.32 pp); -0.0002 [-0.0228, +0.0222] |
| 20:1 | 283 changed (+4.72 pp); +0.0018 [-0.0225, +0.0270] | 89 changed (+1.48 pp); -0.0043 [-0.0143, +0.0092] | 90 changed (-1.50 pp); +0.0080 [-0.0032, +0.0163] | 175 changed (-2.92 pp); +0.0152 [+0.0010, +0.0265] |

#### Accounts near the threshold

Accounts near the threshold are the most susceptible to small probability perturbations (section 3.3). The excess expected cost of a flipped decision grows with the distance from the threshold, so the count below measures susceptibility and not cost. The table counts primary-probability accounts within the stated distance of the threshold on the log-odds scale.

| L:C | Threshold | Within 0.10 log odds | Within 0.25 log odds |
| --- | --- | --- | --- |
| 0.5:1 | 0.6667 | 129 (2.1%) | 293 (4.9%) |
| 1:1 | 0.5000 | 115 (1.9%) | 284 (4.7%) |
| 1.5:1 | 0.4000 | 152 (2.5%) | 354 (5.9%) |
| 2:1 | 0.3333 | 145 (2.4%) | 414 (6.9%) |
| 3:1 | 0.2500 | 304 (5.1%) | 778 (13.0%) |
| 5:1 | 0.1667 | 565 (9.4%) | 1,401 (23.4%) |
| 7.5:1 | 0.1176 | 515 (8.6%) | 1,351 (22.5%) |
| 10:1 | 0.0909 | 402 (6.7%) | 1,052 (17.5%) |
| 15:1 | 0.0625 | 274 (4.6%) | 715 (11.9%) |
| 20:1 | 0.0476 | 179 (3.0%) | 458 (7.6%) |

#### Calibration inside the accepted set

Global calibration (Phase 5) does not imply calibration in every region. The table compares predicted and observed defaults in the set that each rule accepts, which is where the cost at high ratios is incurred. The z value is observed minus expected defaults divided by the Poisson-binomial standard deviation of the predicted probabilities.

| Model | L:C | Accepted | Mean predicted | Observed default rate [95% CI] | Expected defaults | Observed defaults | Observed / expected | z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random forest | 0.5:1 | 5,597 | 0.1861 | 18.60% [17.60, 19.64] | 1041.4 | 1,041 | 1.000 | -0.02 |
| Random forest | 1:1 | 5,331 | 0.1661 | 16.56% [15.59, 17.59] | 885.5 | 883 | 0.997 | -0.10 |
| Random forest | 1.5:1 | 5,031 | 0.1493 | 14.75% [13.80, 15.76] | 751.2 | 742 | 0.988 | -0.38 |
| Random forest | 2:1 | 4,850 | 0.1412 | 13.71% [12.77, 14.71] | 684.7 | 665 | 0.971 | -0.83 |
| Random forest | 3:1 | 4,414 | 0.1268 | 11.69% [10.78, 12.67] | 559.5 | 516 | 0.922 | -2.00 |
| Random forest | 5:1 | 3,259 | 0.0999 | 9.42% [8.46, 10.47] | 325.7 | 307 | 0.943 | -1.10 |
| Random forest | 7.5:1 | 2,067 | 0.0760 | 7.06% [6.04, 8.25] | 157.1 | 146 | 0.929 | -0.92 |
| Random forest | 10:1 | 1,359 | 0.0612 | 5.08% [4.03, 6.38] | 83.1 | 69 | 0.830 | -1.60 |
| Random forest | 15:1 | 687 | 0.0460 | 4.22% [2.95, 6.00] | 31.6 | 29 | 0.918 | -0.48 |
| Random forest | 20:1 | 339 | 0.0363 | 2.65% [1.40, 4.97] | 12.3 | 9 | 0.732 | -0.96 |
| Logit (isotonic) | 0.5:1 | 5,610 | 0.1863 | 18.52% [17.53, 19.56] | 1045.4 | 1,039 | 0.994 | -0.24 |
| Logit (isotonic) | 1:1 | 5,231 | 0.1560 | 15.79% [14.83, 16.80] | 815.8 | 826 | 1.012 | +0.40 |
| Logit (isotonic) | 1.5:1 | 5,125 | 0.1504 | 15.10% [14.15, 16.11] | 770.6 | 774 | 1.004 | +0.13 |
| Logit (isotonic) | 2:1 | 4,940 | 0.1418 | 14.17% [13.23, 15.17] | 700.7 | 700 | 0.999 | -0.03 |
| Logit (isotonic) | 3:1 | 4,466 | 0.1272 | 12.56% [11.62, 13.57] | 568.3 | 561 | 0.987 | -0.33 |
| Logit (isotonic) | 5:1 | 3,585 | 0.1108 | 11.07% [10.09, 12.14] | 397.2 | 397 | 0.999 | -0.01 |
| Logit (isotonic) | 7.5:1 | 2,073 | 0.0817 | 8.44% [7.32, 9.72] | 169.3 | 175 | 1.034 | +0.46 |
| Logit (isotonic) | 10:1 | 1,666 | 0.0757 | 7.44% [6.28, 8.80] | 126.2 | 124 | 0.983 | -0.20 |
| Logit (isotonic) | 15:1 | 54 | 0.0551 | 12.96% [6.42, 24.42] | 3.0 | 7 | 2.354 | +2.40 |
| Logit (isotonic) | 20:1 | 0 | n/a | n/a (no accepted accounts) | n/a | n/a | n/a | n/a |

For the random forest the observed-to-expected ratio is below one at 10 of 10 ratios, so the model predicts more defaults than are observed in the sets it accepts. 1 of 19 model-ratio rows have |z| of at least 2: Logit (isotonic) at 15:1 (z = +2.40, 54 accepted). The accepted sets are nested, so the rows are not independent, and the tests are unadjusted; about one in twenty would reach |z| of 2 by chance if the probabilities were exact. At the highest ratios the accepted sets and expected default counts are small, so the ratios are noisy. None of this is evidence of a systematic error without more data.


#### Isotonic ties

The isotonic benchmark takes 73 distinct values over 6,000 validation accounts, and 99.65% of accounts share a value with at least one other. Decisions are therefore made on groups, and the accept set at a threshold is a union of whole groups. The following table shows the tied groups on either side of each analytic threshold. At 0.5:1 (8 accounts), 3:1 (1 account) and 7.5:1 (181 accounts) the largest accepted value equals the analytic threshold exactly, so the whole group is accepted by the accept-at-the-threshold convention. Those decisions depend on the convention, and on exact floating-point equality of the calibrator value and the threshold.

| L:C | Threshold | Largest accepted value | Accounts at that value | Smallest rejected value | Accounts at that value |
| --- | --- | --- | --- | --- | --- |
| 0.5:1 | 0.6667 | 0.6667 | 8 | 0.6683 | 68 |
| 1:1 | 0.5000 | 0.4728 | 1 | 0.5481 | 82 |
| 1.5:1 | 0.4000 | 0.3841 | 56 | 0.4173 | 51 |
| 2:1 | 0.3333 | 0.3018 | 89 | 0.3529 | 4 |
| 3:1 | 0.2500 | 0.2500 | 1 | 0.2590 | 167 |
| 5:1 | 0.1667 | 0.1620 | 989 | 0.1699 | 1 |
| 7.5:1 | 0.1176 | 0.1176 | 181 | 0.1254 | 437 |
| 10:1 | 0.0909 | 0.0880 | 623 | 0.0966 | 226 |
| 15:1 | 0.0625 | 0.0556 | 45 | 0.0628 | 377 |
| 20:1 | 0.0476 | n/a | none accepted | 0.0526 | 9 |

## 11. Fairness

The fairness audit is in `reports/fairness_assessment.md` and `reports/figures/validation_fairness.png`. It uses SEX, AGE, EDUCATION and MARRIAGE, which are excluded from the models, and makes no claim about intent or compliance. No demographic-specific threshold is implemented.

## 12. Statistical uncertainty

- **Unit and replicates.** The unit is the validation account (rows resampled with replacement, paired across policies, benchmarks and scenarios); 1,000 replicates, seed 20261830.
- **Interval.** percentile 95%. Relative reductions are computed on each replicate and replicates with a zero benchmark are excluded and counted.
- **Conditional on.** fixed predictions, calibrators and thresholds. The intervals therefore reflect sampling variation in the validation accounts, and do not include the uncertainty from refitting the models or recalibrators.
- **Dependence.** The data have one row per cardholder. Dependence between cardholders (for example shared households or issuer practices) is unknown and is not modeled, so intervals may be too narrow.
- **Post-selection.** The probabilities, the primary model and the benchmark were selected using the validation sample in Phase 5. Intervals here do not account for that selection, and comparisons on the same validation sample are optimistic for the selected pipeline relative to a fresh sample.
- **Multiplicity.** Grids, dense curves and fairness comparisons are descriptive and unadjusted. Only the six holdout comparisons are pre-specified, with Bonferroni-adjusted intervals.


## 13. Limitations

- The costs \(L\) and \(C\) are hypothetical scenario inputs. There is no loss given default, exposure, income or profit in the data, so no result is a profit, a loss rate, or a recommended policy.
- The actions are hypothetical account-level actions on existing cardholders. The results are not causal effects of accepting or rejecting any account, and do not describe origination.
- The Bayes rule is optimal only for correct probabilities. The estimated probabilities are approximately calibrated. Accounts near the threshold are the most susceptible to small probability errors, while an incorrect decision farther from the threshold has a larger excess expected cost (section 3.3).
- Constant costs and additive objectives are assumed. Portfolio effects (capacity use proportional to balance, correlated defaults, concentration) are not modeled.
- Everything is one snapshot of Taiwanese cardholders in 2005. The default definition and the population may not transfer.
- The validation sample was already examined in Phases 4 and 5, including four of the ten scenarios, and its results here are exploratory. Newly specified analyses are not independent confirmatory evidence.
- The isotonic benchmark is a step function that accepts nobody at the highest ratios, so comparisons with the logit at those ratios are largely comparisons with a calibrator.
- The fairness audit uses attributes excluded from the models, assesses a hypothetical decision rule, and makes no claim about intent, legality or compliance (see `fairness_assessment.md`).

## 14. Final holdout manifest

The final evaluation protocol is `reports/final_evaluation_protocol.json` (SHA-256 `ed4d50d91ea378e773675672aec461ff0f79af01c93590a041c1fc09b3926c2b`), frozen at 2026-12-01T03:32:38Z before any economic result was computed. It records the model configuration, preprocessing, the identity calibration of the primary model, the logit benchmark and its calibrator, the integrity digests, the scenario grid, the analytic thresholds, the benchmark policies, metrics, fairness definitions, bootstrap settings, software environment, seeds and integrity requirements. This run recomputes the digest and stops if the stored manifest differs.

The holdout was not scored, read or evaluated in Phase 6. The confirmatory family is six comparisons: the realized cost of the primary economic policy minus each of the two comparators (the conventional 0.5 cutoff and the development-selected constant policy) at 2:1, 5:1 and 10:1, with Bonferroni-adjusted 95% bootstrap intervals (2,000 replicates). A comparison is supported if its adjusted interval lies entirely below zero and contradicted if entirely above. No single best ratio is chosen.

## 15. Recommended Phase 7 procedure

1. Verify the checkpoint, workbook, partition, out-of-fold and manifest digests.
2. Refit the frozen random forest and expanded logit on the development rows and check the Phase 5 apparent log loss to 1e-9.
3. Rescore the validation rows and check agreement with the saved validation predictions to 1e-9, before touching the holdout.
4. Refit the isotonic benchmark calibrator on the development out-of-fold predictions and check the stored knots to 1e-9.
5. Score the holdout once, with the primary random forest (identity calibration) and the benchmark, using analytic thresholds only.
6. Evaluate once, with no revision of any model, threshold, calibrator, group definition or reporting criterion.
7. Report the six confirmatory comparisons with the adjusted intervals, then everything else as descriptive.
8. Do not evaluate the holdout a second time, choose a single best ratio, or use demographic-specific thresholds.

## 16. Reproduction

```text
python -m credit_risk.economics.runner
```

The command verifies the pinned digests, verifies (or, the first time, freezes) the protocol, reruns every block and regenerates the JSON, the reports, the figures and the notebook. Execution time 1.6 s with at most 2 workers.
