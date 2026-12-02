# Consumer Credit Risk Modeling & Economic Decision Optimization

[![ci](https://github.com/jmccune35jm/consumer-credit-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jmccune35jm/consumer-credit-risk/actions/workflows/ci.yml)

A reproducible study of next-month default for credit-card accounts. It estimates calibrated probabilities of default, turns them into accept/reject decisions with an explicit cost-based threshold, and tests those decisions on a final holdout under a protocol that was frozen before the holdout was scored.

> **Research portfolio project, not a production credit model.** It uses one public 2005 Taiwanese card portfolio and hypothetical costs. It does not demonstrate real financial savings, regulatory compliance, causal effects or out-of-time performance. See [Research limitations](#research-limitations).

Release version: **1.0.0**, which describes the completed research study and is not a claim of production readiness. Release notes are in [`docs/release_notes_v1.0.0.md`](docs/release_notes_v1.0.0.md).

## Key results

| | |
| --- | --- |
| Data | 30,000 historical consumer credit records: 18,000 development, 6,000 validation and 6,000 final holdout observations |
| Random forest, holdout ROC AUC | **0.7784** (95% interval 0.7632 to 0.7920) |
| Random forest, holdout log loss | **0.4338** (0.4194 to 0.4482) |
| Random forest, holdout Brier score | **0.1367** (0.1309 to 0.1423) |
| Confirmatory economic comparisons | **6 of 6 frozen comparisons supported** with Bonferroni-adjusted intervals (20,000 paired bootstrap replicates) |
| Calibration on the holdout | Observed-to-expected defaults 1.005 (0.962 to 1.048) with no recalibration |

The six confirmatory comparisons are the only inferential claims in the project. The random forest's holdout log-loss advantage over the calibrated logistic benchmark is small and uncertain (its interval includes zero), so it is not presented as established. Its ROC AUC advantage over that benchmark is +0.0125.

![Holdout ROC curves](reports/figures/holdout_roc_curves.png)

## Overview

This study evaluates three separate questions: what is the probability that an account defaults, how well calibrated is that probability, and what action is best at a stated cost. A probability is not a decision, and a rank statistic such as AUC is not a calibrated probability.

**Research objectives.**

1. Estimate `p(x) = P(default next month | x)` for existing cardholders from account information available at the September 2005 cutoff, and compare a nonlinear ensemble with a regularized logistic regression (H1).
2. Test whether six months of payment history adds predictive information beyond the credit limit alone (H2).
3. Examine whether recalibration improves probabilities and decisions (H3), and whether a cost-derived threshold changes decisions and lowers realized hypothetical cost compared with conventional rules (H4).
4. Evaluate the final models once on a protected holdout, report fairness descriptively, and document every deviation from the prospective design.

H1 and H2 were decided on development cross-validation and are supported. H3 was not demonstrated, because validation selected identity calibration and so there was no calibrated random forest to compare. H4 policy disagreement (the economic and 0.5 rules accept different accounts) is distinct from an empirical cost improvement, which only the confirmatory comparisons address.

## Dataset

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI Machine Learning Repository, dataset 350), created by I-Cheng Yeh, licensed CC BY 4.0, DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H).

- 30,000 credit-card accounts of one Taiwanese issuer, with six months of repayment status, bill amounts and payment amounts (April to September 2005), credit limit and demographic fields (23 predictors).
- The target is default in the following month. Overall prevalence is 22.12% (6,636 defaults).
- Accounts are split once, by account identifier, into development (18,000; 3,971 defaults), validation (6,000; 1,330) and holdout (6,000; 1,335, prevalence 22.25%). The partition is reproducible from the official file and a fixed seed.
- The data are not tracked in this repository. [`docs/data_provenance.md`](docs/data_provenance.md) records the source, checksums and license text, and [`docs/data_dictionary.md`](docs/data_dictionary.md) describes the columns.

## Methodology

**Definitions.**

- **Estimand.** The probability of next-month default for an existing cardholder. It is not a probability for a new applicant.
- **Models.** The primary model is a random forest (200 trees, depth 12, minimum leaf 50, `max_features` 0.5), chosen by nested cross-validation on the development sample against a histogram gradient-boosting model and logistic regressions. The benchmark is an L2 logistic regression (`C = 0.1`) with an isotonic calibrator. SEX, AGE, EDUCATION and MARRIAGE are not model or policy inputs and appear only in the descriptive fairness audit. No class weights are used, because reweighting changes the probability being estimated.
- **Calibration.** Candidate calibrators (logistic, beta, isotonic) are fit only on development out-of-fold predictions. The validation sample chose between them by log loss with a pre-specified tolerance. It selected no recalibration for the random forest.
- **Evaluation.** Log loss and the Brier score are the proper scoring rules. ROC AUC and average precision are reported as rank summaries. Calibration is assessed with observed-to-expected defaults, the calibration slope and intercept, and a binned error compared with its sampling noise floor.
- **Inference.** Intervals are paired account-level bootstrap percentile intervals, conditional on the fixed predictions. The six confirmatory comparisons use Bonferroni-adjusted 99.17% intervals. Every other interval is descriptive.
- **Leakage control.** Anything estimated from data (imputation, scaling, calibrators) is fit on development rows only, and the code rejects any other index set. The holdout was scored once, and the evaluation receipt records the order of events.

**Assumptions.**

- Accounts are treated as independent and exchangeable within each partition. The account identifier is unique but is not a person key.
- The three partitions are random splits of one snapshot, so the holdout is same-period and not out-of-time. No decision date exists in the data.
- Costs are known scenario values, not estimated from the data.
- The Bayes threshold is optimal only when the probabilities are correct, the costs are constant and decisions do not interact across accounts.
- Bootstrap intervals resample accounts independently and do not include the variability of model fitting.

The full design, the amendments and the order of events are in [`docs/research_protocol.md`](docs/research_protocol.md).

## Predictive performance (6,000 holdout accounts, 1,335 defaults, prevalence 22.25%)

| Quantity | Primary random forest | Isotonic logit benchmark |
| --- | --- | --- |
| ROC AUC | 0.7784 [0.7632, 0.7920] | 0.7659 [0.7508, 0.7803] |
| Log loss | 0.4338 [0.4194, 0.4482] | 0.4370 [0.4226, 0.4517] |
| Brier score | 0.1367 [0.1309, 0.1423] | 0.1370 [0.1312, 0.1427] |
| Observed / expected defaults | 1.005 [0.962, 1.048] | 1.009 [0.966, 1.052] |

Performance is close to validation (random forest AUC 0.7868, log loss 0.4276) and to development cross-validation (0.7798, 0.4280), and no holdout-minus-validation interval excludes zero. Identity calibration remains reasonable: the observed-to-expected and slope intervals include one.

## Economic decision framework

For a loss `L` on an accepted account that defaults and a cost `C` of rejecting one that would not, accepting an account minimizes expected cost exactly when

    p(x) <= C / (L + C)

At `L = C` the threshold is one half. The threshold is derived from the costs rather than tuned: ten cost ratios from 0.5:1 to 20:1 are reported and none is preferred. The costs are hypothetical scenario inputs. The data contain no loss given default or exposure at default, so the realized hypothetical cost per account is not profit or a monetary saving.

The economic rule is compared with accept-all, reject-all, a constant policy chosen on development data, the conventional 0.5 cutoff, and the logistic benchmark's own economic rule. A capacity and calibration-sensitivity analysis and a descriptive fairness audit (by sex, age, education and marital status) accompany it. The audit makes no claim about intent or compliance and implements no group-specific thresholds.

![Hypothetical realized cost by policy on the holdout](reports/figures/holdout_cost_comparison.png)

## Confirmatory economic findings

Realized hypothetical cost per account of the economic threshold minus the comparator, with Bonferroni-adjusted 99.17% intervals (negative means the economic rule had lower realized cost):

| Ratio L:C | vs conventional 0.5 cutoff | vs development constant policy |
| --- | --- | --- |
| 2:1 | -0.0260 [-0.0407, -0.0125] | -0.1372 [-0.1618, -0.1133] |
| 5:1 | -0.2212 [-0.2767, -0.1662] | -0.2193 [-0.2647, -0.1732] |
| 10:1 | -0.8307 [-0.9565, -0.7039] | -0.0863 [-0.1263, -0.0445] |

All six are supported: every interval lies entirely below zero. The intervals are conditional on the fixed predictions, and costs are hypothetical, so a cost difference is not a profit or a monetary saving.

![Six confirmatory comparisons on the holdout](reports/figures/holdout_confirmatory_intervals.png)

Unfavorable or unexpected results are reported in full. At 0.5:1 to 1.5:1 the logistic benchmark's own economic rule had a slightly lower realized cost than the random forest's (descriptive, not part of the confirmatory family). Two EDUCATION groups show calibration intervals that exclude zero, and 16 of 108 group differences changed direction between validation and holdout. [`reports/final_evaluation.md`](reports/final_evaluation.md) lists every flag.

## Research limitations

**Interpretation limits.** These statements apply to every result in this README and are repeated in the final reports and the model card.

- The data are existing credit-card cardholders of one Taiwanese issuer, observed in a 2005 snapshot (April to September 2005, with default measured in the following month).
- The final holdout is a same-period random sample of that snapshot. It is not an out-of-time evaluation and does not establish performance on a later period.
- Costs are hypothetical scenario inputs (L for an accepted default, C for a rejected non-default). They are not profit, loss given default or exposure at default.
- The analysis is predictive and decision-theoretic. It is not causal.
- The random forest's holdout log-loss advantage over the isotonic-calibrated logistic benchmark is uncertain: the paired difference is -0.0032 with a 95% interval of [-0.0071, +0.0013], which includes zero.
- H3 was not demonstrated: identity calibration was selected, so there was no calibrated random forest to compare with the raw probabilities.
- H4 policy disagreement (the economic and 0.5 rules accept different accounts) is distinct from an empirical cost improvement, which only the confirmatory comparisons address.
- Only the six frozen holdout comparisons (two comparators at L:C of 2:1, 5:1 and 10:1, with Bonferroni-adjusted intervals) are confirmatory. Every other holdout result is descriptive.
- Fairness findings are descriptive. They do not establish regulatory compliance or the absence of discrimination.
- The confirmatory bootstrap was increased from the original specification of 2,000 replicates to 20,000 by an amendment recorded before the holdout was scored. The original manifest is unchanged.

Further limitations: the data come from one issuer and one snapshot, there is no loss given default or exposure at default, subgroup intervals outside the confirmatory family are unadjusted for multiplicity, and the validation sample was examined before the holdout. The model has not been through model-risk governance, monitoring or stability testing, and is not production-ready. [`reports/model_card.md`](reports/model_card.md) lists intended use and prohibited interpretations.

## Reports and notebooks

| Document | Contents |
| --- | --- |
| [`reports/research_summary.md`](reports/research_summary.md) | Full research write-up |
| [`reports/final_evaluation.md`](reports/final_evaluation.md) | Final holdout evaluation |
| [`reports/model_card.md`](reports/model_card.md) | Intended use, limits, prohibited interpretations |
| [`reports/holdout_fairness_assessment.md`](reports/holdout_fairness_assessment.md) | Descriptive group audit on the holdout |
| [`reports/economic_decisions.md`](reports/economic_decisions.md) | Economic decision study on the validation sample |
| [`reports/probability_calibration.md`](reports/probability_calibration.md) | Calibration study on the validation sample |
| [`reports/model_development.md`](reports/model_development.md) | Nested cross-validation on the development sample |
| [`reports/exploratory_analysis.md`](reports/exploratory_analysis.md) | Development-sample exploration |
| [`docs/research_protocol.md`](docs/research_protocol.md) | Frozen protocol, amendments and execution records |
| [`docs/development_log.md`](docs/development_log.md) | Chronological methodology, results and integrity records |
| [`docs/reproducibility.md`](docs/reproducibility.md) | Commands, and exactly what was and was not verified |
| [`docs/roadmap.md`](docs/roadmap.md) | Project phases and their exit criteria |

Notebooks (each renders a report; the calculations live in `src/credit_risk` and are tested):
[exploratory analysis](notebooks/01_exploratory_analysis.ipynb),
[model development](notebooks/02_model_development.ipynb),
[probability calibration](notebooks/03_probability_calibration.ipynb),
[economic decisions](notebooks/04_economic_decisions.ipynb) and
[final holdout evaluation](notebooks/05_final_holdout_evaluation.ipynb).

## Repository structure

```
.github/workflows/ci.yml   Ruff and pytest on the hash-pinned environment
docs/                      Protocol, roadmap, provenance, dictionaries, reproducibility, development log
notebooks/                 Five notebooks that render the reports
reports/                   Written reports, machine-readable results (aggregates only), figures
src/credit_risk/           Package: data, features, statistics, models, calibration, economics, holdout
tests/                     Estimator, partition, leakage, entry-point and documentation-consistency tests
data/, artifacts/          Untracked: raw data, partition membership and account-level predictions
pyproject.toml, requirements.lock, .python-version   Package metadata and the hash-pinned environment
```

## Installation and reproducibility

This study needs CPython 3.12 (developed on 3.12.6). The locked environment installs with hash checking:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --require-hashes -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m credit_risk.data.credit_cards   # download the official zip, verify checksums, rebuild the partition
python -m pytest
```

Tests that need the gitignored research artifacts (account-level predictions and the partition file) skip with a stated reason in a fresh checkout. The numerical results were produced on macOS with CPython 3.12.6.

What has been verified: installation from the lockfile in a clean environment, the full test suite, dataset acquisition and partition reconstruction, the integrity of every stored empirical artifact, regeneration of every report from the stored artifacts, and a successful hosted GitHub Actions run on Linux (Ubuntu 24.04, CPython 3.12.6) of the lint, formatting and test workflow on an artifact-free checkout. What has not: a full clean-environment rerun of the empirical pipeline (the roughly 55-minute nested cross-validation and every later stage from raw data), on any platform. The hosted run checks the code and the tests. It does not reproduce the empirical results. The badge at the top shows the current state of that workflow. Details and all commands are in [`docs/reproducibility.md`](docs/reproducibility.md).

## Licensing and attribution

- **Original code and documentation** in this repository are released under the [MIT License](LICENSE).
- **The dataset is not part of this repository and is not covered by the MIT License.** It is licensed by its creator under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project downloads it from the UCI repository and does not redistribute it. The source, license text and checksums are in [`docs/data_provenance.md`](docs/data_provenance.md).
- Dataset citation: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- Introductory paper named by UCI: Yeh, I., and Lien, C. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*. https://doi.org/10.1016/j.eswa.2007.12.020
- This project is independent. It is not affiliated with or endorsed by the dataset's creator or the UCI Machine Learning Repository.
