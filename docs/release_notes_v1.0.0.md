# Release notes: v1.0.0

Version 1.0.0 marks the completed research study. The version describes the state of the research, not production readiness.

**Consumer Credit Risk Modeling & Economic Decision Optimization.** Reproducible quantitative credit risk research combining econometrics, machine learning, probability calibration assessment, and cost-sensitive decision optimization.

## What this release contains

- A study of next-month default for 30,000 historical credit-card accounts (UCI dataset 350): 18,000 development, 6,000 validation and 6,000 final holdout observations.
- A random forest with identity calibration as the primary model, an isotonic-calibrated L2 logistic regression as the benchmark, and a cost-based accept/reject rule `p <= C / (L + C)`.
- A final holdout evaluation executed once under a protocol that was frozen before the holdout was scored, with a recorded evaluation receipt and a pre-evaluation amendment that raised the confirmatory bootstrap from 2,000 to 20,000 replicates.
- Written reports, a model card, five notebooks, machine-readable aggregate results and the code and tests that regenerate them.

## Headline results (6,000 holdout accounts)

- Random forest ROC AUC 0.7784, log loss 0.4338, Brier score 0.1367.
- Observed-to-expected defaults 1.005 (0.962 to 1.048) with no recalibration.
- Six of six frozen economic comparisons supported with Bonferroni-adjusted intervals.
- The random forest's log-loss advantage over the calibrated logistic benchmark is uncertain: its interval includes zero.

## Interpretation limits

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

## Verification status

- Verified: clean-environment installation from the hash-pinned lockfile, the full test suite (358 tests), dataset acquisition and partition reconstruction, empirical artifact integrity, and report regeneration from stored artifacts.
- Not performed: a full clean-environment rerun of the empirical pipeline. This was an approved scope decision for this release.
- Verified: the hosted GitHub Actions workflow (Ubuntu 24.04, CPython 3.12.6: hash-pinned install, `pip check`, Ruff, format check and pytest on an artifact-free checkout) completed successfully on commit `80ac6bb`. Two earlier hosted runs had failed for reasons that were corrected: a runner image change and a test that depended on a shallow checkout (`docs/research_protocol.md` sections 20 and 21). Artifact-dependent tests are skipped on the hosted runner and the skips are reported in the run summary. The README badge shows the current state of the workflow.
- Not performed: a rerun of the empirical pipeline on Linux. The hosted run checks the code and tests, not the empirical results.
- The numerical results were produced on macOS with CPython 3.12.6.

## Licensing and data

Original code and documentation are under the MIT License. The Default of Credit Card Clients dataset (I-Cheng Yeh, UCI Machine Learning Repository, DOI 10.24432/C55S3H) is licensed separately under CC BY 4.0. It is not included in this repository and is downloaded from the official source by a documented command. See `docs/data_provenance.md`.

## Where to start

`README.md`, then `reports/research_summary.md`, `reports/final_evaluation.md` and `reports/model_card.md`. Reproduction commands are in `docs/reproducibility.md`.
