# Roadmap

Phase 1 was conditionally approved. Phase 2 has acquired the UCI Default of Credit Card Clients workbook and is awaiting human review before exploratory analysis. No model has been estimated.

Each phase below has an exit condition. An exit condition is a gate on the work, not a result that has already been produced.

## Phase 1 — Repository initialization

Status: conditionally approved. The MIT license uses the configured Git author name, Joseph McCune, and the initial commit is the local baseline. Nothing has been pushed.

The checkout contains the package layout, the hash-pinned environment, the leakage guard, and the acceptance tests. Equal decision timestamps are no longer divisible by the temporal split. The credit-card workbook arrived in Phase 2 and is gitignored. No model has been fit.

Exit criteria:

- [x] CPython 3.12.6 virtual environment documented, separate from any shared conda installation
- [x] Modules for ingestion, preprocessing, feature engineering, statistical analysis, training, evaluation, calibration, and credit economics
- [x] Dependencies pinned with hashes in `requirements.lock`
- [x] pytest, Ruff, and GitHub Actions configured
- [x] Train, validation, and test index utilities tested, including rejection of a fit outside the training partition
- [x] `.gitignore` excludes credentials, virtual environments, raw datasets, generated model artifacts, and temporary files
- [x] No dataset and no fitted model were part of the Phase 1 tree
- [x] Conditional human review recorded
- [x] MIT license for original code, separate from the dataset license, and a local initial commit

## Phase 2 — Dataset acquisition and validation

Status: complete locally, awaiting human review before Phase 3. The primary file is UCI dataset 350. Home Credit was not downloaded.

Entry condition: Phase 1 conditionally accepted.

Work, in this order:

1. Choose one public dataset. Record the license and confirm that this use is permitted before any download. Do not use employer data, a credentialed extract, or a file whose license is unclear.
2. Write the unit of observation, the decision-time field, the default definition, and the performance window from the data dictionary. Do not invent them.
3. List columns that are known only after the decision, including the target and any field derived from it. Those columns are not features.
4. Download the file into `data/raw/`. Leave it untracked. Record the row count and the column inventory by reading the file.
5. State whether the rows support a chronological split. This workbook has no decision date. The protocol uses `grouped_split` on `ID` and does not claim out-of-time validation. A missing timestamp is not treated as exchangeability, and the choice is not tuned against a metric.

Exit criteria:

- [x] License recorded and compatible with this project
- [x] Target, performance window, time key, and post-decision columns written from the source documentation
- [x] File present only under `data/raw/` and absent from git
- [x] Row count and schema copied from the file
- [x] Split design chosen and justified, with no model fit

## Phase 3 — Exploratory statistical analysis

Status: awaiting human review. Not started.

Entry condition: Phase 2 exit criteria met.

Describe the named partitions. Report missingness, marginal distributions, and the target rate as descriptions of those partitions. Any association with the target that is used to keep or drop a column is computed on the training indices only. A stability comparison between training and validation may be reported and is not a reason to refit on the pooled sample.

Notebooks may be used as a scratch pad. A number the project reports is computed from `src/credit_risk` and covered by a test. Plots, if saved, go to `artifacts/`.

Exit criteria:

- [ ] Descriptions are tied to a named partition
- [ ] Feature screening, if any, uses the training indices only
- [ ] No out-of-sample model metric is reported
- [ ] No coefficient is estimated

## Phase 4 — Mathematical model development

Status: not started.

Entry condition: Phase 3 exit criteria met.

Fit the intercept-only Bernoulli model, then the logit GLM specified in `credit_risk.models.training`. Preprocessing parameters go through `TrainOnlyFit` and are estimated on the development indices only. If a penalty is used, its strength is part of the objective and is selected by development cross-validated logarithmic loss. A more flexible model is fit only as a comparison against the GLM on that score. The validation partition is not a model-selection sample.

The calibration and holdout indices are not read by the fitting code.

Exit criteria:

- [ ] Likelihood, link, and any penalty written down before the fit
- [ ] Intercept-only model and logit GLM fit on development indices
- [ ] Every estimated preprocessing map restricted to the development partition
- [ ] Development cross-validation used for model and hyperparameter selection
- [ ] Calibration and holdout partitions untouched by fitting

## Phase 5 — Model evaluation and calibration

Status: not started.

Entry condition: Phase 4 exit criteria met. One model is frozen before the test partition is opened.

Report logarithmic loss, the Brier score, ROC AUC, and a calibration summary as separate numbers. Fit candidate calibrators on out-of-fold development predictions. Select the calibrator on the validation partition using scores from the model refit on the whole development sample. Apply that same score-generation procedure to the holdout once. Do not use that evaluation to change the model, the features, or the calibrator.

Exit criteria:

- [ ] Proper scores and the rank statistic reported separately
- [ ] Calibrator fit on out-of-fold development predictions, and selected on validation
- [ ] Holdout evaluation uses the same refit and the same calibrator as the validation comparison
- [ ] Holdout evaluation performed once and not used to select the model

## Phase 6 — Economic decision optimization

Status: not started.

Entry condition: Phase 5 exit criteria met.

State the costs as assumptions. For constant `L > 0` and `C >= 0`, the accept rule is `p(x) <= C / (L + C)`, using the calibrated probability. Choose the reported threshold on the validation partition and freeze it before the holdout. Report how the decision changes with the cost ratio. This dataset has no loss given default and no exposure at default. Do not replace either with 1 except as a named hypothetical scenario. This phase does not produce a regulatory capital ratio.

Exit criteria:

- [ ] Costs stated as assumptions
- [ ] Threshold derived from those costs
- [ ] Sensitivity of the decision to the cost ratio reported
- [ ] No invented loss given default or exposure
- [ ] No regulatory capital claim

## Phase 7 — Testing and documentation

Status: not started.

Entry condition: Phase 6 exit criteria met.

Extend the tests from repository infrastructure to the mathematical properties of the estimators, using constructed arrays that are labeled as constructed arrays. Document the command that recreates the environment from `requirements.lock` and reruns the pipeline. Separate definitions, assumptions, and empirical results in the README.

Exit criteria:

- [ ] Estimator tests cover likelihood, leakage, calibration fit partition, and the cost threshold
- [ ] README distinguishes definitions, assumptions, and empirical results
- [ ] A clean environment can rerun the locked pipeline

## Phase 8 — GitHub publication

Status: not started.

Entry condition: Phase 7 exit criteria met, and a human has agreed to publish.

Inspect the history for data files, credentials, and model artifacts before the first push. Original code is already under the MIT license. The dataset stays under CC BY 4.0. Publish the remote after that inspection. The README status section has to match the committed results. Continuous integration on the host is part of the publication check. This phase is the first phase that creates a remote.

Exit criteria:

- [ ] History reviewed for secrets, raw data, and artifacts
- [ ] MIT code license and CC BY 4.0 dataset license remain separate in the published tree
- [ ] Remote created only after that review
- [ ] Hosted continuous integration green
- [ ] README status matches the committed empirical record
