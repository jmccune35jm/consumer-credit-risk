# Roadmap

Phase 1 was conditionally approved. Phase 2 was approved. Phase 3 was accepted and the development-sample probability models of Phase 4 followed. Phase 4 was approved subject to the closeout corrections recorded below, and the closeout is awaiting human review before Phase 5. No calibrator has been fit, and no model has scored the calibration or holdout partitions.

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

Status: approved. The primary file is UCI dataset 350. Home Credit was not downloaded.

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

Status: complete and accepted. The report uses the development partition only. Validation and holdout outcomes were not read.

Entry condition: Phase 2 exit criteria met.

The development sample is described in `reports/exploratory_analysis.md`. Associations with the target were computed on the development indices only. The prospective H1 and H2 feature sets were not revised from those associations. Exploratory candidate features are labeled as such in `docs/feature_dictionary.md`.

Regenerate the report with `python -m credit_risk.statistics.report`.

Exit criteria:

- [x] Descriptions are tied to the development partition
- [x] Feature screening uses the development indices only
- [x] No out-of-sample model metric is reported
- [x] No probability-of-default coefficient is estimated

## Phase 4 — Mathematical model development

Status: complete locally and approved subject to the closeout corrections below. The closeout is awaiting human review before Phase 5. The comparison used the 18,000 development accounts only.

Entry condition: Phase 3 exit criteria met.

Fit the intercept-only Bernoulli model, then the logit GLM specified in `credit_risk.models.training`. Preprocessing parameters go through `TrainOnlyFit` and are estimated on the development indices only. If a penalty is used, its strength is part of the objective and is selected by development cross-validated logarithmic loss. A more flexible model is fit only as a comparison against the GLM on that score. The validation partition is not a model-selection sample.

The calibration and holdout indices are not read by the fitting code.

Exit criteria:

- [x] Likelihood, link, and any penalty written down before the fit (`credit_risk.models.training`; the penalty sentence there was corrected to development cross-validation, the same rule as this phase)
- [x] Intercept-only model and logit GLM fit on development indices
- [x] Every estimated preprocessing map restricted to the development partition
- [x] Development cross-validation used for model and hyperparameter selection
- [x] Calibration and holdout partitions untouched by fitting

What was executed, recorded in `reports/model_development.md` and `reports/model_comparison.json`:

- Stratified 5-fold outer cross-validation with a 3-fold inner search, seed 20261130, shared by every specification. The recorded run took 3,278 seconds.
- An intercept-only model, an unpenalized limit-only logit, an L2 expanded logit, a random forest, histogram gradient boosting, and a nested procedure that picks the nonlinear family inside each training fold.
- H1 and H2 on the prospective feature sets, plus labeled sensitivity analyses that are not H1 or H2: permutation importance, a September-exclusion sensitivity, and an engineered-feature comparison.
- Out-of-fold log loss of 0.5277 for the intercept, 0.5154 for the limit logit, 0.4382 for the expanded logit, 0.4280 for the forest, 0.4286 for boosting, and 0.4285 for the nested procedure.

Methodological amendments, made after the prospective design in `docs/research_protocol.md` sections 1 to 12:

- The protocol called for one nonlinear ensemble. Two families and a nested selection procedure were fit.
- Histogram gradient boosting replaced XGBoost. The XGBoost releases that support this platform and the Ubuntu CI interpreter require `nvidia-nccl-cu12` on Linux, a 336 MB NVIDIA collective library. XGBoost was not fit.
- Folds are stratified on the outcome. The protocol said folds would be grouped by `ID`. The identifiers are unique, so grouped folds would be row folds.
- The final choice between the expanded logit and the nested procedure compared pooled outer-fold log loss, so the outer folds also informed that choice.
- Average precision uses the step-wise scikit-learn definition. An earlier tie handling was corrected, and the pooled and per-fold values were recomputed from the saved out-of-fold probabilities. Log loss, Brier score, and ROC AUC did not change.
- The saturated unpenalized logit is reported as a rank-deficient design (rank 68 of 71 columns). Quasi-separation is plausible because of sparse repayment categories, and it has not been established.

Limitations recorded at closeout:

- The boosting L2 regularization value of 10 was the largest value offered in all five outer folds. The random-forest minimum leaf of 50 and 200 trees were also at the edge of the values offered. A setting beyond those edges was not evaluated. The grids were not widened.
- The bootstrap intervals are conditional on fixed predictions. They may understate the full uncertainty, and their coverage is not known.
- The stored run used an unbounded random-forest worker count. Estimators now default to at most two workers, and the stored predictions were reproduced under that cap for one outer fold of each family.
- Under the command sandbox of the development environment, the nested-study pytest test first crashed with a segmentation fault. The same test and the full suite passed when run outside that sandbox. After the worker cap was added, the sandboxed run instead failed because joblib's loky backend could not count physical cores and its warning was raised as an error by pytest. With the core count taken from the worker limit (`LOKY_MAX_CPU_COUNT`, set for the process only when unset), the full suite passed both inside and outside the sandbox. These observations do not establish the root cause of the original segmentation fault. No operating-system setting was changed.
- The workbook loader reads the whole workbook into memory and then keeps the development rows. Calibration and holdout rows are not returned or analyzed.

Carried into Phase 5: the nested nonlinear procedure is the primary candidate, and the expanded L2 logit is the secondary benchmark. The nested out-of-fold probabilities come from fold-specific family selection, and the development refit selected the random forest. That difference is part of the Phase 5 calibration design.

## Phase 5 — Model evaluation and calibration

Status: not started.

Entry condition: Phase 4 exit criteria met, and the closeout reviewed. One model is frozen before the test partition is opened. The candidates are the nested nonlinear procedure (primary) and the expanded L2 logit (secondary benchmark), and the mismatch between fold-specific family selection and the development refit has to be handled when the calibrators are fit.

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
