# Roadmap

Phase 1 was conditionally approved. Phase 2 was approved. Phase 3 was accepted and the development-sample probability models of Phase 4 followed. Phase 4 was approved at commit `c2d4d7e`. Phase 5 (calibration and validation-sample evaluation) was approved at commit `a020008`. Phase 6 (economic decisions, policy sensitivity and fairness assessment) was approved at commit `ff71e11`. The final holdout evaluation (designated Phase 7) was executed once under the frozen specification and approved at commit `6054c80` (`docs/research_protocol.md` section 16). The engineering closeout (Phase 7B, section 17) was approved at commit `66e770b`. Phase 7 is closed through a human-approved scope amendment to its clean-environment criterion (see Phase 7 below). Phase 8A, the public repository preparation and publication readiness review (`docs/research_protocol.md` section 18), was approved at commit `8f1e7c4`. Phase 8B.1, the release preparation (section 19), was approved at commit `8cc2247` and pushed to a private GitHub repository. The first hosted CI run failed at Python setup because the `ubuntu-latest` runner had moved to Ubuntu 26.04, which has no CPython 3.12.6 build, and the runner is now pinned to Ubuntu 24.04 (section 20). The second run passed setup, installation and linting but failed one test that depended on repository depth, and CI now fetches full history while the test is isolated from it (section 21). The third run passed on commit `80ac6bb` and Phase 8B.2 was approved. Phase 8B.3, the final release preparation (section 22), adds the CI badge and project URLs and finalizes the release wording. The release tag and any change of repository visibility are separate human-approved steps, and the tag goes on a commit that has passed hosted CI.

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

Status: probability calibration and validation-sample evaluation are complete locally and awaiting human review. The holdout has not been evaluated, as scheduled. The protocol was frozen (`reports/calibration_protocol.json`, SHA-256 `d79b79b10bee70f0bdfbfec2e18532bdf065c3ff5e7bb8f62f6d18139dbc2c5f`) before validation outcomes were read, and the executed results are in `reports/probability_calibration.md` and `reports/calibration_comparison.json`.

Entry condition met: Phase 4 approved at `c2d4d7e`. The frozen model is the random forest with 200 trees, depth 12, minimum leaf 50 and `max_features` 0.5. The expanded L2 logit (`C = 0.1`) is the secondary benchmark.

Executed: identity, logistic, isotonic and monotone beta calibrators were fit on development out-of-fold predictions from a mixed-family source (nested nonlinear), a random-forest-specific source (a post-Phase-4 amendment), and the logit's own out-of-fold predictions. They were evaluated on the validation sample with logarithmic loss as the selection criterion and a tolerance of 0.0005 nats fixed in advance.

Outcome: the frozen rule selects no calibration for the random forest, because every candidate lies within the tolerance. For the logit benchmark it selects isotonic regression, at a measurable cost in discrimination. H3 was not demonstrated for the random forest under the four hypothetical cost scenarios, because identity calibration was selected. The selected candidate's validation metrics are post-selection and are not an independent estimate.

Amendments and limitations: see `docs/research_protocol.md` section 14. The random-forest-specific source is a post-Phase-4 amendment. Intervals are conditional on fixed predictions. The cost scenarios are hypothetical decision costs, not LGD or EAD estimates.

Exit criteria:

- [x] Proper scores and the rank statistic reported separately
- [x] Calibrator candidates fit on out-of-fold development predictions, and selected on validation under a rule frozen in advance
- [x] Holdout evaluation uses the same refit and the same calibrator as the validation comparison (done in the final holdout evaluation: the frozen models reproduced the validation predictions to 2.5e-14 before the holdout was scored)
- [x] Holdout evaluation performed once and not used to select the model (receipt digest `85bd03379169670d7ca7c61ed53580a0666356d8f0940c60c11f3ad8c2d46c01`; the runner refuses a second run)

## Phase 6 — Economic decision optimization

Status: complete locally and awaiting human review before Phase 7. The study used the 6,000 validation accounts and the predictions saved in Phase 5. The evaluation protocol and the final holdout manifest were frozen in `reports/final_evaluation_protocol.json` (SHA-256 `ed4d50d91ea378e773675672aec461ff0f79af01c93590a041c1fc09b3926c2b`) before any economic result was computed. The holdout was not scored or read. Every validation-sample result is exploratory and descriptive: the validation outcomes and four of the ten scenarios had already been examined in Phase 5.

Entry condition met: Phase 5 approved at `a020008`. The primary model is the frozen random forest with the identity calibration, and the benchmark is the expanded logit with its isotonic calibrator.

Executed: the cost matrix, the Bayes rule `p <= C / (L + C)` and its derivation; realized and expected cost, kept separate, at ten cost ratios (0.5 to 20, with C = 1) and an 81-point dense grid; benchmark policies (accept all, reject all, the 0.5 cutoff, the development-selected constant policy and the logit); H4 as the symmetric difference of the 0.5 and economic accept sets, with the cost question kept separate; the model-implied and realized value of predictive information; policy frontiers and capacity constraints (maximum capacity separate from a mandatory quota, with deterministic tie handling); calibration sensitivity (existing recalibrators, log-odds shifts, accepted-set calibration and isotonic ties); a descriptive fairness audit on SEX, AGE, EDUCATION and MARRIAGE; and a paired account bootstrap.

Outcome: the two rules coincide at 1:1 and differ for 266 to 4,992 of 6,000 accounts at the other ratios. The economic rule has a lower realized cost than the 0.5 cutoff (paired interval above zero at the nine ratios other than 1:1) and than the development-selected constant policy (at all ten ratios). The random forest is cheaper than the isotonic logit benchmark at 3:1 and above, and the intervals include zero at 0.5:1 to 2:1. These intervals are descriptive, conditional on fixed predictions and unadjusted for multiplicity. See `reports/economic_decisions.md`, `reports/fairness_assessment.md` and `docs/research_protocol.md` section 15.

Amendments and limitations: see `docs/research_protocol.md` section 15. Thresholds are analytic, and no single ratio or validation-estimated threshold is selected (a departure from the earlier roadmap wording, decided before any result). The costs are hypothetical scenario inputs. The data contain no loss given default or exposure at default, and nothing here is a regulatory capital measure.

Exit criteria:

- [x] Costs stated as assumptions
- [x] Threshold derived from those costs (analytic, `C / (L + C)`; no validation-selected threshold)
- [x] Sensitivity of the decision to the cost ratio reported (ten ratios, a dense grid and capacity constraints)
- [x] No invented loss given default or exposure
- [x] No regulatory capital claim
- [x] Final evaluation protocol frozen before any holdout evaluation (executed afterwards, once)

## Phase 7 — Testing and documentation

Status: complete. Phase 7B was approved at commit `66e770b`, and the third exit criterion was closed on 1 December 2026 through the human-approved scope amendment recorded under the exit criteria below. The final holdout evaluation, which the Phase 5 and Phase 6 exit criteria defer, was assigned to the human-designated Phase 7 and is recorded in `docs/research_protocol.md` section 16. The engineering closeout is recorded in section 17.

Entry condition: Phase 6 exit criteria met.

Extend the tests from repository infrastructure to the mathematical properties of the estimators, using constructed arrays that are labeled as constructed arrays. Document the command that recreates the environment from `requirements.lock` and reruns the pipeline. Separate definitions, assumptions, and empirical results in the README.

Exit criteria:

- [x] Estimator tests cover likelihood, leakage, calibration fit partition, and the cost threshold (`tests/test_closeout.py`, with the cost threshold and leakage controls in the Phase 4 to 7 tests; 354 tests in total)
- [x] README distinguishes definitions, assumptions, and empirical results
- [x] A clean environment can rerun the locked pipeline, as amended below.

**Scope amendment to the clean-environment criterion (human-approved, 1 December 2026).** The criterion as first written asked for a clean-environment rerun of the locked pipeline. The approved scope for this portfolio release is narrower, and the criterion is closed on that scope. The six categories are kept apart:

- Verified: clean-environment installation from the hash-pinned lockfile (CPython 3.12.6, `pip check`, imports, Ruff, entry points, notebooks).
- Verified: automated tests (354 tests pass in the project environment and in the clean environment).
- Verified: dataset acquisition from the official source with checksum verification, and exact reconstruction of the partition.
- Verified: empirical artifact integrity (every stored result, digest and the evaluation receipt).
- Verified: report regeneration from the stored artifacts.
- Not performed: a full clean-environment empirical rerun (the nested cross-validation and every later stage from raw data). The project does not claim that the complete empirical pipeline was independently reproduced in a clean environment.

## Phase 8 — GitHub publication

Status: Phases 8A, 8B.1 and 8B.2 are approved. The repository was pushed to a private GitHub remote. Hosted CI failed twice for reasons that were corrected (`docs/research_protocol.md` sections 20 and 21) and then passed on commit `80ac6bb` (Ubuntu 24.04, CPython 3.12.6, artifact-free checkout). Phase 8B.3 (final release preparation: CI badge, project URLs, release wording) is recorded in section 22. The release tag and any visibility change are separate human-approved steps.

Entry condition: Phase 7 exit criteria met, and a human has agreed to publish.

Inspect the history for data files, credentials, and model artifacts before the first push. Original code is already under the MIT license. The dataset stays under CC BY 4.0. Publish the remote after that inspection. The README status section has to match the committed results. Continuous integration on the host is part of the publication check. This phase is the first phase that creates a remote.

Exit criteria:

- [x] History reviewed for secrets, raw data, and artifacts (Phase 8A, all reachable commits; to be repeated on the exact commits that are pushed)
- [x] MIT code license and CC BY 4.0 dataset license remain separate in the published tree
- [x] Remote created only after that review (private repository first, public only after human approval)
- [x] Hosted continuous integration green (workflow run 3 on `80ac6bb`; the final release commit must also pass before it is tagged)
- [x] README status matches the committed empirical record (checked against the machine-readable results by `tests/test_closeout.py`)
