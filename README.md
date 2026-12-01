# Consumer Credit Risk Modeling

Status: Phase 4 development-sample model comparison is complete and was approved subject to the closeout corrections recorded below. Phase 5 has not started. The dataset is the UCI Default of Credit Card Clients file (dataset 350, CC BY 4.0). The workbook is stored untracked under `data/raw/`. Probability models were fit and cross-validated on the 18,000 development accounts only. No calibrator has been fit, and no model has scored the calibration or holdout partitions. The numbers in `reports/exploratory_analysis.md` and `reports/model_development.md` describe the development partition only.

The estimand is the probability of next-month default for an existing cardholder, using information available at the September 2005 cutoff. It is not a probability for a new applicant and it is not a claim about contemporary US lending.

This project builds a probability-of-default framework for consumer credit. The estimand, once a default definition exists, is

    p(x) = P(Y = 1 | X = x)

under the sampling scheme of the book that was actually acquired. A probability is not a decision, and a rank statistic is not a probability. Those three layers stay separate: the conditional probability, the calibration of that probability, and the action taken at a stated cost.

The project does not implement a regulatory capital model, and it will not use employer data or any other proprietary portfolio.

## Planned methodology

The steps below are the prospective methodology. The development-sample exploration in `reports/exploratory_analysis.md` and the development cross-validation in `reports/model_development.md` have been run. The calibrator and the decision rule have not. Where Phase 4 departed from the prospective design, the departure is listed under Phase 4 amendments below and in `docs/research_protocol.md` section 13. This section is left as the design that was written first.

**Target and sample.** `Y` is `default payment next month` on the UCI workbook. The history columns run from April through September 2005, and the horizon is the following month. The rows are existing cardholders. The UCI page does not state a days-past-due cutoff inside that month, and this project does not invent one.

**Validation design.** The development sample is `IndexSplit.train`. Model selection is cross-validation inside it. Out-of-fold predictions from that cross-validation fit candidate calibrators. The calibration sample is `IndexSplit.validation`. It selects the calibrator and the economic threshold from scores produced by a development-sample refit. The holdout is `IndexSplit.test`. It is scored once by that same refit and the same calibrator. The workbook has no decision date, so the study does not claim an out-of-time split. Accounts are assigned with `grouped_split` on `ID`. The full design is in `docs/research_protocol.md`.

**Parameters and leakage.** Any map estimated from the sample is a parameter. That includes imputation constants, rare-level collapsing, standardization, weight of evidence, regression coefficients, and calibrators. Parameters are fit on development rows only. `assert_training_indices` rejects every other row. The calibration partition and the holdout are not fitting samples.

**Baseline model.** The objective is the Bernoulli log likelihood. The baseline is the intercept-only model, then the canonical logit GLM

    logit p(x) = beta_0 + beta' x.

Coefficients are changes in log odds. Class reweighting is not part of the baseline: it would change the probability being estimated. The sample is expected to be unbalanced. Asymmetric costs belong in the threshold. A more flexible model is admissible later only if it improves a strictly proper validation score relative to this GLM. The statement and payment slopes in the exploratory report are descriptions of the six-month path. They are not the logit. The logits that Phase 4 fit are reported in `reports/model_development.md`.

**Evaluation.** Selection uses logarithmic loss inside the development cross-validation. The Brier score is reported with it. ROC AUC may be reported as a rank summary. It is invariant to monotone recalibration, so it cannot certify the probabilities. The Gini coefficient `2 * AUC - 1` is the same rank information. Accuracy at a cutoff of one half is not a selection criterion.

**Calibration.** A calibrator is a second model. It is fit on out-of-fold development probabilities. Validation then chooses among those calibrators, and chooses the economic threshold, using scores from the model refit on the whole development sample. The holdout repeats that scoring procedure once. A calibrator fit on validation is not the calibrator applied to the holdout.

**Decision.** For a constant loss `L > 0` on an accepted default and a constant opportunity cost `C >= 0` of rejecting a non-default, accept when

    p(x) <= C / (L + C).

The threshold is a function of the costs. Expected loss is `PD * LGD * EAD` only when loss given default and exposure are separately defined. They will not be set to 1 to make the product computable.

**Reproducibility.** Stochastic routines take an explicit integer seed. The project seed is `20261130`, the initialization date, not a tuned value. Index permutation uses a local NumPy generator. Reproducing a permutation requires the NumPy version in `requirements.lock`.

## Phase 1 decisions

- Development uses CPython 3.12.6 in a virtual environment created from that interpreter. The project does not take its packages from a shared conda environment.
- Runtime dependencies are NumPy, pandas, xlrd, SciPy, statsmodels, matplotlib, scikit-learn, and threadpoolctl. The spreadsheet reader is the reason pandas and xlrd are present. SciPy, statsmodels, and matplotlib support the development-sample tests, variance inflation factors, and figures. scikit-learn, added in Phase 4, supplies the logistic, random-forest, and histogram gradient-boosting estimators and the fold splitter. threadpoolctl, already a scikit-learn dependency, is declared directly because the project uses it to bound thread pools.
- Installs are hash-pinned. Continuous integration installs `requirements.lock` with `--require-hashes`.
- Development, calibration, and holdout are index sets. Fitting outside the development set raises `LeakageError`.
- The cardholder file has no decision date. `grouped_split` on `ID` keeps one account identifier in one partition. That choice is not a claim that accounts are exchangeable, and a unique identifier is not a unique person.
- Research notebooks, when they exist, are not on the import path. Calculations that the project stands behind live in `src/credit_risk` and are tested.

## Repository structure

```
consumer-credit-risk/
├── .github/workflows/ci.yml      # Ruff and pytest on the locked environment
├── docs/roadmap.md               # phases through publication
├── docs/dataset_selection.md     # UCI 350 selected; Home Credit withdrawn
├── docs/research_protocol.md     # prospective design and hypotheses
├── docs/data_dictionary.md       # workbook columns and observed codes
├── docs/data_provenance.md       # URL, CC BY 4.0, checksums
├── docs/leakage_assessment.md    # partition, cutoff, and proxy risks
├── docs/feature_dictionary.md    # prospective sets and exploratory formulas
├── pyproject.toml                # package metadata and tool configuration
├── requirements.lock             # hash-pinned install
├── reports/exploratory_analysis.md
├── reports/model_development.md  # Phase 4 development cross-validation
├── reports/model_comparison.json # machine-readable aggregates, no account rows
├── reports/figures/              # development-sample figures
├── src/credit_risk/
│   ├── config.py                 # explicit seeds
│   ├── paths.py                  # checkout layout
│   ├── splits.py                 # train, validation, and test indices
│   ├── data/ingestion.py         # raw-file resolution, no parser
│   ├── data/credit_cards.py      # UCI workbook check and account partition
│   ├── preprocessing/pipeline.py # train-only fit guard
│   ├── features/engineering.py   # WOE contract
│   ├── features/financial.py     # exploratory account features
│   ├── statistics/               # development-sample analysis and report
│   ├── resources.py              # worker limit, default two, and bounded threads
│   ├── models/training.py        # Bernoulli GLM contract
│   ├── models/study.py           # nested cross-validation on the development sample
│   ├── models/cross_validation.py, estimators.py, interpretation.py
│   ├── models/report.py          # report, figures, notebook; refresh from saved predictions
│   ├── preprocessing/design.py   # fold-wise standardization and category coding
│   ├── evaluation/metrics.py     # proper scores, ROC AUC, average precision
│   ├── calibration/calibrators.py
│   └── economics/decisions.py    # cost threshold, not applied
├── tests/
├── notebooks/01_exploratory_analysis.ipynb
├── notebooks/02_model_development.ipynb
├── data/raw/                     # untracked UCI zip and workbook
└── artifacts/                    # untracked partition membership and out-of-fold predictions
```

`credit_risk.data`, `credit_risk.features`, `credit_risk.statistics`, `credit_risk.models`, `credit_risk.evaluation`, `credit_risk.calibration`, and `credit_risk.economics` expose an implementation status. Importing them does not produce a fitted object. `credit_risk.calibration` and `credit_risk.economics` are still `not_implemented`.

## Environment

The initialized interpreter is CPython 3.12.6. The package requires Python `>=3.12,<3.13`. Create the environment from that interpreter:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --require-hashes -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
```

The second install uses the setuptools and wheel versions already locked, so the build does not download an unpinned build backend. `pip install -e ".[dev]"` without the lockfile is not the reproducible path.

Check the tree the same way continuous integration does:

```bash
python -m ruff check src tests
python -m ruff format --check src tests
python -m pytest
```

Regenerate the development-sample report, figures, and notebook from the locked partition:

```bash
python -m credit_risk.statistics.report
```

The Phase 4 study is a long run (the recorded run took about 55 minutes). Do not repeat it to correct a reporting metric. This command recomputes the aggregates from the saved out-of-fold probabilities, trains nothing, and rewrites the report, figures, and notebook:

```bash
python -m credit_risk.models.report --refresh-from-artifacts
```

The full study, which refits everything, is `python -m credit_risk.models.report`.

Estimators use at most two workers by default. `CREDIT_RISK_MAX_WORKERS` sets a different positive integer, and `credit_risk.resources.bounded_threads` caps the OpenMP and BLAS pools of the running process.

Regenerate the lockfile only when a dependency changes:

```bash
python -m piptools compile --extra dev --generate-hashes --allow-unsafe --output-file requirements.lock pyproject.toml
```

`PYTHONHASHSEED` is recorded for child processes. Setting it inside a running interpreter does not change hash randomization of that interpreter.

## What is not in this checkout

- The UCI workbook and zip are on disk and gitignored. They are not part of a commit.
- The partition file under `artifacts/` is gitignored. The report stores counts, not the index lists.
- No calibrator, no validation score, and no holdout score. The account-level out-of-fold probabilities are under `artifacts/` and are gitignored.
- No credentials. Do not force-add ignored data or secret files.
- `notebooks/01_exploratory_analysis.ipynb` and `notebooks/02_model_development.ipynb` record the development-sample reports. The calculations live in `src/credit_risk`.
- Original code is under the MIT license. The dataset remains under CC BY 4.0. Publication of the repository is a later phase.

## Review order

1. This file and `docs/roadmap.md`.
2. `src/credit_risk/splits.py` and `src/credit_risk/preprocessing/pipeline.py`.
3. The module docstrings under `features`, `statistics`, `models`, `evaluation`, `calibration`, and `economics`.
4. `src/credit_risk/models/study.py` and `src/credit_risk/models/cross_validation.py`.
5. `tests/test_acceptance.py`, `tests/test_phase4.py`, and `tests/test_phase4_closeout.py`.

Phase 5 does not start until the Phase 4 closeout is reviewed. The design and the checksums are in `docs/`.

## Phase 4 results

These are empirical results on the development partition only (18,000 accounts, 3,971 defaults, prevalence 22.06%). Every probability is an outer-fold prediction from stratified 5-fold cross-validation with a 3-fold inner search. Calibration and holdout outcomes were not read, and no calibrator was fit.

| Procedure | Log loss | Brier | ROC AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Intercept only | 0.5277 | 0.1719 | 0.4999 | 0.2206 |
| Limit-only logit | 0.5154 | 0.1676 | 0.6159 | 0.2980 |
| Expanded logit, L2 | 0.4382 | 0.1367 | 0.7643 | 0.5340 |
| Random forest | 0.4280 | 0.1342 | 0.7798 | 0.5502 |
| Histogram gradient boosting | 0.4286 | 0.1342 | 0.7777 | 0.5541 |
| Nested nonlinear procedure | 0.4285 | 0.1342 | 0.7783 | 0.5534 |

- H2: the expanded logit lowers log loss by 0.0772 relative to the limit-only logit (percentile interval 0.0713 to 0.0829).
- H1: the nested nonlinear procedure lowers log loss by 0.0096 relative to the expanded logit (percentile interval 0.0072 to 0.0119). The nonlinear procedure has the lower loss in each of the five outer folds.
- These intervals resample accounts with the predictions held fixed. They are conditional on those predictions and may understate the full uncertainty. Their coverage is not known.
- The pooled intercept-only AUC is 0.4999, not exactly 0.5. Each outer fold predicts its own training-fold prevalence, so the constant score differs slightly between folds. Within a fold the AUC is exactly 0.5.
- Average precision is the step-wise definition used by scikit-learn. Tied scores enter the ranking together. An earlier version broke ties by row order, and the values above were recomputed from the saved out-of-fold probabilities. Log loss, Brier score, and ROC AUC did not change.

**Carried into Phase 5.** The nested nonlinear procedure is the primary candidate, and the expanded L2 logit is the secondary benchmark. The out-of-fold probabilities of the nested procedure come from fold-specific family selection (random forest in folds 0 and 2, gradient boosting in folds 1, 3, and 4). The development refit selected one family, the random forest with 200 trees, depth 12, minimum leaf 50, and `max_features` 0.5. A calibrator fit on the first set of probabilities is applied to the second, and Phase 5 has to account for that difference.

## Phase 4 amendments to the prospective design

These were made after the design in `docs/research_protocol.md` sections 1 to 12 was written. They are not part of the prospective design.

- The prospective protocol called for one nonlinear ensemble. Phase 4 fit a random forest and a histogram gradient-boosting model, and a nested procedure that chooses between them inside each training fold.
- XGBoost was not fit. Releases that support this macOS and the Ubuntu CI interpreter require the 336 MB NVIDIA collective library `nvidia-nccl-cu12` on Linux. scikit-learn's `HistGradientBoostingClassifier` is used instead.
- Outer and inner folds are stratified on the outcome. The protocol said folds would be grouped by `ID`. The identifiers are unique, so grouped folds would be row folds, and stratification is an addition.
- The final choice between the expanded logit and the nested procedure compared pooled outer-fold log loss. The outer folds that evaluate the procedures therefore also informed that choice. The nested search does not protect that last comparison.
- The boosting L2 regularization value of 10 was the largest value offered in all five outer folds. The random-forest minimum leaf of 50 and the 200-tree setting were also at the edge of the values offered. A setting beyond those edges was not evaluated. The grids were not widened.
- Permutation importance, a September-exclusion sensitivity, and an engineered-feature comparison were added as separate, labeled analyses. They are not H1 or H2.

## Phase 4 integrity record

- Workbook SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.
- Partition file SHA-256 `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8`. The membership was regenerated from the Phase 2 rule (`grouped_split` on the identifier column, seed 20261130, NumPy 2.5.5) and matches the stored file. The file was not rewritten.
- The workbook loader reads the whole source workbook into memory and then keeps the development rows. Calibration and holdout rows are in memory briefly and are not returned, summarized, or analyzed. The partitions are separated after the read.
- The saturated unpenalized logit has a rank-deficient design (rank 68 of 71 columns) and a singular matrix. Sparse repayment categories make quasi-separation plausible, but no diagnostic that establishes separation was run, so separation is not reported.

## Execution environment note

Under the command sandbox of the development environment, the nested-study pytest test first crashed with a segmentation fault. The same test and the full suite passed when run outside that sandbox. After the worker cap was added, the sandboxed run instead failed because joblib's loky backend could not count physical cores and its warning was raised as an error by pytest. With the core count taken from the worker limit (`LOKY_MAX_CPU_COUNT`, set for the process only when unset), the full suite passed both inside and outside the sandbox. These observations do not establish the root cause of the original segmentation fault. No operating-system setting was changed. The estimators cap workers at two, and the stored out-of-fold probabilities were reproduced under that cap for one outer fold of each family.
