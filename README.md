# Consumer Credit Risk Modeling

Status: Phase 3 exploratory analysis is complete on the development sample and is awaiting review before any model is fit. The dataset is the UCI Default of Credit Card Clients file (dataset 350, CC BY 4.0). The workbook is stored untracked under `data/raw/`. No probability-of-default model has been estimated. The numbers in `reports/exploratory_analysis.md` describe the development partition only.

The estimand is the probability of next-month default for an existing cardholder, using information available at the September 2005 cutoff. It is not a probability for a new applicant and it is not a claim about contemporary US lending.

This project builds a probability-of-default framework for consumer credit. The estimand, once a default definition exists, is

    p(x) = P(Y = 1 | X = x)

under the sampling scheme of the book that was actually acquired. A probability is not a decision, and a rank statistic is not a probability. Those three layers stay separate: the conditional probability, the calibration of that probability, and the action taken at a stated cost.

The project does not implement a regulatory capital model, and it will not use employer data or any other proprietary portfolio.

## Planned methodology

The steps below are the methodology. The development-sample exploration in `reports/exploratory_analysis.md` has been run. The probability model, the calibrator, and the decision rule have not.

**Target and sample.** `Y` is `default payment next month` on the UCI workbook. The history columns run from April through September 2005, and the horizon is the following month. The rows are existing cardholders. The UCI page does not state a days-past-due cutoff inside that month, and this project does not invent one.

**Validation design.** The development sample is `IndexSplit.train`. Model selection is cross-validation inside it. Out-of-fold predictions from that cross-validation fit candidate calibrators. The calibration sample is `IndexSplit.validation`. It selects the calibrator and the economic threshold from scores produced by a development-sample refit. The holdout is `IndexSplit.test`. It is scored once by that same refit and the same calibrator. The workbook has no decision date, so the study does not claim an out-of-time split. Accounts are assigned with `grouped_split` on `ID`. The full design is in `docs/research_protocol.md`.

**Parameters and leakage.** Any map estimated from the sample is a parameter. That includes imputation constants, rare-level collapsing, standardization, weight of evidence, regression coefficients, and calibrators. Parameters are fit on development rows only. `assert_training_indices` rejects every other row. The calibration partition and the holdout are not fitting samples.

**Baseline model.** The objective is the Bernoulli log likelihood. The baseline is the intercept-only model, then the canonical logit GLM

    logit p(x) = beta_0 + beta' x.

Coefficients are changes in log odds. Class reweighting is not part of the baseline: it would change the probability being estimated. The sample is expected to be unbalanced. Asymmetric costs belong in the threshold. A more flexible model is admissible later only if it improves a strictly proper validation score relative to this GLM. No probability-of-default coefficient has been fit. The statement and payment slopes in the exploratory report are descriptions of the six-month path. They are not the logit.

**Evaluation.** Selection uses logarithmic loss inside the development cross-validation. The Brier score is reported with it. ROC AUC may be reported as a rank summary. It is invariant to monotone recalibration, so it cannot certify the probabilities. The Gini coefficient `2 * AUC - 1` is the same rank information. Accuracy at a cutoff of one half is not a selection criterion.

**Calibration.** A calibrator is a second model. It is fit on out-of-fold development probabilities. Validation then chooses among those calibrators, and chooses the economic threshold, using scores from the model refit on the whole development sample. The holdout repeats that scoring procedure once. A calibrator fit on validation is not the calibrator applied to the holdout.

**Decision.** For a constant loss `L > 0` on an accepted default and a constant opportunity cost `C >= 0` of rejecting a non-default, accept when

    p(x) <= C / (L + C).

The threshold is a function of the costs. Expected loss is `PD * LGD * EAD` only when loss given default and exposure are separately defined. They will not be set to 1 to make the product computable.

**Reproducibility.** Stochastic routines take an explicit integer seed. The project seed is `20261130`, the initialization date, not a tuned value. Index permutation uses a local NumPy generator. Reproducing a permutation requires the NumPy version in `requirements.lock`.

## Phase 1 decisions

- Development uses CPython 3.12.6 in a virtual environment created from that interpreter. The project does not take its packages from a shared conda environment.
- Runtime dependencies are NumPy, pandas, xlrd, SciPy, statsmodels, and matplotlib. The spreadsheet reader is the reason pandas and xlrd are present. SciPy, statsmodels, and matplotlib support the development-sample tests, variance inflation factors, and figures. A probability model has not been fit.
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
│   ├── models/training.py        # Bernoulli GLM contract, not fit
│   ├── evaluation/metrics.py     # proper scores and AUC, not computed
│   ├── calibration/calibrators.py
│   └── economics/decisions.py    # cost threshold, not applied
├── tests/
├── notebooks/01_exploratory_analysis.ipynb
├── data/raw/                     # untracked UCI zip and workbook
└── artifacts/                    # untracked partition membership; no fitted model
```

`credit_risk.data`, `credit_risk.features`, `credit_risk.statistics`, `credit_risk.models`, `credit_risk.evaluation`, `credit_risk.calibration`, and `credit_risk.economics` expose an implementation status. Importing them does not produce a fitted object.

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

Regenerate the lockfile only when a dependency changes:

```bash
python -m piptools compile --extra dev --generate-hashes --allow-unsafe --output-file requirements.lock pyproject.toml
```

`PYTHONHASHSEED` is recorded for child processes. Setting it inside a running interpreter does not change hash randomization of that interpreter.

## What is not in this checkout

- The UCI workbook and zip are on disk and gitignored. They are not part of a commit.
- The partition file under `artifacts/` is gitignored. The report stores counts, not the index lists.
- No fitted probability model and no holdout score.
- No credentials. Do not force-add ignored data or secret files.
- `notebooks/01_exploratory_analysis.ipynb` records the development-sample report. The calculations live in `src/credit_risk`.
- Original code is under the MIT license. The dataset remains under CC BY 4.0. Publication of the repository is a later phase.

## Review order

1. This file and `docs/roadmap.md`.
2. `src/credit_risk/splits.py` and `src/credit_risk/preprocessing/pipeline.py`.
3. The module docstrings under `features`, `statistics`, `models`, `evaluation`, `calibration`, and `economics`.
4. `tests/test_acceptance.py`.

Phase 4 does not start until this exploratory report is accepted. The design and the checksums are in `docs/`.
