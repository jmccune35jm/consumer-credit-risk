# Reproducibility

This page gives the commands that recreate the environment, acquire the data and regenerate the reports, and it states exactly what has and has not been verified. The short version is in `README.md`.

## What was verified, and what was not

| Category | Status |
| --- | --- |
| Clean-environment installation from the hash-pinned lockfile on CPython 3.12.6 | Verified (macOS, Phase 7B). |
| Automated tests | Verified: 358 tests pass in the project environment. In the clean environment 354 passed at Phase 7B, before later phases added tests for the package metadata, the CI configuration and the README badge. Tests that need gitignored research artifacts skip with a stated reason when the artifacts are absent. A fresh clone of the committed tree with no artifacts, installed from the lockfile and run with the workflow's commands on macOS, gave 339 passed and 16 skipped (355 tests). That is a local simulation of the hosted job, not a hosted result. |
| Dataset acquisition and partition reconstruction | Verified: the official UCI download matched both recorded SHA-256 digests and reproduced the partition digest exactly. |
| Empirical artifact integrity | Verified: every stored result, digest and the evaluation receipt were checked against the stored artifacts. |
| Report regeneration from stored artifacts | Verified: every report, figure and notebook regenerates from the stored artifacts, with only timing and git-head metadata differing. |
| Full clean-environment empirical rerun (nested cross-validation and every later stage from raw data) | Not performed. A human accepted this scope for the portfolio release (`docs/roadmap.md`, Phase 7). |
| Hosted continuous integration on Linux | Verified: the GitHub Actions workflow (Ubuntu 24.04, CPython 3.12.6) completed successfully on commit `80ac6bb` (workflow run 3), on an artifact-free checkout. The first two runs had failed for infrastructure and test-isolation reasons that were corrected (`docs/research_protocol.md` sections 20 and 21). Success was confirmed from the GitHub Actions page. The exact hosted pytest totals were not independently verified here. The totals expected for an artifact-free checkout at that commit, and measured locally in artifact-free clones, were 341 passed and 16 skipped (357 tests in total). The final release-preparation commit adds one test, so the expected totals there are 342 passed and 16 skipped (358 in total). The hosted run did not rerun the empirical pipeline, and no claim is made that it was reproduced on Linux. |

The empirical results were produced in one environment (macOS, CPython 3.12.6, the versions in `requirements.lock`). Reproducing a partition permutation requires the NumPy version in the lockfile.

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

Acquire and verify the dataset, then rebuild the partition. The command downloads the official UCI zip only when it is absent, checks the recorded SHA-256 of the zip (`56c885f8…7602`) and the workbook (`30c6be3a…0933`), and writes `artifacts/uci350_partition_indices.json` from the account identifier alone (SHA-256 `9bd58387…89a8`). Source and license details are in `docs/data_provenance.md`. On a python.org build of Python on macOS, set `SSL_CERT_FILE` to a CA bundle (for example `/etc/ssl/cert.pem`) if the download fails certificate verification.

```bash
python -m credit_risk.data.credit_cards
```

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

Regenerate the Phase 5 calibration study. It verifies the checkpoint and digests, checks the frozen protocol, refits the two frozen estimators on the development rows (about 5 seconds), and runs the paired bootstrap (about a minute). It does not repeat the nested cross-validation and it does not read the holdout:

```bash
python -m credit_risk.calibration.runner
python -m credit_risk.calibration.runner --from-artifacts   # rebuild from the saved validation predictions
```

Regenerate the Phase 6 economic study. It verifies the approved checkpoint and every pinned digest, verifies the frozen protocol (or freezes it on the first run), runs the paired bootstrap and every analysis block on the saved validation predictions (about 2 seconds after loading), and rewrites the JSON, the two reports, the five figures and the notebook. It refits nothing and does not read the holdout:

```bash
python -m credit_risk.economics.runner
python -m credit_risk.economics.runner --render-only   # rebuild reports, figures and notebook from the stored JSON
```

The final holdout evaluation was executed once with `python -m credit_risk.holdout.runner` (about 83 seconds). The runner verifies the checkpoint, a clean working tree, every pinned digest, the frozen manifest, the amendment and the environment, rebuilds the frozen models, writes and checksums the predictions, and only then reveals the outcomes. It refuses to run a second time. These commands do not repeat the evaluation:

```bash
python -m credit_risk.holdout.runner --verify-only                      # integrity and reconstruction checks, no holdout outcome
python -m credit_risk.holdout.runner --verify-from-artifacts            # recompute every result from the frozen artifacts and compare
python -m credit_risk.holdout.runner --verify-from-artifacts --regenerate-predictions  # also refit the frozen models and compare predictions
python -m credit_risk.holdout.runner --render-only                      # rebuild figures, reports and notebook from the stored result
```

Estimators use at most two workers by default. `CREDIT_RISK_MAX_WORKERS` sets a different positive integer, and `credit_risk.resources.bounded_threads` caps the OpenMP and BLAS pools of the running process.

Regenerate the lockfile only when a dependency changes:

```bash
python -m piptools compile --extra dev --generate-hashes --allow-unsafe --output-file requirements.lock pyproject.toml
```

`PYTHONHASHSEED` is recorded for child processes. Setting it inside a running interpreter does not change hash randomization of that interpreter.

## What is not in this checkout

- The UCI workbook and zip are on disk and gitignored. They are not part of a commit.
- The partition file under `artifacts/` is gitignored. The report stores counts, not the index lists.
- No account-level data. The out-of-fold, validation and holdout probabilities, outcomes, identifiers, demographic records and isotonic knots are under `artifacts/` and are gitignored. The holdout predictions regenerate deterministically from the frozen specification. The fitted estimators are not serialized.
- No credentials. Do not force-add ignored data or secret files.
- `notebooks/01_exploratory_analysis.ipynb`, `notebooks/02_model_development.ipynb`, and `notebooks/03_probability_calibration.ipynb`, `notebooks/04_economic_decisions.ipynb` and `notebooks/05_final_holdout_evaluation.ipynb` record the reports. The calculations live in `src/credit_risk`.
- Original code is under the MIT license. The dataset remains under CC BY 4.0 and is not redistributed in this repository.
