"""Phase 7B closeout tests.

These cover the original Phase 7 criteria that earlier phases only approximated: the exact
likelihood conditions of the logit estimators, the calibration fit partition, the documented
command-line entry points, notebook structure, and the agreement of the README and the internal
links with the machine-readable results. Arrays here are constructed, not empirical. Nothing in
this module reads or scores the holdout.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
import sys
import textwrap

import numpy as np
import pytest
from scipy.special import expit

from credit_risk.calibration import study as calibration_study
from credit_risk.calibration.calibrators import fit_calibrator
from credit_risk.holdout import scoring
from credit_risk.models.estimators import fit_forest, fit_logistic
from credit_risk.models.interpretation import fit_unpenalized_logit
from credit_risk.paths import artifacts_dir, project_root
from credit_risk.resources import bounded_threads

ROOT = project_root()
RESULT = ROOT / "reports" / "final_evaluation.json"


def constructed_design(n: int = 3000, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Constructed covariates and Bernoulli outcomes from a known logit."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    eta = -1.1 + x @ np.array([0.8, -0.5, 0.3])
    return x, rng.binomial(1, expit(eta))


# ----------------------------------------------------------------------------- likelihood


def test_unpenalized_logit_solves_the_bernoulli_score_equations_and_maximizes_the_likelihood() -> (
    None
):
    x, y = constructed_design()
    with bounded_threads():
        fit = fit_unpenalized_logit(("a", "b", "c"), x, y)
    beta = np.array([row["coefficient"] for row in fit["coefficients"]])
    design = np.column_stack([np.ones(len(y)), x])
    p = expit(design @ beta)
    # The score of the Bernoulli log likelihood is X'(y - p); it is zero at the maximum.
    assert np.abs(design.T @ (y - p)).max() < 1e-4

    def log_likelihood(b: np.ndarray) -> float:
        eta = design @ b
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    assert fit["log_likelihood"] == pytest.approx(log_likelihood(beta), abs=1e-6)
    rng = np.random.default_rng(0)
    for _ in range(20):
        step = rng.normal(size=beta.size) * 0.05
        assert log_likelihood(beta) > log_likelihood(beta + step)


def test_l2_logit_satisfies_the_penalized_stationarity_conditions_without_class_weights() -> None:
    x, y = constructed_design(seed=12)
    strength = 0.1
    model = fit_logistic(x, y, strength=strength, seed=1)
    assert model.class_weight is None
    p = model.predict_proba(x)[:, 1]
    # Objective: 0.5 ||w||^2 + C * (negative log likelihood), intercept unpenalized.
    slope_gradient = strength * (x.T @ (y - p)) - model.coef_.ravel()
    assert np.abs(slope_gradient).max() < 1e-2
    # lbfgs stops at a gradient tolerance, so the intercept condition holds to a few parts in 1e6 of n.
    assert abs(float(np.sum(y - p))) < 1e-5 * len(y)


def test_the_frozen_forest_uses_no_class_weights_and_the_frozen_parameters() -> None:
    x, y = constructed_design(n=400, seed=13)
    params = {"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 10, "max_features": 0.5}
    model = fit_forest(x, y, params=params, seed=2)
    assert model.class_weight is None
    assert (model.n_estimators, model.max_depth, model.min_samples_leaf) == (20, 4, 10)
    assert calibration_study.FROZEN_FOREST["max_depth"] == 12
    assert calibration_study.FROZEN_FOREST["min_samples_leaf"] == 50
    assert calibration_study.FROZEN_FOREST["n_estimators"] == 200
    assert calibration_study.FROZEN_FOREST["max_features"] == 0.5


# ------------------------------------------------------------- calibration fit partition


def _constructed_oof() -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(21)
    n = 1500
    truth = rng.uniform(0.03, 0.7, size=n)
    outcome = rng.binomial(1, truth)
    keys = {c.oof_key for c in calibration_study.CANDIDATES if c.method != "identity"}
    oof = {
        key: np.clip(truth * (1.0 + 0.15 * i) + rng.normal(0, 0.03, n), 0.01, 0.99)
        for i, key in enumerate(sorted(keys))
    }
    return oof, outcome


def test_each_calibrator_is_fit_only_on_its_own_development_out_of_fold_source() -> None:
    oof, outcome = _constructed_oof()
    grid = np.linspace(0.02, 0.9, 60)
    with bounded_threads():
        calibrators = calibration_study.fit_candidate_calibrators(oof, outcome)
        for candidate in calibration_study.CANDIDATES:
            if candidate.method == "identity":
                assert np.array_equal(calibrators[candidate.identifier].predict(grid), grid)
                continue
            independent = fit_calibrator(candidate.method, oof[candidate.oof_key], outcome)
            assert np.allclose(
                calibrators[candidate.identifier].predict(grid), independent.predict(grid)
            )


def test_applying_a_calibrator_to_new_scores_does_not_refit_it() -> None:
    oof, outcome = _constructed_oof()
    grid = np.linspace(0.02, 0.9, 60)
    rng = np.random.default_rng(5)
    with bounded_threads():
        calibrators = calibration_study.fit_candidate_calibrators(oof, outcome)
        before = {k: c.predict(grid) for k, c in calibrators.items()}
        for calibrator in calibrators.values():
            calibrator.predict(rng.uniform(0.01, 0.99, size=500))  # a stand-in for new scores
        after = {k: c.predict(grid) for k, c in calibrators.items()}
    for key in before:
        assert np.array_equal(before[key], after[key])


def test_the_calibration_fit_code_never_names_validation_or_holdout_objects() -> None:
    function = inspect.getsource(calibration_study.fit_candidate_calibrators)
    tree = ast.parse(textwrap.dedent(function))
    node = tree.body[0]
    assert [a.arg for a in node.args.args] == ["oof", "outcome"]
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    assert not names & {"validation", "holdout", "test", "calibration_frame", "split"}

    source = inspect.getsource(scoring.reconstruct_frozen)
    call = next(
        n
        for n in ast.walk(ast.parse(textwrap.dedent(source)))
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "fit_candidate_calibrators"
    )
    assert [a.id for a in call.args] == ["oof", "y_oof"]  # the development out-of-fold arrays


@pytest.mark.skipif(
    not (artifacts_dir() / "development_oof_predictions.npz").exists(),
    reason="development out-of-fold artifacts are not present in this checkout",
)
def test_the_stored_calibrator_fit_sample_is_the_18000_development_rows() -> None:
    oof, outcome, _fold = calibration_study.load_development_predictions()
    stored = json.loads(
        (ROOT / "reports" / "calibration_comparison.json").read_text(encoding="utf-8")
    )
    assert len(outcome) == 18_000
    assert all(len(v) == 18_000 for v in oof.values())
    for record in stored["development"]["oof_sources"].values():
        assert record["n"] == 18_000


# --------------------------------------------------------------------- entry points

ENTRY_POINTS = [
    "credit_risk.statistics.report",
    "credit_risk.models.report",
    "credit_risk.calibration.runner",
    "credit_risk.economics.runner",
    "credit_risk.holdout.runner",
]


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_entry_points_answer_help_and_reject_unknown_options_without_running(
    module: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    main = importlib.import_module(module).main
    monkeypatch.setattr(sys, "argv", ["prog", "--help"])
    with pytest.raises(SystemExit) as helped:
        main()
    assert helped.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
    monkeypatch.setattr(sys, "argv", ["prog", "--no-such-option"])
    with pytest.raises(SystemExit) as rejected:
        main()
    assert rejected.value.code == 2


def test_every_documented_python_m_command_resolves_to_a_module_with_main() -> None:
    documented: set[str] = set()
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        documented |= set(
            re.findall(r"python -m (credit_risk(?:\.\w+)+)", path.read_text(encoding="utf-8"))
        )
    assert documented, "no documented commands were found"
    for name in sorted(documented):
        module = importlib.import_module(name)
        assert callable(getattr(module, "main", None)), name


# ------------------------------------------------------------------------- notebooks


def test_notebooks_are_structurally_valid_and_carry_no_bulk_output() -> None:
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) >= 5
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4, path
        # Cells carry no ids, which nbformat 4.5 requires, so the minor version stays at 4.
        assert notebook["nbformat_minor"] == 4 or all("id" in c for c in notebook["cells"]), path
        assert isinstance(notebook["metadata"], dict) and notebook["cells"], path
        for cell in notebook["cells"]:
            assert cell["cell_type"] in {"markdown", "code"}, path
            assert isinstance(cell["source"], str | list) and isinstance(cell["metadata"], dict)
            if cell["cell_type"] == "code":
                assert isinstance(cell["outputs"], list) and "execution_count" in cell, path
                for output in cell["outputs"]:
                    assert output["output_type"] in {"stream", "display_data", "execute_result"}
                    text = output.get("text", "")
                    text = "".join(text) if isinstance(text, list) else text
                    # An account-level array would be thousands of lines; summaries are short.
                    assert text.count("\n") < 400, path
            else:
                assert "outputs" not in cell
        assert "/Users/" not in path.read_text(encoding="utf-8"), path


# ----------------------------------------------------- documentation consistency

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
PATH_IN_BACKTICKS = re.compile(
    r"`((?:reports|docs|notebooks|src|tests)/[\w./-]+\.(?:md|json|png|ipynb|py|lock|toml))`"
)


def _markdown_files() -> list:
    return [
        ROOT / "README.md",
        *sorted((ROOT / "docs").glob("*.md")),
        *sorted((ROOT / "reports").glob("*.md")),
    ]


def test_relative_markdown_links_and_figures_resolve() -> None:
    missing = []
    for path in _markdown_files():
        for target in LINK.findall(path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (path.parent / target.split("#")[0]).resolve()
            if not resolved.exists():
                missing.append((str(path.relative_to(ROOT)), target))
    assert missing == []


def test_repository_paths_named_in_backticks_exist() -> None:
    missing = []
    for path in _markdown_files():
        for target in PATH_IN_BACKTICKS.findall(path.read_text(encoding="utf-8")):
            if "*" in target or "<" in target:
                continue
            if not (ROOT / target).exists():
                missing.append((str(path.relative_to(ROOT)), target))
    assert missing == []


@pytest.mark.skipif(not RESULT.exists(), reason="the final evaluation result is not present")
def test_readme_and_model_card_quote_the_machine_readable_results() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    card = (ROOT / "reports" / "model_card.md").read_text(encoding="utf-8")
    models = result["predictive_performance"]["models"]
    forest = models["random_forest"]["intervals"]
    bench = models["logistic_benchmark"]["intervals"]
    for text in (readme, card):
        assert f"{forest['roc_auc']['estimate']:.4f}" in text
        assert f"{forest['logarithmic_loss']['estimate']:.4f}" in text
    assert f"{bench['roc_auc']['estimate']:.4f}" in readme
    sample = result["predictive_performance"]
    assert f"{sample['n_default']:,}" in readme
    assert f"{100 * sample['prevalence']:.2f}%" in readme
    calibration = result["calibration"]["models"]["random_forest"]["intervals"]
    assert f"{calibration['observed_to_expected']['estimate']:.3f}" in readme
    family = result["confirmatory_family"]
    assert family["replicates"] == 20_000 and family["original_specification_replicates"] == 2_000
    for row in family["comparisons"]:
        assert f"{row['difference']:.4f}" in readme
        low, high = row["adjusted_interval"]["low"], row["adjusted_interval"]["high"]
        assert f"[{low:.4f}, {high:.4f}]" in readme


@pytest.mark.skipif(not RESULT.exists(), reason="the final evaluation result is not present")
def test_interpretation_limits_are_stated_identically_in_every_final_document() -> None:
    from credit_risk.holdout.report import scope_statements

    result = json.loads(RESULT.read_text(encoding="utf-8"))
    statements = scope_statements(result)
    assert len(statements) == 10
    documents = {
        "README.md": ROOT / "README.md",
        "final_evaluation.md": ROOT / "reports" / "final_evaluation.md",
        "research_summary.md": ROOT / "reports" / "research_summary.md",
        "model_card.md": ROOT / "reports" / "model_card.md",
    }
    for name, path in documents.items():
        text = path.read_text(encoding="utf-8")
        for statement in statements:
            assert statement in text, (name, statement[:60])
    # The stored paired interval is what makes the log-loss statement an uncertainty statement.
    contrast = result["predictive_performance"]["contrasts"][
        "random_forest_minus_logistic_benchmark"
    ]
    assert contrast["logarithmic_loss"]["low"] <= 0.0 <= contrast["logarithmic_loss"]["high"]
    assert not any(
        "H3 is not supported" in p.read_text(encoding="utf-8") for p in documents.values()
    )


@pytest.mark.skipif(not RESULT.exists(), reason="the final evaluation result is not present")
def test_protocol_and_roadmap_quote_the_machine_readable_results() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    receipt = json.loads((ROOT / "reports" / "final_evaluation_receipt.json").read_text())
    protocol = (ROOT / "docs" / "research_protocol.md").read_text(encoding="utf-8")
    roadmap = (ROOT / "docs" / "roadmap.md").read_text(encoding="utf-8")
    forest = result["predictive_performance"]["models"]["random_forest"]["intervals"]
    calibration = result["calibration"]["models"]["random_forest"]["intervals"]
    for key in ("roc_auc", "logarithmic_loss", "brier_score", "average_precision"):
        assert f"{forest[key]['estimate']:.4f}" in protocol, key
    assert f"{calibration['observed_to_expected']['estimate']:.3f}" in protocol
    assert f"{calibration['slope_joint']['estimate']:.3f}" in protocol
    assert f"{result['predictive_performance']['n_default']:,}" in protocol
    assert receipt["sha256"] in protocol and receipt["sha256"] in roadmap
    assert f"{receipt['runtime_seconds']['total']:.1f} seconds" in protocol
