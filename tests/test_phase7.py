"""Targeted checks for the Phase 7 final holdout evaluation.

Constructed arrays are labeled as constructed and are not account data. Tests that read the
frozen holdout artifacts or the stored final result are skipped until the single evaluation has
run and the gitignored artifacts exist. No test reads or scores the protected holdout: the
isolation checks inspect source code and use constructed frames.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from credit_risk.calibration import study as calibration_study
from credit_risk.calibration.decisions import accept_threshold
from credit_risk.config import DEFAULT_SEED
from credit_risk.data.credit_cards import TARGET_COLUMN
from credit_risk.economics import protocol as econ_protocol
from credit_risk.economics.decisions import (
    capacity_count,
    capacity_policy,
    policy_disagreement,
)
from credit_risk.exceptions import LeakageError
from credit_risk.holdout import analysis, protocol, scoring
from credit_risk.holdout.runner import _differences, _receipt_digest, content_digest
from credit_risk.paths import artifacts_dir, project_root
from credit_risk.resources import bounded_threads

ROOT = project_root()
MANIFEST = ROOT / "reports" / "final_evaluation_protocol.json"
RESULT = ROOT / "reports" / "final_evaluation.json"
RECEIPT = ROOT / "reports" / protocol.RECEIPT_FILE
ARRAYS = artifacts_dir() / scoring.HOLDOUT_ARRAYS_ARTIFACT
PREDICTIONS = artifacts_dir() / scoring.HOLDOUT_PREDICTIONS_ARTIFACT

needs_evaluation = pytest.mark.skipif(
    not (RESULT.exists() and RECEIPT.exists() and ARRAYS.exists()),
    reason="the gitignored holdout artifacts are not present in this checkout",
)
needs_validation_artifacts = pytest.mark.skipif(
    not (
        (artifacts_dir() / "validation_predictions.npz").exists()
        and (ROOT / "reports" / "economic_decisions.json").exists()
    ),
    reason="the gitignored validation artifacts are not present in this checkout",
)


def constructed(n: int = 2000, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Constructed probabilities and outcomes drawn from them."""
    rng = np.random.default_rng(seed)
    p = np.clip(rng.beta(0.8, 2.6, size=n), 1e-4, 1 - 1e-4)
    return p, (rng.uniform(size=n) < p).astype(int)


# ------------------------------------------------------------------ manifest enforcement


def test_original_manifest_verifies_and_is_pinned() -> None:
    record = protocol.verify_original_manifest()
    assert record["manifest_file_sha256"] == protocol.ORIGINAL_MANIFEST_FILE_SHA256
    assert record["protocol_digest_recomputed"] == protocol.ORIGINAL_PROTOCOL_DIGEST
    assert record["confirmatory_family_matches"] is True


def test_a_single_changed_byte_in_the_manifest_is_refused(tmp_path: Path) -> None:
    text = MANIFEST.read_text(encoding="utf-8")
    tampered = tmp_path / "manifest.json"
    tampered.write_text(
        text.replace('"replicates": 2000', '"replicates": 2001', 1), encoding="utf-8"
    )
    with pytest.raises(RuntimeError):
        protocol.verify_original_manifest(tampered)


def test_a_changed_protocol_digest_is_refused(tmp_path: Path) -> None:
    record = json.loads(MANIFEST.read_text(encoding="utf-8"))
    record["sha256"] = "0" * 64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RuntimeError):
        protocol.verify_original_manifest(path)


def test_the_amendment_preserves_the_frozen_family_and_changes_only_the_replicates() -> None:
    amendment = protocol.build_amendment()
    plan = json.loads(MANIFEST.read_text(encoding="utf-8"))["protocol"]["holdout_plan"][
        "confirmatory_family"
    ]
    kept = amendment["preserved_unchanged"]
    assert amendment["amends"]["original_value"] == plan["bootstrap"]["replicates"] == 2000
    assert amendment["amends"]["amended_value"] == protocol.CONFIRMATORY_REPLICATES == 20_000
    assert kept["seed"] == plan["bootstrap"]["seed"] == protocol.CONFIRMATORY_SEED
    assert kept["comparators"] == plan["comparators"]
    assert kept["ratios"] == plan["ratios"]
    assert kept["family_size"] == plan["family_size"] == 6
    assert kept["individual_two_sided_level"] == pytest.approx(1 - 0.05 / 6)
    assert amendment["constraints"]["original_manifest_modified"] is False
    assert amendment["constraints"]["family_or_comparisons_selected_from_results"] is False


def test_the_stored_pre_evaluation_records_match_the_code_and_cannot_be_rewritten(
    tmp_path: Path,
) -> None:
    for name, builder in (
        (protocol.AMENDMENT_FILE, protocol.build_amendment),
        (protocol.CONFIGURATION_FILE, protocol.build_configuration),
    ):
        stored = json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))
        assert stored["sha256"] == protocol.digest(builder())
        assert stored["holdout_outcomes_accessed_before_recording"] is False
        assert stored["holdout_predictions_computed_before_recording"] is False
    # an existing record whose digest no longer matches is refused rather than overwritten
    path = tmp_path / "amendment.json"
    first = protocol.freeze_amendment(path)
    assert protocol.freeze_amendment(path)["sha256"] == first["sha256"]
    altered = json.loads(path.read_text(encoding="utf-8"))
    altered["sha256"] = "f" * 64
    path.write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(RuntimeError):
        protocol.freeze_amendment(path)


def test_a_missing_pre_evaluation_record_stops_the_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scoring, "project_root", lambda: tmp_path)
    with pytest.raises(scoring.VerificationError):
        scoring._load_record(protocol.AMENDMENT_FILE, protocol.build_amendment, "amendment")


def _checkpoint_record(*, ancestor: bool) -> dict[str, object]:
    return {
        "approved_checkpoint": scoring.APPROVED_CHECKPOINT,
        "head": "x",
        "checkpoint_is_ancestor_of_head": ancestor,
    }


def test_a_dirty_working_tree_stops_the_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    # The ancestry check runs before the working-tree check, and a shallow checkout (the default
    # of a hosted CI job) does not contain the checkpoint. The ancestry boundary is stubbed so
    # that this test exercises the dirty-tree rejection and not the depth of the clone.
    monkeypatch.setattr(scoring, "git_checkpoint", lambda *_: _checkpoint_record(ancestor=True))
    dirty = {"head": "x", "branch": "b", "working_tree_clean": False, "status_porcelain": [" M f"]}
    monkeypatch.setattr(scoring, "git_state", lambda: dirty)
    with pytest.raises(scoring.VerificationError, match="not clean"):
        scoring.verify_preconditions(require_clean_tree=True)


def test_an_invalid_historical_checkpoint_independently_stops_the_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clean tree is not enough: the approved checkpoint must be an ancestor of HEAD."""

    def must_not_be_reached(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a later check ran after the checkpoint was refused")

    clean = {"head": "x", "branch": "b", "working_tree_clean": True, "status_porcelain": []}
    monkeypatch.setattr(scoring, "git_checkpoint", lambda *_: _checkpoint_record(ancestor=False))
    monkeypatch.setattr(scoring, "git_state", lambda: clean)
    monkeypatch.setattr(scoring, "verify_inputs", must_not_be_reached)
    monkeypatch.setattr(scoring, "verify_original_manifest", must_not_be_reached)
    with pytest.raises(scoring.VerificationError, match="not an ancestor of HEAD"):
        scoring.verify_preconditions(require_clean_tree=True)


def test_git_checkpoint_distinguishes_an_ancestor_from_other_and_unknown_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ancestry check itself, on a constructed throwaway repository (no project history)."""
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@users.noreply.github.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@users.noreply.github.com",
    }

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    git("init", "-q", "-b", "main")
    git("commit", "-q", "--allow-empty", "-m", "first")
    first = git("rev-parse", "HEAD")
    git("commit", "-q", "--allow-empty", "-m", "second")
    git("checkout", "-q", "-b", "side", first)
    git("commit", "-q", "--allow-empty", "-m", "side")
    side = git("rev-parse", "HEAD")
    git("checkout", "-q", "main")
    monkeypatch.setattr(calibration_study, "project_root", lambda: tmp_path)

    assert calibration_study.git_checkpoint(first)["checkpoint_is_ancestor_of_head"] is True
    assert calibration_study.git_checkpoint(side)["checkpoint_is_ancestor_of_head"] is False
    unknown = calibration_study.git_checkpoint("0" * 40)
    assert unknown["checkpoint_is_ancestor_of_head"] is False


# ------------------------------------------------------------------ Bonferroni and the bootstrap


def test_bonferroni_level_and_quantiles() -> None:
    assert protocol.FAMILY_SIZE == 6
    assert pytest.approx(1 - 0.05 / 6, abs=1e-15) == protocol.ADJUSTED_LEVEL
    p, y = constructed()
    with bounded_threads():
        family = analysis.confirmatory_family(y, p, 0.22, n_boot=1000)
    assert family["individual_level"] == pytest.approx(1 - 0.05 / 6, abs=1e-15)
    low, high = family["quantile_levels"]
    assert low == pytest.approx(0.05 / 12, abs=1e-12) and high == pytest.approx(
        1 - 0.05 / 12, abs=1e-12
    )
    assert family["family_size"] == 6 and len(family["comparisons"]) == 6


def naive_replicate_means(values: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Independent implementation: one account resample per replicate, from one stream."""
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    return np.array([values[rng.integers(0, n, size=n)].mean(axis=0) for _ in range(n_boot)])


def test_batched_bootstrap_matches_a_naive_loop_and_is_batch_size_invariant() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(300, 3))
    with bounded_threads():
        batched = analysis.batched_replicate_means(values, 700, 11, batch_size=250)
        other = analysis.batched_replicate_means(values, 700, 11, batch_size=1000)
    naive = naive_replicate_means(values, 700, 11)
    np.testing.assert_allclose(batched, naive, atol=1e-12)
    np.testing.assert_allclose(batched, other, atol=1e-14)


def test_the_first_replicates_of_a_longer_run_are_the_original_specification() -> None:
    values = np.random.default_rng(1).normal(size=(400, 2))
    with bounded_threads():
        long_run = analysis.batched_replicate_means(values, 3000, 5, batch_size=1000)
        short_run = analysis.batched_replicate_means(values, 2000, 5, batch_size=700)
    np.testing.assert_allclose(long_run[:2000], short_run, atol=1e-14)


def test_adjusted_interval_is_the_percentile_interval_at_the_bonferroni_quantiles() -> None:
    p, y = constructed(1500, seed=8)
    pi_dev = 0.22
    with bounded_threads():
        family = analysis.confirmatory_family(y, p, pi_dev, n_boot=1000, batch_size=400)
    level = 1 - 0.05 / 6
    for row in family["comparisons"]:
        ratio = row["ratio"]
        t = accept_threshold(ratio, 1.0)
        econ = np.where(p <= t, np.where(y == 1, ratio, 0.0), np.where(y == 0, 1.0, 0.0))
        if row["comparator"] == "conventional_0.5_cutoff":
            other = np.where(p <= 0.5, np.where(y == 1, ratio, 0.0), np.where(y == 0, 1.0, 0.0))
        else:
            accept = ratio * pi_dev <= (1 - pi_dev) * 1.0  # expected cost of accepting everyone
            other = (y * ratio) if accept else (1 - y) * 1.0
        diff = econ - other
        reps = naive_replicate_means(diff[:, None], 1000, protocol.CONFIRMATORY_SEED)[:, 0]
        low, high = np.quantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2])
        assert row["difference"] == pytest.approx(diff.mean(), abs=1e-12)
        assert row["adjusted_interval"]["low"] == pytest.approx(low, abs=1e-12)
        assert row["adjusted_interval"]["high"] == pytest.approx(high, abs=1e-12)


@pytest.mark.parametrize(
    ("low", "high", "verdict"),
    [
        (-0.3, -0.01, "supported"),
        (0.01, 0.3, "contradicted"),
        (-0.1, 0.2, "inconclusive"),
        (-0.2, 0.0, "inconclusive"),
        (0.0, 0.2, "inconclusive"),
    ],
)
def test_verdict_classification(low: float, high: float, verdict: str) -> None:
    assert analysis._verdict({"low": low, "high": high}) == verdict


def test_confirmatory_family_is_reproducible_and_the_same_for_any_batch_size() -> None:
    p, y = constructed(1200, seed=12)
    with bounded_threads():
        a = analysis.confirmatory_family(y, p, 0.22, n_boot=2500, batch_size=1000)
        b = analysis.confirmatory_family(y, p, 0.22, n_boot=2500, batch_size=640)
    assert _differences(a, {**b, "batch_size": a["batch_size"]}) == []


# ------------------------------------------------------------------ metric correctness


def test_predictive_and_classification_metrics_match_scikit_learn() -> None:
    p, y = constructed(1500, seed=21)
    predictions = {
        key: np.clip(p + shift, 1e-3, 1 - 1e-3)
        for key, shift in zip(
            (analysis.PRIMARY, analysis.BENCHMARK, analysis.BENCHMARK_RAW),
            (0.0, 0.02, -0.02),
            strict=True,
        )
    }
    for key in (c.identifier for c in analysis.RF_CANDIDATES):
        predictions.setdefault(key, p)
    with bounded_threads():
        block = analysis.predictive_block(y, predictions, n_boot=50, keys=[])
    model = block["models"]["random_forest"]
    q = predictions[analysis.PRIMARY]
    iv = model["intervals"]
    assert iv["logarithmic_loss"]["estimate"] == pytest.approx(log_loss(y, q), abs=1e-12)
    assert iv["brier_score"]["estimate"] == pytest.approx(brier_score_loss(y, q), abs=1e-12)
    assert iv["roc_auc"]["estimate"] == pytest.approx(roc_auc_score(y, q), abs=1e-12)
    assert iv["average_precision"]["estimate"] == pytest.approx(
        average_precision_score(y, q), abs=1e-12
    )
    predicted = q >= 0.5
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    c = model["classification_at_0.5"]
    assert c["confusion_matrix"] == {
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "predicted_defaults": tp + fp,
    }
    assert c["accuracy"]["estimate"] == pytest.approx((tp + tn) / y.size)
    assert c["sensitivity"]["estimate"] == pytest.approx(tp / (tp + fn))
    assert c["specificity"]["estimate"] == pytest.approx(tn / (tn + fp))
    assert c["precision"]["estimate"] == pytest.approx(tp / (tp + fp))
    assert c["f1"]["estimate"] == pytest.approx(2 * tp / (2 * tp + fp + fn))


# ------------------------------------------------------------------ economics: hand and brute force


def test_realized_costs_and_the_six_differences_on_a_hand_computed_example() -> None:
    # Constructed. Ratio 5:1 gives t = 1/6; account 1 (p=0.1) is accepted, the others rejected.
    p = np.array([0.1, 0.1, 0.5, 0.9])
    y = np.array([1, 0, 0, 1])
    vectors = analysis._policy_vectors(y, p, development_prevalence=0.2, ratio=5.0)
    # economic: accepts accounts 1 and 2 -> costs 5 (defaulter accepted), 0, 1 (good rejected), 0
    assert vectors["economic"][1].tolist() == [5.0, 0.0, 1.0, 0.0]
    # conventional 0.5 cutoff accepts accounts 1, 2 and 3 -> 5, 0, 0, 0
    assert vectors["conventional_0.5_cutoff"][1].tolist() == [5.0, 0.0, 0.0, 0.0]
    # constant at prevalence 0.2: 0.2*5 = 1.0 > 0.8*1 so reject all -> costs of good accounts
    assert vectors["development_constant_policy"][1].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert vectors["economic"][1].mean() - vectors["conventional_0.5_cutoff"][
        1
    ].mean() == pytest.approx(0.25)


def test_h4_direction_reverses_when_loss_is_below_the_cost_of_rejection() -> None:
    p = np.array([0.1, 0.45, 0.55, 0.62, 0.9])
    for ratio, expected in ((5.0, (1, 0)), (0.5, (0, 2))):
        economic = p <= accept_threshold(ratio, 1.0)
        conventional = p <= 0.5
        d = policy_disagreement(conventional, economic)
        assert (d["first_accept_second_reject"], d["first_reject_second_accept"]) == expected


def brute_force_value(delta: np.ndarray, capacity: int) -> float:
    """Minimum total incremental cost over accept sets of size at most ``capacity``."""
    chosen = np.sort(delta)[:capacity]
    return float(chosen[chosen < 0].sum())


@pytest.mark.parametrize("seed", range(40))
def test_shadow_price_is_zero_when_slack_and_expansion_value_is_the_next_marginal_saving(
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(8, 60))
    p = np.round(rng.beta(1.0, 2.5, size=n), 3 if seed % 3 == 0 else 6)
    loss = float(rng.choice([1.5, 2.0, 5.0, 10.0]))
    fraction = float(rng.choice([0.05, 0.2, 0.4, 0.7, 1.0]))
    result = capacity_policy(p, fraction, loss, 1.0)
    delta = p * (loss + 1.0) - 1.0
    limit = capacity_count(n, fraction)
    saving_next = brute_force_value(delta, limit) - brute_force_value(delta, limit + 1)
    saving_last = (
        brute_force_value(delta, limit - 1) - brute_force_value(delta, limit) if limit else 0.0
    )
    assert result["expansion_value"] == pytest.approx(saving_next, abs=1e-12)
    if result["binding"]:
        assert result["shadow_price"] == pytest.approx(saving_last, abs=1e-12)
    else:
        assert result["shadow_price"] == 0.0
    assert result["shadow_price"] >= 0.0
    # the dual of the continuous relaxation lies between the discrete next and last savings
    if limit >= 1 and n > limit:
        lp = linprog(delta, A_ub=np.ones((1, n)), b_ub=[limit], bounds=[(0, 1)] * n, method="highs")
        price = -float(lp.ineqlin.marginals[0])
        assert lp.fun == pytest.approx(brute_force_value(delta, limit), abs=1e-9)
        assert saving_next - 1e-9 <= price <= saving_last + 1e-9 or price == pytest.approx(
            0.0, abs=1e-9
        )


# ------------------------------------------------------------------ isolation and prediction integrity


def test_analysis_reporting_and_figure_code_never_touch_the_holdout_loaders() -> None:
    forbidden = {
        "load_holdout_features",
        "SealedOutcome",
        "acquire_raw_files",
        "read_credit_card_table",
        "PARTITION_ARTIFACT",
        "score_holdout",
        "reconstruct_frozen",
    }
    base = ROOT / "src" / "credit_risk" / "holdout"
    for module in (
        "analysis.py",
        "figures.py",
        "report.py",
        "synthesis.py",
        "output.py",
        "protocol.py",
    ):
        tree = ast.parse((base / module).read_text(encoding="utf-8"))
        used = (
            {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            | {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        )
        assert not used & forbidden, f"{module} references {used & forbidden}"


def test_scoring_refuses_a_frame_that_contains_the_outcome() -> None:
    frame = pd.DataFrame({"x": [1, 2], TARGET_COLUMN: [0, 1]})
    with pytest.raises(LeakageError):
        scoring.score_holdout(SimpleNamespace(design=None, models={}, calibrators={}), frame)


def test_the_outcome_is_released_only_against_the_frozen_prediction_digest(tmp_path: Path) -> None:
    ids = np.arange(5)
    y = np.array([0, 1, 0, 0, 1])
    path = tmp_path / "p.npz"
    sealed = scoring.SealedOutcome(ids, y)
    with pytest.raises(LeakageError):
        sealed.reveal(path)  # nothing frozen yet
    raw = {"a": np.linspace(0.1, 0.9, 5)}
    sha = scoring.write_frozen_predictions(path, ids, raw, {"c": raw["a"]})
    sealed.freeze(sha)
    with pytest.raises(LeakageError):
        sealed.freeze(sha)  # cannot be re-frozen
    assert sealed.reveal(path)[1].tolist() == y.tolist()
    scoring.write_frozen_predictions(path, ids, raw, {"c": raw["a"] + 1e-9})
    with pytest.raises(LeakageError):
        sealed.reveal(path)  # predictions changed after the freeze


def test_content_digest_is_independent_of_archive_timestamps_and_detects_changes(
    tmp_path: Path,
) -> None:
    ids = np.arange(4)
    raw = {"a": np.array([0.1, 0.2, 0.3, 0.4])}
    one, two = tmp_path / "one.npz", tmp_path / "two.npz"
    scoring.write_frozen_predictions(one, ids, raw, {"c": raw["a"]})
    scoring.write_frozen_predictions(two, ids, raw, {"c": raw["a"]})

    def digest_of(path: Path) -> str:
        stored = np.load(path)
        return content_digest({k: stored[k] for k in stored.files})

    assert digest_of(one) == digest_of(two)
    scoring.write_frozen_predictions(two, ids, raw, {"c": raw["a"] + 1e-12})
    assert digest_of(one) != digest_of(two)


def test_receipt_digest_excludes_its_own_field_and_detects_edits() -> None:
    body = {"stage": "evaluation_complete", "value": 1}
    receipt = {**body, "sha256": _receipt_digest(body)}
    assert receipt["sha256"] == _receipt_digest(receipt)
    assert _receipt_digest({**receipt, "value": 2}) != receipt["sha256"]


def test_evaluate_once_guard_refuses_when_an_artifact_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from credit_risk.holdout import runner

    existing = tmp_path / "receipt.json"
    existing.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        runner,
        "_paths",
        lambda: (tmp_path / "p.npz", tmp_path / "a.npz", existing, tmp_path / "r.json"),
    )
    with pytest.raises(scoring.VerificationError, match="evaluated once"):
        runner.run_evaluation()


# ------------------------------------------------------------------ rehearsal equivalence with Phase 6


@needs_validation_artifacts
def test_the_holdout_economics_code_reproduces_phase_6_on_the_validation_sample() -> None:
    from credit_risk.economics import study

    stored = json.loads((ROOT / "reports" / "economic_decisions.json").read_text(encoding="utf-8"))
    with bounded_threads():
        inputs = study.load_validation_inputs()
        rebuilt = analysis.descriptive_economics(inputs, None)
    from credit_risk.economics.runner import _jsonable

    rebuilt = _jsonable(rebuilt)
    for key in ("scenarios", "h4", "value_of_information", "tail_calibration", "capacity"):
        assert _differences(rebuilt[key], stored[key]) == [], key


def test_economic_constants_were_not_changed_by_phase_7() -> None:
    assert econ_protocol.HOLDOUT_N_BOOTSTRAP == 2000
    assert protocol.CONFIRMATORY_SEED == DEFAULT_SEED + 800
    assert tuple(econ_protocol.HOLDOUT_FAMILY_RATIOS) == (2.0, 5.0, 10.0)


# ------------------------------------------------------------------ the executed evaluation


def _load() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    from credit_risk.holdout.output import load_arrays

    result = json.loads(RESULT.read_text(encoding="utf-8"))
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    return result, receipt, load_arrays(ARRAYS)


@needs_evaluation
def test_receipt_digests_and_frozen_artifacts_are_intact() -> None:
    result, receipt, _arrays = _load()
    assert receipt["sha256"] == _receipt_digest(receipt)
    assert receipt["stage"] == "evaluation_complete"
    assert receipt["holdout"]["outcome_read_before_freeze"] is False
    assert receipt["git"]["working_tree_clean"] is True
    assert receipt["result_sha256"] == scoring.sha256_file(RESULT)
    assert receipt["holdout"]["predictions_sha256"] == scoring.sha256_file(PREDICTIONS)
    assert (
        receipt["original_manifest"]["manifest_file_sha256"]
        == protocol.ORIGINAL_MANIFEST_FILE_SHA256
    )
    assert scoring.sha256_file(MANIFEST) == protocol.ORIGINAL_MANIFEST_FILE_SHA256
    assert result["confirmatory_family"]["replicates"] == protocol.CONFIRMATORY_REPLICATES
    assert (
        result["protocol"]["bootstrap_amendment_sha256"] == receipt["bootstrap_amendment"]["sha256"]
    )
    rec = receipt["reconstruction"]
    assert max(rec["validation_prediction_max_absolute_difference"].values()) <= 1e-9
    assert max(rec["isotonic_knot_max_absolute_difference"].values()) <= 1e-9


@needs_evaluation
def test_holdout_size_membership_and_isolation_from_other_partitions() -> None:
    result, receipt, arrays = _load()
    payload = json.loads((artifacts_dir() / "uci350_partition_indices.json").read_text())
    assert arrays["y"].size == len(payload["holdout"]) == 6000 == result["sample"]["n"]
    assert len(set(payload["holdout"]) & set(payload["development"])) == 0
    assert len(set(payload["holdout"]) & set(payload["calibration"])) == 0
    assert len(np.unique(arrays["id"])) == arrays["id"].size
    assert receipt["holdout"]["membership"]["partitions_disjoint"] is True
    assert result["sample"]["n_default"] == int(arrays["y"].sum())


@needs_evaluation
def test_key_metrics_are_recomputed_independently_from_the_frozen_artifacts() -> None:
    result, _receipt, arrays = _load()
    y = arrays["y"]
    for name, key in analysis.MODELS.items():
        p = arrays["p"][key]
        iv = result["predictive_performance"]["models"][name]["intervals"]
        assert iv["logarithmic_loss"]["estimate"] == pytest.approx(log_loss(y, p), abs=1e-10)
        assert iv["brier_score"]["estimate"] == pytest.approx(brier_score_loss(y, p), abs=1e-10)
        assert iv["roc_auc"]["estimate"] == pytest.approx(roc_auc_score(y, p), abs=1e-10)
        assert iv["average_precision"]["estimate"] == pytest.approx(
            average_precision_score(y, p), abs=1e-10
        )
        cal = result["calibration"]["models"][name]
        assert cal["mean_predicted"] == pytest.approx(p.mean(), abs=1e-12)
        assert cal["intervals"]["observed_to_expected"]["estimate"] == pytest.approx(
            y.sum() / p.sum(), abs=1e-10
        )


@needs_evaluation
def test_the_six_confirmatory_comparisons_are_recomputed_independently() -> None:
    result, _receipt, arrays = _load()
    y = arrays["y"]
    p = arrays["p"][analysis.PRIMARY]
    pi_dev = result["confirmatory_family"]["development_prevalence"]
    columns, expected = [], {}
    for ratio in (2.0, 5.0, 10.0):
        t = 1.0 / (ratio + 1.0)

        def cost(accept: np.ndarray, ratio: float = ratio) -> np.ndarray:
            return np.where(accept, np.where(y == 1, ratio, 0.0), np.where(y == 0, 1.0, 0.0))

        econ = cost(p <= t)
        for comparator in ("conventional_0.5_cutoff", "development_constant_policy"):
            if comparator == "conventional_0.5_cutoff":
                other = cost(p <= 0.5)
            else:
                other = cost(np.full(y.size, ratio * pi_dev <= (1 - pi_dev)))
            columns.append(econ - other)
            expected[f"{comparator}@{ratio:g}:1"] = len(columns) - 1
    matrix = np.column_stack(columns)
    reps = naive_replicate_means(
        matrix, protocol.CONFIRMATORY_REPLICATES, protocol.CONFIRMATORY_SEED
    )
    level = 1 - 0.05 / 6
    low, high = np.quantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    for row in result["confirmatory_family"]["comparisons"]:
        j = expected[row["id"]]
        assert row["difference"] == pytest.approx(matrix[:, j].mean(), abs=1e-12)
        assert row["adjusted_interval"]["low"] == pytest.approx(low[j], abs=1e-10)
        assert row["adjusted_interval"]["high"] == pytest.approx(high[j], abs=1e-10)
        verdict = "supported" if high[j] < 0 else "contradicted" if low[j] > 0 else "inconclusive"
        assert row["verdict"] == verdict


@needs_evaluation
def test_reports_agree_with_the_stored_result() -> None:
    from credit_risk.holdout.report import build_report
    from credit_risk.holdout.synthesis import build_model_card, build_research_summary

    result, receipt, _arrays = _load()
    report = build_report(result, receipt)
    assert (ROOT / "reports" / "final_evaluation.md").read_text(encoding="utf-8") == report
    assert receipt["sha256"] in report
    for row in result["confirmatory_family"]["comparisons"]:
        assert f"{row['difference']:+.4f}" in report
        assert row["verdict"] in report
    summary = build_research_summary(result, receipt)
    assert (ROOT / "reports" / "research_summary.md").read_text(encoding="utf-8") == summary
    headings = [line for line in summary.splitlines() if line.startswith("## ")]
    assert [h.split(".")[0] for h in headings] == [f"## {i}" for i in range(1, 20)]
    card = build_model_card(result, receipt)
    assert (ROOT / "reports" / "model_card.md").read_text(encoding="utf-8") == card
    assert receipt["sha256"] in card


@needs_evaluation
def test_tracked_outputs_contain_aggregates_only() -> None:
    result, _receipt, arrays = _load()
    text = RESULT.read_text(encoding="utf-8")

    def longest(value: object) -> int:
        if isinstance(value, list):
            return max([len(value), *[longest(v) for v in value]])
        if isinstance(value, dict):
            return max([0, *[longest(v) for v in value.values()]])
        return 0

    assert longest(result) < 1000
    assert "id" not in result.get("inputs", {})
    sample_ids = [str(int(i)) for i in arrays["id"][:20]]
    assert not any(f'"{i}"' in text for i in sample_ids)
    figures = [
        ROOT / "reports" / "figures" / f"holdout_{n}.png"
        for n in (
            "roc_curves",
            "precision_recall",
            "reliability",
            "cost_comparison",
            "confirmatory_intervals",
            "fairness",
        )
    ]
    assert all(f.exists() and f.stat().st_size > 10_000 for f in figures)


@needs_evaluation
def test_the_stored_result_is_reproducible_from_the_frozen_artifacts() -> None:
    from credit_risk.calibration.study import load_authorized_frames

    result, receipt, arrays = _load()
    development, validation, _split = load_authorized_frames()
    context = analysis.reference_context(development, validation)
    recomputed = analysis.analyze(
        arrays, context, n_confirmatory=result["confirmatory_family"]["replicates"]
    )
    from credit_risk.economics.runner import _jsonable

    recomputed = _jsonable(recomputed)
    recomputed.pop("stage_seconds", None)
    stored = {
        k: v
        for k, v in result.items()
        if k not in ("execution", "phase", "status", "protocol", "inputs")
    }
    assert _differences(recomputed, stored) == []
    assert receipt["holdout"]["arrays_content_sha256"] == content_digest(
        {k: np.load(ARRAYS)[k] for k in np.load(ARRAYS).files}
    )
