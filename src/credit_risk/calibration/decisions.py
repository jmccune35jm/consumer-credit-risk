"""Hypothetical decision costs for the H3 comparison.

The rule is the constant-cost Bayes rule of ``credit_risk.economics``. Let
``L > 0`` be the hypothetical cost of accepting an account that defaults and
``C > 0`` the hypothetical cost of rejecting an account that does not. Then

    accept when p <= C / (L + C).

``L`` and ``C`` are scenario inputs on an arbitrary common scale. They are
not estimates of loss given default or exposure at default, and nothing in
this module chooses between scenarios. The scenarios are fixed before any
validation outcome is read. Only the ratio ``L : C`` matters for which
accounts are accepted. The scale sets the units of the cost, which are
hypothetical cost units with ``C = 1``.

Realized cost on a set of accounts is ``L`` times the accepted defaults
plus ``C`` times the rejected non-defaults. The expected cost under the
predicted probabilities that made the decision is the mean of ``p * L`` over
accepted accounts and ``(1 - p) * C`` over rejected ones. For calibrated
probabilities the two should agree. A gap between them is a measure of how
far the probabilities that drive the decision are from the observed
frequencies, at the decision boundary.

A strictly increasing calibration map changes decisions only by moving the
cutoff on the raw score, because the ranking is unchanged. The accepted set
under a calibrated probability and threshold ``t`` is the accepted set of the
raw score under the cutoff ``g^-1(t)``. A calibrator therefore improves the
realized cost only to the extent that the raw probabilities put the cost
cutoff in the wrong place.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "COST_SCENARIOS",
    "accept_threshold",
    "decision_costs",
    "scenario_label",
    "scenario_summary",
]

# (L, C) with C = 1 hypothetical cost unit. Fixed before validation outcomes were read.
COST_SCENARIOS: tuple[tuple[float, float], ...] = ((1.0, 1.0), (2.0, 1.0), (5.0, 1.0), (10.0, 1.0))


def accept_threshold(loss_if_default: float, cost_if_rejected: float) -> float:
    """``C / (L + C)``. ``L`` must be positive and ``C`` non-negative."""
    if not (np.isfinite(loss_if_default) and np.isfinite(cost_if_rejected)):
        raise ValueError("costs must be finite")
    if loss_if_default <= 0.0 or cost_if_rejected < 0.0:
        raise ValueError("L must be positive and C must not be negative")
    return float(cost_if_rejected / (loss_if_default + cost_if_rejected))


def scenario_label(loss_if_default: float, cost_if_rejected: float) -> str:
    ratio = loss_if_default / cost_if_rejected
    return f"{ratio:g}:1"


def decision_costs(
    y: Sequence[int] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    loss_if_default: float,
    cost_if_rejected: float,
) -> dict[str, np.ndarray]:
    """Per-account decisions and costs.

    ``accept`` is a boolean vector. ``realized`` is ``L`` for an accepted
    default, ``C`` for a rejected non-default, and zero otherwise.
    ``expected`` is the cost the account's own probability assigns to the
    decision taken.
    """
    outcome = np.asarray(y, dtype=float)
    probability = np.asarray(p, dtype=float)
    if outcome.shape != probability.shape or outcome.ndim != 1:
        raise ValueError("outcome and probability must be equal-length one-dimensional sequences")
    threshold = accept_threshold(loss_if_default, cost_if_rejected)
    accept = probability <= threshold
    realized = np.where(
        accept, outcome * loss_if_default, (1.0 - outcome) * cost_if_rejected
    ).astype(float)
    expected = np.where(
        accept, probability * loss_if_default, (1.0 - probability) * cost_if_rejected
    ).astype(float)
    return {"accept": accept, "realized": realized, "expected": expected}


def scenario_summary(
    y: Sequence[int] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    loss_if_default: float,
    cost_if_rejected: float,
) -> dict[str, object]:
    """Counts and costs for one scenario."""
    outcome = np.asarray(y, dtype=int)
    parts = decision_costs(outcome, p, loss_if_default, cost_if_rejected)
    accept = parts["accept"]
    n_accept = int(accept.sum())
    false_accept = int(np.count_nonzero(accept & (outcome == 1)))
    false_reject = int(np.count_nonzero(~accept & (outcome == 0)))
    return {
        "label": scenario_label(loss_if_default, cost_if_rejected),
        "loss_if_default": float(loss_if_default),
        "cost_if_rejected": float(cost_if_rejected),
        "threshold": accept_threshold(loss_if_default, cost_if_rejected),
        "n_accepted": n_accept,
        "acceptance_rate": n_accept / outcome.size,
        "default_rate_among_accepted": (false_accept / n_accept) if n_accept else None,
        "mean_predicted_among_accepted": (
            float(np.asarray(p, dtype=float)[accept].mean()) if n_accept else None
        ),
        "expected_false_accept": float(np.asarray(p, dtype=float)[accept].sum()),
        "expected_false_accept_sd": float(
            np.sqrt(
                (
                    np.asarray(p, dtype=float)[accept] * (1.0 - np.asarray(p, dtype=float)[accept])
                ).sum()
            )
        ),
        "false_accept": false_accept,
        "false_reject": false_reject,
        "realized_cost_per_account": float(parts["realized"].mean()),
        "expected_cost_per_account": float(parts["expected"].mean()),
        "expected_minus_realized": float(parts["expected"].mean() - parts["realized"].mean()),
    }
