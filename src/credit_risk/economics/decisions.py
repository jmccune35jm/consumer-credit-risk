"""Bayes decisions under a constant hypothetical cost matrix.

Setting
    An account has features ``x`` and a binary outcome ``Y`` (1 = default next
    month). A decision-maker takes one of two account-level actions, *accept*
    or *reject*. The cost matrix, in hypothetical cost units, is

    ==========  =========  =========
    action      Y = 0      Y = 1
    ==========  =========  =========
    accept      0          L
    reject      C          0
    ==========  =========  =========

    ``L > 0`` is the cost of accepting an account that defaults and ``C >= 0``
    the cost of rejecting an account that does not. Both are scenario inputs.
    They are not estimates of loss given default, exposure at default,
    interest income, or profit, and the file contains none of those. Only the
    ratio ``L : C`` changes which accounts are accepted. ``C`` is normalized to
    one cost unit throughout the study.

    The data are existing cardholders. *Accept* and *reject* are hypothetical
    account-level policy labels. They are not observed underwriting decisions,
    and nothing here estimates the causal effect of an action on a later
    default.

Conditional expected costs, with ``p(x) = P(Y = 1 | X = x)``

    E[cost | accept, x] = (1 - p) * 0 + p * L       = p * L
    E[cost | reject, x] = (1 - p) * C + p * 0       = (1 - p) * C

Bayes rule
    The risk-neutral decision-maker who minimizes conditional expected cost
    accepts when ``p L <= (1 - p) C``, that is

        p(x) <= t = C / (L + C).

    Ties at the threshold are accepted. The rule minimizes the expected cost
    pointwise, hence also on average, when ``p`` is the true conditional
    probability. With estimated probabilities the rule is optimal only to the
    extent that those probabilities are correct near ``t``. Reading the rule
    as optimal needs four assumptions: risk neutrality, correctly specified
    conditional probabilities, constant costs within a scenario, and no
    portfolio dependence or capital constraint. ``L = C`` gives ``t = 1/2``,
    which is the only cost ratio at which the conventional cutoff is the Bayes
    rule.

Value of predictive information
    Without features the decision-maker knows only the prevalence ``pi`` and
    chooses a constant action. Its expected cost is

        R0 = min(pi L, (1 - pi) C).

    With ``p(X)`` the expected cost of the individualized Bayes rule is

        R1 = E[min(p(X) L, (1 - p(X)) C)].

    The value of the information is ``V = R0 - R1``. Since ``min`` of two
    affine functions is concave, Jensen's inequality gives
    ``E[min(p L, (1-p) C)] <= min(E[p] L, (1 - E[p]) C)``. If ``E[p(X)] = pi``,
    as the law of total probability gives for the true conditional
    probability, then ``R1 <= R0`` and ``V >= 0``. Nonnegativity therefore
    needs a coherent probability distribution (the mean of the probabilities
    is the prevalence that defines ``R0``), the same cost matrix in both
    problems, and risk neutrality. A model-implied ``V`` that uses the mean of
    its own probabilities as ``pi`` is nonnegative by construction. A realized
    difference against a constant policy that was chosen elsewhere is not
    guaranteed to be nonnegative and is not forced to be. With perfect
    information the cost is zero for every account, so ``V <= R0`` and the
    ratio ``V / R0`` is the share of the perfect-information value that a
    probability model captures.

Capacity constraints
    Let ``delta_i = p_i (L + C) - C`` be the incremental expected cost of
    accepting account ``i`` relative to rejecting it. The expected cost of an
    accept set ``A`` is ``sum_i (1 - p_i) C + sum_{i in A} delta_i``. If the
    number of accepted accounts is limited to ``K`` (a maximum), minimizing
    over ``A`` with ``|A| <= K`` takes the accounts with the smallest
    ``delta_i`` while ``delta_i <= 0``. Because ``L + C > 0``, ``delta_i`` is
    strictly increasing in ``p_i``, so accounts are taken in ascending order of
    probability and the accept set is the smallest ``min(K, m)`` probabilities,
    where ``m = #{p_i <= t}``. That ordering is optimal under these conditions:
    the objective is additive over accounts, costs are constant across accounts
    (otherwise the order is by ``delta_i``, not by ``p_i``), every account uses
    one unit of capacity (with unequal sizes the problem is a knapsack and the
    order is by ``delta_i`` per unit of capacity), and the probabilities are
    taken as given. A *maximum* capacity never forces an account with
    ``delta_i > 0`` into the accept set. A *mandatory quota* of exactly ``K``
    accepts the ``K`` smallest probabilities even where ``delta_i > 0``; it is
    a different constraint and is reported separately.

    The continuous relaxation (``0 <= a_i <= 1``) has the optimal value
    ``V(K) = sum of the min(K, m) smallest delta_i``, a piecewise-linear convex
    function of ``K`` whose slope changes at each integer. Its dual price of the
    capacity constraint is therefore an *interval* at an integer ``K``,
    ``[max(0, -delta_(K+1)), -delta_(K)]``, nonnegative, and exactly zero when the
    constraint is slack (``K > m``; at ``K = m`` the lower endpoint is zero). Any multiplier in the interval gives the
    threshold shift ``accept if p <= (C - mu) / (L + C)`` with the same accept
    set. ``shadow_price`` reports the *upper* endpoint ``-delta_(K)``, the cost
    saved by the marginal *accepted* account (what is lost if capacity shrinks
    by one). The discrete value of *expanding* capacity by one is a different
    number, ``expansion_value = max(0, -delta_(K+1))``, which depends on the next
    eligible account and is zero when no further account has ``delta <= 0``.

Ties and determinism
    Accounts are ordered by ``(p, position)`` with a stable sort, where
    ``position`` is the account's row position in the evaluated sample. The
    position carries no outcome information. When a capacity boundary splits a
    group of equal probabilities the realized cost depends on which members are
    chosen, so the split is reported and the cost that a uniformly random
    choice within the split group would give is reported beside it.

Undefined quantities are ``None``. A rate whose denominator is zero is never
reported as zero, and a relative reduction against a zero benchmark is not
reported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from credit_risk.calibration.decisions import accept_threshold

SCHEDULED_PHASE = "Economic decision optimization"
IMPLEMENTATION_STATUS = "validation_economic_analysis"

__all__ = [
    "IMPLEMENTATION_STATUS",
    "SCHEDULED_PHASE",
    "accept_set",
    "accept_threshold",
    "ascending_order",
    "capacity_count",
    "capacity_policy",
    "constant_policy",
    "constant_policy_risk",
    "cost_matrix",
    "expected_action_costs",
    "information_value",
    "log_odds_shift",
    "policy_cost_vectors",
    "policy_disagreement",
    "policy_summary",
    "rate",
    "ratio_grid",
    "relative_reduction",
    "threshold_sweep",
    "tie_neutral_cost",
]


def rate(numerator: float, denominator: float) -> float | None:
    """``numerator / denominator``, or ``None`` when the denominator is zero."""
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def relative_reduction(benchmark_cost: float, policy_cost: float) -> float | None:
    """``(benchmark - policy) / benchmark``, or ``None`` when the benchmark is zero."""
    if benchmark_cost == 0:
        return None
    return float(benchmark_cost - policy_cost) / float(benchmark_cost)


def cost_matrix(loss_if_default: float, cost_if_rejected: float) -> np.ndarray:
    """Rows are (accept, reject), columns are (Y = 0, Y = 1)."""
    accept_threshold(loss_if_default, cost_if_rejected)  # validates the inputs
    return np.array([[0.0, loss_if_default], [cost_if_rejected, 0.0]], dtype=float)


def expected_action_costs(
    p: Sequence[float] | np.ndarray, loss_if_default: float, cost_if_rejected: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(p L, (1 - p) C)``: conditional expected cost of accepting and of rejecting."""
    accept_threshold(loss_if_default, cost_if_rejected)
    probability = np.asarray(p, dtype=float)
    return probability * loss_if_default, (1.0 - probability) * cost_if_rejected


def accept_set(p: Sequence[float] | np.ndarray, threshold: float) -> np.ndarray:
    """Boolean accept mask: ``p <= threshold``. Ties at the threshold are accepted."""
    return np.asarray(p, dtype=float) <= float(threshold)


def policy_cost_vectors(
    y: Sequence[int] | np.ndarray,
    p_eval: Sequence[float] | np.ndarray,
    accept: Sequence[bool] | np.ndarray,
    loss_if_default: float,
    cost_if_rejected: float,
) -> dict[str, np.ndarray]:
    """Per-account realized and expected cost of an arbitrary accept mask.

    ``realized`` uses the outcome and the cost matrix. ``expected`` uses the
    probabilities in ``p_eval``, which need not be the probabilities that
    produced the mask.
    """
    outcome = np.asarray(y, dtype=float)
    probability = np.asarray(p_eval, dtype=float)
    mask = np.asarray(accept, dtype=bool)
    if not (outcome.shape == probability.shape == mask.shape) or outcome.ndim != 1:
        raise ValueError("outcome, probability and mask must be equal-length vectors")
    accept_threshold(loss_if_default, cost_if_rejected)
    realized = np.where(mask, outcome * loss_if_default, (1.0 - outcome) * cost_if_rejected)
    expected = np.where(mask, probability * loss_if_default, (1.0 - probability) * cost_if_rejected)
    return {"realized": realized.astype(float), "expected": expected.astype(float)}


def policy_summary(
    y: Sequence[int] | np.ndarray,
    p_eval: Sequence[float] | np.ndarray,
    accept: Sequence[bool] | np.ndarray,
    loss_if_default: float,
    cost_if_rejected: float,
) -> dict[str, object]:
    """Counts, rates and costs of a policy. Undefined rates are ``None``, never zero."""
    outcome = np.asarray(y, dtype=int)
    probability = np.asarray(p_eval, dtype=float)
    mask = np.asarray(accept, dtype=bool)
    parts = policy_cost_vectors(outcome, probability, mask, loss_if_default, cost_if_rejected)
    n = int(outcome.size)
    n_accept = int(mask.sum())
    n_reject = n - n_accept
    false_accept = int(np.count_nonzero(mask & (outcome == 1)))
    false_reject = int(np.count_nonzero(~mask & (outcome == 0)))
    rejected_defaults = int(np.count_nonzero(~mask & (outcome == 1)))
    realized = float(parts["realized"].mean()) if n else math.nan
    expected = float(parts["expected"].mean()) if n else math.nan
    undefined: dict[str, str] = {}
    if n_accept == 0:
        undefined["default_rate_among_accepted"] = "no accepted accounts"
        undefined["mean_predicted_among_accepted"] = "no accepted accounts"
    if n_reject == 0:
        undefined["default_rate_among_rejected"] = "no rejected accounts"
        undefined["mean_predicted_among_rejected"] = "no rejected accounts"
    return {
        "n": n,
        "n_accepted": n_accept,
        "n_rejected": n_reject,
        "acceptance_rate": rate(n_accept, n),
        "default_rate_among_accepted": rate(false_accept, n_accept),
        "default_rate_among_rejected": rate(rejected_defaults, n_reject),
        "false_accept": false_accept,
        "false_reject": false_reject,
        "mean_predicted_among_accepted": float(probability[mask].mean()) if n_accept else None,
        "mean_predicted_among_rejected": float(probability[~mask].mean()) if n_reject else None,
        "realized_cost_per_account": realized,
        "expected_cost_per_account": expected,
        "expected_minus_realized": expected - realized,
        "undefined": undefined,
    }


def constant_policy(prevalence: float, loss_if_default: float, cost_if_rejected: float) -> str:
    """The cheaper constant action at a given prevalence: ``accept_all`` or ``reject_all``.

    Accepting everyone has expected cost ``pi L`` and rejecting everyone has
    ``(1 - pi) C``. Equality is resolved toward accepting, as the Bayes rule
    does.
    """
    accept_threshold(loss_if_default, cost_if_rejected)
    if not 0.0 <= prevalence <= 1.0:
        raise ValueError("prevalence must lie in [0, 1]")
    if prevalence * loss_if_default <= (1.0 - prevalence) * cost_if_rejected:
        return "accept_all"
    return "reject_all"


def constant_policy_risk(
    prevalence: float, loss_if_default: float, cost_if_rejected: float
) -> float:
    """``R0 = min(pi L, (1 - pi) C)``."""
    accept_threshold(loss_if_default, cost_if_rejected)
    return float(min(prevalence * loss_if_default, (1.0 - prevalence) * cost_if_rejected))


def information_value(
    p: Sequence[float] | np.ndarray, loss_if_default: float, cost_if_rejected: float
) -> dict[str, float | None]:
    """Model-implied ``R0``, ``R1`` and ``V = R0 - R1`` from one probability vector.

    The implied prevalence is the mean of the probabilities, so the two
    problems use one coherent distribution and ``V >= 0`` by Jensen's
    inequality (up to floating-point error).
    """
    probability = np.asarray(p, dtype=float)
    pi = float(probability.mean())
    r0 = constant_policy_risk(pi, loss_if_default, cost_if_rejected)
    accept_cost, reject_cost = expected_action_costs(probability, loss_if_default, cost_if_rejected)
    r1 = float(np.minimum(accept_cost, reject_cost).mean())
    return {
        "implied_prevalence": pi,
        "r0": r0,
        "r1": r1,
        "value": r0 - r1,
        "share_of_perfect_information_value": rate(r0 - r1, r0),
    }


def policy_disagreement(
    first: Sequence[bool] | np.ndarray, second: Sequence[bool] | np.ndarray
) -> dict[str, float | int | None]:
    """Symmetric difference of two accept sets and the direction of the changes.

    Direction is from ``first`` to ``second``: ``first_accept_second_reject`` counts
    accounts that ``first`` accepts and ``second`` rejects.
    """
    a = np.asarray(first, dtype=bool)
    b = np.asarray(second, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("masks must be equal-length vectors")
    forward = int(np.count_nonzero(a & ~b))
    backward = int(np.count_nonzero(~a & b))
    return {
        "n": int(a.size),
        "n_changed": forward + backward,
        "share_changed": rate(forward + backward, a.size),
        "first_accept_second_reject": forward,
        "first_reject_second_accept": backward,
    }


def ratio_grid(low: float, high: float, n: int) -> np.ndarray:
    """Geometric grid of cost ratios ``L : C`` from ``low`` to ``high`` inclusive."""
    if not (0 < low < high) or n < 2:
        raise ValueError("need 0 < low < high and n >= 2")
    return np.geomspace(low, high, n)


def log_odds_shift(p: Sequence[float] | np.ndarray, delta: float) -> np.ndarray:
    """Shift log odds by ``delta``: ``odds' = odds * exp(delta)``.

    Accepting when the shifted odds are at most ``C / L`` is the same as
    accepting the original odds when they are at most ``(C / L) * exp(-delta)``,
    so a shift ``delta`` is exactly a cost ratio ``L : C`` scaled by
    ``exp(delta)``.
    """
    probability = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore"):
        odds = probability / (1.0 - probability)
    shifted = odds * math.exp(delta)
    return shifted / (1.0 + shifted)


def capacity_count(n: int, fraction: float) -> int:
    """Largest whole number of accounts not exceeding ``fraction * n``."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("capacity fraction must lie in [0, 1]")
    return math.floor(fraction * n + 1e-9)


def ascending_order(p: Sequence[float] | np.ndarray) -> np.ndarray:
    """Stable ascending order of ``p``. Equal probabilities keep their row order."""
    return np.argsort(np.asarray(p, dtype=float), kind="stable")


def capacity_policy(
    p: Sequence[float] | np.ndarray,
    fraction: float,
    loss_if_default: float,
    cost_if_rejected: float,
    *,
    mandatory: bool = False,
) -> dict[str, object]:
    """Accept the smallest probabilities up to a capacity.

    With ``mandatory=False`` the capacity is a maximum: the accept set is the
    smallest ``min(K, m)`` probabilities, where ``m`` counts probabilities at or
    below the Bayes threshold, and no account with positive incremental
    expected cost is added. With ``mandatory=True`` exactly ``K`` accounts are
    accepted, including accounts above the threshold.
    """
    probability = np.asarray(p, dtype=float)
    n = int(probability.size)
    threshold = accept_threshold(loss_if_default, cost_if_rejected)
    limit = capacity_count(n, fraction)
    economic = int(np.count_nonzero(probability <= threshold))
    chosen = limit if mandatory else min(limit, economic)
    order = ascending_order(probability)
    mask = np.zeros(n, dtype=bool)
    mask[order[:chosen]] = True
    marginal = float(probability[order[chosen - 1]]) if chosen > 0 else None
    tie_size = int(np.count_nonzero(probability == marginal)) if marginal is not None else 0
    tie_selected = (
        int(np.count_nonzero(mask & (probability == marginal))) if marginal is not None else 0
    )
    binding = bool(limit < economic) if not mandatory else bool(limit != economic)
    shadow: float | None = None
    expansion: float | None = None
    next_probability: float | None = None
    if not mandatory:
        # Upper endpoint of the dual interval of the capacity maximum: the negative incremental
        # expected cost of the marginal accepted account when the maximum binds, zero when it
        # is slack. The lower endpoint is the discrete value of one more unit of capacity, the
        # negative incremental cost of the next eligible account (zero if there is none).
        shadow = 0.0
        expansion = 0.0
        if binding and marginal is not None:
            shadow = max(0.0, cost_if_rejected - marginal * (loss_if_default + cost_if_rejected))
        if chosen < economic:
            next_probability = float(probability[order[chosen]])
            expansion = max(
                0.0, cost_if_rejected - next_probability * (loss_if_default + cost_if_rejected)
            )
    return {
        "mask": mask,
        "capacity_limit": limit,
        "economic_set_size": economic,
        "n_accepted": chosen,
        "binding": binding,
        "mandatory": bool(mandatory),
        "n_forced_above_threshold": max(0, chosen - economic),
        "marginal_probability": marginal,
        "shadow_price": shadow,
        "expansion_value": expansion,
        "next_eligible_probability": next_probability,
        "boundary_tie_size": tie_size,
        "boundary_tie_selected": tie_selected,
        "boundary_tie_split": bool(0 < tie_selected < tie_size),
    }


def tie_neutral_cost(
    y: Sequence[int] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    mask: Sequence[bool] | np.ndarray,
    loss_if_default: float,
    cost_if_rejected: float,
) -> float:
    """Mean realized cost if the capacity boundary's tied group were filled at random.

    The accounts whose probability equals the largest accepted probability form
    the boundary group. If the mask accepts only part of it, the group's
    members are costed at the share ``k / m`` accepted, which is the expectation
    over a uniformly random choice of ``k`` of the ``m`` members. If the mask
    accepts all or none of it, this equals the realized cost.
    """
    outcome = np.asarray(y, dtype=float)
    probability = np.asarray(p, dtype=float)
    selected = np.asarray(mask, dtype=bool)
    realized = np.where(
        selected, outcome * loss_if_default, (1.0 - outcome) * cost_if_rejected
    ).astype(float)
    if not selected.any():
        return float(realized.mean())
    boundary = probability[selected].max()
    group = probability == boundary
    size = int(group.sum())
    taken = int((group & selected).sum())
    if taken == size:
        return float(realized.mean())
    share = taken / size
    group_cost = (
        share * (loss_if_default * outcome[group]).sum()
        + (1.0 - share) * (cost_if_rejected * (1.0 - outcome[group])).sum()
    )
    return float((realized[~group].sum() + group_cost) / outcome.size)


def threshold_sweep(
    y: Sequence[int] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray,
    loss_if_default: float,
    cost_if_rejected: float,
) -> dict[str, list[float | int | None]]:
    """Policy curve over probability thresholds: accept ``p <= t`` for each ``t``.

    Returns, per threshold, the acceptance rate, the observed and the expected
    (mean predicted) default rate among accepted accounts (``None`` when no
    account is accepted), and the realized and expected cost per account.
    """
    outcome = np.asarray(y, dtype=float)
    probability = np.asarray(p, dtype=float)
    grid = np.asarray(thresholds, dtype=float)
    n = outcome.size
    order = np.argsort(probability, kind="stable")
    sorted_p = probability[order]
    cum_y = np.concatenate([[0.0], np.cumsum(outcome[order])])
    cum_p = np.concatenate([[0.0], np.cumsum(sorted_p)])
    count = np.searchsorted(sorted_p, grid, side="right")
    total_y, total_p = cum_y[-1], cum_p[-1]
    accepted = count.astype(int)
    false_accept = cum_y[count]
    rejected_nondefault = (n - count) - (total_y - false_accept)
    expected_accept = cum_p[count]
    expected_reject = (n - count) - (total_p - expected_accept)
    realized = (loss_if_default * false_accept + cost_if_rejected * rejected_nondefault) / n
    expected = (loss_if_default * expected_accept + cost_if_rejected * expected_reject) / n
    out: dict[str, list[float | int | None]] = {
        "threshold": [float(t) for t in grid],
        "n_accepted": [int(k) for k in accepted],
        "acceptance_rate": [float(k) / n for k in accepted],
        "observed_default_rate_accepted": [
            (float(fa) / int(k)) if k else None
            for fa, k in zip(false_accept, accepted, strict=True)
        ],
        "expected_default_rate_accepted": [
            (float(ep) / int(k)) if k else None
            for ep, k in zip(expected_accept, accepted, strict=True)
        ],
        "realized_cost_per_account": [float(v) for v in realized],
        "expected_cost_per_account": [float(v) for v in expected],
    }
    return out
