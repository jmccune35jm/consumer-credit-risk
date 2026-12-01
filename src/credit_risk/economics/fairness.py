"""Descriptive group audit of a fixed accept policy.

The audit describes how one fixed probability model and one fixed cost-based
accept rule behave across demographic groups of historical Taiwanese card
accounts. ``SEX``, ``AGE``, ``EDUCATION`` and ``MARRIAGE`` are not inputs to
the model or the policy. Nothing here fits a model, sets a group-specific
threshold, or infers intent. Statistical disparities are descriptions of a
sample. They are not evidence of discrimination and not a statement about
legal compliance.

Rate definitions, with ``Y = 1`` a default, ``A = 1`` an accepted account, and
every denominator named

    prevalence                 P(Y=1)        = defaults / accounts in the group
    acceptance rate            P(A=1)        = accepted / accounts in the group
    false acceptance rate      P(A=1 | Y=1)  = accepted defaults / defaults in the group
    false rejection rate       P(A=0 | Y=0)  = rejected non-defaults / non-defaults in the group
    default rate among accepted P(Y=1 | A=1) = accepted defaults / accepted accounts
    calibration discrepancy    mean(p) - P(Y=1) = mean(p - y) over the group

Demographic parity compares acceptance rates across groups. Equalized odds
compares ``P(A=1 | Y=1)`` and ``P(A=1 | Y=0) = 1 - false rejection rate``
across groups. Group calibration compares ``P(Y=1 | p)`` across groups, which
this audit summarizes by the calibration discrepancy overall and among
accepted accounts. When group prevalences differ and the score is imperfect,
a score cannot satisfy group calibration and equal error rates together
(Kleinberg, Mullainathan and Raghavan, 2017; Chouldechova, 2017). The audit
reports all of them and does not rank them.

Reliability rules, fixed before any group result was computed

    * a group with fewer than ``SUPPRESS_GROUP_BELOW`` accounts is not
      reported beyond its size;
    * a group with fewer than ``FLAG_GROUP_BELOW`` accounts is flagged small;
    * a rate whose denominator is below ``SUPPRESS_RATE_BELOW`` is suppressed;
    * a rate whose denominator is below ``FLAG_RATE_BELOW`` is flagged
      low precision;
    * ROC AUC needs at least ``SUPPRESS_RATE_BELOW`` accounts of each class.

Intervals: Wilson 95% for proportions, normal approximation for the mean
residual, DeLong for ROC AUC, Newcombe for differences of two independent
proportions. They are unadjusted for multiplicity and treat accounts as
independent.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr

Z95 = 1.959963984540054
SUPPRESS_GROUP_BELOW = 50
FLAG_GROUP_BELOW = 200
SUPPRESS_RATE_BELOW = 30
FLAG_RATE_BELOW = 100

AGE_BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("21-29", 21, 29),
    ("30-39", 30, 39),
    ("40-49", 40, 49),
    ("50+", 50, None),
)
UNDER_BAND = "under 21"

DOCUMENTED = {
    "SEX": {1: "1 male", 2: "2 female"},
    "EDUCATION": {1: "1 graduate school", 2: "2 university", 3: "3 high school", 4: "4 others"},
    "MARRIAGE": {1: "1 married", 2: "2 single", 3: "3 others"},
}
UNDOCUMENTED_NOTE = "undocumented code, meaning unknown"

__all__ = [
    "AGE_BANDS",
    "DOCUMENTED",
    "FLAG_GROUP_BELOW",
    "FLAG_RATE_BELOW",
    "SUPPRESS_GROUP_BELOW",
    "SUPPRESS_RATE_BELOW",
    "age_band",
    "delong_auc",
    "demographic_groups",
    "difference_interval",
    "eta_squared",
    "group_calibration",
    "group_scenario_metrics",
    "rate_estimate",
    "score_association",
    "wilson_interval",
]


def wilson_interval(successes: int, total: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval, or ``None`` when ``total`` is zero."""
    if total <= 0:
        return None
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def rate_estimate(successes: int, denominator: int) -> dict[str, object]:
    """A proportion with its Wilson interval and a reliability status.

    ``status`` is ``ok``, ``low_precision`` (denominator below the flag level) or
    ``suppressed`` (denominator below the suppression level, or zero). A
    suppressed rate carries no value.
    """
    base: dict[str, object] = {"numerator": int(successes), "denominator": int(denominator)}
    if denominator <= 0:
        return {
            **base,
            "value": None,
            "low": None,
            "high": None,
            "status": "suppressed",
            "reason": "empty denominator",
        }
    if denominator < SUPPRESS_RATE_BELOW:
        return {
            **base,
            "value": None,
            "low": None,
            "high": None,
            "status": "suppressed",
            "reason": f"denominator below {SUPPRESS_RATE_BELOW}",
        }
    low, high = wilson_interval(successes, denominator)  # type: ignore[misc]
    status = "low_precision" if denominator < FLAG_RATE_BELOW else "ok"
    return {
        **base,
        "value": successes / denominator,
        "low": low,
        "high": high,
        "status": status,
        "reason": None,
    }


def age_band(age: Sequence[float] | np.ndarray) -> np.ndarray:
    """Band label per account. Ages below 21 get their own label and are not dropped."""
    values = np.asarray(age, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("age must be finite")
    labels = np.full(values.shape, UNDER_BAND, dtype=object)
    for label, low, high in AGE_BANDS:
        inside = values >= low if high is None else (values >= low) & (values <= high)
        labels[inside] = label
    return labels


def demographic_groups(
    attribute: str, values: Sequence[float] | np.ndarray
) -> list[dict[str, object]]:
    """Group definitions for one attribute: label, boolean mask, kind and documented flag.

    Codes outside the documented legend keep their own row, labelled as
    undocumented with an unknown meaning, and are also pooled into one
    ``undocumented`` row. They are never merged into ``others``.
    """
    column = np.asarray(values)
    groups: list[dict[str, object]] = []
    if attribute == "AGE":
        labels = age_band(column)
        order = [label for label, _, _ in AGE_BANDS]
        if (labels == UNDER_BAND).any():
            order = [UNDER_BAND, *order]
        for label in order:
            groups.append(
                {"label": label, "mask": labels == label, "kind": "age_band", "documented": True}
            )
        return groups
    if attribute not in DOCUMENTED:
        raise ValueError(f"unknown attribute {attribute!r}")
    legend = DOCUMENTED[attribute]
    integers = column.astype(int)
    for code, label in legend.items():
        groups.append(
            {"label": label, "mask": integers == code, "kind": "documented", "documented": True}
        )
    extras = sorted(set(integers.tolist()) - set(legend))
    for code in extras:
        groups.append(
            {
                "label": f"{code} ({UNDOCUMENTED_NOTE})",
                "mask": integers == code,
                "kind": "undocumented_code",
                "documented": False,
            }
        )
    if extras:
        pooled = np.isin(integers, extras)
        groups.append(
            {
                "label": "pooled undocumented codes (" + ", ".join(map(str, extras)) + ")",
                "mask": pooled,
                "kind": "undocumented_pooled",
                "documented": False,
            }
        )
    return groups


def delong_auc(
    y: Sequence[int] | np.ndarray, score: Sequence[float] | np.ndarray
) -> dict[str, float | int | None]:
    """ROC AUC with a DeLong standard error and 95% normal interval.

    Returns ``None`` entries when either class has fewer than
    ``SUPPRESS_RATE_BELOW`` accounts. Tied scores count one half.
    """
    outcome = np.asarray(y, dtype=int)
    values = np.asarray(score, dtype=float)
    positive = values[outcome == 1]
    negative = values[outcome == 0]
    m, n = int(positive.size), int(negative.size)
    if min(m, n) < SUPPRESS_RATE_BELOW:
        return {
            "auc": None,
            "se": None,
            "low": None,
            "high": None,
            "n_default": m,
            "n_nondefault": n,
        }
    pooled = rankdata(np.concatenate([positive, negative]))
    rank_pos = rankdata(positive)
    rank_neg = rankdata(negative)
    v10 = (pooled[:m] - rank_pos) / n
    v01 = 1.0 - (pooled[m:] - rank_neg) / m
    auc = float(v10.mean())
    variance = float(v10.var(ddof=1) / m + v01.var(ddof=1) / n)
    se = math.sqrt(max(variance, 0.0))
    return {
        "auc": auc,
        "se": se,
        "low": max(0.0, auc - Z95 * se),
        "high": min(1.0, auc + Z95 * se),
        "n_default": m,
        "n_nondefault": n,
    }


def difference_interval(
    group: dict[str, object], reference: dict[str, object]
) -> dict[str, object]:
    """Newcombe interval for ``group - reference`` of two independent proportions.

    Both inputs are ``rate_estimate`` records. The difference is withheld if
    either rate is suppressed.
    """
    if group["status"] == "suppressed" or reference["status"] == "suppressed":
        return {"difference": None, "low": None, "high": None}
    p1, l1, u1 = group["value"], group["low"], group["high"]
    p2, l2, u2 = reference["value"], reference["low"], reference["high"]
    difference = p1 - p2
    low = difference - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = difference + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return {"difference": difference, "low": low, "high": high}


def group_scenario_metrics(
    y: Sequence[int] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    accept: Sequence[bool] | np.ndarray,
) -> dict[str, object]:
    """All audit quantities for one group under one fixed accept mask."""
    outcome = np.asarray(y, dtype=int)
    probability = np.asarray(p, dtype=float)
    mask = np.asarray(accept, dtype=bool)
    n = int(outcome.size)
    defaults = int((outcome == 1).sum())
    non_defaults = n - defaults
    accepted = int(mask.sum())
    accepted_defaults = int(np.count_nonzero(mask & (outcome == 1)))
    rejected_non_defaults = int(np.count_nonzero(~mask & (outcome == 0)))
    return {
        "acceptance_rate": rate_estimate(accepted, n),
        "false_acceptance_rate": rate_estimate(accepted_defaults, defaults),
        "false_rejection_rate": rate_estimate(rejected_non_defaults, non_defaults),
        "default_rate_among_accepted": rate_estimate(accepted_defaults, accepted),
        "n_accepted": accepted,
        "accepted_defaults": accepted_defaults,
        "rejected_non_defaults": rejected_non_defaults,
        "mean_predicted_among_accepted": float(probability[mask].mean()) if accepted else None,
    }


def group_calibration(
    y: Sequence[int] | np.ndarray, p: Sequence[float] | np.ndarray
) -> dict[str, object]:
    """Prevalence, mean prediction and the calibration discrepancy ``mean(p - y)``."""
    outcome = np.asarray(y, dtype=float)
    probability = np.asarray(p, dtype=float)
    n = int(outcome.size)
    defaults = int(outcome.sum())
    prevalence = rate_estimate(defaults, n)
    record: dict[str, object] = {
        "n": n,
        "n_default": defaults,
        "n_nondefault": n - defaults,
        "prevalence": prevalence,
        "mean_predicted": float(probability.mean()) if n else None,
    }
    if n < SUPPRESS_RATE_BELOW:
        record.update(
            {
                "calibration_discrepancy": None,
                "calibration_discrepancy_low": None,
                "calibration_discrepancy_high": None,
                "observed_to_expected": None,
            }
        )
        return record
    residual = probability - outcome
    discrepancy = float(residual.mean())
    se = float(residual.std(ddof=1) / math.sqrt(n))
    record.update(
        {
            "calibration_discrepancy": discrepancy,
            "calibration_discrepancy_low": discrepancy - Z95 * se,
            "calibration_discrepancy_high": discrepancy + Z95 * se,
            "calibration_discrepancy_se": se,
            "observed_to_expected": (defaults / float(probability.sum()))
            if probability.sum() > 0
            else None,
        }
    )
    return record


def eta_squared(
    values: Sequence[float] | np.ndarray, groups: Sequence[object] | np.ndarray
) -> float | None:
    """Share of the variance of ``values`` that lies between ``groups``."""
    x = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    total = float(((x - x.mean()) ** 2).sum())
    if total == 0.0:
        return None
    between = 0.0
    for level in np.unique(g):
        member = x[g == level]
        between += member.size * (member.mean() - x.mean()) ** 2
    return float(between / total)


def score_association(
    attribute: str,
    p: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
) -> dict[str, object]:
    """How strongly the score relates to an attribute the model never saw.

    This is a proxy diagnostic. A nonzero association shows that the score
    varies with the attribute in this sample, through whatever channels the
    permitted features provide. It does not identify a cause or an intent. Binary
    ``SEX``: the probability that a random female account scores above a random
    male account (AUC of the score for the female indicator). ``AGE``: Spearman
    correlation. ``EDUCATION`` and ``MARRIAGE``: the share of log-odds variance
    between documented levels (``eta_squared``).
    """
    probability = np.asarray(p, dtype=float)
    column = np.asarray(values)
    logit = np.log(
        np.clip(probability, 1e-12, 1 - 1e-12) / (1 - np.clip(probability, 1e-12, 1 - 1e-12))
    )
    if attribute == "SEX":
        female = (column.astype(int) == 2).astype(int)
        keep = np.isin(column.astype(int), [1, 2])
        result = delong_auc(female[keep], probability[keep])
        result["n_female"] = result.pop("n_default")
        result["n_male"] = result.pop("n_nondefault")
        return {
            "statistic": "P(score of a random female account > score of a random male account)",
            **result,
        }
    if attribute == "AGE":
        rho = float(spearmanr(column.astype(float), probability).statistic)
        n = int(column.size)
        se = 1.0 / math.sqrt(n - 3)
        z = math.atanh(rho)
        return {
            "statistic": "Spearman correlation of age with the score",
            "rho": rho,
            "low": math.tanh(z - Z95 * se),
            "high": math.tanh(z + Z95 * se),
            "n": n,
        }
    legend = DOCUMENTED[attribute]
    keep = np.isin(column.astype(int), list(legend))
    return {
        "statistic": "share of score log-odds variance between documented levels (eta squared)",
        "eta_squared": eta_squared(logit[keep], column.astype(int)[keep]),
        "n": int(keep.sum()),
    }
