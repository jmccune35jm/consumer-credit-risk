"""Development-sample association statistics.

Intervals and p-values are computed as if the analyzed rows were
independent draws from the extract. They are not design-consistent
standard errors for an unknown sampling plan, and they do not correct for
two account identifiers that may belong to one person.

A small p-value is not a measure of practical importance. Effect sizes are
reported beside every test. False-discovery-rate adjustment is applied
inside a named family and is not comparable across families.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from credit_risk.config import DEFAULT_SEED

Z_95 = float(stats.norm.ppf(0.975))


def wilson_interval(successes: int, n: int, *, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    ``successes`` is the count of the event in ``n`` rows. The interval is
    the usual normal approximation to the score test, without a continuity
    correction.
    """
    if isinstance(successes, bool) or isinstance(n, bool):
        raise TypeError("counts must be integers")
    successes = int(successes)
    n = int(n)
    if n < 1 or successes < 0 or successes > n:
        raise ValueError("successes must lie between 0 and n, and n must be positive")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be a positive finite quantile")
    phat = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denominator
    half = z * math.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / denominator
    return center - half, center + half


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg q-values, in the input order.

    The procedure sorts the p-values, multiplies each by ``m / rank``, and
    enforces monotonicity from the largest rank downward. q-values are
    capped at 1.
    """
    values = [float(p) for p in p_values]
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in values):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda index: values[index])
    adjusted = [0.0] * m
    running = 1.0
    for rank_from_end, index in enumerate(reversed(order), start=0):
        rank = m - rank_from_end
        raw = values[index] * m / rank
        running = min(running, raw)
        adjusted[index] = min(1.0, running)
    return adjusted


def cramers_v(chi_square: float, n: int, n_rows: int, n_columns: int) -> float:
    """Classical Cramér's V. It is not the bias-corrected variant."""
    if n < 1 or n_rows < 2 or n_columns < 2:
        raise ValueError("Cramér's V requires a table with at least two rows and columns")
    if chi_square < 0:
        raise ValueError("chi-square must be non-negative")
    return math.sqrt(chi_square / (n * (min(n_rows, n_columns) - 1)))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta, positive when values in ``x`` tend to exceed values in ``y``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        raise ValueError("Cliff's delta requires finite observations in both groups")
    statistic = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").statistic
    return float(2.0 * statistic / (x.size * y.size) - 1.0)


def cliffs_delta_interval(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap interval for Cliff's delta."""
    if n_bootstrap < 100:
        raise ValueError("the percentile interval uses at least 100 resamples")
    point = cliffs_delta(x, y)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    generator = np.random.default_rng(seed)
    replicates = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        draw_x = generator.choice(x, size=x.size, replace=True)
        draw_y = generator.choice(y, size=y.size, replace=True)
        replicates[index] = cliffs_delta(draw_x, draw_y)
    low, high = np.quantile(replicates, [0.025, 0.975], method="linear")
    return point, float(low), float(high)


def welch_mean_difference(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Difference of means, ``mean(x) - mean(y)``, with a Welch interval.

    The interval uses the Welch-Satterthwaite degrees of freedom and the
    0.975 quantile of that t distribution. It describes the difference in
    means. It is not a statement that either sample is normal.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size < 2 or y.size < 2:
        raise ValueError("Welch's interval requires two finite observations in each group")
    mean_x = float(x.mean())
    mean_y = float(y.mean())
    var_x = float(x.var(ddof=1))
    var_y = float(y.var(ddof=1))
    se2 = var_x / x.size + var_y / y.size
    if se2 == 0:
        return {
            "difference": mean_x - mean_y,
            "low": mean_x - mean_y,
            "high": mean_x - mean_y,
            "statistic": math.nan,
            "p_value": math.nan,
            "degrees_of_freedom": math.nan,
        }
    degrees = se2**2 / ((var_x / x.size) ** 2 / (x.size - 1) + (var_y / y.size) ** 2 / (y.size - 1))
    difference = mean_x - mean_y
    statistic = difference / math.sqrt(se2)
    p_value = float(2.0 * stats.t.sf(abs(statistic), degrees))
    critical = float(stats.t.ppf(0.975, degrees))
    half = critical * math.sqrt(se2)
    return {
        "difference": difference,
        "low": difference - half,
        "high": difference + half,
        "statistic": float(statistic),
        "p_value": p_value,
        "degrees_of_freedom": float(degrees),
    }


def mann_whitney(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Two-sided Mann-Whitney test. The statistic is the U count for ``x``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        raise ValueError("Mann-Whitney requires finite observations in both groups")
    result = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
    return {
        "u_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n_x": int(x.size),
        "n_y": int(y.size),
    }


def chi_square_independence(
    y: Sequence[int],
    groups: Sequence[object],
    *,
    min_level_count: int = 5,
) -> dict[str, object]:
    """Pearson chi-square test of independence.

    Levels whose marginal count is below ``min_level_count`` are pooled into
    one analysis category. The pooling uses the marginal count, not the
    default rate. The unpooled counts are the descriptive table. Yates's
    correction is not applied.
    """
    outcome = np.asarray(list(y), dtype=int)
    level = np.asarray(list(groups), dtype=object)
    if outcome.shape != level.shape:
        raise ValueError("y and groups must have the same length")
    counts = pd.Series(level).value_counts()
    rare = set(counts[counts < min_level_count].index.tolist())
    analysis_level = np.array(
        ["pooled rare codes" if code in rare else code for code in level],
        dtype=object,
    )
    table = pd.crosstab(pd.Series(analysis_level, name="level"), pd.Series(outcome, name="y"))
    for column in (0, 1):
        if column not in table.columns:
            table[column] = 0
    table = table.loc[:, [0, 1]]
    usable = table.to_numpy(dtype=float)
    if usable.shape[0] < 2 or (usable.sum(axis=0) == 0).any():
        return {
            "computed": False,
            "reason": "the pooled table does not have two populated outcome columns and two levels",
            "pooled_levels": sorted(rare, key=str),
            "min_expected": None,
            "cells_below_5": None,
            "n_cells": int(usable.size),
        }
    chi2, p_value, degrees, expected = stats.chi2_contingency(usable, correction=False)
    n = int(usable.sum())
    return {
        "computed": True,
        "chi_square": float(chi2),
        "p_value": float(p_value),
        "degrees_of_freedom": int(degrees),
        "cramers_v": cramers_v(float(chi2), n, usable.shape[0], usable.shape[1]),
        "min_expected": float(expected.min()),
        "cells_below_5": int((expected < 5).sum()),
        "n_cells": int(expected.size),
        "n": n,
        "pooled_levels": sorted(rare, key=str),
        "analysis_levels": [str(index) for index in table.index],
    }


def correlation_matrices(frame: pd.DataFrame) -> dict[str, object]:
    """Pearson and Spearman correlations. Non-finite values are pairwise dropped."""
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    pearson = numeric.corr(method="pearson")
    spearman = numeric.corr(method="spearman")
    return {
        "variables": [str(column) for column in numeric.columns],
        "pearson": _matrix_records(pearson),
        "spearman": _matrix_records(spearman),
    }


def _matrix_records(matrix: pd.DataFrame) -> list[dict[str, float | str | None]]:
    records: list[dict[str, float | str | None]] = []
    columns = [str(column) for column in matrix.columns]
    for row_name in columns:
        for column_name in columns:
            value = matrix.loc[row_name, column_name]
            records.append(
                {
                    "row": row_name,
                    "column": column_name,
                    "value": None if not math.isfinite(float(value)) else float(value),
                }
            )
    return records


def variance_inflation(frame: pd.DataFrame) -> dict[str, object]:
    """VIF from the regression of each column on the others, with an intercept.

    Rows with a non-finite value are excluded from this calculation only.
    An infinite VIF means the column is an exact linear combination of the
    others in the numeric sample that remains. No column is dropped because
    of the size of its VIF.
    """
    numeric = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    n_input = len(numeric.index)
    complete = numeric.dropna()
    n_used = len(complete.index)
    names = [str(column) for column in complete.columns]
    if n_used <= len(names) + 1:
        return {
            "n_input": n_input,
            "n_used": n_used,
            "rank": None,
            "factors": [
                {"variable": name, "vif": None, "status": "not computed; too few complete rows"}
                for name in names
            ],
        }
    matrix = complete.to_numpy(dtype=float)
    exog = np.column_stack([np.ones(n_used), matrix])
    rank = int(np.linalg.matrix_rank(exog, tol=1e-8))
    factors: list[dict[str, object]] = []
    for index, name in enumerate(names):
        if float(matrix[:, index].std(ddof=0)) == 0.0:
            factors.append(
                {"variable": name, "vif": None, "status": "undefined; column is constant"}
            )
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                value = float(variance_inflation_factor(exog, index + 1))
        except (np.linalg.LinAlgError, ValueError):
            value = math.inf
        if math.isinf(value):
            status = "infinite; exact linear collinearity"
            stored: float | None = None
        elif math.isnan(value):
            status = "undefined"
            stored = None
        else:
            status = "finite"
            stored = value
        factors.append({"variable": name, "vif": stored, "status": status})
    return {
        "n_input": n_input,
        "n_used": n_used,
        "rank": rank,
        "n_columns": len(names),
        "factors": factors,
    }
