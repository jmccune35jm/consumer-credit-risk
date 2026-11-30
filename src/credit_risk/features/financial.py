"""Exploratory financial features for the credit-card extract.

Formulas use only fields available at the September 2005 cutoff. They do
not use the default indicator, the account identifier, or demographic
columns. An undefined ratio is left missing. It is not imputed, and a
negative statement balance is not recoded as missing.

These columns are candidates. They are not part of the prospectively
specified H1 or H2 feature sets. A later model that uses a target-informed
map, including weight of evidence, refits that map inside each development
cross-validation training fold.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from credit_risk.data.credit_cards import (
    BILL_AMOUNTS,
    PAYMENT_AMOUNTS,
    STATIC_FEATURES,
)

LIMIT = STATIC_FEATURES[0]
# Oldest statement is BILL_AMT6 (April); the cutoff statement is BILL_AMT1.
BILLS_OLDEST_TO_NEWEST = tuple(reversed(BILL_AMOUNTS))
PAYMENTS_OLDEST_TO_NEWEST = tuple(reversed(PAYMENT_AMOUNTS))
# PAY_0 is September. The series has no PAY_1. Time order skips that name.
STATUS_OLDEST_TO_NEWEST = ("PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0")
# September payment over the August statement, then one month earlier,
# through the May payment over the April statement. April has no prior bill.
PRIOR_STATEMENT_PAIRS = tuple(
    (PAYMENT_AMOUNTS[index], BILL_AMOUNTS[index + 1]) for index in range(5)
)
SMOOTHING_HALF = 0.5
DOCUMENTED_DELAY_MINIMUM = 1
DOCUMENTED_DULY = -1
UNVERIFIED_REPAYMENT_CODES = frozenset({-2, 0})


def _as_float_frame(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"financial features require columns {missing}")
    values = frame.loc[:, list(columns)].to_numpy(dtype=float, copy=True)
    if values.ndim != 2 or values.shape[0] != len(frame.index):
        raise ValueError("financial features require one row per account")
    return values


def utilization_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Statement balance divided by the credit limit, one column per month.

    The limit is not exposure at default. A non-positive limit makes every
    ratio undefined. A negative balance remains a negative ratio.
    """
    bills = _as_float_frame(frame, BILL_AMOUNTS)
    limit = _as_float_frame(frame, (LIMIT,)).reshape(-1)
    ratios = np.full(bills.shape, np.nan, dtype=float)
    positive_limit = limit > 0
    ratios[positive_limit] = bills[positive_limit] / limit[positive_limit, None]
    columns = [f"utilization_{column.lower()}" for column in BILL_AMOUNTS]
    return pd.DataFrame(ratios, index=frame.index, columns=columns)


def _row_slope(values_oldest_to_newest: np.ndarray) -> np.ndarray:
    """Ordinary-least-squares slope per month.

    Column 0 is April 2005 and column 5 is September 2005. A positive slope
    is an increase toward the cutoff. The time axis is fixed, so the slope
    is a function of the six amounts only.
    """
    time = np.arange(values_oldest_to_newest.shape[1], dtype=float)
    time = time - time.mean()
    denominator = float(np.dot(time, time))
    centered = values_oldest_to_newest - values_oldest_to_newest.mean(axis=1, keepdims=True)
    return (centered * time).sum(axis=1) / denominator


def repayment_summaries(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts that do not treat repayment codes as an interval scale.

    A documented delay is a code of at least 1, which is the UCI legend for
    months past due. Code -1 is the UCI legend for payment duly. Codes -2
    and 0 are counted as unverified. They are not coded as current or as
    delinquent.
    """
    status = _as_float_frame(frame, STATUS_OLDEST_TO_NEWEST)
    if not np.isfinite(status).all() or not np.equal(status, np.rint(status)).all():
        raise ValueError("repayment status must be finite integers")
    codes = status.astype(int)
    distinct = np.apply_along_axis(lambda row: len(set(row.tolist())), 1, codes)
    changes = (codes[:, 1:] != codes[:, :-1]).sum(axis=1)
    return pd.DataFrame(
        {
            "delinquency_months": (codes >= DOCUMENTED_DELAY_MINIMUM).sum(axis=1).astype(int),
            "duly_months": (codes == DOCUMENTED_DULY).sum(axis=1).astype(int),
            "unverified_status_months": np.isin(codes, tuple(UNVERIFIED_REPAYMENT_CODES))
            .sum(axis=1)
            .astype(int),
            "distinct_status_count": distinct.astype(int),
            "status_change_count": changes.astype(int),
            "most_recent_status": codes[:, -1].astype(int),
        },
        index=frame.index,
    )


def _nan_reduce(values: np.ndarray, how: str) -> np.ndarray:
    """Row reduction that leaves an all-missing row missing, without warnings."""
    finite = np.isfinite(values)
    count = finite.sum(axis=1)
    out = np.full(values.shape[0], np.nan, dtype=float)
    if how == "mean":
        total = np.where(finite, values, 0.0).sum(axis=1)
        ok = count > 0
        out[ok] = total[ok] / count[ok]
        return out
    if how == "max":
        filled = np.where(finite, values, -np.inf)
        reduced = filled.max(axis=1)
        ok = count > 0
        out[ok] = reduced[ok]
        return out
    if how == "std":
        total = np.where(finite, values, 0.0).sum(axis=1)
        ok = count >= 2
        mean = np.zeros(values.shape[0], dtype=float)
        mean[count > 0] = total[count > 0] / count[count > 0]
        deviation = np.where(finite, values - mean[:, None], 0.0)
        out[ok] = np.sqrt((deviation[ok] ** 2).sum(axis=1) / (count[ok] - 1))
        return out
    raise ValueError(f"unsupported reduction {how}")


def _ratio_where_denominator_positive(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    ratio = np.full(numerator.shape, np.nan, dtype=float)
    defined = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0)
    ratio[defined] = numerator[defined] / denominator[defined]
    return ratio


def payment_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """Payment divided by a statement balance, where the balance is positive.

    ``payment_ratio_prior_*`` divides the payment in a month by the previous
    month's statement. The UCI text dates both the September payment and the
    September statement to September, and it does not state which statement
    that payment settles. The prior-statement ratio is the contractual
    reading of a bill that is issued and then paid. It is not identified by
    the file. ``payment_ratio_same_*`` divides amounts that carry the same
    month name. A non-positive denominator is undefined, not zero.
    """
    bills = {column: _as_float_frame(frame, (column,)).reshape(-1) for column in BILL_AMOUNTS}
    payments = {column: _as_float_frame(frame, (column,)).reshape(-1) for column in PAYMENT_AMOUNTS}
    prior = [
        _ratio_where_denominator_positive(payments[payment], bills[bill])
        for payment, bill in PRIOR_STATEMENT_PAIRS
    ]
    prior_matrix = np.column_stack(prior)
    same = [
        _ratio_where_denominator_positive(payments[payment], bills[bill])
        for payment, bill in zip(PAYMENT_AMOUNTS, BILL_AMOUNTS, strict=True)
    ]
    same_matrix = np.column_stack(same)
    prior_mean = _nan_reduce(prior_matrix, "mean")
    same_mean = _nan_reduce(same_matrix, "mean")
    return pd.DataFrame(
        {
            "payment_ratio_prior_sep": prior_matrix[:, 0],
            "payment_ratio_prior_mean": prior_mean,
            "payment_ratio_same_sep": same_matrix[:, 0],
            "payment_ratio_same_mean": same_mean,
        },
        index=frame.index,
    )


def engineer_financial_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return exploratory features aligned to ``frame.index``.

    The input is not modified. No row is removed.
    """
    utilization = utilization_matrix(frame)
    values = utilization.to_numpy(dtype=float)
    average = _nan_reduce(values, "mean")
    maximum = _nan_reduce(values, "max")
    deviation = _nan_reduce(values, "std")
    bills = _as_float_frame(frame, BILLS_OLDEST_TO_NEWEST)
    payments = _as_float_frame(frame, PAYMENTS_OLDEST_TO_NEWEST)
    assembled = utilization.copy()
    assembled["utilization_mean"] = average
    assembled["utilization_max"] = maximum
    assembled["utilization_sd"] = deviation
    assembled["bill_slope_ntd_per_month"] = _row_slope(bills)
    assembled["payment_slope_ntd_per_month"] = _row_slope(payments)
    assembled["bill_mean_ntd"] = bills.mean(axis=1)
    assembled["payment_mean_ntd"] = payments.mean(axis=1)
    for column, series in repayment_summaries(frame).items():
        assembled[column] = series
    for column, series in payment_ratios(frame).items():
        assembled[column] = series
    return assembled


def weight_of_evidence(
    y: Sequence[int],
    groups: Sequence[object],
    *,
    smoothing: float = SMOOTHING_HALF,
) -> pd.DataFrame:
    """Weight of evidence and its contribution to information value.

    Non-default is the reference class. For level ``j``,

        WoE_j = ln( (g_j / g) / (b_j / b) )

    where ``g_j`` and ``b_j`` are the smoothed non-default and default
    counts and ``g`` and ``b`` are their sums across observed levels.
    Information value adds ``(g_j / g - b_j / b) * WoE_j``. A positive
    weight of evidence means the level holds a larger share of
    non-defaults than of defaults.

    Smoothing adds ``smoothing`` to both class counts in every observed
    level before the shares are formed. Levels with no rows are omitted.
    The default smoothing is one half. This is a stated convention for
    exploratory screening. It is not a substitute for refitting the map
    inside a cross-validation training fold.
    """
    if not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be a positive finite number")
    outcome = np.asarray(list(y))
    level = np.asarray(list(groups), dtype=object)
    if outcome.shape != level.shape:
        raise ValueError("y and groups must have the same length")
    if outcome.size == 0:
        raise ValueError("weight of evidence requires at least one row")
    if set(np.unique(outcome).tolist()) - {0, 1}:
        raise ValueError("y must be coded 0 for non-default and 1 for default")
    rows: list[dict[str, object]] = []
    for code in pd.unique(level):
        mask = level == code
        defaults = int(outcome[mask].sum())
        count = int(mask.sum())
        rows.append(
            {
                "level": code,
                "n": count,
                "n_default": defaults,
                "n_non_default": count - defaults,
            }
        )
    table = pd.DataFrame(rows)
    table["smoothed_non_default"] = table["n_non_default"].astype(float) + smoothing
    table["smoothed_default"] = table["n_default"].astype(float) + smoothing
    good_share = table["smoothed_non_default"] / table["smoothed_non_default"].sum()
    bad_share = table["smoothed_default"] / table["smoothed_default"].sum()
    table["non_default_share"] = good_share
    table["default_share"] = bad_share
    table["woe"] = np.log(good_share / bad_share)
    table["iv_component"] = (good_share - bad_share) * table["woe"]
    table["information_value"] = float(table["iv_component"].sum())
    table["smoothing"] = smoothing
    return table.sort_values("level", key=lambda series: series.map(_sort_key)).reset_index(
        drop=True
    )


def _sort_key(value: object) -> tuple[int, str]:
    if isinstance(value, (int, np.integer)):
        return (0, f"{int(value):+09d}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return (2, str(value))
    if math.isfinite(number):
        return (1, f"{number:+024.8f}")
    return (2, str(value))


def information_value(table: pd.DataFrame) -> float:
    """Return the information value stored on a weight-of-evidence table."""
    values = table["information_value"].unique()
    if len(values) != 1:
        raise ValueError("weight-of-evidence table has more than one information value")
    return float(values[0])
