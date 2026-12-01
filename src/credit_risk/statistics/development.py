"""Exploratory summaries restricted to the development partition.

The loader reads the Phase 2 membership file and does not rewrite it.
Outcome counts are computed only after rows outside the development
partition have been dropped. Nothing in this module fits a classifier.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from credit_risk.config import DEFAULT_SEED
from credit_risk.data.credit_cards import (
    BILL_AMOUNTS,
    DEMOGRAPHIC_FEATURES,
    ID_COLUMN,
    PARTITION_ARTIFACT,
    PAYMENT_AMOUNTS,
    REPAYMENT_STATUS,
    TARGET_COLUMN,
    WORKBOOK_SHA256,
    acquire_raw_files,
    read_credit_card_table,
    sha256_file,
)
from credit_risk.exceptions import LeakageError
from credit_risk.features.financial import (
    engineer_financial_features,
    information_value,
    weight_of_evidence,
)
from credit_risk.paths import artifacts_dir
from credit_risk.statistics.inference import (
    benjamini_hochberg,
    chi_square_independence,
    cliffs_delta_interval,
    correlation_matrices,
    mann_whitney,
    variance_inflation,
    welch_mean_difference,
    wilson_interval,
)

N_BOOTSTRAP = 1000
MIN_LEVEL_COUNT = 5
FINANCIAL_RANK_VARIABLES = (
    "LIMIT_BAL",
    "bill_mean_ntd",
    "payment_mean_ntd",
    "utilization_bill_amt1",
    "utilization_mean",
    "utilization_max",
    "delinquency_months",
    "payment_ratio_prior_sep",
    "bill_slope_ntd_per_month",
    "payment_slope_ntd_per_month",
)
FINANCIAL_MEAN_VARIABLES = ("LIMIT_BAL", "bill_mean_ntd", "payment_mean_ntd")
AUDIT_RANK_VARIABLES = ("AGE",)
REPAYMENT_TESTS = REPAYMENT_STATUS
AUDIT_CATEGORICAL_TESTS = ("SEX", "EDUCATION", "MARRIAGE")
RAW_VIF_COLUMNS = ("LIMIT_BAL", *BILL_AMOUNTS, *PAYMENT_AMOUNTS)
ENGINEERED_VIF_COLUMNS = (
    "LIMIT_BAL",
    "utilization_bill_amt1",
    "utilization_mean",
    "utilization_max",
    "utilization_sd",
    "bill_slope_ntd_per_month",
    "payment_slope_ntd_per_month",
    "delinquency_months",
    "payment_ratio_prior_sep",
    "bill_mean_ntd",
    "payment_mean_ntd",
)
UTILIZATION_BIN_ORDER = (
    "negative balance",
    "0 to under 30%",
    "30% to under 70%",
    "70% to 100%",
    "above the credit limit",
    "undefined",
)
RATIO_BIN_ORDER = (
    "negative ratio",
    "zero payment",
    "above 0 to under 0.5",
    "0.5 to under 1",
    "at least 1",
    "undefined",
)


def restrict_to_development(
    frame: pd.DataFrame,
    development: Sequence[int],
    calibration: Sequence[int],
    holdout: Sequence[int],
) -> pd.DataFrame:
    """Return a copy of the development rows.

    Overlap between partitions, or a repeated development index, is rejected.
    The caller does not receive the calibration or holdout rows.
    """
    dev = tuple(int(index) for index in development)
    calibration_set = {int(index) for index in calibration}
    holdout_set = {int(index) for index in holdout}
    development_set = set(dev)
    if len(development_set) != len(dev):
        raise LeakageError("development indices repeat; the partition was not used")
    if (
        development_set & calibration_set
        or development_set & holdout_set
        or calibration_set & holdout_set
    ):
        raise LeakageError("partition membership overlaps; exploratory analysis was not run")
    if any(index < 0 or index >= len(frame.index) for index in dev):
        raise LeakageError("a development index does not refer to a row of this table")
    return frame.iloc[list(dev)].copy()


def load_development_frame() -> tuple[pd.DataFrame, dict[str, object]]:
    """Check the workbook digest, then return only the saved development rows.

    The workbook is read into memory whole, including the outcome column of
    the calibration and holdout rows, and the non-development rows are
    dropped before anything is returned. The partitions are separated after
    the read, not by reading less. No outcome count, summary, or score is
    computed from the dropped rows.
    """
    _zip_path, workbook = acquire_raw_files()
    if sha256_file(workbook) != WORKBOOK_SHA256:
        raise ValueError("workbook checksum does not match the Phase 2 record")
    payload = json.loads((artifacts_dir() / PARTITION_ARTIFACT).read_text(encoding="utf-8"))
    if payload.get("workbook_sha256") != WORKBOOK_SHA256:
        raise ValueError("partition artifact was not built from the recorded workbook")
    full = read_credit_card_table(workbook)
    development = restrict_to_development(
        full,
        payload["development"],
        payload["calibration"],
        payload["holdout"],
    )
    del full
    meta = {
        "n_development": len(development.index),
        "n_calibration_rows": len(payload["calibration"]),
        "n_holdout_rows": len(payload["holdout"]),
        "seed": payload["seed"],
        "method": payload["method"],
    }
    return development, meta


def analyze_development(frame: pd.DataFrame) -> dict[str, object]:
    """Summarize one development sample. The frame must already be restricted."""
    if TARGET_COLUMN not in frame.columns:
        raise KeyError(TARGET_COLUMN)
    if ID_COLUMN in frame.columns and frame[ID_COLUMN].duplicated().any():
        raise ValueError("development rows contain a repeated account identifier")
    outcome = frame[TARGET_COLUMN].to_numpy(dtype=int)
    if set(np.unique(outcome).tolist()) - {0, 1}:
        raise ValueError("the development target must be coded 0 or 1")
    features = engineer_financial_features(frame)
    working = pd.concat([frame.reset_index(drop=True), features.reset_index(drop=True)], axis=1)
    n = len(working.index)
    n_default = int(outcome.sum())
    low, high = wilson_interval(n_default, n)
    return {
        "sample": {
            "partition": "development",
            "n": n,
            "n_default": n_default,
            "n_non_default": n - n_default,
            "prevalence": n_default / n,
            "wilson_low": low,
            "wilson_high": high,
            "bootstrap_replicates": N_BOOTSTRAP,
            "bootstrap_seed": DEFAULT_SEED,
        },
        "distributions": _distributions(working, outcome),
        "frequencies": _frequencies(working, outcome),
        "unusual_counts": _unusual_counts(working),
        "statement_payment_alignment": _alignment(working),
        "tests": _tests(working, outcome),
        "correlations": correlation_matrices(working.loc[:, list(RAW_VIF_COLUMNS)]),
        "spearman_with_default": _spearman_with_default(working, outcome),
        "vif": {
            "raw_continuous": variance_inflation(working.loc[:, list(RAW_VIF_COLUMNS)]),
            "exploratory_candidates": variance_inflation(
                working.loc[:, list(ENGINEERED_VIF_COLUMNS)]
            ),
        },
        "information_value": _information_values(working, outcome),
        "feature_roles": {
            "prospective_h1_and_h2_expanded": [
                "LIMIT_BAL",
                *REPAYMENT_STATUS,
                *BILL_AMOUNTS,
                *PAYMENT_AMOUNTS,
            ],
            "prospective_h2_baseline": ["LIMIT_BAL"],
            "excluded_from_primary_models": list(DEMOGRAPHIC_FEATURES),
            "exploratory_candidates": [column for column in features.columns],
        },
    }


def _distribution(values: np.ndarray) -> dict[str, float | int | None]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    n = int(finite.size)
    if n == 0:
        return {"n": 0, "n_undefined": len(values)}
    quantiles = np.quantile(finite, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], method="linear")
    std = float(finite.std(ddof=1)) if n > 1 else None
    skewness = float(stats.skew(finite, bias=False)) if n > 2 else None
    return {
        "n": n,
        "n_undefined": int(len(values) - n),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "std": std,
        "iqr": float(quantiles[4] - quantiles[2]),
        "skewness": skewness,
        "q01": float(quantiles[0]),
        "q05": float(quantiles[1]),
        "q25": float(quantiles[2]),
        "q50": float(quantiles[3]),
        "q75": float(quantiles[4]),
        "q95": float(quantiles[5]),
        "q99": float(quantiles[6]),
    }


def _distributions(frame: pd.DataFrame, outcome: np.ndarray) -> dict[str, object]:
    columns = [
        "LIMIT_BAL",
        "AGE",
        *BILL_AMOUNTS,
        *PAYMENT_AMOUNTS,
        "bill_mean_ntd",
        "payment_mean_ntd",
        "utilization_bill_amt1",
        "utilization_mean",
        "utilization_max",
        "utilization_sd",
        "bill_slope_ntd_per_month",
        "payment_slope_ntd_per_month",
        "delinquency_months",
        "payment_ratio_prior_sep",
        "payment_ratio_prior_mean",
        "payment_ratio_same_sep",
    ]
    overall = []
    by_outcome = []
    for column in columns:
        values = frame[column].to_numpy(dtype=float)
        overall.append({"variable": column, **_distribution(values)})
        for label, code in (("non_default", 0), ("default", 1)):
            by_outcome.append(
                {
                    "variable": column,
                    "outcome": label,
                    **_distribution(values[outcome == code]),
                }
            )
    return {"overall": overall, "by_outcome": by_outcome}


def _frequencies(frame: pd.DataFrame, outcome: np.ndarray) -> dict[str, list[dict[str, object]]]:
    tables = {}
    for column in (*REPAYMENT_STATUS, "SEX", "EDUCATION", "MARRIAGE"):
        tables[column] = _frequency_table(outcome, frame[column].to_numpy(), _label_for(column))
    tables["utilization_bill_amt1"] = _frequency_table(
        outcome,
        np.array(
            _utilization_bins(frame["utilization_bill_amt1"].to_numpy(dtype=float)), dtype=object
        ),
        lambda label: str(label),
    )
    tables["delinquency_months_grouped"] = _frequency_table(
        outcome,
        np.array(_delinquency_bins(frame["delinquency_months"].to_numpy(dtype=int)), dtype=object),
        lambda label: str(label),
    )
    return tables


def _frequency_table(outcome: np.ndarray, groups: np.ndarray, labeler) -> list[dict[str, object]]:
    rows = []
    for code in sorted(pd.unique(groups), key=_level_sort):
        mask = groups == code
        n = int(mask.sum())
        defaults = int(outcome[mask].sum())
        low, high = wilson_interval(defaults, n)
        rows.append(
            {
                "level": _json_level(code),
                "label": labeler(code),
                "n": n,
                "share": n / len(outcome),
                "n_default": defaults,
                "prevalence": defaults / n,
                "wilson_low": low,
                "wilson_high": high,
            }
        )
    return rows


def _unusual_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = {
        "nonpositive_credit_limit": int((frame["LIMIT_BAL"].to_numpy(dtype=float) <= 0).sum()),
        "negative_payment_amounts": int(
            (frame.loc[:, list(PAYMENT_AMOUNTS)].to_numpy(dtype=float) < 0).sum()
        ),
        "zero_payment_amounts": int(
            (frame.loc[:, list(PAYMENT_AMOUNTS)].to_numpy(dtype=float) == 0).sum()
        ),
    }
    for column in BILL_AMOUNTS:
        values = frame[column].to_numpy(dtype=float)
        counts[f"{column}_negative"] = int((values < 0).sum())
        counts[f"{column}_zero"] = int((values == 0).sum())
    september = frame["utilization_bill_amt1"].to_numpy(dtype=float)
    counts["september_utilization_above_1"] = int(np.nansum(september > 1))
    counts["september_utilization_above_5"] = int(np.nansum(september > 5))
    counts["september_utilization_negative"] = int(np.nansum(september < 0))
    counts["september_utilization_undefined"] = int((~np.isfinite(september)).sum())
    for column, documented in (
        ("EDUCATION", {1, 2, 3, 4}),
        ("MARRIAGE", {1, 2, 3}),
        ("SEX", {1, 2}),
    ):
        values = frame[column].to_numpy(dtype=int)
        counts[f"{column}_undocumented"] = int((~np.isin(values, list(documented))).sum())
    status = frame.loc[:, list(REPAYMENT_STATUS)].to_numpy(dtype=int)
    documented_status = {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9}
    counts["repayment_unverified_code_cells"] = int(
        (~np.isin(status, list(documented_status))).sum()
    )
    counts["repayment_code_minus_2_cells"] = int((status == -2).sum())
    counts["repayment_code_0_cells"] = int((status == 0).sum())
    return counts


def _alignment(frame: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for index, payment in enumerate(PAYMENT_AMOUNTS):
        paid = frame[payment].to_numpy(dtype=float)
        same = frame[BILL_AMOUNTS[index]].to_numpy(dtype=float)
        rows.append(
            {
                "payment": payment,
                "statement": BILL_AMOUNTS[index],
                "alignment": "same month name",
                **_spearman(paid, same),
            }
        )
        if index + 1 < len(BILL_AMOUNTS):
            prior = frame[BILL_AMOUNTS[index + 1]].to_numpy(dtype=float)
            rows.append(
                {
                    "payment": payment,
                    "statement": BILL_AMOUNTS[index + 1],
                    "alignment": "previous statement",
                    **_spearman(paid, prior),
                }
            )
    return rows


def _spearman(x: np.ndarray, y: np.ndarray) -> dict[str, float | int]:
    finite = np.isfinite(x) & np.isfinite(y)
    rho, _p_value = stats.spearmanr(x[finite], y[finite])
    return {"n": int(finite.sum()), "spearman": float(rho)}


def _tests(frame: pd.DataFrame, outcome: np.ndarray) -> dict[str, list[dict[str, object]]]:
    families = {
        "repayment_status": [
            _categorical_test(outcome, frame[column].to_numpy(), column)
            for column in REPAYMENT_TESTS
        ],
        "audit_categorical": [
            _categorical_test(outcome, frame[column].to_numpy(), column)
            for column in AUDIT_CATEGORICAL_TESTS
        ],
        "financial_rank": [
            _rank_test(outcome, frame[column].to_numpy(dtype=float), column, position)
            for position, column in enumerate(FINANCIAL_RANK_VARIABLES)
        ],
        "financial_mean": [
            _mean_test(outcome, frame[column].to_numpy(dtype=float), column)
            for column in FINANCIAL_MEAN_VARIABLES
        ],
        "audit_rank": [
            _rank_test(outcome, frame[column].to_numpy(dtype=float), column, position)
            for position, column in enumerate(AUDIT_RANK_VARIABLES)
        ],
    }
    for records in families.values():
        q_values = benjamini_hochberg(
            [float(record["p_value"]) for record in records if record["computed"]]
        )
        q_index = 0
        for record in records:
            if record["computed"]:
                record["q_value"] = q_values[q_index]
                q_index += 1
            else:
                record["q_value"] = None
    return families


def _categorical_test(outcome: np.ndarray, groups: np.ndarray, name: str) -> dict[str, object]:
    result = chi_square_independence(outcome, groups, min_level_count=MIN_LEVEL_COUNT)
    result["variable"] = name
    result["family"] = "chi_square"
    return result


def _rank_test(
    outcome: np.ndarray, values: np.ndarray, name: str, position: int
) -> dict[str, object]:
    default = values[outcome == 1]
    other = values[outcome == 0]
    if np.isfinite(default).sum() == 0 or np.isfinite(other).sum() == 0:
        return {
            "variable": name,
            "computed": False,
            "reason": "one outcome group has no finite values",
        }
    test = mann_whitney(default, other)
    delta, low, high = cliffs_delta_interval(
        default,
        other,
        n_bootstrap=N_BOOTSTRAP,
        seed=DEFAULT_SEED + position,
    )
    return {
        "variable": name,
        "computed": True,
        "test": "mann_whitney",
        "p_value": test["p_value"],
        "u_statistic": test["u_statistic"],
        "n_default": test["n_x"],
        "n_non_default": test["n_y"],
        "cliffs_delta": delta,
        "cliffs_low": low,
        "cliffs_high": high,
        "delta_definition": "positive when default rows tend to have larger values than non-default rows",
    }


def _mean_test(outcome: np.ndarray, values: np.ndarray, name: str) -> dict[str, object]:
    default = values[outcome == 1]
    other = values[outcome == 0]
    result = welch_mean_difference(default, other)
    return {
        "variable": name,
        "computed": math.isfinite(result["p_value"]),
        "test": "welch",
        "p_value": result["p_value"],
        "difference_default_minus_non_default": result["difference"],
        "low": result["low"],
        "high": result["high"],
        "degrees_of_freedom": result["degrees_of_freedom"],
        "statistic": result["statistic"],
    }


def _spearman_with_default(frame: pd.DataFrame, outcome: np.ndarray) -> list[dict[str, object]]:
    rows = []
    for column in FINANCIAL_RANK_VARIABLES:
        values = frame[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        rho, _p_value = stats.spearmanr(values[finite], outcome[finite])
        rows.append(
            {"variable": column, "n": int(finite.sum()), "spearman_with_default": float(rho)}
        )
    return rows


def _information_values(frame: pd.DataFrame, outcome: np.ndarray) -> dict[str, object]:
    utilization = np.array(
        _utilization_bins(frame["utilization_bill_amt1"].to_numpy(dtype=float)), dtype=object
    )
    delinquency = np.array(
        _delinquency_bins(frame["delinquency_months"].to_numpy(dtype=int)), dtype=object
    )
    ratio = np.array(
        _ratio_bins(frame["payment_ratio_prior_sep"].to_numpy(dtype=float)), dtype=object
    )
    limit_groups, limit_edges = _quintile_groups(frame["LIMIT_BAL"].to_numpy(dtype=float))
    age_groups, age_edges = _quintile_groups(frame["AGE"].to_numpy(dtype=float))
    primary_specs = [
        ("most_recent_repayment_status", frame["PAY_0"].to_numpy()),
        ("september_utilization_prespecified", utilization),
        ("credit_limit_quintiles", limit_groups),
        ("documented_delinquency_months", delinquency),
        ("prior_statement_payment_ratio_september", ratio),
        ("PAY_2", frame["PAY_2"].to_numpy()),
        ("PAY_3", frame["PAY_3"].to_numpy()),
        ("PAY_4", frame["PAY_4"].to_numpy()),
        ("PAY_5", frame["PAY_5"].to_numpy()),
        ("PAY_6", frame["PAY_6"].to_numpy()),
    ]
    audit_specs = [
        ("SEX", frame["SEX"].to_numpy()),
        ("EDUCATION", frame["EDUCATION"].to_numpy()),
        ("MARRIAGE", frame["MARRIAGE"].to_numpy()),
        ("AGE_quintiles", age_groups),
    ]
    primary = [_iv_record(outcome, groups, name, 0.5) for name, groups in primary_specs]
    audit = [_iv_record(outcome, groups, name, 0.5) for name, groups in audit_specs]
    sensitivity = [
        _iv_record(outcome, frame["PAY_0"].to_numpy(), "most_recent_repayment_status", 1.0),
        _iv_record(
            outcome,
            _quintile_groups(frame["utilization_bill_amt1"].to_numpy(dtype=float))[0],
            "september_utilization_quintiles",
            0.5,
        ),
    ]
    return {
        "smoothing_primary": 0.5,
        "sign_convention": "positive WoE means a larger share of non-defaults than of defaults",
        "limit_quintile_edges_ntd": limit_edges,
        "age_quintile_edges_years": age_edges,
        "primary": primary,
        "audit_excluded_from_predictors": audit,
        "sensitivity": sensitivity,
    }


def _iv_record(
    outcome: np.ndarray, groups: np.ndarray, name: str, smoothing: float
) -> dict[str, object]:
    table = weight_of_evidence(outcome, groups, smoothing=smoothing)
    levels = []
    for row in table.itertuples(index=False):
        levels.append(
            {
                "level": _json_level(row.level),
                "n": int(row.n),
                "n_default": int(row.n_default),
                "n_non_default": int(row.n_non_default),
                "woe": float(row.woe),
                "iv_component": float(row.iv_component),
            }
        )
    return {
        "variable": name,
        "smoothing": smoothing,
        "information_value": information_value(table),
        "levels": levels,
    }


def _utilization_bins(values: np.ndarray) -> list[str]:
    labels = []
    for value in values:
        if not np.isfinite(value):
            labels.append("undefined")
        elif value < 0:
            labels.append("negative balance")
        elif value < 0.3:
            labels.append("0 to under 30%")
        elif value < 0.7:
            labels.append("30% to under 70%")
        elif value <= 1:
            labels.append("70% to 100%")
        else:
            labels.append("above the credit limit")
    return labels


def _ratio_bins(values: np.ndarray) -> list[str]:
    labels = []
    for value in values:
        if not np.isfinite(value):
            labels.append("undefined")
        elif value < 0:
            labels.append("negative ratio")
        elif value == 0:
            labels.append("zero payment")
        elif value < 0.5:
            labels.append("above 0 to under 0.5")
        elif value < 1:
            labels.append("0.5 to under 1")
        else:
            labels.append("at least 1")
    return labels


def _delinquency_bins(values: np.ndarray) -> list[str]:
    labels = []
    for value in values:
        if value <= 0:
            labels.append("0 documented delay months")
        elif value == 1:
            labels.append("1 documented delay month")
        elif value == 2:
            labels.append("2 documented delay months")
        else:
            labels.append("3 or more documented delay months")
    return labels


def _quintile_groups(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    labels = np.array(["undefined"] * len(values), dtype=object)
    finite = np.isfinite(values)
    if int(finite.sum()) < 5:
        return labels, []
    edges = np.unique(
        np.quantile(values[finite], [0, 0.2, 0.4, 0.6, 0.8, 1], method="linear").astype(float)
    )
    categories = pd.cut(values[finite], bins=edges, include_lowest=True, duplicates="drop")
    labels[finite] = np.array([str(value) for value in categories], dtype=object)
    return labels, [float(edge) for edge in edges]


def _label_for(column: str):
    def label(code: object) -> str:
        number = int(code)
        if column == "SEX":
            return {1: "male", 2: "female"}.get(number, f"unverified code {number}")
        if column == "EDUCATION":
            return {
                1: "graduate school",
                2: "university",
                3: "high school",
                4: "others",
            }.get(number, f"unverified code {number}")
        if column == "MARRIAGE":
            return {1: "married", 2: "single", 3: "others"}.get(number, f"unverified code {number}")
        documented = {
            -1: "pay duly",
            1: "delay 1 month",
            2: "delay 2 months",
            3: "delay 3 months",
            4: "delay 4 months",
            5: "delay 5 months",
            6: "delay 6 months",
            7: "delay 7 months",
            8: "delay 8 months",
            9: "delay 9 months or more",
        }
        return documented.get(number, f"unverified code {number}")

    return label


def _json_level(value: object) -> str | int | float:
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else str(value)
    return str(value)


def _level_sort(value: object) -> tuple[int, float, str]:
    try:
        return (0, float(value), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(value))
