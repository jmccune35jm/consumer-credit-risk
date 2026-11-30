"""Mathematical checks for the development-sample exploratory functions.

The constructed frames are not the credit-card book. The loader test checks
partition membership and does not summarize the default indicator.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from credit_risk.data.credit_cards import (
    BILL_AMOUNTS,
    DEMOGRAPHIC_FEATURES,
    PARTITION_ARTIFACT,
    PAYMENT_AMOUNTS,
    REPAYMENT_STATUS,
    TARGET_COLUMN,
    WORKBOOK_NAME,
)
from credit_risk.exceptions import LeakageError
from credit_risk.features.financial import (
    engineer_financial_features,
    information_value,
    repayment_summaries,
    utilization_matrix,
    weight_of_evidence,
)
from credit_risk.paths import artifacts_dir, data_raw_dir
from credit_risk.statistics.development import load_development_frame, restrict_to_development
from credit_risk.statistics.inference import (
    benjamini_hochberg,
    cliffs_delta,
    variance_inflation,
    wilson_interval,
)

Z95 = 1.959963984540054


def _account(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {TARGET_COLUMN: 0, "LIMIT_BAL": 10000}
    row.update({column: 0 for column in (*BILL_AMOUNTS, *PAYMENT_AMOUNTS, *REPAYMENT_STATUS)})
    row.update(overrides)
    return row


def test_wilson_interval_has_the_known_zero_and_center_cases() -> None:
    low, high = wilson_interval(0, 20, z=Z95)
    assert low == pytest.approx(0.0)
    assert high == pytest.approx(Z95**2 / (20 + Z95**2))
    low, high = wilson_interval(50, 100, z=Z95)
    assert (low + high) / 2 == pytest.approx(0.5)
    assert low < 0.5 < high
    low_n, high_n = wilson_interval(500, 1000, z=Z95)
    assert high_n - low_n < high - low


def test_benjamini_hochberg_matches_the_step_up_formula() -> None:
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.04, 0.04])


def test_weight_of_evidence_uses_the_non_default_sign_and_smoothing() -> None:
    table = weight_of_evidence([0, 0, 0, 1], ["a", "a", "a", "b"], smoothing=0.5)
    by_level = {row.level: row for row in table.itertuples(index=False)}
    assert by_level["a"].woe == pytest.approx(math.log((3.5 / 4) / (0.5 / 2)))
    assert by_level["b"].woe < 0 < by_level["a"].woe
    assert information_value(table) > 0
    assert np.isfinite(table["woe"]).all()


def test_financial_formulas_keep_undefined_ratios_and_negative_balances() -> None:
    frame = pd.DataFrame(
        [
            _account(
                LIMIT_BAL=10000,
                BILL_AMT1=5000,
                BILL_AMT2=100,
                PAY_AMT1=50,
                PAY_0=2,
                PAY_2=1,
                PAY_3=-1,
                PAY_4=0,
                PAY_5=-2,
                PAY_6=-1,
            ),
            _account(LIMIT_BAL=0, BILL_AMT1=-250, BILL_AMT2=0, PAY_AMT1=80),
            _account(LIMIT_BAL=1000, BILL_AMT1=-100, BILL_AMT2=-40, PAY_AMT1=10),
        ]
    )
    utilization = utilization_matrix(frame)
    assert utilization.loc[0, "utilization_bill_amt1"] == pytest.approx(0.5)
    assert math.isnan(utilization.loc[1, "utilization_bill_amt1"])
    assert utilization.loc[2, "utilization_bill_amt1"] == pytest.approx(-0.1)
    features = engineer_financial_features(frame)
    assert math.isnan(features.loc[1, "payment_ratio_prior_sep"])
    assert math.isnan(features.loc[2, "payment_ratio_prior_sep"])
    assert features.loc[0, "payment_ratio_prior_sep"] == pytest.approx(0.5)
    summaries = repayment_summaries(frame.iloc[[0]])
    assert int(summaries.loc[0, "delinquency_months"]) == 2
    assert int(summaries.loc[0, "duly_months"]) == 2
    assert int(summaries.loc[0, "unverified_status_months"]) == 2
    assert set(DEMOGRAPHIC_FEATURES).isdisjoint(features.columns)
    assert TARGET_COLUMN not in features.columns


def test_increasing_statements_have_a_positive_slope_toward_september() -> None:
    amounts = {column: value for value, column in enumerate(reversed(BILL_AMOUNTS), start=1)}
    frame = pd.DataFrame([_account(**amounts)])
    slope = float(engineer_financial_features(frame).loc[0, "bill_slope_ntd_per_month"])
    assert slope > 0


def test_exact_collinearity_is_reported_as_an_infinite_vif() -> None:
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0],
            "c": [1.0, 0.0, 1.0, 0.0, 1.0],
        }
    )
    result = variance_inflation(frame)
    status = {row["variable"]: row["status"] for row in result["factors"]}
    assert status["a"].startswith("infinite")
    assert status["b"].startswith("infinite")
    assert result["n_used"] == 5


def test_development_restriction_drops_other_partitions_before_any_summary() -> None:
    frame = pd.DataFrame({TARGET_COLUMN: [0, 0, 0, 1, 1]})
    development = restrict_to_development(frame, [0, 1, 2], [3], [4])
    assert development[TARGET_COLUMN].tolist() == [0, 0, 0]
    with pytest.raises(LeakageError):
        restrict_to_development(frame, [0, 1, 3], [3], [4])


def test_cliff_delta_is_positive_when_the_first_sample_is_larger() -> None:
    assert cliffs_delta(np.array([5.0, 6.0, 7.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)


def test_loader_returns_the_saved_development_indices_only() -> None:
    workbook = data_raw_dir() / WORKBOOK_NAME
    if not workbook.is_file():
        pytest.skip("untracked UCI workbook is not in this checkout")
    frame, meta = load_development_frame()
    payload = json.loads((artifacts_dir() / PARTITION_ARTIFACT).read_text(encoding="utf-8"))
    assert list(frame.index) == list(payload["development"])
    assert set(frame.index).isdisjoint(payload["calibration"])
    assert set(frame.index).isdisjoint(payload["holdout"])
    assert meta["n_development"] == 18000
    assert "calibration" not in frame.columns
