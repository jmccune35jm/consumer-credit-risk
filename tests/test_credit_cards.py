"""Structural checks for the UCI credit-card table.

These tests use constructed rows or, when the untracked workbook is present,
the checksum and the partition sizes. They do not compute a default rate
inside a partition.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data.credit_cards import (
    BASELINE_FEATURES,
    DEMOGRAPHIC_FEATURES,
    EXPANDED_FEATURES,
    HISTORY_FEATURES,
    ID_COLUMN,
    TARGET_COLUMN,
    WORKBOOK_NAME,
    WORKBOOK_SHA256,
    account_ids,
    partition_accounts,
    read_credit_card_table,
    sha256_file,
    structural_report,
    write_partition_artifact,
)
from credit_risk.paths import data_raw_dir


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_primary_feature_sets_exclude_demographics() -> None:
    assert BASELINE_FEATURES == ("LIMIT_BAL",)
    assert set(BASELINE_FEATURES) <= set(EXPANDED_FEATURES)
    assert set(HISTORY_FEATURES) <= set(EXPANDED_FEATURES)
    assert set(DEMOGRAPHIC_FEATURES).isdisjoint(EXPANDED_FEATURES)
    assert "PAY_0" in HISTORY_FEATURES
    assert "BILL_AMT1" in HISTORY_FEATURES
    assert "PAY_AMT1" in HISTORY_FEATURES


def test_undocumented_codes_are_reported_and_rows_are_kept() -> None:
    frame = _frame(
        [
            {ID_COLUMN: 1, "EDUCATION": 1, "SEX": 1, "PAY_0": -1, TARGET_COLUMN: 0},
            {ID_COLUMN: 2, "EDUCATION": 0, "SEX": 2, "PAY_0": 0, TARGET_COLUMN: 1},
            {ID_COLUMN: 2, "EDUCATION": 5, "SEX": 3, "PAY_0": -2, TARGET_COLUMN: 1},
        ]
    )
    before = frame.copy()
    report = structural_report(frame)
    assert frame.equals(before)
    assert report.n_rows == 3
    assert report.undocumented_levels["EDUCATION"] == (0, 5)
    assert report.undocumented_levels["SEX"] == (3,)
    assert report.undocumented_levels["PAY_0"] == (-2, 0)
    assert report.duplicate_id_values == 1
    assert report.rows_sharing_an_id == 2
    assert report.target_levels == (0, 1)
    assert report.target_counts == {"0": 1, "1": 2}


def test_partition_uses_identifiers_only_and_repeats() -> None:
    ids = (1, 1, 2, 3, 4, 5)
    first = partition_accounts(ids, seed=11)
    second = partition_accounts(ids, seed=11)
    other = partition_accounts(ids, seed=12)
    assert first == second
    assert first != other
    assert set(first.train) | set(first.validation) | set(first.test) == set(range(6))
    assert set(first.train).isdisjoint(first.validation)
    assert set(first.train).isdisjoint(first.test)
    shared = {index for index, identifier in enumerate(ids) if identifier == 1}
    partitions = [set(first.train), set(first.validation), set(first.test)]
    assert sum(shared <= partition for partition in partitions) == 1


def test_partition_artifact_has_no_outcome(tmp_path: Path) -> None:
    split = partition_accounts((1, 2, 3, 4, 5), seed=3)
    path = tmp_path / "membership.json"
    write_partition_artifact(split, path, n_rows=5, workbook_sha256="abc")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert TARGET_COLUMN not in json.dumps(payload)
    assert "target_counts" not in payload
    assert payload["n_development"] + payload["n_calibration"] + payload["n_holdout"] == 5


def test_non_integral_identifier_is_not_partitioned() -> None:
    frame = _frame([{ID_COLUMN: 1.5}])
    with pytest.raises(ValueError, match="ID"):
        account_ids(frame)


def test_local_workbook_checksum_schema_and_partition_sizes() -> None:
    workbook = data_raw_dir() / WORKBOOK_NAME
    if not workbook.is_file():
        pytest.skip("untracked UCI workbook is not in this checkout")
    assert sha256_file(workbook) == WORKBOOK_SHA256
    frame = read_credit_card_table(workbook)
    report = structural_report(frame)
    split = partition_accounts(account_ids(frame))
    assert report.n_rows == 30000
    assert report.columns[-1] == TARGET_COLUMN
    assert sum(report.null_counts.values()) == 0
    assert report.duplicate_id_values == 0
    assert report.extra_exact_duplicate_rows == 0
    assert report.id_is_exactly_one_through_n
    assert "SEX" not in report.undocumented_levels
    assert report.undocumented_levels["EDUCATION"] == (0, 5, 6)
    assert report.undocumented_levels["MARRIAGE"] == (0,)
    assert report.undocumented_levels["PAY_0"] == (-2, 0)
    assert report.undocumented_levels["PAY_6"] == (-2, 0)
    pay_5 = {int(value) for value in frame["PAY_5"].tolist()}
    pay_6 = {int(value) for value in frame["PAY_6"].tolist()}
    assert 1 not in pay_5 and 1 not in pay_6
    assert 9 not in pay_5 and 9 not in pay_6
    assert report.target_levels == (0, 1)
    assert len(split.train) == 18000
    assert len(split.validation) == 6000
    assert len(split.test) == 6000
    assert set(split.train).isdisjoint(split.validation)
    assert set(split.validation).isdisjoint(split.test)
