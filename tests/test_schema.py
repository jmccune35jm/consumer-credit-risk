"""Structural validation on constructed tables. These rows are not a credit book."""

from pathlib import Path

import pytest

from credit_risk.data.schema import (
    SchemaValidationError,
    require_valid,
    validate_delimited_table,
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_table_is_counted_and_not_rewritten(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "table.csv",
        "entity_id,outcome\nA,0\nB,1\nC,0\n",
    )
    before = path.read_bytes()
    report = require_valid(
        validate_delimited_table(
            path,
            required_columns=("entity_id", "outcome"),
            primary_key="entity_id",
            target_column="outcome",
            allowed_target_values=frozenset({"0", "1"}),
        )
    )
    assert report.n_rows == 3
    assert report.duplicate_key_count == 0
    assert report.target_counts == (("0", 2), ("1", 1))
    assert path.read_bytes() == before


def test_duplicate_keys_and_blank_fields_are_reported_without_deletion(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "table.csv",
        "entity_id,outcome,note\nA,0,\nA,1,x\n,0,y\n",
    )
    report = validate_delimited_table(
        path,
        required_columns=("entity_id", "outcome"),
        primary_key="entity_id",
        target_column="outcome",
        allowed_target_values=frozenset({"0", "1"}),
    )
    assert report.n_rows == 3
    assert report.duplicate_key_count == 1
    assert dict(report.missing_counts)["note"] == 1
    assert not report.ok
    with pytest.raises(SchemaValidationError, match="duplicate"):
        require_valid(report)
    assert path.read_text(encoding="utf-8").count("\n") == 4


def test_disallowed_target_text_is_kept_and_flagged(tmp_path: Path) -> None:
    path = _write(tmp_path / "table.csv", "entity_id,outcome\nA,0\nB,pending\n")
    report = validate_delimited_table(
        path,
        required_columns=("entity_id", "outcome"),
        primary_key="entity_id",
        target_column="outcome",
        allowed_target_values=frozenset({"0", "1"}),
    )
    assert report.target_counts == (("0", 1), ("pending", 1))
    assert any("pending" in error for error in report.errors)


def test_empty_file_has_no_header(tmp_path: Path) -> None:
    path = _write(tmp_path / "empty.csv", "")
    report = validate_delimited_table(
        path,
        required_columns=("entity_id",),
        primary_key="entity_id",
    )
    assert report.errors == ("table has no header",)
