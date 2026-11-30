"""Structural checks for a delimited table.

The checker counts rows, missing fields, duplicate keys, and target values.
It does not drop, impute, or rewrite observations. An empty field is the
only missing-value convention applied here. Sentinels such as a vendor's
placeholder code are left as ordinary values until a data dictionary
identifies them from the acquired file.
"""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_MAX_ROW_ERRORS = 20


class SchemaValidationError(ValueError):
    """The table was read and does not satisfy its declared contract."""


@dataclass(frozen=True)
class SchemaReport:
    """Counts produced by reading a table once, without altering it."""

    n_rows: int
    columns: tuple[str, ...]
    missing_counts: tuple[tuple[str, int], ...]
    duplicate_key_count: int
    target_counts: tuple[tuple[str, int], ...]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_delimited_table(
    path: Path,
    *,
    required_columns: tuple[str, ...],
    primary_key: str,
    target_column: str | None = None,
    allowed_target_values: frozenset[str] | None = None,
    delimiter: str = ",",
    encoding: str = "utf-8",
) -> SchemaReport:
    """Read ``path`` and report structure. The file is not modified.

    ``allowed_target_values`` are compared to the raw field text. Values
    are not cast. A violation is recorded in ``errors`` and the row is
    still counted.
    """
    source = Path(path)
    errors: list[str] = []
    with source.open(newline="", encoding=encoding) as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        try:
            header = next(reader)
        except StopIteration:
            report = SchemaReport(0, (), (), 0, (), ("table has no header",))
            return report
        columns = tuple(header)
        if len(columns) != len(set(columns)):
            errors.append("header contains duplicate column names")
        missing_required = [name for name in required_columns if name not in columns]
        if missing_required:
            errors.append("missing required columns: " + ", ".join(missing_required))
        if primary_key not in columns:
            errors.append(f"primary key {primary_key!r} is not in the header")
        if target_column is not None and target_column not in columns:
            errors.append(f"target column {target_column!r} is not in the header")

        index = {name: position for position, name in enumerate(columns)}
        missing = dict.fromkeys(columns, 0)
        keys: set[str] = set()
        duplicate_key_count = 0
        missing_key_count = 0
        target_counter: Counter[str] = Counter()
        n_rows = 0
        width = len(columns)
        row_errors = 0
        for row_number, row in enumerate(reader, start=2):
            n_rows += 1
            if len(row) != width:
                row_errors += 1
                if row_errors <= _MAX_ROW_ERRORS:
                    errors.append(f"row {row_number} has {len(row)} fields, header has {width}")
                continue
            for name, position in index.items():
                if row[position] == "":
                    missing[name] += 1
            if primary_key in index:
                key = row[index[primary_key]]
                if key == "":
                    missing_key_count += 1
                elif key in keys:
                    duplicate_key_count += 1
                else:
                    keys.add(key)
            if target_column is not None and target_column in index:
                observed = row[index[target_column]]
                target_counter[observed] += 1
                if allowed_target_values is not None and observed not in allowed_target_values:
                    row_errors += 1
                    if row_errors <= _MAX_ROW_ERRORS:
                        errors.append(f"row {row_number} has target value {observed!r}")
        if row_errors > _MAX_ROW_ERRORS:
            errors.append(f"{row_errors} row-level errors; the first {_MAX_ROW_ERRORS} are listed")

    if missing_key_count:
        errors.append(f"primary key contains {missing_key_count} missing values")
    if duplicate_key_count:
        errors.append(f"primary key has {duplicate_key_count} duplicate values")
    report = SchemaReport(
        n_rows=n_rows,
        columns=columns,
        missing_counts=tuple(missing.items()),
        duplicate_key_count=duplicate_key_count,
        target_counts=tuple(sorted(target_counter.items())),
        errors=tuple(errors),
    )
    return report


def require_valid(report: SchemaReport) -> SchemaReport:
    """Return ``report`` when it has no errors."""
    if not report.ok:
        raise SchemaValidationError("; ".join(report.errors))
    return report


__all__ = [
    "SchemaReport",
    "SchemaValidationError",
    "require_valid",
    "validate_delimited_table",
]
