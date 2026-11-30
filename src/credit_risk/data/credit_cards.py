"""UCI Default of Credit Card Clients, dataset 350.

The official workbook is read and checked. Rows are not dropped, imputed,
or recoded. Account identifiers are a grouping key for the partition.
A unique identifier is not evidence of a unique person.

The partition is written from the identifier column alone. This module
does not summarize the default indicator inside a partition.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import DEFAULT_SEED
from credit_risk.paths import artifacts_dir, data_raw_dir
from credit_risk.splits import IndexSplit, grouped_split

OFFICIAL_PAGE = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
DOI = "10.24432/C55S3H"
DATASET_ID = 350
ACQUIRED_ON = "2026-11-30"
ZIP_NAME = "default+of+credit+card+clients.zip"
WORKBOOK_NAME = "default of credit card clients.xls"
ZIP_SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
WORKBOOK_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"

ID_COLUMN = "ID"
TARGET_COLUMN = "default payment next month"
STATIC_FEATURES = ("LIMIT_BAL",)
DEMOGRAPHIC_FEATURES = ("SEX", "EDUCATION", "MARRIAGE", "AGE")
REPAYMENT_STATUS = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
BILL_AMOUNTS = (
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
)
PAYMENT_AMOUNTS = (
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
)
HISTORY_FEATURES = REPAYMENT_STATUS + BILL_AMOUNTS + PAYMENT_AMOUNTS
BASELINE_FEATURES = STATIC_FEATURES
EXPANDED_FEATURES = STATIC_FEATURES + HISTORY_FEATURES
COLUMNS = (ID_COLUMN, *STATIC_FEATURES, *DEMOGRAPHIC_FEATURES, *HISTORY_FEATURES, TARGET_COLUMN)
CODE_ROW = (
    None,
    "X1",
    "X2",
    "X3",
    "X4",
    "X5",
    "X6",
    "X7",
    "X8",
    "X9",
    "X10",
    "X11",
    "X12",
    "X13",
    "X14",
    "X15",
    "X16",
    "X17",
    "X18",
    "X19",
    "X20",
    "X21",
    "X22",
    "X23",
    "Y",
)

# Levels named on the UCI dataset page. Other integers are recorded, not recoded.
DOCUMENTED_LEVELS: dict[str, frozenset[int]] = {
    "SEX": frozenset({1, 2}),
    "EDUCATION": frozenset({1, 2, 3, 4}),
    "MARRIAGE": frozenset({1, 2, 3}),
}
DOCUMENTED_LEVELS.update(
    {name: frozenset({-1, 1, 2, 3, 4, 5, 6, 7, 8, 9}) for name in REPAYMENT_STATUS}
)
TARGET_LEVELS = frozenset({0, 1})

STATEMENT_MONTHS = {
    "PAY_0": "September 2005",
    "PAY_2": "August 2005",
    "PAY_3": "July 2005",
    "PAY_4": "June 2005",
    "PAY_5": "May 2005",
    "PAY_6": "April 2005",
    "BILL_AMT1": "September 2005",
    "BILL_AMT2": "August 2005",
    "BILL_AMT3": "July 2005",
    "BILL_AMT4": "June 2005",
    "BILL_AMT5": "May 2005",
    "BILL_AMT6": "April 2005",
    "PAY_AMT1": "September 2005",
    "PAY_AMT2": "August 2005",
    "PAY_AMT3": "July 2005",
    "PAY_AMT4": "June 2005",
    "PAY_AMT5": "May 2005",
    "PAY_AMT6": "April 2005",
}

PARTITION_ARTIFACT = "uci350_partition_indices.json"
STRUCTURAL_ARTIFACT = "uci350_structural_report.json"


@dataclass(frozen=True)
class StructuralReport:
    """Full-file checks. Counts are not broken out by partition."""

    n_rows: int
    columns: tuple[str, ...]
    null_counts: dict[str, int]
    duplicate_id_values: int
    rows_sharing_an_id: int
    extra_exact_duplicate_rows: int
    non_integral_counts: dict[str, int]
    undocumented_levels: dict[str, tuple[int, ...]]
    target_levels: tuple[int, ...]
    target_counts: dict[str, int]
    id_is_exactly_one_through_n: bool

    @property
    def ok(self) -> bool:
        required = set(COLUMNS)
        return set(self.columns) == required and sum(self.null_counts.values()) == 0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return bool(isinstance(value, str) and value.strip() == "")


def _python_int(value: object) -> int | None:
    if isinstance(value, bool) or _blank(value):
        return None
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        as_float = float(value)
        if as_float.is_integer():
            return int(as_float)
    return None


def acquire_raw_files(raw_dir: Path | None = None) -> tuple[Path, Path]:
    """Return the zip and the workbook, downloading only if the zip is absent.

    An existing file whose checksum differs from the recorded digest is left
    in place and rejected. The workbook bytes are not rewritten when they
    already match.
    """
    directory = data_raw_dir() if raw_dir is None else Path(raw_dir)
    directory.mkdir(parents=True, exist_ok=True)
    zip_path = directory / ZIP_NAME
    workbook_path = directory / WORKBOOK_NAME
    if not zip_path.is_file():
        temporary = directory / "uci350-download.tmp"
        request = urllib.request.Request(
            DOWNLOAD_URL, headers={"User-Agent": "consumer-credit-risk"}
        )
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            temporary.open("wb") as handle,
        ):
            handle.write(response.read())
        temporary.replace(zip_path)
    if sha256_file(zip_path) != ZIP_SHA256:
        raise ValueError(f"{zip_path.name} does not match the recorded SHA-256 {ZIP_SHA256}")
    if not workbook_path.is_file():
        _extract_workbook(zip_path, workbook_path)
    if sha256_file(workbook_path) != WORKBOOK_SHA256:
        raise ValueError(
            f"{workbook_path.name} does not match the recorded SHA-256 {WORKBOOK_SHA256}"
        )
    return zip_path, workbook_path


def _extract_workbook(zip_path: Path, workbook_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        if names != [WORKBOOK_NAME]:
            raise ValueError(f"unexpected zip members: {names}")
        workbook_path.write_bytes(archive.read(WORKBOOK_NAME))


def read_credit_card_table(path: Path) -> pd.DataFrame:
    """Return the data rows with the workbook's own column names.

    Row 1 of the sheet is the X1-Y code line. Row 2 is the names. Both are
    checked and then excluded from the returned frame. The file is not written.
    """
    raw = pd.read_excel(path, sheet_name="Data", header=None, engine="xlrd")
    if len(raw.index) < 3 or len(raw.columns) != len(COLUMNS):
        raise ValueError("workbook does not have the documented two header rows and 25 columns")
    observed_codes = tuple(None if _blank(value) else value for value in raw.iloc[0].tolist())
    observed_names = tuple(raw.iloc[1].tolist())
    if observed_codes != CODE_ROW:
        raise ValueError(f"code row was {observed_codes}, expected {CODE_ROW}")
    if observed_names != COLUMNS:
        raise ValueError(f"name row was {observed_names}, expected {COLUMNS}")
    frame = raw.iloc[2:].copy()
    frame.columns = pd.Index(COLUMNS)
    return frame.reset_index(drop=True)


def structural_report(frame: pd.DataFrame) -> StructuralReport:
    """Count keys, blanks, and codes on the whole table.

    The target tally is the full-file support of the indicator. It is not
    a rate inside the development, calibration, or holdout partition.
    """
    columns = tuple(str(column) for column in frame.columns)
    null_counts = {column: int(frame[column].map(_blank).sum()) for column in columns}
    id_values = (
        [_python_int(value) for value in frame[ID_COLUMN].tolist()] if ID_COLUMN in frame else []
    )
    id_counts = Counter(value for value in id_values if value is not None)
    duplicate_id_values = sum(1 for count in id_counts.values() if count > 1)
    rows_sharing_an_id = sum(count for count in id_counts.values() if count > 1)
    extra_exact_duplicate_rows = int(frame.duplicated(keep="first").sum())
    non_integral_counts = {
        column: sum(
            _python_int(value) is None and not _blank(value) for value in frame[column].tolist()
        )
        for column in columns
    }
    undocumented: dict[str, tuple[int, ...]] = {}
    for column, allowed in DOCUMENTED_LEVELS.items():
        if column not in frame:
            continue
        observed = {
            parsed
            for value in frame[column].tolist()
            if (parsed := _python_int(value)) is not None and parsed not in allowed
        }
        if observed:
            undocumented[column] = tuple(sorted(observed))
    target_counter: Counter[int] = Counter()
    if TARGET_COLUMN in frame:
        for value in frame[TARGET_COLUMN].tolist():
            parsed = _python_int(value)
            if parsed is not None:
                target_counter[parsed] += 1
    n_rows = len(frame.index)
    id_set = {value for value in id_values if value is not None}
    return StructuralReport(
        n_rows=n_rows,
        columns=columns,
        null_counts=null_counts,
        duplicate_id_values=duplicate_id_values,
        rows_sharing_an_id=rows_sharing_an_id,
        extra_exact_duplicate_rows=extra_exact_duplicate_rows,
        non_integral_counts={key: value for key, value in non_integral_counts.items() if value},
        undocumented_levels=undocumented,
        target_levels=tuple(sorted(target_counter)),
        target_counts={str(key): target_counter[key] for key in sorted(target_counter)},
        id_is_exactly_one_through_n=id_set == set(range(1, n_rows + 1))
        and len(id_values) == n_rows,
    )


def account_ids(frame: pd.DataFrame) -> tuple[int, ...]:
    """Return one integer identifier per row. Non-integral identifiers are an error."""
    parsed = tuple(_python_int(value) for value in frame[ID_COLUMN].tolist())
    if any(value is None for value in parsed):
        raise ValueError(
            "ID contains a blank or non-integral value, so the accounts were not partitioned"
        )
    return parsed


def partition_accounts(ids: Sequence[int], *, seed: int = DEFAULT_SEED) -> IndexSplit:
    """Assign accounts with ``grouped_split``.

    The identifier sequence is the only input. The default indicator is not
    an argument, so the cut cannot be stratified on the outcome.
    """
    return grouped_split(tuple(ids), seed=seed)


def write_partition_artifact(
    split: IndexSplit,
    path: Path,
    *,
    n_rows: int,
    workbook_sha256: str,
) -> None:
    """Write membership only. The artifact has no outcome field."""
    payload = {
        "dataset_id": DATASET_ID,
        "method": "grouped_split",
        "entity": ID_COLUMN,
        "seed": DEFAULT_SEED,
        "numpy": np.__version__,
        "workbook_sha256": workbook_sha256,
        "n_rows": n_rows,
        "n_development": len(split.train),
        "n_calibration": len(split.validation),
        "n_holdout": len(split.test),
        "development": list(split.train),
        "calibration": list(split.validation),
        "holdout": list(split.test),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_structural_artifact(report: StructuralReport, path: Path) -> None:
    payload: dict[str, object] = {
        "dataset_id": DATASET_ID,
        "n_rows": report.n_rows,
        "columns": list(report.columns),
        "null_counts": report.null_counts,
        "duplicate_id_values": report.duplicate_id_values,
        "rows_sharing_an_id": report.rows_sharing_an_id,
        "extra_exact_duplicate_rows": report.extra_exact_duplicate_rows,
        "non_integral_counts": report.non_integral_counts,
        "undocumented_levels": {
            key: list(value) for key, value in report.undocumented_levels.items()
        },
        "target_levels": list(report.target_levels),
        "target_counts": report.target_counts,
        "id_is_exactly_one_through_n": report.id_is_exactly_one_through_n,
        "partition_outcome_counts": None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    """Acquire, check, and partition. Prints sizes, not partition-level default rates."""
    _zip_path, workbook_path = acquire_raw_files()
    frame = read_credit_card_table(workbook_path)
    split = partition_accounts(account_ids(frame))
    artifact_root = artifacts_dir()
    write_partition_artifact(
        split,
        artifact_root / PARTITION_ARTIFACT,
        n_rows=len(frame.index),
        workbook_sha256=WORKBOOK_SHA256,
    )
    report = structural_report(frame)
    write_structural_artifact(report, artifact_root / STRUCTURAL_ARTIFACT)
    print(f"rows {report.n_rows}")
    print(f"columns {len(report.columns)}")
    print(f"nulls {sum(report.null_counts.values())}")
    print(f"duplicate_id_values {report.duplicate_id_values}")
    print(f"rows_sharing_an_id {report.rows_sharing_an_id}")
    print(f"extra_exact_duplicate_rows {report.extra_exact_duplicate_rows}")
    print(f"non_integral {report.non_integral_counts}")
    print(f"undocumented_levels {report.undocumented_levels}")
    print(f"target_levels {report.target_levels}")
    print(f"target_counts {report.target_counts}")
    print(f"id_is_exactly_one_through_n {report.id_is_exactly_one_through_n}")
    print(
        "partition_sizes "
        f"development {len(split.train)} calibration {len(split.validation)} holdout {len(split.test)}"
    )


if __name__ == "__main__":
    main()
