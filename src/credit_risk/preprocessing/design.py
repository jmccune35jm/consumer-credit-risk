"""Fold-wise design matrices for the credit-card models.

Location, scale, category levels, and imputation medians are estimated on
the rows passed to ``fit``. Those rows must be a subset of the development
partition. A level that appears only in a later prediction fold has no
column. That row stays in the sample and receives the reference-category
coding for the affected variable. Rows are not dropped.

Repayment codes are dummy indicators. The reference category is the
documented ``pay duly`` code, ``-1``, when that code is present in the
fitting rows. The integer order of the codes is not used as a regressor.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_risk.data.credit_cards import (
    DEMOGRAPHIC_FEATURES,
    ID_COLUMN,
    TARGET_COLUMN,
)
from credit_risk.splits import IndexSplit, assert_training_indices

PAY_REFERENCE = -1
FORBIDDEN_COLUMNS = frozenset({ID_COLUMN, TARGET_COLUMN, *DEMOGRAPHIC_FEATURES})

__all__ = ["PAY_REFERENCE", "DesignSpec", "FoldDesign"]


@dataclass(frozen=True)
class DesignSpec:
    """Columns that enter one specification. Demographics and the identifier are rejected."""

    name: str
    continuous: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    median_impute: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for column in (*self.continuous, *self.categorical, *self.median_impute):
            if column in FORBIDDEN_COLUMNS:
                raise ValueError(f"{column} is excluded from the primary design")
            if column in seen:
                raise ValueError(f"{column} is listed more than once")
            seen.add(column)
        if not seen:
            raise ValueError("a design needs at least one column")


class FoldDesign:
    """Standardize continuous columns and dummy-code categories from one fitting sample."""

    def __init__(self, spec: DesignSpec) -> None:
        self.spec = spec
        self._means: dict[str, float] = {}
        self._scales: dict[str, float] = {}
        self._medians: dict[str, float] = {}
        self._references: dict[str, int] = {}
        self._levels: dict[str, tuple[int, ...]] = {}
        self._columns: tuple[str, ...] = ()
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def columns(self) -> tuple[str, ...]:
        self._require_fit()
        return self._columns

    @property
    def references(self) -> dict[str, int]:
        self._require_fit()
        return dict(self._references)

    def fit(
        self,
        frame: pd.DataFrame,
        original_indices: Sequence[int],
        split: IndexSplit,
    ) -> FoldDesign:
        assert_training_indices(original_indices, split)
        if len(original_indices) != len(frame.index):
            raise ValueError("original_indices must align with the fitting frame")
        names: list[str] = []
        for column in self.spec.continuous:
            mean, scale = _location_scale(_numeric(frame, column))
            self._means[column] = mean
            self._scales[column] = scale
            names.append(column)
        for column in self.spec.median_impute:
            filled, median, mean, scale = _imputed_location(frame, column)
            self._medians[column] = median
            self._means[column] = mean
            self._scales[column] = scale
            names.extend((column, f"{column}_missing"))
            del filled
        for column in self.spec.categorical:
            codes = _codes(frame, column)
            reference = PAY_REFERENCE if PAY_REFERENCE in set(codes.tolist()) else int(codes.min())
            levels = tuple(
                int(level) for level in sorted(set(codes.tolist())) if level != reference
            )
            self._references[column] = reference
            self._levels[column] = levels
            names.extend(f"{column}={level}" for level in levels)
        self._columns = tuple(names)
        self._fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        self._require_fit()
        n_rows = len(frame.index)
        matrix = np.zeros((n_rows, len(self._columns)), dtype=float)
        cursor = 0
        for column in self.spec.continuous:
            matrix[:, cursor] = (_numeric(frame, column) - self._means[column]) / self._scales[
                column
            ]
            cursor += 1
        for column in self.spec.median_impute:
            raw = _numeric(frame, column)
            missing = ~np.isfinite(raw)
            filled = raw.copy()
            filled[missing] = self._medians[column]
            matrix[:, cursor] = (filled - self._means[column]) / self._scales[column]
            matrix[:, cursor + 1] = missing.astype(float)
            cursor += 2
        for column in self.spec.categorical:
            codes = _codes(frame, column)
            for offset, level in enumerate(self._levels[column]):
                matrix[:, cursor + offset] = (codes == level).astype(float)
            cursor += len(self._levels[column])
        return matrix

    def unseen_category_rows(self, frame: pd.DataFrame) -> dict[str, int]:
        """Count prediction rows whose category was absent from the fitting sample.

        The reference category is not unseen. A row that carries it is coded
        as the reference on purpose.
        """
        self._require_fit()
        counts: dict[str, int] = {}
        for column in self.spec.categorical:
            known = np.array([*self._levels[column], self._references[column]], dtype=int)
            codes = _codes(frame, column)
            counts[column] = int(np.count_nonzero(~np.isin(codes, known)))
        return counts

    def _require_fit(self) -> None:
        if not self._fitted:
            raise RuntimeError("fit the design before reading it")


def _numeric(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        raise KeyError(column)
    return frame[column].to_numpy(dtype=float, copy=True)


def _codes(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = _numeric(frame, column)
    if not np.isfinite(values).all():
        raise ValueError(f"{column} contains a non-finite category")
    if not np.all(values == np.trunc(values)):
        raise ValueError(f"{column} is not an integer category")
    return values.astype(int)


def _location_scale(values: np.ndarray) -> tuple[float, float]:
    if not np.isfinite(values).all():
        raise ValueError("a continuous column contains a non-finite value")
    mean = float(values.mean())
    scale = float(values.std(ddof=0))
    if scale < 1e-12:
        scale = 1.0
    return mean, scale


def _imputed_location(frame: pd.DataFrame, column: str) -> tuple[np.ndarray, float, float, float]:
    raw = _numeric(frame, column)
    observed = raw[np.isfinite(raw)]
    if observed.size == 0:
        raise ValueError(f"{column} has no finite training value to impute from")
    median = float(np.median(observed))
    if not math.isfinite(median):
        raise ValueError(f"{column} median is not finite")
    filled = raw.copy()
    filled[~np.isfinite(raw)] = median
    mean, scale = _location_scale(filled)
    return filled, median, mean, scale
