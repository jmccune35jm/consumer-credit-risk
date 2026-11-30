"""Train-only fitting.

Every estimated transformation is a parameter. An imputation constant, a
rare-level map, a location and scale, and a weight-of-evidence table are
parameters even when they are computed before a regression routine is
called. Fitting them on validation or test rows uses those rows in the
model.

``TrainOnlyFit`` records the training indices after
``assert_training_indices`` accepts them. It does not estimate a credit
quantity. Concrete transformers belong to mathematical model development
and are not implemented.
"""

from collections.abc import Sequence
from typing import Self

from credit_risk.splits import IndexSplit, assert_training_indices

SCHEDULED_PHASE = "Mathematical model development"
IMPLEMENTATION_STATUS = "train_index_guard_only"


class TrainOnlyFit:
    """Base for estimators that may be fit only on the training partition.

    A later subclass overrides ``fit``, calls ``super().fit``, and only
    then estimates parameters. There is no ``transform`` method: no
    transformer has been defined.
    """

    def __init__(self) -> None:
        self._train_indices: tuple[int, ...] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._train_indices is not None

    @property
    def train_indices(self) -> tuple[int, ...]:
        if self._train_indices is None:
            raise RuntimeError("Call fit on training indices before reading them.")
        return self._train_indices

    def fit(self, train_indices: Sequence[int], split: IndexSplit) -> Self:
        self._train_indices = assert_training_indices(train_indices, split)
        return self


__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE", "TrainOnlyFit"]
