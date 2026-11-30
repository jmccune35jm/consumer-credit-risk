"""The training-partition guard. Indices are synthetic positions, not a portfolio."""

import pytest

from credit_risk.exceptions import LeakageError
from credit_risk.preprocessing import TrainOnlyFit
from credit_risk.splits import assert_training_indices, chronological_split


@pytest.fixture
def split():
    return chronological_split(10)


def test_fit_accepts_the_training_partition_and_a_subset(split) -> None:
    model = TrainOnlyFit()
    returned = model.fit(split.train, split)
    assert returned is model
    assert model.is_fitted
    assert model.train_indices == split.train

    subset = TrainOnlyFit().fit((2, 0, 1), split)
    assert subset.train_indices == (2, 0, 1)


def test_fit_stores_indices_independently_of_the_caller_sequence(split) -> None:
    indices = [0, 1, 2]
    model = TrainOnlyFit().fit(indices, split)
    indices.append(9)
    assert model.train_indices == (0, 1, 2)


def test_refit_replaces_the_recorded_indices(split) -> None:
    model = TrainOnlyFit()
    model.fit((0, 1), split)
    model.fit((2, 3), split)
    assert model.train_indices == (2, 3)


def test_unfitted_estimator_does_not_invent_indices() -> None:
    model = TrainOnlyFit()
    assert model.is_fitted is False
    with pytest.raises(RuntimeError, match="before reading"):
        _ = model.train_indices


@pytest.mark.parametrize(
    "indices",
    [(6,), (9,), (0, 9), (6, 7), (8, 9)],
)
def test_fit_rejects_rows_outside_training(split, indices: tuple[int, ...]) -> None:
    with pytest.raises(LeakageError, match="development partition"):
        TrainOnlyFit().fit(indices, split)


def test_guard_rejects_empty_duplicate_and_non_integer_indices(split) -> None:
    with pytest.raises(ValueError, match="at least one"):
        assert_training_indices((), split)
    with pytest.raises(ValueError, match="unique"):
        assert_training_indices((0, 0), split)
    with pytest.raises(TypeError):
        assert_training_indices((0.0, 1.0), split)
    with pytest.raises(ValueError, match="non-negative"):
        assert_training_indices((-1, 0), split)
    with pytest.raises(TypeError):
        assert_training_indices("01", split)


def test_guard_requires_an_index_split(split) -> None:
    with pytest.raises(TypeError):
        assert_training_indices(split.train, split.train)
