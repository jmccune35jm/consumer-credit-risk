"""Properties of the index partitions. No credit sample is involved."""

import pytest

from credit_risk.config import DEFAULT_SEED
from credit_risk.splits import (
    IndexSplit,
    chronological_split,
    default_partition_sizes,
    exchangeable_split,
)


def _assert_cover(split: IndexSplit, n_rows: int, n_train: int, n_validation: int) -> None:
    assert len(split.train) == n_train
    assert len(split.validation) == n_validation
    assert len(split.test) == n_rows - n_train - n_validation
    combined = split.train + split.validation + split.test
    assert sorted(combined) == list(range(n_rows))
    assert len(set(combined)) == n_rows
    assert split.train == tuple(sorted(split.train))
    assert split.validation == tuple(sorted(split.validation))
    assert split.test == tuple(sorted(split.test))


def test_default_partition_sizes_use_integer_percentages() -> None:
    assert default_partition_sizes(10) == (6, 2, 2)
    assert default_partition_sizes(5) == (3, 1, 1)
    assert default_partition_sizes(100) == (60, 20, 20)


@pytest.mark.parametrize("n_rows", [1, 2, 3, 4])
def test_default_partition_rejects_sizes_that_empty_a_partition(n_rows: int) -> None:
    with pytest.raises(ValueError):
        default_partition_sizes(n_rows)


def test_chronological_split_keeps_time_order() -> None:
    split = chronological_split(10)
    assert split.train == (0, 1, 2, 3, 4, 5)
    assert split.validation == (6, 7)
    assert split.test == (8, 9)


def test_chronological_split_honors_explicit_counts() -> None:
    split = chronological_split(10, n_train=4, n_validation=3)
    assert split.train == (0, 1, 2, 3)
    assert split.validation == (4, 5, 6)
    assert split.test == (7, 8, 9)


def test_exchangeable_split_covers_every_row_without_overlap() -> None:
    split = exchangeable_split(50, seed=DEFAULT_SEED)
    _assert_cover(split, 50, 30, 10)


def test_exchangeable_split_is_determined_by_its_seed() -> None:
    first = exchangeable_split(40, seed=7)
    second = exchangeable_split(40, seed=7)
    other = exchangeable_split(40, seed=8)
    assert first == second
    assert first != other


def test_half_specified_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="both"):
        chronological_split(10, n_train=4)


def test_counts_that_empty_the_test_partition_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        chronological_split(10, n_train=9, n_validation=1)


def test_boolean_row_count_is_rejected() -> None:
    with pytest.raises(TypeError):
        chronological_split(True)


def test_index_split_rejects_overlap() -> None:
    with pytest.raises(ValueError, match="disjoint"):
        IndexSplit(train=(0, 1), validation=(1, 2), test=(3,))


def test_index_split_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        IndexSplit(train=(0, 0), validation=(1,), test=(2,))


def test_index_split_rejects_an_empty_partition() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        IndexSplit(train=(), validation=(1,), test=(2,))


def test_index_split_requires_tuples() -> None:
    with pytest.raises(TypeError):
        IndexSplit(train=[0], validation=(1,), test=(2,))
