"""Temporal separation must keep a tied decision timestamp in one partition."""

import math

import pytest

from credit_risk.splits import (
    assert_label_integrity,
    chronological_split,
    grouped_split,
    time_separated_split,
)

TIED_CLOCK = (1, 1, 1, 2, 2, 3, 3, 3, 4)


def test_positional_cut_divides_a_tied_timestamp() -> None:
    split = chronological_split(len(TIED_CLOCK))
    with pytest.raises(ValueError, match="both"):
        assert_label_integrity(TIED_CLOCK, split)


def test_time_separated_split_keeps_each_timestamp_together() -> None:
    split = time_separated_split(TIED_CLOCK)
    assert split.train == (0, 1, 2, 3, 4)
    assert split.validation == (5, 6, 7)
    assert split.test == (8,)
    assert_label_integrity(TIED_CLOCK, split)


def test_oversized_timestamp_is_not_divided_to_hit_the_row_budget() -> None:
    timestamps = (0, 0, 0, 0, 1, 2)
    split = time_separated_split(timestamps)
    assert split.train == (0, 1, 2, 3)
    assert split.validation == (4,)
    assert split.test == (5,)
    assert_label_integrity(timestamps, split)


def test_fewer_than_three_distinct_timestamps_cannot_be_separated() -> None:
    with pytest.raises(ValueError, match="three distinct"):
        time_separated_split((1, 1, 2, 2, 2))


def test_missing_or_non_finite_timestamps_are_rejected() -> None:
    with pytest.raises(ValueError, match="missing"):
        time_separated_split((1, None, 2, 3))
    with pytest.raises(ValueError, match="non-finite"):
        time_separated_split((1, math.nan, 2, 3))


def test_grouped_split_does_not_divide_an_entity_and_repeats() -> None:
    entities = ("a", "a", "b", "b", "c", "d", "d")
    first = grouped_split(entities, seed=11)
    second = grouped_split(entities, seed=11)
    other = grouped_split(entities, seed=12)
    assert first == second
    assert first != other
    assert_label_integrity(entities, first)
    covered = first.train + first.validation + first.test
    assert sorted(covered) == list(range(len(entities)))


def test_two_entities_cannot_fill_three_partitions() -> None:
    with pytest.raises(ValueError, match="three distinct entities"):
        grouped_split(("a", "a", "b", "b", "b"))
