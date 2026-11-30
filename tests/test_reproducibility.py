"""Seed control. These tests check reproducibility, not a fitted model."""

import os
import random

import numpy as np
import pytest

from credit_risk.config import DEFAULT_SEED, set_global_seed, validate_seed
from credit_risk.splits import chronological_split, exchangeable_split


def test_default_seed_is_the_project_identifier() -> None:
    assert DEFAULT_SEED == 20261130
    assert set_global_seed() == DEFAULT_SEED


def test_set_global_seed_records_pythonhashseed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    assert set_global_seed(99) == 99
    assert os.environ["PYTHONHASHSEED"] == "99"


def test_invalid_seed_does_not_replace_the_recorded_hashseed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "5")
    with pytest.raises(ValueError):
        set_global_seed(-1)
    assert os.environ["PYTHONHASHSEED"] == "5"


@pytest.mark.parametrize("seed", [True, False, 1.5, "1", -1, 2**32])
def test_illegal_seeds_are_rejected(seed: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        validate_seed(seed)  # type: ignore[arg-type]


def test_hashseed_bounds_are_accepted() -> None:
    assert validate_seed(0) == 0
    assert validate_seed(2**32 - 1) == 2**32 - 1
    assert validate_seed(np.int64(5)) == 5


def test_global_generators_repeat_under_the_same_seed() -> None:
    set_global_seed(123)
    numpy_first = np.random.random(5)
    python_first = [random.random() for _ in range(5)]
    set_global_seed(123)
    numpy_second = np.random.random(5)
    python_second = [random.random() for _ in range(5)]
    assert np.array_equal(numpy_first, numpy_second)
    assert python_first == python_second


def test_index_assignment_does_not_consume_the_global_generator() -> None:
    set_global_seed(3)
    expected = np.random.random(4)
    set_global_seed(3)
    chronological_split(25)
    exchangeable_split(25, seed=4)
    observed = np.random.random(4)
    assert np.array_equal(expected, observed)


def test_exchangeable_split_depends_on_its_argument_not_on_global_state() -> None:
    set_global_seed(1)
    first = exchangeable_split(80, seed=11)
    set_global_seed(2)
    second = exchangeable_split(80, seed=11)
    assert first == second
