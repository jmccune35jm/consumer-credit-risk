"""Index assignment for development, calibration, and holdout.

``IndexSplit.train`` is the development sample. Model selection uses
cross-validation inside it. ``IndexSplit.validation`` is the calibration
sample. It is reserved for a calibrator and for the economic threshold.
``IndexSplit.test`` is the final holdout. It is used once, after the model,
the calibrator, and the threshold are frozen.

``time_separated_split`` is the chronological design when a decision
timestamp exists. Rows that share a timestamp stay in one partition.
``chronological_split`` only cuts a positional prefix. It can divide a
tied timestamp, so it is not a valid temporal split.

``grouped_split`` keeps every row of an entity in one partition. It is
the design when a clock is missing and an entity could otherwise fall on
both sides of a cut. It does not make the entities exchangeable.

``exchangeable_split`` is a seeded permutation of rows. It is appropriate
only when the observations are exchangeable. An absent timestamp is not
evidence of exchangeability.

A label-stratified split is not implemented. Stratification uses the
default indicator to build the partitions.

None of these functions reads features or labels. Ordering a chronological
split on the default indicator, or on any field realized after the
decision, puts the target into the design.

The default sizes are an uninitialized protocol, not a tuned allocation.
For ``n`` rows the development count is ``(n * 60) // 100``, the
calibration count is ``(n * 20) // 100``, and the remainder is holdout.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from credit_risk.config import DEFAULT_SEED, validate_seed
from credit_risk.exceptions import LeakageError

IMPLEMENTATION_STATUS = "implemented"
SCHEDULED_PHASE = "Repository initialization"


def _require_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def default_partition_sizes(n_rows: int) -> tuple[int, int, int]:
    """Return the default ``(n_train, n_validation, n_test)`` counts.

    The 60/20/20 shares are a protocol. They are not an optimal design,
    and they have not been tuned to a sample.
    """
    n_rows = _require_int(n_rows, name="n_rows")
    if n_rows < 3:
        raise ValueError(
            "n_rows must be at least 3 so train, validation, and test can all be non-empty"
        )
    n_train = (n_rows * 60) // 100
    n_validation = (n_rows * 20) // 100
    n_test = n_rows - n_train - n_validation
    if min(n_train, n_validation, n_test) < 1:
        raise ValueError(
            "n_rows is too small for a non-empty 60/20/20 partition; "
            "pass explicit counts once a sample size is known"
        )
    return n_train, n_validation, n_test


def _resolve_counts(
    n_rows: int,
    n_train: int | None,
    n_validation: int | None,
) -> tuple[int, int, int]:
    n_rows = _require_int(n_rows, name="n_rows")
    if n_rows < 3:
        raise ValueError(
            "n_rows must be at least 3 so train, validation, and test can all be non-empty"
        )
    if (n_train is None) ^ (n_validation is None):
        raise ValueError("pass both n_train and n_validation, or neither to use the default shares")
    if n_train is None or n_validation is None:
        return default_partition_sizes(n_rows)
    resolved_train = _require_int(n_train, name="n_train")
    resolved_validation = _require_int(n_validation, name="n_validation")
    n_test = n_rows - resolved_train - resolved_validation
    if min(resolved_train, resolved_validation, n_test) < 1:
        raise ValueError(
            "n_train, n_validation, and the implied test count must each be at least 1"
        )
    return resolved_train, resolved_validation, n_test


def _normalize_indices(indices: tuple[int, ...], *, name: str) -> tuple[int, ...]:
    if not isinstance(indices, tuple):
        raise TypeError(f"{name} must be a tuple of indices")
    if not indices:
        raise ValueError(f"{name} must be non-empty")
    normalized: list[int] = []
    for index in indices:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError(f"{name} must contain integers")
        as_int = int(index)
        if as_int < 0:
            raise ValueError(f"{name} must contain non-negative indices")
        normalized.append(as_int)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} contains duplicate indices")
    return tuple(normalized)


def _assert_disjoint(
    train: tuple[int, ...],
    validation: tuple[int, ...],
    test: tuple[int, ...],
) -> None:
    owners: dict[int, str] = {}
    named = (("train", train), ("validation", validation), ("test", test))
    for name, indices in named:
        for index in indices:
            previous = owners.get(index)
            if previous is not None:
                raise ValueError(
                    f"index {index} is in both {previous} and {name}; "
                    "train, validation, and test must be disjoint"
                )
            owners[index] = name


@dataclass(frozen=True)
class IndexSplit:
    """Disjoint development, calibration, and holdout index sets.

    ``train`` is the development sample. Parameters and model selection
    stay inside it. ``validation`` is the calibration sample. ``test`` is
    the final holdout.
    """

    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]

    def __post_init__(self) -> None:
        train = _normalize_indices(self.train, name="train")
        validation = _normalize_indices(self.validation, name="validation")
        test = _normalize_indices(self.test, name="test")
        _assert_disjoint(train, validation, test)
        object.__setattr__(self, "train", train)
        object.__setattr__(self, "validation", validation)
        object.__setattr__(self, "test", test)


def chronological_split(
    n_rows: int,
    *,
    n_train: int | None = None,
    n_validation: int | None = None,
) -> IndexSplit:
    """Cut a positional prefix. This does not enforce temporal separation.

    Index 0 is treated as the earliest row and index ``n_rows - 1`` as the
    latest. The function does not read a date. If two rows share a decision
    timestamp and the count boundary falls inside that tie, those rows are
    placed in different partitions. Use ``time_separated_split`` whenever
    temporal separation is required.
    """
    resolved_train, resolved_validation, _resolved_test = _resolve_counts(
        n_rows,
        n_train,
        n_validation,
    )
    indices = tuple(range(_require_int(n_rows, name="n_rows")))
    validation_end = resolved_train + resolved_validation
    return IndexSplit(
        train=indices[:resolved_train],
        validation=indices[resolved_train:validation_end],
        test=indices[validation_end:],
    )


def exchangeable_split(
    n_rows: int,
    *,
    n_train: int | None = None,
    n_validation: int | None = None,
    seed: int = DEFAULT_SEED,
) -> IndexSplit:
    """Assign rows by a seeded permutation.

    The permutation comes from a local NumPy ``Generator`` seeded by
    ``seed``. It does not consume the global NumPy random state. Indices
    inside each partition are stored in ascending order. That order is not
    a time order.

    The permutation stream is part of NumPy's versioned contract.
    Reproducing an assignment requires the NumPy version pinned in
    ``requirements.lock``, not merely any NumPy 2.x install.
    """
    resolved_train, resolved_validation, resolved_test = _resolve_counts(
        n_rows,
        n_train,
        n_validation,
    )
    validated_seed = validate_seed(seed)
    order = np.random.default_rng(validated_seed).permutation(_require_int(n_rows, name="n_rows"))
    positions = [int(index) for index in order]
    validation_end = resolved_train + resolved_validation
    train = tuple(sorted(positions[:resolved_train]))
    validation = tuple(sorted(positions[resolved_train:validation_end]))
    test = tuple(sorted(positions[validation_end:]))
    if len(test) != resolved_test:
        raise RuntimeError("exchangeable split did not cover every row")
    return IndexSplit(train=train, validation=validation, test=test)


def assert_training_indices(train_indices: Sequence[int], split: IndexSplit) -> tuple[int, ...]:
    """Return ``train_indices`` when they are a non-empty subset of ``split.train``.

    An empty set is rejected because an estimator with no rows is
    unidentified. Duplicate indices are rejected because repeating a row
    changes empirical frequencies relative to the distinct training rows.
    A genuine duplicate observation occupies two row positions; it is not
    the same index passed twice.

    Any index outside the training partition raises ``LeakageError``. A
    subset of the training indices is allowed, for example after a
    complete-case rule defined on the training fold alone.
    """
    if not isinstance(split, IndexSplit):
        raise TypeError("split must be an IndexSplit")
    if isinstance(train_indices, (str, bytes)):
        raise TypeError("train_indices must be a sequence of integers")
    try:
        raw = tuple(train_indices)
    except TypeError as exc:
        raise TypeError("train_indices must be a sequence of integers") from exc
    if not raw:
        raise ValueError("fit requires at least one training row")

    validated: list[int] = []
    for index in raw:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("train indices must be integers")
        as_int = int(index)
        if as_int < 0:
            raise ValueError("train indices must be non-negative")
        validated.append(as_int)
    if len(set(validated)) != len(validated):
        raise ValueError("train indices must be unique; a repeated index would reweight the fit")

    training = set(split.train)
    outside = [index for index in validated if index not in training]
    if outside:
        preview = ", ".join(str(index) for index in outside[:8])
        if len(outside) > 8:
            preview = f"{preview}, ..."
        raise LeakageError(
            "Refusing to fit on rows outside the development partition. "
            "The calibration partition is reserved for the calibrator and "
            "the decision threshold. The holdout is reserved for one final "
            f"evaluation. Out-of-development indices include {preview}."
        )
    return tuple(validated)


def assert_label_integrity(labels: Sequence[object], split: IndexSplit) -> None:
    """Raise if one label value appears in more than one partition.

    The label is a decision timestamp or an entity id. A label that appears
    in two partitions means the cut divided observations that the design
    required to stay together.
    """
    if not isinstance(split, IndexSplit):
        raise TypeError("split must be an IndexSplit")
    if isinstance(labels, (str, bytes)):
        raise TypeError("labels must be a sequence with one entry per row")
    try:
        sequence = tuple(labels)
    except TypeError as exc:
        raise TypeError("labels must be a sequence with one entry per row") from exc
    owners: dict[object, str] = {}
    named = (("train", split.train), ("validation", split.validation), ("test", split.test))
    for name, indices in named:
        for index in indices:
            if index >= len(sequence):
                raise IndexError(f"index {index} is outside the label sequence")
            label = sequence[index]
            previous = owners.get(label)
            if previous is not None and previous != name:
                raise ValueError(
                    f"label {label!r} is in both {previous} and {name}; "
                    "temporal or entity separation forbids that cut"
                )
            owners[label] = name


def _reject_unusable_label(label: object, *, name: str) -> None:
    if label is None:
        raise ValueError(f"{name} contains a missing value and cannot be grouped")
    if isinstance(label, bool):
        raise TypeError(f"{name} must not contain booleans")
    if isinstance(label, (float, np.floating)) and not np.isfinite(label):
        raise ValueError(f"{name} contains a non-finite value and cannot be grouped")


def _as_row_sequence(labels: Sequence[object], *, name: str) -> tuple[object, ...]:
    if isinstance(labels, (str, bytes)):
        raise TypeError(f"{name} must be a sequence with one entry per row")
    try:
        sequence = tuple(labels)
    except TypeError as exc:
        raise TypeError(f"{name} must be a sequence with one entry per row") from exc
    if len(sequence) < 3:
        raise ValueError(f"{name} needs at least 3 rows")
    return sequence


def _group_rows(sequence: tuple[object, ...], *, name: str) -> list[tuple[object, tuple[int, ...]]]:
    buckets: dict[object, list[int]] = {}
    order: list[object] = []
    for index, label in enumerate(sequence):
        _reject_unusable_label(label, name=name)
        try:
            hash(label)
        except TypeError as exc:
            raise TypeError(f"{name} values must be hashable") from exc
        if label not in buckets:
            buckets[label] = []
            order.append(label)
        buckets[label].append(index)
    return [(label, tuple(buckets[label])) for label in order]


def _choose_group_count(
    sizes: list[int],
    target: int,
    *,
    min_groups: int,
    max_groups: int,
) -> int:
    """Choose how many leading groups to take without splitting one.

    Among counts from ``min_groups`` through ``max_groups``, pick the
    cumulative row count closest to ``target``. An equal distance prefers
    the count that does not exceed ``target``. That choice keeps a later
    group out of the earlier partition when both cuts are equally close.
    """
    if min_groups > max_groups:
        raise ValueError("cannot keep every partition non-empty without splitting a group")
    best_key: tuple[int, int, int] | None = None
    best_count: int | None = None
    cumulative = 0
    for count in range(1, max_groups + 1):
        cumulative += sizes[count - 1]
        if count < min_groups:
            continue
        gap = abs(cumulative - target)
        undershoot = cumulative <= target
        key = (gap, 0 if undershoot else 1, -count if undershoot else count)
        if best_key is None or key < best_key:
            best_key = key
            best_count = count
    if best_count is None:
        raise ValueError("cannot keep every partition non-empty without splitting a group")
    return best_count


def _flatten_sorted(groups: list[tuple[int, ...]]) -> tuple[int, ...]:
    return tuple(sorted(index for group in groups for index in group))


def _split_ordered_groups(
    groups: list[tuple[int, ...]],
    *,
    n_train: int | None,
    n_validation: int | None,
) -> IndexSplit:
    n_rows = sum(len(group) for group in groups)
    resolved_train, resolved_validation, _resolved_test = _resolve_counts(
        n_rows,
        n_train,
        n_validation,
    )
    if len(groups) < 3:
        raise ValueError("separation requires at least three distinct groups")
    sizes = [len(group) for group in groups]
    development_groups = _choose_group_count(
        sizes,
        resolved_train,
        min_groups=1,
        max_groups=len(groups) - 2,
    )
    calibration_groups = _choose_group_count(
        sizes[development_groups:],
        resolved_validation,
        min_groups=1,
        max_groups=len(groups) - development_groups - 1,
    )
    development = groups[:development_groups]
    calibration = groups[development_groups : development_groups + calibration_groups]
    holdout = groups[development_groups + calibration_groups :]
    return IndexSplit(
        train=_flatten_sorted(development),
        validation=_flatten_sorted(calibration),
        test=_flatten_sorted(holdout),
    )


def time_separated_split(
    timestamps: Sequence[object],
    *,
    n_train: int | None = None,
    n_validation: int | None = None,
) -> IndexSplit:
    """Split on a decision clock without dividing a tied timestamp.

    Groups are ordered by the timestamp values themselves. ISO-8601 strings
    sort chronologically. An arbitrary string does not. Missing and
    non-finite timestamps are rejected because they have no place on the
    clock. Fewer than three distinct timestamps cannot support a
    development, calibration, and holdout cut.
    """
    sequence = _as_row_sequence(timestamps, name="timestamps")
    labeled = _group_rows(sequence, name="timestamps")
    ordered = [indices for _label, indices in sorted(labeled, key=lambda item: item[0])]
    if len(ordered) < 3:
        raise ValueError("temporal separation needs at least three distinct decision timestamps")
    split = _split_ordered_groups(ordered, n_train=n_train, n_validation=n_validation)
    assert_label_integrity(sequence, split)
    return split


def grouped_split(
    entity_ids: Sequence[object],
    *,
    n_train: int | None = None,
    n_validation: int | None = None,
    seed: int = DEFAULT_SEED,
) -> IndexSplit:
    """Keep every row of an entity inside one partition.

    Distinct entities are permuted with a local NumPy generator. The
    permutation is not evidence that the entities are exchangeable. It is
    the reproducible assignment used when no decision clock is available
    and a row-wise cut could place one entity on both sides. Reproducing
    the permutation requires the locked NumPy version.
    """
    sequence = _as_row_sequence(entity_ids, name="entity_ids")
    labeled = _group_rows(sequence, name="entity_ids")
    if len(labeled) < 3:
        raise ValueError("a grouped split needs at least three distinct entities")
    validated_seed = validate_seed(seed)
    order = np.random.default_rng(validated_seed).permutation(len(labeled))
    permuted = [labeled[int(position)][1] for position in order]
    split = _split_ordered_groups(permuted, n_train=n_train, n_validation=n_validation)
    assert_label_integrity(sequence, split)
    return split


__all__ = [
    "IMPLEMENTATION_STATUS",
    "SCHEDULED_PHASE",
    "IndexSplit",
    "LeakageError",
    "assert_label_integrity",
    "assert_training_indices",
    "chronological_split",
    "default_partition_sizes",
    "exchangeable_split",
    "grouped_split",
    "time_separated_split",
]
