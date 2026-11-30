"""Path resolution for raw files. No credit file is created in the repository."""

from pathlib import Path

import pytest

from credit_risk.data import resolve_raw_dataset


@pytest.mark.parametrize(
    "name",
    ["", ".", "..", "../README.md", "nested/file.csv", "a\\b.csv", None],
)
def test_rejects_names_that_are_not_a_single_file_segment(name: object) -> None:
    with pytest.raises(ValueError, match="single name"):
        resolve_raw_dataset(name)  # type: ignore[arg-type]


def test_missing_file_is_not_created(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="does not download or synthesize"):
        resolve_raw_dataset("applications.csv", root=tmp_path)
    assert list(raw.iterdir()) == []


def test_resolves_an_existing_file_without_reading_it(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    target = raw / "present.csv"
    target.write_bytes(b"")
    resolved = resolve_raw_dataset("present.csv", root=tmp_path)
    assert resolved == target.resolve()
    assert resolved.read_bytes() == b""


def test_rejects_a_symlink_inside_the_raw_directory(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"x")
    (raw / "linked.csv").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        resolve_raw_dataset("linked.csv", root=tmp_path)
