"""Raw dataset paths.

Phase 1 resolves a file name inside ``data/raw`` and refuses to invent a
table when the file is absent. It does not parse bytes, infer a schema, or
download anything.

The unit of observation, the decision-time field, the default definition,
and the list of columns known only after the decision are properties of a
particular dataset. They will be recorded from that dataset's
documentation during acquisition. They are not hardcoded here.
"""

from pathlib import Path

from credit_risk.paths import project_root


def resolve_raw_dataset(filename: str, *, root: Path | None = None) -> Path:
    """Return the path of one raw file without reading it.

    ``filename`` must be a single path segment. A missing file is an error,
    not an empty book. This function does not download or synthesize data.
    """
    if not isinstance(filename, str) or filename in {"", ".", ".."}:
        raise ValueError("filename must be a single name inside data/raw, not a path")
    if "/" in filename or "\\" in filename:
        raise ValueError("filename must be a single name inside data/raw, not a path")

    repository = project_root() if root is None else Path(root)
    raw_dir = (repository / "data" / "raw").resolve()
    requested = raw_dir / filename
    if requested.is_symlink():
        raise ValueError("raw dataset paths must not be symlinks")
    candidate = requested.resolve()
    if not candidate.is_relative_to(raw_dir):
        raise ValueError("dataset path escapes the raw data directory")
    if not candidate.exists():
        raise FileNotFoundError(
            f"No raw file named {filename!r} under {raw_dir}. "
            "This function does not download or synthesize datasets."
        )
    if not candidate.is_file():
        raise ValueError(f"{filename!r} is not a file")
    return candidate


__all__ = ["resolve_raw_dataset"]
