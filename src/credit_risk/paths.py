"""Repository locations.

Paths are resolved from the checkout that contains this package. That
resolution is valid for an editable install. Data and artifacts stay next
to the source tree and are not installed into ``site-packages``.
"""

from pathlib import Path

IMPLEMENTATION_STATUS = "implemented"
SCHEDULED_PHASE = "Repository initialization"

LAYOUT_DIRECTORIES: tuple[str, ...] = (
    "data/raw",
    "data/interim",
    "data/processed",
    "artifacts",
    "notebooks",
    "docs",
    "src/credit_risk/data",
    "src/credit_risk/preprocessing",
    "src/credit_risk/features",
    "src/credit_risk/statistics",
    "src/credit_risk/models",
    "src/credit_risk/evaluation",
    "src/credit_risk/calibration",
    "src/credit_risk/economics",
    "tests",
    ".github/workflows",
)


def project_root() -> Path:
    """Return the checkout root, identified by ``pyproject.toml``."""
    here = Path(__file__).resolve()
    for candidate in here.parents:
        marker = candidate / "pyproject.toml"
        package = candidate / "src" / "credit_risk" / "__init__.py"
        if marker.is_file() and package.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find the repository root. Expected pyproject.toml above "
        "src/credit_risk. Install the package in editable mode from this checkout."
    )


def data_raw_dir() -> Path:
    return project_root() / "data" / "raw"


def data_interim_dir() -> Path:
    return project_root() / "data" / "interim"


def data_processed_dir() -> Path:
    return project_root() / "data" / "processed"


def artifacts_dir() -> Path:
    return project_root() / "artifacts"


def notebooks_dir() -> Path:
    return project_root() / "notebooks"


def require_repository_layout(root: Path | None = None) -> Path:
    """Raise ``FileNotFoundError`` if a Phase 1 directory is missing."""
    resolved = project_root() if root is None else Path(root)
    missing = [relative for relative in LAYOUT_DIRECTORIES if not (resolved / relative).is_dir()]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(f"Repository layout is missing: {joined}")
    return resolved


__all__ = [
    "IMPLEMENTATION_STATUS",
    "LAYOUT_DIRECTORIES",
    "SCHEDULED_PHASE",
    "artifacts_dir",
    "data_interim_dir",
    "data_processed_dir",
    "data_raw_dir",
    "notebooks_dir",
    "project_root",
    "require_repository_layout",
]
