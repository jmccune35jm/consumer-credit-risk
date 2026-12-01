"""Phase 1 exit checks for the repository itself.

These tests do not estimate a credit-risk quantity. They lock the layout,
the dependency pin, the leakage boundary, and the absence of data.
"""

import importlib
import importlib.util
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest

import credit_risk
from credit_risk.paths import project_root, require_repository_layout

EXPECTED_COMPONENTS = {
    "credit_risk.splits": ("Repository initialization", "implemented"),
    "credit_risk.paths": ("Repository initialization", "implemented"),
    "credit_risk.data": ("Dataset acquisition and validation", "structural_validation_only"),
    "credit_risk.preprocessing": ("Mathematical model development", "foldwise_design"),
    "credit_risk.features": ("Mathematical model development", "exploratory_candidates"),
    "credit_risk.statistics": ("Exploratory statistical analysis", "development_sample_only"),
    "credit_risk.models": ("Mathematical model development", "development_cross_validation"),
    "credit_risk.evaluation": ("Model evaluation and calibration", "development_oof_metrics"),
    "credit_risk.calibration": ("Model evaluation and calibration", "validation_calibration"),
    "credit_risk.economics": ("Economic decision optimization", "validation_economic_analysis"),
}

ROADMAP_PHASES = (
    "Repository initialization",
    "Dataset acquisition and validation",
    "Exploratory statistical analysis",
    "Mathematical model development",
    "Model evaluation and calibration",
    "Economic decision optimization",
    "Testing and documentation",
    "GitHub publication",
)

FORBIDDEN_SUFFIXES = {
    ".csv",
    ".tsv",
    ".parquet",
    ".feather",
    ".arrow",
    ".xlsx",
    ".xls",
    ".sas7bdat",
    ".joblib",
    ".pkl",
    ".pickle",
    ".onnx",
    ".h5",
    ".hdf5",
    ".rds",
}

IGNORED_PATHS = (
    ".env",
    "credentials.json",
    "nested/secrets.yaml",
    ".venv/pyvenv.cfg",
    "data/raw/applications.csv",
    "data/interim/cleaned.parquet",
    "data/processed/training.parquet",
    "artifacts/pd_model.joblib",
    "outputs/model.pkl",
    "notes.csv",
    "archive.zip",
    "notebooks/.ipynb_checkpoints/notes-checkpoint.ipynb",
    "src/credit_risk/__pycache__/config.cpython-312.pyc",
    ".pytest_cache/v/cache/nodeids",
    ".ruff_cache/CACHEDIR.TAG",
    ".DS_Store",
    "scratch.tmp",
)

TRACKED_PATHS = (
    "README.md",
    "pyproject.toml",
    "requirements.lock",
    "docs/roadmap.md",
    "src/credit_risk/splits.py",
    "tests/test_acceptance.py",
    "data/raw/.gitkeep",
    "data/interim/.gitkeep",
    "data/processed/.gitkeep",
    "artifacts/.gitkeep",
    "notebooks/.gitkeep",
    ".github/workflows/ci.yml",
    ".env.example",
)


def _is_ignored(root: Path, relative: str) -> bool:
    completed = subprocess.run(
        ["git", "check-ignore", "-q", "--", relative],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        return True
    if completed.returncode == 1:
        return False
    raise AssertionError(completed.stderr)


def _locked_version(lock_text: str, distribution: str) -> str:
    prefix = f"{distribution}=="
    for line in lock_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            token = stripped.split("\\", 1)[0].strip()
            token = token.split(";", 1)[0].strip()
            return token.removeprefix(prefix)
    raise AssertionError(f"{distribution} is not pinned in requirements.lock")


def test_runtime_is_cpython_3_12() -> None:
    assert sys.implementation.name == "cpython"
    assert sys.version_info[:2] == (3, 12)


def test_package_version_matches_pyproject(project_root: Path) -> None:
    project = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["name"] == "consumer-credit-risk"
    assert project["project"]["version"] == credit_risk.__version__ == "1.0.0"
    assert project["project"]["requires-python"] == ">=3.12,<3.13"


def test_package_metadata_declares_the_mit_license_and_no_maturity_classifier(
    project_root: Path,
) -> None:
    project = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = project["project"]
    assert declared["license"] == "MIT"
    assert declared["license-files"] == ["LICENSE"] and (project_root / "LICENSE").exists()
    # A development-status classifier would assert a maturity this research release does not claim.
    assert not any(c.startswith("Development Status") for c in declared["classifiers"])
    assert not any(c.startswith("License ::") for c in declared["classifiers"])
    assert "cost-sensitive decision optimization" in declared["description"]
    assert declared["urls"] == {
        "Repository": "https://github.com/jmccune35jm/consumer-credit-risk",
        "Issues": "https://github.com/jmccune35jm/consumer-credit-risk/issues",
    }


def test_readme_badge_points_at_the_ci_workflow_on_main(project_root: Path) -> None:
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    workflow = "https://github.com/jmccune35jm/consumer-credit-risk/actions/workflows/ci.yml"
    assert f"[![ci]({workflow}/badge.svg?branch=main)]({workflow})" in readme
    assert (project_root / ".github" / "workflows" / "ci.yml").exists()
    # Wording that would be wrong before or after the tag exists must not be in the final docs.
    notes = (project_root / "docs" / "release_notes_v1.0.0.md").read_text(encoding="utf-8")
    for text in (readme, notes):
        assert "Planned release" not in text and "has not been created" not in text


def test_pyproject_declares_phase1_dependencies(project_root: Path) -> None:
    project = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = project["project"]
    assert any(item.startswith("numpy") for item in declared["dependencies"])
    dev = declared["optional-dependencies"]["dev"]
    for name in ("pytest", "ruff", "setuptools", "wheel", "pip-tools"):
        assert any(item.startswith(name) for item in dev)


def test_python_version_file_pins_3_12_6(project_root: Path) -> None:
    assert (project_root / ".python-version").read_text(encoding="utf-8").strip() == "3.12.6"


def test_this_checkout_has_the_phase1_layout() -> None:
    assert require_repository_layout() == project_root()


def test_incomplete_layout_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing"):
        require_repository_layout(tmp_path)


def test_component_status_matches_the_roadmap() -> None:
    for module_name, (phase, status) in EXPECTED_COMPONENTS.items():
        module = importlib.import_module(module_name)
        assert phase == module.SCHEDULED_PHASE
        assert status == module.IMPLEMENTATION_STATUS


def test_roadmap_names_every_planned_phase(project_root: Path) -> None:
    roadmap = (project_root / "docs" / "roadmap.md").read_text(encoding="utf-8")
    for phase in ROADMAP_PHASES:
        assert phase in roadmap
    assert "awaiting human review" in roadmap


def test_dataset_files_are_ignored_rather_than_tracked(project_root: Path) -> None:
    excluded = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    offenders: list[str] = []
    for path in project_root.rglob("*"):
        if any(part in excluded for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in FORBIDDEN_SUFFIXES:
            relative = str(path.relative_to(project_root))
            if not _is_ignored(project_root, relative):
                offenders.append(relative)
    assert offenders == []


def test_library_code_does_not_import_notebooks_or_modeling_frameworks(project_root: Path) -> None:
    # The notebook file is written as JSON. Its schema key is not an import of nbformat.
    banned = (
        "import notebooks",
        "import nbformat",
        "from nbformat",
        "nbconvert",
        "import xgboost",
        "from xgboost",
        "lightgbm",
        "torch",
    )
    for path in (project_root / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for term in banned:
            assert term not in text, f"{path.name} contains {term}"


def test_unused_modeling_libraries_are_not_installed() -> None:
    assert importlib.util.find_spec("sklearn") is not None
    for name in ("xgboost", "lightgbm", "torch"):
        assert importlib.util.find_spec(name) is None


@pytest.mark.parametrize("relative", IGNORED_PATHS)
def test_gitignore_excludes_secrets_data_artifacts_and_scratch(
    project_root: Path, relative: str
) -> None:
    assert _is_ignored(project_root, relative)


@pytest.mark.parametrize("relative", TRACKED_PATHS)
def test_gitignore_keeps_source_docs_and_directory_markers(
    project_root: Path, relative: str
) -> None:
    assert not _is_ignored(project_root, relative)


def test_ci_installs_the_lockfile_and_runs_ruff_and_pytest(project_root: Path) -> None:
    workflow = (project_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    required = (
        # Actions are pinned to the commits of v7.0.1 and v7.1.0, which tags can move away from.
        "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
        "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0",
        'python-version: "3.12.6"',
        "python -m pip check",
        'CREDIT_RISK_MAX_WORKERS: "2"',
        'OMP_NUM_THREADS: "2"',
        "-ra",
        "requirements.lock",
        "--require-hashes",
        "--no-build-isolation",
        "python -m ruff check src tests",
        "python -m ruff format --check src tests",
        "python -m pytest",
        "contents: read",
        # A pinned image: CPython 3.12.6 is built for Ubuntu 24.04, not for every runner image.
        "runs-on: ubuntu-24.04",
        # Full history, because integrity checks verify historical checkpoints.
        "fetch-depth: 0",
    )
    for snippet in required:
        assert snippet in workflow
    assert "pull_request_target" not in workflow
    assert "ubuntu-latest" not in workflow  # it moved to 26.04, which has no CPython 3.12.6
    # No private credentials, no data download, no holdout scoring, no expensive experiment.
    for forbidden in (
        "secrets.",
        "credit_risk.data.credit_cards",
        "credit_risk.holdout",
        "credit_risk.models.report",
        "credit_risk.calibration.runner",
        "credit_risk.economics.runner",
    ):
        assert forbidden not in workflow, forbidden


def test_lockfile_contains_ubuntu_wheels_for_the_ci_interpreter(project_root: Path) -> None:
    """The CI job runs on ubuntu-24.04 with CPython 3.12.6.

    These digests were matched to the PyPI files
    ``numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl``,
    ``ruff-0.17.6-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl``,
    ``pytest-9.2.0-py3-none-any.whl``, and
    ``pandas-2.3.3-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl``,
    ``scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl``,
    ``statsmodels-0.14.6-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl``,
    ``matplotlib-3.11.2-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl``,
    and ``scikit_learn-1.9.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl``
    on 30 November 2026.
    """
    lock_text = (project_root / "requirements.lock").read_text(encoding="utf-8")
    ubuntu_digests = (
        "704d819265e5d1064d932968e9ee85fff2103ccc78c05b878c06943ba27b8507",
        "aa3b08254a732acba246891089a152c47c5733dc36b8ecb76ce8602f8326e5e4",
        "07acdcf88ec174f907dc01af70bf52d49b014bbab03faeeade31c96b18c2e588",
        "b3d11d2fda7eb164ef27ffc14b4fcab16a80e1ce67e9f57e19ec0afaf715ba89",
        "f55fa87b6c612ecd6b058f167c53231b1d14e412efe361d3d6e38b3631c73218",
        "19b58cf7474aa9e7e3b0771a66537148b2df9b5884fbf156096c0e6c1ff0469d",
        "df4f7784aca81a94f254c0a2767d592ee25f407e488f5fa7203e51093fb6ca27",
        "e5d7b18a5b9dca241a74695f3275fa4c895a9dadc72b3d8df5fa9d1083c9b83e",
    )
    for digest in ubuntu_digests:
        assert digest in lock_text


def test_lockfile_hashes_match_the_installed_tools(project_root: Path) -> None:
    lock_text = (project_root / "requirements.lock").read_text(encoding="utf-8")
    assert lock_text.count("--hash=sha256:") > 0
    assert "-e ." not in lock_text
    for distribution in (
        "numpy",
        "pandas",
        "pytest",
        "ruff",
        "xlrd",
        "scipy",
        "statsmodels",
        "matplotlib",
        "scikit-learn",
    ):
        assert version(distribution) == _locked_version(lock_text, distribution)
