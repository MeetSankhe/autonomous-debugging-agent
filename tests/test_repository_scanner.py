"""Unit tests for Phase 2: Repository Scanner."""

import zipfile
from pathlib import Path

import pytest

from analysis import (
    FileCategory,
    InvalidRepositoryError,
    MalformedArchiveError,
    PathTraversalError,
    RepositoryMetadata,
    RepositoryScanner,
)


def _create_sample_repo(root: Path) -> Path:
    """Create a realistic sample Python repository structure."""
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / ".venv" / "Lib").mkdir(parents=True)
    (root / "src" / "__pycache__").mkdir()
    (root / "node_modules" / "pkg").mkdir(parents=True)

    (root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "app.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (root / "src" / "helper.py").write_text(
        "def greet(name: str) -> str:\n    return f'Hello, {name}'\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_app.py").write_text(
        "from src.app import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    (root / "requirements.txt").write_text("pytest>=8.0\npydantic>=2.7\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 'sample'\n", encoding="utf-8")
    (root / "config.yaml").write_text("debug: true\n", encoding="utf-8")
    (root / "README.md").write_text("# Sample Repo\n", encoding="utf-8")

    # Files that should be excluded
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / ".venv" / "Lib" / "site.py").write_text("# venv\n", encoding="utf-8")
    (root / "src" / "__pycache__" / "app.cpython-313.pyc").write_bytes(b"\x00\x01\x02")
    (root / "node_modules" / "pkg" / "index.js").write_text(
        "module.exports = {};\n", encoding="utf-8"
    )
    (root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    return root


def test_scan_valid_python_repository(tmp_path: Path) -> None:
    """Scanner should discover source, test, config, and dependency files accurately."""
    repo = _create_sample_repo(tmp_path / "sample_repo")
    scanner = RepositoryScanner()

    metadata = scanner.scan(repo)

    assert isinstance(metadata, RepositoryMetadata)
    assert metadata.source_type == "local_directory"
    assert metadata.primary_language == "Python"
    assert metadata.languages["Python"] == 4
    assert "src/app.py" in metadata.source_files
    assert "src/helper.py" in metadata.source_files
    assert "tests/test_app.py" in metadata.test_files
    assert "requirements.txt" in metadata.dependency_files
    assert "pyproject.toml" in metadata.dependency_files
    assert "config.yaml" in metadata.config_files
    assert metadata.skipped_files_count >= 1  # logo.png skipped by extension

    # Excluded directories must never appear
    all_paths = {f.relative_path for f in metadata.files}
    assert not any(p.startswith(".git/") for p in all_paths)
    assert not any(p.startswith(".venv/") for p in all_paths)
    assert not any("__pycache__" in p for p in all_paths)
    assert not any(p.startswith("node_modules/") for p in all_paths)

    app_info = next(f for f in metadata.files if f.relative_path == "src/app.py")
    assert app_info.category == FileCategory.SOURCE
    assert app_info.language == "Python"
    assert app_info.line_count == 2
    assert app_info.size_bytes > 0


def test_scan_skips_oversized_files(tmp_path: Path) -> None:
    """Files exceeding max_file_size_bytes should be skipped."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "small.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "large.py").write_text("x = 1\n" * 500, encoding="utf-8")

    scanner = RepositoryScanner(max_file_size_bytes=100)
    metadata = scanner.scan(repo)

    assert metadata.source_files == ["small.py"]
    assert metadata.skipped_files_count == 1


def test_scan_valid_zip_archive(tmp_path: Path) -> None:
    """Scanner should extract and scan a valid ZIP repository archive."""
    src_repo = _create_sample_repo(tmp_path / "src_repo")
    zip_path = tmp_path / "repo.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for file_path in src_repo.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src_repo))

    scanner = RepositoryScanner()
    metadata = scanner.scan(zip_path)

    assert metadata.source_type == "zip_archive"
    assert metadata.primary_language == "Python"
    assert "src/app.py" in metadata.source_files
    assert "tests/test_app.py" in metadata.test_files
    assert "requirements.txt" in metadata.dependency_files


def test_scan_malformed_zip_raises(tmp_path: Path) -> None:
    """Corrupt ZIP archives should raise MalformedArchiveError."""
    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_bytes(b"not a valid zip archive")

    scanner = RepositoryScanner()
    with pytest.raises(MalformedArchiveError):
        scanner.scan(bad_zip)


def test_scan_zip_path_traversal_raises(tmp_path: Path) -> None:
    """ZIP archives with '..' path traversal entries must be rejected."""
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.py", "print('pwned')\n")

    scanner = RepositoryScanner()
    with pytest.raises(PathTraversalError):
        scanner.scan(evil_zip)


def test_scan_invalid_paths_raise(tmp_path: Path) -> None:
    """Missing paths or unsupported file types should raise InvalidRepositoryError."""
    scanner = RepositoryScanner()

    with pytest.raises(InvalidRepositoryError):
        scanner.scan(tmp_path / "does_not_exist")

    plain_file = tmp_path / "notes.txt"
    plain_file.write_text("hello", encoding="utf-8")
    with pytest.raises(InvalidRepositoryError):
        scanner.scan(plain_file)
