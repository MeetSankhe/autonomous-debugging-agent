"""Repository discovery, language detection, filtering, and safe archive extraction."""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from analysis.models import FileCategory, FileInfo, RepositoryMetadata
from configs.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "dist",
        "build",
        ".eggs",
        "site-packages",
        ".tox",
        ".nox",
        ".idea",
        ".vscode",
    }
)

DEFAULT_EXCLUDED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".pt",
        ".pth",
        ".safetensors",
        ".faiss",
        ".sqlite",
        ".db",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".pdf",
        ".whl",
        ".lock",
    }
)

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".go": "Go",
    ".rs": "Rust",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".hpp": "C++",
    ".cc": "C++",
    ".cs": "C#",
    ".rb": "Ruby",
    ".php": "PHP",
    ".sh": "Shell",
    ".bash": "Shell",
    ".ps1": "PowerShell",
    ".sql": "SQL",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".json": "JSON",
    ".toml": "TOML",
    ".ini": "INI",
    ".cfg": "Config",
    ".md": "Markdown",
    ".rst": "reStructuredText",
    ".txt": "Text",
    ".html": "HTML",
    ".css": "CSS",
}

SOURCE_LANGUAGES: frozenset[str] = frozenset(
    {
        "Python",
        "JavaScript",
        "TypeScript",
        "Java",
        "Go",
        "Rust",
        "C",
        "C++",
        "C#",
        "Ruby",
        "PHP",
        "Shell",
        "PowerShell",
        "SQL",
    }
)

DEPENDENCY_FILENAMES: frozenset[str] = frozenset(
    {
        "requirements.txt",
        "requirements-dev.txt",
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "pipfile",
        "poetry.lock",
        "environment.yml",
        "environment.yaml",
        "package.json",
        "cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
        "gemfile",
    }
)

CONFIG_FILENAMES: frozenset[str] = frozenset(
    {
        ".env.example",
        ".gitignore",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "pytest.ini",
        "ruff.toml",
        ".ruff.toml",
        ".flake8",
        "mypy.ini",
        ".pre-commit-config.yaml",
        "makefile",
        "tox.ini",
    }
)

CONFIG_EXTENSIONS: frozenset[str] = frozenset({".yaml", ".yml", ".toml", ".ini", ".cfg", ".json"})
DOC_EXTENSIONS: frozenset[str] = frozenset({".md", ".rst", ".txt"})


class RepositoryScannerError(Exception):
    """Base exception for repository scanner failures."""


class InvalidRepositoryError(RepositoryScannerError):
    """Raised when the repository path or type is invalid or inaccessible."""


class MalformedArchiveError(RepositoryScannerError):
    """Raised when a repository ZIP archive is corrupt or unreadable."""


class PathTraversalError(RepositoryScannerError):
    """Raised when an archive member attempts path traversal outside target root."""


def detect_language(path: Path) -> str:
    """Detect programming or markup language from file extension or name."""
    ext = path.suffix.lower()
    if ext in EXTENSION_LANGUAGE_MAP:
        return EXTENSION_LANGUAGE_MAP[ext]
    if path.name.lower() == "dockerfile":
        return "Docker"
    if path.name.lower() == "makefile":
        return "Makefile"
    return "Unknown"


def is_test_file(relative_path: Path) -> bool:
    """Determine whether a file is a test file based on path and naming conventions."""
    parts = [part.lower() for part in relative_path.parts]
    name = relative_path.name.lower()
    in_test_dir = any(part in {"test", "tests"} for part in parts[:-1])

    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py"):
        return True
    if any(name.endswith(suffix) for suffix in (".test.js", ".spec.js", ".test.ts", ".spec.ts")):
        return True
    if (
        in_test_dir
        and relative_path.suffix.lower() in {".py", ".js", ".ts"}
        and name != "__init__.py"
    ):
        return True
    return False


def classify_file(relative_path: Path, language: str) -> FileCategory:
    """Classify a repository file into source, test, config, dependency, doc, or other."""
    name_lower = relative_path.name.lower()
    ext_lower = relative_path.suffix.lower()

    if name_lower in DEPENDENCY_FILENAMES or (
        name_lower.startswith("requirements") and ext_lower == ".txt"
    ):
        return FileCategory.DEPENDENCY

    if is_test_file(relative_path):
        return FileCategory.TEST

    if name_lower in CONFIG_FILENAMES or ext_lower in CONFIG_EXTENSIONS:
        return FileCategory.CONFIG

    if ext_lower in DOC_EXTENSIONS:
        return FileCategory.DOCUMENTATION

    if language in SOURCE_LANGUAGES:
        return FileCategory.SOURCE

    return FileCategory.OTHER


def count_lines(file_path: Path) -> int:
    """Count lines in a text file safely, returning 0 if unreadable."""
    try:
        with file_path.open("r", encoding="utf-8", errors="replace") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return 0


def extract_zip_safely(archive_path: Path, destination_dir: Path) -> Path:
    """Extract a ZIP archive into destination_dir while blocking path traversal."""
    if not archive_path.is_file():
        raise InvalidRepositoryError(f"Archive path does not exist: {archive_path}")

    dest_root = destination_dir.resolve()
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                member_path = Path(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise PathTraversalError(
                        f"Unsafe archive entry detected: {member.filename}"
                    )
                resolved_target = (dest_root / member_path).resolve()
                if resolved_target != dest_root and dest_root not in resolved_target.parents:
                    raise PathTraversalError(
                        f"Archive entry escapes target directory: {member.filename}"
                    )
            zf.extractall(dest_root)
    except zipfile.BadZipFile as exc:
        raise MalformedArchiveError(f"Malformed ZIP archive: {archive_path}") from exc
    except OSError as exc:
        raise MalformedArchiveError(f"Failed to read ZIP archive {archive_path}: {exc}") from exc

    return dest_root


class RepositoryScanner:
    """Scans local directories or ZIP archives and produces structured metadata."""

    def __init__(
        self,
        excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
        excluded_extensions: frozenset[str] = DEFAULT_EXCLUDED_EXTENSIONS,
        max_file_size_bytes: int = 2 * 1024 * 1024,
    ) -> None:
        self.excluded_dirs = excluded_dirs
        self.excluded_extensions = excluded_extensions
        self.max_file_size_bytes = max_file_size_bytes

    def scan(self, target: str | Path, cleanup_extracted: bool = True) -> RepositoryMetadata:
        """Scan a local repository directory or ZIP archive."""
        target_path = Path(target)
        if not target_path.exists():
            raise InvalidRepositoryError(f"Repository path does not exist: {target_path}")

        if target_path.is_dir():
            return self.scan_directory(target_path)

        if target_path.is_file() and target_path.suffix.lower() == ".zip":
            return self.scan_zip(target_path, cleanup_extracted=cleanup_extracted)

        raise InvalidRepositoryError(
            f"Unsupported repository input (expected directory or .zip): {target_path}"
        )

    def scan_directory(
        self,
        directory: str | Path,
        source_type: str = "local_directory",
    ) -> RepositoryMetadata:
        """Scan a local directory and return structured RepositoryMetadata."""
        root = Path(directory).resolve()
        if not root.is_dir():
            raise InvalidRepositoryError(f"Directory does not exist: {root}")

        logger.info("Scanning repository directory: %s", root)
        discovered_files: list[FileInfo] = []
        language_counts: Counter[str] = Counter()
        source_language_counts: Counter[str] = Counter()
        source_files: list[str] = []
        test_files: list[str] = []
        config_files: list[str] = []
        dependency_files: list[str] = []
        errors: list[str] = []
        total_bytes = 0
        skipped_count = 0

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in self.excluded_dirs and not d.endswith(".egg-info")
            )
            current_dir = Path(dirpath)
            for filename in sorted(filenames):
                file_path = current_dir / filename
                ext_lower = file_path.suffix.lower()
                if ext_lower in self.excluded_extensions:
                    skipped_count += 1
                    continue

                try:
                    size_bytes = file_path.stat().st_size
                except OSError as exc:
                    errors.append(f"Cannot stat {file_path}: {exc}")
                    skipped_count += 1
                    continue

                if size_bytes > self.max_file_size_bytes:
                    skipped_count += 1
                    continue

                rel_path = file_path.relative_to(root)
                rel_posix = rel_path.as_posix()
                language = detect_language(file_path)
                category = classify_file(rel_path, language)
                line_count = count_lines(file_path)

                file_info = FileInfo(
                    relative_path=rel_posix,
                    absolute_path=str(file_path),
                    extension=ext_lower,
                    language=language,
                    category=category,
                    size_bytes=size_bytes,
                    line_count=line_count,
                )
                discovered_files.append(file_info)
                total_bytes += size_bytes

                if language != "Unknown":
                    language_counts[language] += 1
                    if category in {FileCategory.SOURCE, FileCategory.TEST}:
                        source_language_counts[language] += 1

                if category == FileCategory.SOURCE:
                    source_files.append(rel_posix)
                elif category == FileCategory.TEST:
                    test_files.append(rel_posix)
                elif category == FileCategory.CONFIG:
                    config_files.append(rel_posix)
                elif category == FileCategory.DEPENDENCY:
                    dependency_files.append(rel_posix)

        primary_language: str | None = None
        if source_language_counts:
            primary_language = source_language_counts.most_common(1)[0][0]
        elif language_counts:
            primary_language = language_counts.most_common(1)[0][0]

        metadata = RepositoryMetadata(
            root_path=str(root),
            source_type=source_type,
            total_files=len(discovered_files),
            total_bytes=total_bytes,
            skipped_files_count=skipped_count,
            languages=dict(sorted(language_counts.items())),
            primary_language=primary_language,
            source_files=source_files,
            test_files=test_files,
            config_files=config_files,
            dependency_files=dependency_files,
            files=discovered_files,
            errors=errors,
        )
        logger.info(
            "Scan complete: %d files (%d source, %d test, primary=%s)",
            metadata.total_files,
            len(source_files),
            len(test_files),
            primary_language,
        )
        return metadata

    def scan_zip(
        self,
        archive_path: str | Path,
        cleanup_extracted: bool = True,
    ) -> RepositoryMetadata:
        """Safely extract a ZIP archive and scan its contents."""
        archive = Path(archive_path).resolve()
        temp_dir = Path(tempfile.mkdtemp(prefix="repo_scan_"))
        try:
            extracted_root = extract_zip_safely(archive, temp_dir)
            metadata = self.scan_directory(extracted_root, source_type="zip_archive")
            if cleanup_extracted:
                metadata.root_path = str(archive)
            return metadata
        finally:
            if cleanup_extracted and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
