# Changelog

All notable changes to this project will be documented in this file.

## [v0.3.0] - 2026-12-30
### Added
- Structured code models (`analysis/code_models.py`: `SourceLocation`, `ParameterInfo`, `ImportInfo`, `CallInfo`, `FunctionInfo`, `ClassInfo`, `ParsedFile`, `ParseErrorInfo`, `ParseStatus`, `CodeStructureIndex`).
- Python AST parser (`analysis/ast_parser.py`: `PythonASTParser`) extracting functions, async functions, methods, classes, bases, decorators, docstrings, parameter kinds/defaults/annotations, imports, scope-isolated calls, and source locations.
- Repository-level `CodeStructureExtractor` integrating with `RepositoryScanner` and `RepositoryMetadata` with graceful handling of syntax errors, read errors, and unsupported languages.
- Unit and integration tests (`tests/test_ast_parser.py`).

## [v0.2.0] - 2026-12-29
### Added
- Structured repository metadata models (`analysis/models.py`: `FileCategory`, `FileInfo`, `RepositoryMetadata`).
- Repository scanner (`analysis/repository_scanner.py`) supporting local directories and safe ZIP archive extraction.
- Path-traversal (`PathTraversalError`) and corrupt-archive (`MalformedArchiveError`) protections.
- Programming language detection, source/test/config/dependency classification, and directory/extension/size exclusions.
- Unit tests for repository scanning (`tests/test_repository_scanner.py`).

## [v0.1.0] - 2026-12-28
### Added
- Initialized Git repository and Python virtual environment setup.
- Created modular project directory structure (`agents/`, `analysis/`, `ml/`, `execution/`, `backend/`, `frontend/`, `tests/`, `benchmarks/`, `configs/`, `examples/`, `docs/`).
- Added dependency and tool configuration (`requirements.txt`, `pyproject.toml`, `.gitignore`, `.env.example`).
- Implemented YAML + Pydantic environment-aware configuration (`configs/settings.py`, `configs/default.yaml`).
- Implemented centralized console and rotating file logging (`configs/logging_config.py`).
- Added initial foundation unit tests (`tests/test_foundation.py`).
- Added `README.md`, `CHANGELOG.md`, and `docs/DEVELOPMENT_STATUS.md`.
