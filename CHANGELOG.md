# Changelog

All notable changes to this project will be documented in this file.

## [v0.5.0] - 2027-01-01
### Added
- NetworkX dependency graph builder (`analysis/dependency_graph.py`) with module, class, and function nodes and import, definition, and resolved call relationships.
- Deterministic caller/callee traversal, graph JSON export, unresolved reference diagnostics, and related-code expansion from semantic search results.
- Public dependency graph models and helpers exported through `analysis`.
- Phase 5 graph construction, relationship, traversal, export, and semantic search integration tests (`tests/test_dependency_graph.py`).

## [v0.4.0] - 2026-12-31
### Added
- Phase 4 ML dependencies in `requirements.txt` (`numpy`, `faiss-cpu`, `torch`, `transformers`).
- Search configuration section in `configs/default.yaml` and `SearchSettings` in `configs/settings.py` (with `EMBEDDING_MODEL_NAME` and `EMBEDDING_DEVICE` overrides).
- Embedding pipeline (`ml/embeddings.py`): `BaseEmbedder`, `CodeBERTEmbedder` (lazy-loaded Hugging Face encoder supporting `microsoft/codebert-base` and `microsoft/graphcodebert-base`), deterministic offline baseline `TokenHashEmbedder`, `l2_normalize`, `format_function_signature`, `format_function_for_embedding`, and `format_bug_report_query`.
- FAISS vector index and semantic retrieval (`analysis/code_indexer.py`: `SemanticCodeIndex`, `IndexedCodeChunk`, `SearchResult`) with exact cosine similarity (`IndexFlatIP`), deterministic tie-breaking, file/score filters, persistence (`save`/`load`), and validation error handling.
- Retrieval evaluation utilities (`ml/evaluation.py`: `RetrievalCase`, `RetrievalCaseResult`, `RetrievalEvaluationReport`, `evaluate_retrieval`).
- Unit and integration tests (`tests/test_semantic_search.py`).
- Configured `--capture=sys` in `pyproject.toml` to prevent Windows `faiss-cpu` DLL init failure (`0xc0000008`) under pytest's default `fd` capture.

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
