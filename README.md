# Autonomous Software Debugging and Repair Agent

An AI-powered, multi-agent software debugging and repair system designed to analyze existing software repositories, investigate bug reports, generate targeted code patches, review proposed changes, and verify repairs through automated testing in an isolated environment.

---

## Problem Statement

Traditional software debugging requires developers to manually explore unfamiliar codebases, reproduce reported bugs, trace dependencies, locate faulty functions, write and review patches, and run regression tests. This project automates and coordinates these steps using static analysis, code understanding, machine learning, and specialized collaborating agents while keeping humans in control of final code changes.

---

## Current Implementation Status

**Phase 5 (Dependency and Call Graph — `v0.5.0`)** is currently implemented on top of Phases 1–4:
- **Phase 1 (Project Foundation):** Modular directory structure, dependency management (`requirements.txt`, `pyproject.toml`), YAML + Pydantic settings (`configs/settings.py`), centralized logging (`configs/logging_config.py`), and foundation tests.
- **Phase 2 (Repository Scanner):** Local directory and safe ZIP archive scanning (`analysis/repository_scanner.py`, `analysis/models.py`), path-traversal and malformed-archive protection, language detection, file categorization, and exclusions.
- **Phase 3 (Code Parsing and Understanding):** Python AST parsing (`analysis/ast_parser.py`, `analysis/code_models.py`) extracting functions, async functions, methods, classes, bases, decorators, docstrings, parameters, imports, call sites, and source locations into a searchable `CodeStructureIndex`.
- **Phase 4 (Semantic Code Search):** Pretrained code embedding interface (`ml/embeddings.py`: `CodeBERTEmbedder` supporting `microsoft/codebert-base` and `microsoft/graphcodebert-base`, plus deterministic offline baseline `TokenHashEmbedder`), FAISS `IndexFlatIP` vector index with persistence and deterministic tie-breaking (`analysis/code_indexer.py`: `SemanticCodeIndex`), retrieval evaluation metrics (`ml/evaluation.py`: Top-1, Top-k, MRR), search config (`configs/default.yaml`, `configs/settings.py`), and unit/integration tests (`tests/test_semantic_search.py`).
- **Phase 5 (Dependency and Call Graph):** NetworkX directed graph (`analysis/dependency_graph.py`) with module, class, and function nodes; import, definition, and resolved call edges; caller/callee traversal; semantic-search result expansion; stable JSON export; and diagnostics for unresolved imports and calls. The graph is built from the Phase 3 Python `CodeStructureIndex` and is covered by `tests/test_dependency_graph.py`.

> **Note:** Specialized agents, sandbox execution, the developer UI, and full benchmarking are planned across Phases 6–12 and are not yet implemented.

---

## Target Architecture Overview

The planned system coordinates six specialized agents via a centralized orchestrator:
1. **Orchestrator Agent** — Manages shared workflow state, retries, and execution order.
2. **Repository Analyst Agent** — Scans repositories, detects languages, and parses code structure.
3. **Bug Investigation Agent** — Combines semantic retrieval, stack traces, and dependency graphs to localize root causes.
4. **Patch Generation Agent** — Produces candidate unified diffs in temporary workspaces.
5. **Code Review Agent** — Runs static analysis and reviews diffs for scope and security.
6. **Testing and Verification Agent** — Executes tests in an isolated Docker sandbox.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PRD.md](docs/PRD.md), and [docs/TRD.md](docs/TRD.md) for full design details.

---

## Technology Stack (Planned & Initial)

- **Language:** Python 3.11+ (tested on Python 3.13 on Windows)
- **Configuration & Validation:** Pydantic, pydantic-settings, PyYAML, python-dotenv
- **Testing & Linting:** Pytest, Ruff
- **Core Stack:** NetworkX, PyTorch, Hugging Face Transformers (CodeBERT/GraphCodeBERT), FAISS. Planned components include LangGraph, Tree-sitter, Docker, FastAPI, Streamlit, and SQLite.

---

## Installation (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template (optional)
Copy-Item .env.example .env
```

---

## Running Tests & Linting

```powershell
# Run unit tests
.\.venv\Scripts\python.exe -m pytest

# Run linter
.\.venv\Scripts\python.exe -m ruff check .
```

---

## Project Documentation

- [Product Requirements Document (PRD)](docs/PRD.md)
- [Technical Requirements Document (TRD)](docs/TRD.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md)
- [Development Status](docs/DEVELOPMENT_STATUS.md)
- [Changelog](CHANGELOG.md)

---

## Limitations (Current Phase)

- Phases 1–5 (foundation, repository scanner, Python AST code parser, semantic code search, and dependency/call graph) are implemented.
- Non-Python AST/Tree-sitter parsing is not yet implemented (non-Python files are marked `unsupported`).
- Pretrained `microsoft/codebert-base` weights have not yet been downloaded or benchmarked live in this environment; unit tests verify `CodeBERTEmbedder` with a deterministic encoder stub and verify FAISS end-to-end retrieval with the `TokenHashEmbedder` lexical baseline.
- The graph resolves static relationships found in Python AST data. Dynamic dispatch, runtime imports, and external or ambiguous symbols remain unresolved diagnostics.
- Agent workflows, Docker sandboxing, and UI are not yet implemented.

---

## Development Roadmap

1. **Phase 1:** Project Foundation (`v0.1.0`) — *Completed*
2. **Phase 2:** Repository Scanner (`v0.2.0`) — *Completed*
3. **Phase 3:** Code Parsing and Understanding (`v0.3.0`) — *Completed*
4. **Phase 4:** Semantic Code Search (`v0.4.0`) — *Completed*
5. **Phase 5:** Dependency and Call Graph (`v0.5.0`) — *Completed*
6. **Phase 6:** Bug Investigation Agent (`v0.6.0`)
7. **Phase 7:** Patch Generation Agent (`v0.7.0`)
8. **Phase 8:** Code Review Agent (`v0.8.0`)
9. **Phase 9:** Testing and Sandbox Execution (`v0.9.0`)
10. **Phase 10:** Multi-Agent Orchestration (`v1.0.0`)
11. **Phase 11:** Developer Interface and Human Approval (`v1.1.0`)
12. **Phase 12:** Benchmarking and Final Release (`v1.2.0`)
