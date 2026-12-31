"""FAISS-backed semantic code index and similarity search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from analysis.code_models import CodeStructureIndex, FunctionInfo
from configs.logging_config import get_logger
from ml.embeddings import (
    BaseEmbedder,
    format_bug_report_query,
    format_function_for_embedding,
    format_function_signature,
    l2_normalize,
)

logger = get_logger(__name__)

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


class CodeIndexError(Exception):
    """Base exception for semantic code index errors."""


class EmptyIndexError(CodeIndexError):
    """Raised when searching an index that contains no code embeddings."""


class IndexPersistenceError(CodeIndexError):
    """Raised when saving or loading a persisted code index fails."""


class IndexedCodeChunk(BaseModel):
    """Metadata stored alongside each indexed function embedding vector."""

    chunk_id: int = Field(ge=0)
    file_path: str
    qualified_name: str
    name: str
    is_method: bool = False
    parent_class: str | None = None
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    signature: str
    docstring: str | None = None
    text_preview: str = ""


class SearchResult(BaseModel):
    """Ranked semantic search result pointing to a function or method."""

    rank: int = Field(ge=1)
    score: float
    file_path: str
    qualified_name: str
    name: str
    is_method: bool = False
    parent_class: str | None = None
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    signature: str
    docstring: str | None = None
    text_preview: str = ""


def _import_faiss() -> Any:
    """Import faiss lazily with a clear error message if unavailable."""
    try:
        import faiss
    except ImportError as exc:
        raise CodeIndexError(
            "faiss-cpu is required for SemanticCodeIndex. Install it via requirements.txt."
        ) from exc
    return faiss


def _is_test_path(file_path: str) -> bool:
    """Return True if a normalized repository path appears to be a test file."""
    parts = [p.lower() for p in file_path.replace("\\", "/").split("/")]
    name = parts[-1] if parts else ""
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py"):
        return True
    return any(part in {"test", "tests"} for part in parts[:-1])


class SemanticCodeIndex:
    """Vector index mapping function-level code embeddings to source locations."""

    def __init__(self, embedder: BaseEmbedder) -> None:
        self.embedder = embedder
        self._index: Any | None = None
        self._dimension: int | None = None
        self._chunks: list[IndexedCodeChunk] = []

    @property
    def size(self) -> int:
        """Number of indexed code chunks."""
        return len(self._chunks)

    @property
    def dimension(self) -> int | None:
        """Embedding vector dimensionality of the current index."""
        return self._dimension

    @property
    def chunks(self) -> list[IndexedCodeChunk]:
        """Return a copy of indexed chunk metadata."""
        return list(self._chunks)

    def _ensure_index(self, dimension: int) -> Any:
        if dimension <= 0:
            raise CodeIndexError(f"Embedding dimension must be positive, got {dimension}.")
        if self._index is None:
            faiss = _import_faiss()
            self._index = faiss.IndexFlatIP(dimension)
            self._dimension = dimension
        elif self._dimension != dimension:
            raise CodeIndexError(
                f"Embedding dimension mismatch: index expects {self._dimension}, got {dimension}."
            )
        return self._index

    def index_functions(
        self,
        functions: list[FunctionInfo],
        include_docstring: bool = True,
        max_source_chars: int = 2000,
    ) -> int:
        """Embed and add a list of FunctionInfo entries into the FAISS index."""
        if not functions:
            return 0

        texts = [
            format_function_for_embedding(
                func,
                include_docstring=include_docstring,
                max_source_chars=max_source_chars,
            )
            for func in functions
        ]
        vectors = self.embedder.embed_texts(texts)
        if vectors.ndim != 2 or vectors.shape[0] != len(functions):
            raise CodeIndexError(
                f"Expected embeddings shape ({len(functions)}, dim), got {vectors.shape}."
            )

        normalized = np.ascontiguousarray(l2_normalize(vectors), dtype=np.float32)
        index = self._ensure_index(int(normalized.shape[1]))
        start_id = len(self._chunks)

        new_chunks: list[IndexedCodeChunk] = []
        for offset, (func, text) in enumerate(zip(functions, texts)):
            preview = text[:300].strip()
            new_chunks.append(
                IndexedCodeChunk(
                    chunk_id=start_id + offset,
                    file_path=func.location.file_path.replace("\\", "/"),
                    qualified_name=func.qualified_name,
                    name=func.name,
                    is_method=func.is_method,
                    parent_class=func.parent_class,
                    start_line=func.location.start_line,
                    end_line=func.location.end_line,
                    signature=format_function_signature(func),
                    docstring=func.docstring,
                    text_preview=preview,
                )
            )

        index.add(normalized)
        self._chunks.extend(new_chunks)
        logger.info(
            "Indexed %d functions with model '%s' (total=%d, dim=%d)",
            len(new_chunks),
            self.embedder.model_name,
            len(self._chunks),
            self._dimension,
        )
        return len(new_chunks)

    def index_code_structure(
        self,
        code_index: CodeStructureIndex,
        include_tests: bool = False,
        include_docstring: bool = True,
        max_source_chars: int = 2000,
    ) -> int:
        """Index all functions extracted in a Phase 3 CodeStructureIndex."""
        functions = [
            func
            for func in code_index.all_functions()
            if include_tests or not _is_test_path(func.location.file_path)
        ]
        # Deterministic ordering ensures repeatable chunk IDs and tie-breaking.
        functions.sort(
            key=lambda f: (
                f.location.file_path,
                f.location.start_line,
                f.qualified_name,
            )
        )
        return self.index_functions(
            functions,
            include_docstring=include_docstring,
            max_source_chars=max_source_chars,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        stack_trace: str | None = None,
        error_type: str | None = None,
        file_filter: str | None = None,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        """Retrieve ranked functions semantically similar to a bug query."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self._index is None or not self._chunks:
            raise EmptyIndexError("Cannot search an empty SemanticCodeIndex.")

        formatted_query = format_bug_report_query(
            description=query,
            stack_trace=stack_trace,
            error_type=error_type,
        )
        query_vec = self.embedder.embed_query(formatted_query)
        query_vec = np.ascontiguousarray(
            l2_normalize(query_vec.reshape(1, -1)),
            dtype=np.float32,
        )
        if self._dimension is not None and query_vec.shape[1] != self._dimension:
            raise CodeIndexError(
                f"Query embedding dimension mismatch: index expects {self._dimension}, "
                f"got {query_vec.shape[1]}."
            )

        # Search all vectors when filtering so valid matches aren't prematurely truncated.
        search_k = len(self._chunks) if (file_filter or min_score is not None) else min(
            top_k, len(self._chunks)
        )
        scores, indices = self._index.search(query_vec, search_k)

        normalized_filter = (
            file_filter.replace("\\", "/") if file_filter is not None else None
        )
        candidates: list[tuple[float, IndexedCodeChunk]] = []
        for raw_score, raw_idx in zip(scores[0], indices[0]):
            if raw_idx < 0 or raw_idx >= len(self._chunks):
                continue
            score = float(raw_score)
            chunk = self._chunks[int(raw_idx)]
            if normalized_filter is not None and normalized_filter not in chunk.file_path:
                continue
            if min_score is not None and score < min_score:
                continue
            candidates.append((score, chunk))

        # Deterministic tie-breaking for repeatable rankings across runs.
        candidates.sort(
            key=lambda item: (
                -round(item[0], 6),
                item[1].file_path,
                item[1].start_line,
                item[1].qualified_name,
            )
        )

        results: list[SearchResult] = []
        for rank, (score, chunk) in enumerate(candidates[:top_k], start=1):
            results.append(
                SearchResult(
                    rank=rank,
                    score=score,
                    file_path=chunk.file_path,
                    qualified_name=chunk.qualified_name,
                    name=chunk.name,
                    is_method=chunk.is_method,
                    parent_class=chunk.parent_class,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    signature=chunk.signature,
                    docstring=chunk.docstring,
                    text_preview=chunk.text_preview,
                )
            )
        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and chunk metadata to a local directory."""
        if self._index is None or self._dimension is None:
            raise EmptyIndexError("Cannot save an empty SemanticCodeIndex.")
        faiss = _import_faiss()
        target_dir = Path(directory)
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(target_dir / INDEX_FILENAME))
            payload = {
                "model_name": self.embedder.model_name,
                "dimension": self._dimension,
                "chunks": [chunk.model_dump() for chunk in self._chunks],
            }
            (target_dir / METADATA_FILENAME).write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            raise IndexPersistenceError(
                f"Failed to save semantic code index to '{target_dir}': {exc}"
            ) from exc

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedder: BaseEmbedder,
    ) -> SemanticCodeIndex:
        """Load a persisted FAISS index and metadata from disk."""
        faiss = _import_faiss()
        target_dir = Path(directory)
        index_path = target_dir / INDEX_FILENAME
        metadata_path = target_dir / METADATA_FILENAME
        if not index_path.is_file() or not metadata_path.is_file():
            raise IndexPersistenceError(
                f"Missing index files in '{target_dir}' "
                f"(expected {INDEX_FILENAME} and {METADATA_FILENAME})."
            )

        try:
            raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            stored_model = raw_metadata["model_name"]
            stored_dim = int(raw_metadata["dimension"])
            chunks = [IndexedCodeChunk.model_validate(c) for c in raw_metadata["chunks"]]
            faiss_index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise IndexPersistenceError(
                f"Failed to load semantic code index from '{target_dir}': {exc}"
            ) from exc

        if stored_model != embedder.model_name:
            raise IndexPersistenceError(
                f"Model mismatch: index was built with '{stored_model}', "
                f"but embedder uses '{embedder.model_name}'."
            )
        if faiss_index.d != stored_dim:
            raise IndexPersistenceError(
                f"Corrupt index: FAISS dim {faiss_index.d} != metadata dim {stored_dim}."
            )
        if faiss_index.ntotal != len(chunks):
            raise IndexPersistenceError(
                f"Corrupt index: FAISS count {faiss_index.ntotal} != metadata count {len(chunks)}."
            )

        instance = cls(embedder=embedder)
        instance._index = faiss_index
        instance._dimension = stored_dim
        instance._chunks = chunks
        return instance
