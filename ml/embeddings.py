"""Code and query embedding pipeline for semantic code search.

Supports pretrained Hugging Face code encoders (default: microsoft/codebert-base;
also compatible with microsoft/graphcodebert-base) as well as a deterministic
offline feature-hashing baseline embedder for tests and zero-download evaluation.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from analysis.code_models import FunctionInfo
from configs.logging_config import get_logger

logger = get_logger(__name__)

_TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL_SPLIT_PATTERN = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


class EmbeddingError(Exception):
    """Base exception for embedding generation failures."""


class ModelLoadError(EmbeddingError):
    """Raised when a pretrained embedding model or tokenizer fails to load."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array without dividing by zero."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            return arr.copy()
        return arr / norm
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        return arr / safe_norms
    raise ValueError(f"Expected 1D or 2D array for normalization, got shape {arr.shape}")


def format_function_signature(func: FunctionInfo) -> str:
    """Format a FunctionInfo signature string including parameters and return type."""
    prefix = "async def " if func.is_async else "def "
    parts: list[str] = []
    for param in func.parameters:
        piece = param.name
        if param.kind == "var_positional":
            piece = f"*{piece}"
        elif param.kind == "var_keyword":
            piece = f"**{piece}"
        if param.annotation:
            piece = f"{piece}: {param.annotation}"
        if param.default is not None:
            piece = f"{piece} = {param.default}"
        parts.append(piece)
    sig = f"{prefix}{func.name}({', '.join(parts)})"
    if func.return_annotation:
        sig = f"{sig} -> {func.return_annotation}"
    return sig


def format_function_for_embedding(
    func: FunctionInfo,
    include_docstring: bool = True,
    max_source_chars: int = 2000,
) -> str:
    """Convert a parsed FunctionInfo into a clean text snippet for embedding."""
    lines = [
        f"File: {func.location.file_path}",
        f"Function: {func.qualified_name}",
        f"Signature: {format_function_signature(func)}",
    ]
    if include_docstring and func.docstring:
        lines.append(f"Docstring: {func.docstring.strip()}")
    if func.calls:
        unique_callees = sorted({call.callee for call in func.calls})
        lines.append(f"Calls: {', '.join(unique_callees[:20])}")
    if func.source_code:
        snippet = func.source_code.strip()
        if max_source_chars > 0 and len(snippet) > max_source_chars:
            snippet = snippet[:max_source_chars]
        lines.append(f"Code:\n{snippet}")
    return "\n".join(lines)


def format_bug_report_query(
    description: str,
    stack_trace: str | None = None,
    error_type: str | None = None,
) -> str:
    """Build a normalized search query from a bug report and optional diagnostics."""
    cleaned = description.strip()
    if not cleaned:
        raise ValueError("Bug description query must not be empty.")
    sections = [cleaned]
    if error_type and error_type.strip():
        sections.append(f"Error: {error_type.strip()}")
    if stack_trace and stack_trace.strip():
        sections.append(f"Stack trace:\n{stack_trace.strip()}")
    return "\n".join(sections)


def _tokenize_code_text(text: str) -> list[str]:
    """Tokenize code/prose by splitting snake_case and camelCase identifiers."""
    tokens: list[str] = []
    for raw in _TOKEN_PATTERN.findall(text):
        lower_raw = raw.lower()
        tokens.append(lower_raw)
        for snake_part in raw.split("_"):
            if not snake_part:
                continue
            camel_parts = _CAMEL_SPLIT_PATTERN.split(snake_part)
            for part in camel_parts:
                cleaned = part.lower()
                if cleaned and cleaned != lower_raw:
                    tokens.append(cleaned)
    return tokens


class BaseEmbedder(ABC):
    """Abstract base interface for code and query embedding generators."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""

    @property
    @abstractmethod
    def dimension(self) -> int | None:
        """Embedding vector dimensionality, or None if not yet known."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (len(texts), dim)."""

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query into an L2-normalized float32 1D vector."""
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")
        matrix = self.embed_texts([query.strip()])
        return matrix[0]


class CodeBERTEmbedder(BaseEmbedder):
    """Pretrained transformer encoder supporting CodeBERT and GraphCodeBERT."""

    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        device: str = "cpu",
        max_length: int = 256,
        batch_size: int = 8,
        local_files_only: bool = False,
        _tokenizer: Any = None,
        _model: Any = None,
    ) -> None:
        if max_length < 8:
            raise ValueError("max_length must be at least 8.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        self._model_name = model_name
        self._device = device
        self._max_length = max_length
        self._batch_size = batch_size
        self._local_files_only = local_files_only
        self._tokenizer = _tokenizer
        self._model = _model
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int | None:
        if self._dimension is not None:
            return self._dimension
        config = getattr(self._model, "config", None)
        hidden_size = getattr(config, "hidden_size", None)
        if isinstance(hidden_size, int) and hidden_size > 0:
            return hidden_size
        return None

    def load(self) -> None:
        """Lazy-load tokenizer and model weights into memory."""
        if self._tokenizer is not None and self._model is not None:
            return
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ModelLoadError(
                "transformers and torch are required to use CodeBERTEmbedder."
            ) from exc

        logger.info(
            "Loading embedding model '%s' on device '%s' (local_files_only=%s)",
            self._model_name,
            self._device,
            self._local_files_only,
        )
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                local_files_only=self._local_files_only,
            )
            model = AutoModel.from_pretrained(
                self._model_name,
                local_files_only=self._local_files_only,
            )
            if hasattr(model, "to"):
                model = model.to(self._device)
            if hasattr(model, "eval"):
                model.eval()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load embedding model '{self._model_name}': {exc}"
            ) from exc

        self._tokenizer = tokenizer
        self._model = model

    def _mean_pool(self, last_hidden_state: Any, attention_mask: Any) -> np.ndarray:
        """Compute attention-masked mean pooling over token embeddings."""
        import torch

        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        pooled = summed / counts
        return pooled.detach().cpu().numpy().astype(np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Generate L2-normalized mean-pooled embeddings for a batch of texts."""
        if not texts:
            dim = self.dimension or 0
            return np.empty((0, dim), dtype=np.float32)

        self.load()
        try:
            import torch
        except ImportError as exc:
            raise EmbeddingError("torch is required for CodeBERTEmbedder inference.") from exc

        batches: list[np.ndarray] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                chunk = [
                    text if text.strip() else " "
                    for text in texts[start : start + self._batch_size]
                ]
                encoded = self._tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                if hasattr(encoded, "items"):
                    encoded = {
                        k: v.to(self._device) if hasattr(v, "to") else v
                        for k, v in encoded.items()
                    }
                with torch.no_grad():
                    outputs = self._model(**encoded)
                hidden_state = outputs.last_hidden_state
                attention_mask = encoded["attention_mask"]
                pooled = self._mean_pool(hidden_state, attention_mask)
                batches.append(pooled)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Embedding inference failed: {exc}") from exc

        vectors = np.vstack(batches).astype(np.float32)
        self._dimension = int(vectors.shape[1])
        return l2_normalize(vectors)


class TokenHashEmbedder(BaseEmbedder):
    """Deterministic local feature-hashing baseline embedder (no model download).

    Splits code identifiers across snake_case and camelCase boundaries and projects
    sublinear term frequencies into a fixed-dimension L2-normalized vector. This
    provides a fast, repeatable lexical baseline for offline testing and comparisons.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 16:
            raise ValueError("dimension must be at least 16.")
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return f"baseline-token-hash-{self._dimension}"

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            counts: dict[str, int] = {}
            for token in _tokenize_code_text(text):
                counts[token] = counts.get(token, 0) + 1
            for token, freq in counts.items():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], byteorder="little") % self._dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                weight = 1.0 + float(np.log1p(freq - 1))
                matrix[row_idx, bucket] += sign * weight
        return l2_normalize(matrix)
