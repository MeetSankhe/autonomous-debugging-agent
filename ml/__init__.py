"""Machine learning, embedding, and evaluation package."""

from ml.embeddings import (
    BaseEmbedder,
    CodeBERTEmbedder,
    EmbeddingError,
    ModelLoadError,
    TokenHashEmbedder,
    format_bug_report_query,
    format_function_for_embedding,
    format_function_signature,
    l2_normalize,
)
from ml.evaluation import (
    RetrievalCase,
    RetrievalCaseResult,
    RetrievalEvaluationReport,
    evaluate_retrieval,
)

__all__ = [
    "BaseEmbedder",
    "CodeBERTEmbedder",
    "EmbeddingError",
    "ModelLoadError",
    "RetrievalCase",
    "RetrievalCaseResult",
    "RetrievalEvaluationReport",
    "TokenHashEmbedder",
    "evaluate_retrieval",
    "format_bug_report_query",
    "format_function_for_embedding",
    "format_function_signature",
    "l2_normalize",
]
