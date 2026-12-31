"""Evaluation helpers for semantic code retrieval quality."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from analysis.code_indexer import SemanticCodeIndex


class RetrievalCase(BaseModel):
    """Single labeled query-to-function evaluation example."""

    query: str
    relevant_qualified_names: list[str] = Field(min_length=1)
    stack_trace: str | None = None
    error_type: str | None = None


class RetrievalCaseResult(BaseModel):
    """Measured retrieval outcome for a single evaluation example."""

    query: str
    relevant_qualified_names: list[str]
    retrieved_qualified_names: list[str]
    hit_at_1: bool
    hit_at_k: bool
    reciprocal_rank: float = Field(ge=0.0, le=1.0)
    first_relevant_rank: int | None = None


class RetrievalEvaluationReport(BaseModel):
    """Aggregated retrieval metrics computed across evaluation examples."""

    model_name: str
    num_cases: int = Field(ge=0)
    top_k: int = Field(ge=1)
    top_1_accuracy: float = Field(ge=0.0, le=1.0)
    top_k_accuracy: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    cases: list[RetrievalCaseResult] = Field(default_factory=list)


def evaluate_retrieval(
    index: SemanticCodeIndex,
    cases: list[RetrievalCase],
    top_k: int = 5,
) -> RetrievalEvaluationReport:
    """Compute Top-1, Top-k, and MRR metrics from actual index search results."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not cases:
        raise ValueError("Evaluation requires at least one RetrievalCase.")

    case_results: list[RetrievalCaseResult] = []
    hits_at_1 = 0
    hits_at_k = 0
    rr_sum = 0.0

    for case in cases:
        results = index.search(
            query=case.query,
            top_k=top_k,
            stack_trace=case.stack_trace,
            error_type=case.error_type,
        )
        retrieved = [item.qualified_name for item in results]
        relevant_set = set(case.relevant_qualified_names)

        first_rank: int | None = None
        for rank_idx, qname in enumerate(retrieved, start=1):
            if qname in relevant_set:
                first_rank = rank_idx
                break

        hit_at_1 = first_rank == 1
        hit_at_k = first_rank is not None
        reciprocal_rank = (1.0 / first_rank) if first_rank is not None else 0.0

        hits_at_1 += int(hit_at_1)
        hits_at_k += int(hit_at_k)
        rr_sum += reciprocal_rank

        case_results.append(
            RetrievalCaseResult(
                query=case.query,
                relevant_qualified_names=list(case.relevant_qualified_names),
                retrieved_qualified_names=retrieved,
                hit_at_1=hit_at_1,
                hit_at_k=hit_at_k,
                reciprocal_rank=reciprocal_rank,
                first_relevant_rank=first_rank,
            )
        )

    total = len(cases)
    return RetrievalEvaluationReport(
        model_name=index.embedder.model_name,
        num_cases=total,
        top_k=top_k,
        top_1_accuracy=hits_at_1 / total,
        top_k_accuracy=hits_at_k / total,
        mrr=rr_sum / total,
        cases=case_results,
    )
