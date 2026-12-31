"""Unit and integration tests for Phase 4: Semantic Code Search."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis import (
    CodeIndexError,
    CodeStructureExtractor,
    EmptyIndexError,
    IndexPersistenceError,
    PythonASTParser,
    SemanticCodeIndex,
)
from ml import (
    CodeBERTEmbedder,
    ModelLoadError,
    RetrievalCase,
    TokenHashEmbedder,
    evaluate_retrieval,
    format_bug_report_query,
    format_function_for_embedding,
    l2_normalize,
)


class _DummyTokenizer:
    """Minimal Hugging Face tokenizer stub for deterministic offline unit tests."""

    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        batch = len(texts)
        input_ids = torch.ones((batch, 4), dtype=torch.long)
        mask = torch.ones((batch, 4), dtype=torch.long)
        for idx, text in enumerate(texts):
            # Vary active token count to verify attention-masked mean pooling.
            active = max(1, min(4, len(text.split())))
            mask[idx, active:] = 0
            input_ids[idx, :active] = torch.arange(1, active + 1)
        return {"input_ids": input_ids, "attention_mask": mask}


class _DummyModel:
    """Minimal Hugging Face encoder stub returning deterministic hidden states."""

    def __init__(self, hidden_size: int = 8) -> None:
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.eval_called = False
        self.device: str | None = None

    def to(self, device: str) -> _DummyModel:
        self.device = device
        return self

    def eval(self) -> _DummyModel:
        self.eval_called = True
        return self

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        batch, seq_len = input_ids.shape
        hidden = torch.zeros((batch, seq_len, self.config.hidden_size), dtype=torch.float32)
        for b in range(batch):
            for s in range(seq_len):
                val = float(input_ids[b, s].item())
                hidden[b, s, :] = torch.arange(
                    1, self.config.hidden_size + 1, dtype=torch.float32
                ) * (val / 10.0)
        return SimpleNamespace(last_hidden_state=hidden)


def _build_sample_repo(root: Path) -> Path:
    """Create a multi-module Python repo for semantic search and evaluation tests."""
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)

    (root / "src" / "auth.py").write_text(
        '''\
def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify a user password against a salted hash digest."""
    if not plain_password or not stored_hash:
        return False
    return stored_hash == f"hashed:{plain_password}"


def create_session_token(user_id: int, secret_key: str) -> str:
    """Create an authentication session token for a logged-in user."""
    return f"token:{user_id}:{secret_key}"
''',
        encoding="utf-8",
    )

    (root / "src" / "billing.py").write_text(
        '''\
def calculate_invoice_total(items: list[float], tax_rate: float) -> float:
    """Calculate invoice subtotal plus percentage tax rate."""
    subtotal = sum(items)
    return subtotal * (1.0 + tax_rate)


def apply_discount_coupon(total: float, discount_percent: float) -> float:
    """Apply a promotional discount coupon percentage to an invoice total."""
    if discount_percent < 0 or discount_percent > 100:
        raise ValueError("Invalid discount percentage")
    return total * (1.0 - discount_percent / 100.0)
''',
        encoding="utf-8",
    )

    (root / "src" / "database.py").write_text(
        '''\
def connect_database(connection_url: str, timeout: int = 30) -> str:
    """Open a database connection pool using the configured SQL URL."""
    if not connection_url:
        raise ValueError("Empty database connection URL")
    return f"pool:{connection_url}:{timeout}"
''',
        encoding="utf-8",
    )

    (root / "tests" / "test_auth.py").write_text(
        "def test_password_verification():\n    assert True\n",
        encoding="utf-8",
    )
    return root


def test_l2_normalize_handles_zero_and_nonzero_vectors() -> None:
    vec = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.isclose(np.linalg.norm(vec), 1.0)
    assert np.allclose(vec, [0.6, 0.8])

    zero = l2_normalize(np.zeros((2, 4), dtype=np.float32))
    assert not np.isnan(zero).any()
    assert np.allclose(zero, 0.0)

    with pytest.raises(ValueError):
        l2_normalize(np.zeros((2, 2, 2), dtype=np.float32))


def test_formatting_helpers() -> None:
    parser = PythonASTParser()
    parsed = parser.parse_source(
        'def compute_tax(amount: float, rate: float = 0.1) -> float:\n'
        '    """Compute sales tax."""\n'
        '    return round(amount * rate, 2)\n',
        file_path="src/tax.py",
    )
    func = parsed.functions[0]
    formatted = format_function_for_embedding(func)
    assert "File: src/tax.py" in formatted
    assert "Function: compute_tax" in formatted
    assert "Signature: def compute_tax(amount: float, rate: float = 0.1) -> float" in formatted
    assert "Docstring: Compute sales tax." in formatted
    assert "Calls: round" in formatted

    query = format_bug_report_query(
        "Tax rounding bug",
        stack_trace="File src/tax.py, line 3",
        error_type="ValueError",
    )
    assert "Tax rounding bug" in query
    assert "Error: ValueError" in query
    assert "Stack trace:" in query

    with pytest.raises(ValueError):
        format_bug_report_query("   ")


def test_codebert_embedder_batching_and_normalization() -> None:
    model = _DummyModel(hidden_size=8)
    embedder = CodeBERTEmbedder(
        model_name="microsoft/codebert-base",
        device="cpu",
        max_length=64,
        batch_size=2,
        _tokenizer=_DummyTokenizer(),
        _model=model,
    )

    assert embedder.dimension == 8
    empty = embedder.embed_texts([])
    assert empty.shape == (0, 8)

    texts = ["one", "one two", "one two three four"]
    vectors_1 = embedder.embed_texts(texts)
    vectors_2 = embedder.embed_texts(texts)

    assert vectors_1.shape == (3, 8)
    assert vectors_1.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors_1, axis=1), 1.0, atol=1e-5)
    assert np.allclose(vectors_1, vectors_2)

    q_vec = embedder.embed_query("password hash mismatch")
    assert q_vec.shape == (8,)
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)


def test_codebert_embedder_load_failure_wraps_error() -> None:
    embedder = CodeBERTEmbedder(
        model_name="nonexistent-org/definitely-missing-model-xyz",
        local_files_only=True,
    )
    with pytest.raises(ModelLoadError):
        embedder.embed_texts(["def f(): pass"])


def test_token_hash_embedder_determinism_and_validation() -> None:
    with pytest.raises(ValueError):
        TokenHashEmbedder(dimension=4)

    embedder = TokenHashEmbedder(dimension=128)
    v1 = embedder.embed_texts(["verifyUserPassword"])
    v2 = embedder.embed_texts(["verify user password"])
    assert v1.shape == (1, 128)
    assert np.isclose(np.linalg.norm(v1[0]), 1.0, atol=1e-5)
    # CamelCase splitting should yield positive cosine similarity with prose words.
    assert float(np.dot(v1[0], v2[0])) > 0.5


def test_semantic_code_index_search_filters_and_repeatability(tmp_path: Path) -> None:
    repo = _build_sample_repo(tmp_path / "repo")
    code_index = CodeStructureExtractor().extract_from_directory(repo)

    embedder = TokenHashEmbedder(dimension=256)
    search_index = SemanticCodeIndex(embedder=embedder)

    added = search_index.index_code_structure(code_index, include_tests=False)
    assert added == 5
    assert search_index.size == 5
    assert search_index.dimension == 256

    results_run1 = search_index.search("password hash verification fails", top_k=3)
    results_run2 = search_index.search("password hash verification fails", top_k=3)

    assert results_run1 == results_run2
    assert len(results_run1) == 3
    assert results_run1[0].rank == 1
    assert results_run1[0].qualified_name == "verify_password"
    assert results_run1[0].file_path == "src/auth.py"
    assert results_run1[0].start_line == 1
    assert results_run1[0].end_line >= 5
    assert "def verify_password" in results_run1[0].signature

    # File filter narrows candidates to billing.py only.
    filtered = search_index.search("total", top_k=5, file_filter="billing.py")
    assert len(filtered) == 2
    assert all(r.file_path == "src/billing.py" for r in filtered)

    # min_score filter drops low-similarity matches.
    strict = search_index.search("database connection pool url", top_k=5, min_score=0.99)
    assert len(strict) <= 1


def test_semantic_code_index_persistence_and_errors(tmp_path: Path) -> None:
    repo = _build_sample_repo(tmp_path / "repo")
    code_index = CodeStructureExtractor().extract_from_directory(repo)

    embedder = TokenHashEmbedder(dimension=128)
    empty_index = SemanticCodeIndex(embedder=embedder)
    with pytest.raises(EmptyIndexError):
        empty_index.search("anything")
    with pytest.raises(EmptyIndexError):
        empty_index.save(tmp_path / "empty_saved")

    index = SemanticCodeIndex(embedder=embedder)
    index.index_code_structure(code_index, include_tests=False)

    with pytest.raises(ValueError):
        index.search("query", top_k=0)
    with pytest.raises(ValueError):
        index.search("   ", top_k=3)

    save_dir = tmp_path / "index_store"
    index.save(save_dir)
    reloaded = SemanticCodeIndex.load(save_dir, embedder=embedder)
    assert reloaded.size == index.size
    assert reloaded.dimension == index.dimension
    assert reloaded.search("discount coupon invoice", top_k=2)[0].qualified_name == (
        "apply_discount_coupon"
    )

    # Model mismatch must be rejected on load.
    with pytest.raises(IndexPersistenceError):
        SemanticCodeIndex.load(save_dir, embedder=TokenHashEmbedder(dimension=64))

    # Corrupt metadata must be rejected cleanly.
    (save_dir / "metadata.json").write_text(json.dumps({"bad": "data"}), encoding="utf-8")
    with pytest.raises(IndexPersistenceError):
        SemanticCodeIndex.load(save_dir, embedder=embedder)

    # Missing directory must raise IndexPersistenceError.
    with pytest.raises(IndexPersistenceError):
        SemanticCodeIndex.load(tmp_path / "missing_index", embedder=embedder)

    # Dimension mismatch on search must raise CodeIndexError.
    class _WrongDimEmbedder(TokenHashEmbedder):
        def embed_query(self, query: str) -> np.ndarray:
            return l2_normalize(np.ones(64, dtype=np.float32))

    index.embedder = _WrongDimEmbedder(dimension=128)
    with pytest.raises(CodeIndexError):
        index.search("invoice total")


def test_retrieval_evaluation_metrics(tmp_path: Path) -> None:
    repo = _build_sample_repo(tmp_path / "repo")
    code_index = CodeStructureExtractor().extract_from_directory(repo)

    index = SemanticCodeIndex(embedder=TokenHashEmbedder(dimension=256))
    index.index_code_structure(code_index, include_tests=False)

    cases = [
        RetrievalCase(
            query="verify user password hash digest",
            relevant_qualified_names=["verify_password"],
        ),
        RetrievalCase(
            query="invoice subtotal tax rate calculation",
            relevant_qualified_names=["calculate_invoice_total"],
        ),
        RetrievalCase(
            query="database connection pool SQL URL timeout",
            relevant_qualified_names=["connect_database"],
        ),
    ]
    report = evaluate_retrieval(index, cases, top_k=3)

    assert report.model_name == "baseline-token-hash-256"
    assert report.num_cases == 3
    assert report.top_k == 3
    assert report.top_1_accuracy == 1.0
    assert report.top_k_accuracy == 1.0
    assert report.mrr == 1.0

    with pytest.raises(ValueError):
        evaluate_retrieval(index, [], top_k=3)
    with pytest.raises(ValueError):
        evaluate_retrieval(index, cases, top_k=0)
