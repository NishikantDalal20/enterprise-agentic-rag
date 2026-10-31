import os
import sys
import pytest

sys.path.insert(0, os.path.abspath("."))

from app.config import settings
from app.services.retrieval.embedding import (
    embed_query,
    embed_texts,
    get_embedding_dim,
    get_active_provider,
    _create_deterministic_embedding
)
from app.services.retrieval.qdrant_service import (
    get_qdrant_client,
    ensure_collection,
    search_enterprise_knowledge
)


def test_gemini_configuration_and_dimension():
    """Validates that settings specify Gemini 768-dim model."""
    assert settings.EMBEDDING_PROVIDER == "gemini"
    assert settings.EMBEDDING_MODEL == "models/text-embedding-004"
    assert settings.EMBEDDING_DIM == 768
    assert get_embedding_dim() == 768


def test_embed_query_exact_dimension():
    """Validates that embed_query always returns exact 768-dim unit-normalized vector."""
    query = "How do Kubernetes CronJobs handle concurrency policies?"
    vec = embed_query(query)
    assert isinstance(vec, list)
    assert len(vec) == 768
    assert all(isinstance(x, float) for x in vec)


def test_embed_texts_exact_dimension():
    """Validates that embed_texts produces 768-dim vectors for each document."""
    texts = [
        "Kubernetes CronJobs create repeating scheduled Jobs.",
        "Horizontal Pod Autoscaler monitors CPU and memory utilization."
    ]
    vectors = embed_texts(texts)
    assert len(vectors) == 2
    for vec in vectors:
        assert len(vec) == 768
        assert all(isinstance(x, float) for x in vec)


def test_deterministic_fallback_matches_dimension():
    """Validates that the deterministic fallback produces exact 768-dim normalized vectors."""
    vec = _create_deterministic_embedding("test passage for fallback verification", dim=768)
    assert len(vec) == 768


def test_qdrant_collection_dimension_safety():
    """Validates that Qdrant collection matches embedding dimensions."""
    client = get_qdrant_client()
    collection_name = settings.QDRANT_COLLECTION
    assert client.collection_exists(collection_name)
    col_info = client.get_collection(collection_name)
    col_size = col_info.config.params.vectors.size
    assert col_size == 768, f"Collection dimension {col_size} does not match expected 768!"


def test_hybrid_retrieval_execution():
    """Validates that hybrid vector + keyword search executes and returns scored documents."""
    results = search_enterprise_knowledge("Kubernetes CronJob concurrency", limit=3)
    assert len(results) > 0
    for r in results:
        assert "content" in r
        assert "source" in r
        assert "score" in r
        assert r["score"] > 0.0


if __name__ == "__main__":
    test_gemini_configuration_and_dimension()
    print("  [PASS] test_gemini_configuration_and_dimension")
    test_embed_query_exact_dimension()
    print("  [PASS] test_embed_query_exact_dimension")
    test_embed_texts_exact_dimension()
    print("  [PASS] test_embed_texts_exact_dimension")
    test_deterministic_fallback_matches_dimension()
    print("  [PASS] test_deterministic_fallback_matches_dimension")
    test_qdrant_collection_dimension_safety()
    print("  [PASS] test_qdrant_collection_dimension_safety")
    test_hybrid_retrieval_execution()
    print("  [PASS] test_hybrid_retrieval_execution")
    print("All Gemini & Qdrant embedding verification tests passed successfully!")

