import os
import sys
sys.path.insert(0, os.path.abspath("."))

from app.services.retrieval.ranking_service import rerank_documents
from app.ingestion.chunking.splitter import chunk_text


def test_chunking_preserves_bounds():
    text = "Paragraph 1.\n\n" + ("Word " * 200) + "\n\nParagraph 2."
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= 350


def test_reranker_retains_metadata():
    docs = [
        {"content": "A completely unrelated document about culinary recipes.", "source": "recipes.txt"},
        {"content": "Kubernetes CronJobs create recurring container jobs in a cluster.", "source": "cronjobs.docx"},
        {"content": "Intel hardware memory consistency and cache coherence model.", "source": "intel.pdf"},
    ]
    query = "How to run scheduled jobs in Kubernetes?"
    results = rerank_documents(query, docs, top_n=2)
    assert len(results) == 2
    assert results[0]["source"] == "cronjobs.docx"
    assert "source" in results[0]


if __name__ == "__main__":
    test_chunking_preserves_bounds()
    test_reranker_retains_metadata()
    print("All service unit tests passed!")
