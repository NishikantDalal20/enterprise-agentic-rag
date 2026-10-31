import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

from tests.test_loaders import (
    test_docx_loader,
    test_pptx_loader,
    test_html_loader,
    test_text_loader,
    test_pdf_loader,
)
from tests.test_services import (
    test_chunking_preserves_bounds,
    test_reranker_retains_metadata,
)
from tests.test_gemini_embeddings import (
    test_gemini_configuration_and_dimension,
    test_embed_query_exact_dimension,
    test_embed_texts_exact_dimension,
    test_qdrant_collection_dimension_safety,
    test_hybrid_retrieval_execution,
)
from tests.test_api import (
    test_home_endpoint,
    test_health_endpoint,
    test_graph_endpoint,
    test_query_legitimate,
    test_query_jailbreak_blocked,
    test_query_off_topic_blocked,
)


def run_full_suite():
    print("\n" + "=" * 70)
    print("      ENTERPRISE AGENTIC RAG - COMPREHENSIVE TEST SUITE")
    print("=" * 70)

    tests = [
        ("DOCX Parser", test_docx_loader),
        ("PPTX Parser", test_pptx_loader),
        ("HTML Parser", test_html_loader),
        ("TXT Parser", test_text_loader),
        ("PDF Parser", test_pdf_loader),
        ("Text Chunking & Overlap", test_chunking_preserves_bounds),
        ("Gemini Model & Dimension Config", test_gemini_configuration_and_dimension),
        ("Gemini Query Embeddings (768-dim)", test_embed_query_exact_dimension),
        ("Gemini Text Embeddings (768-dim)", test_embed_texts_exact_dimension),
        ("Qdrant Collection Dimension Safety", test_qdrant_collection_dimension_safety),
        ("Qdrant Hybrid Retrieval (Vector+Keyword)", test_hybrid_retrieval_execution),
        ("FlashRank Semantic Reranking", test_reranker_retains_metadata),
        ("API Root Endpoint", test_home_endpoint),
        ("API Health Endpoint", test_health_endpoint),
        ("API Graph Endpoint", test_graph_endpoint),
        ("API Legitimate Query RAG", test_query_legitimate),
        ("API Jailbreak Guardrail Defense", test_query_jailbreak_blocked),
        ("API Off-Topic Guardrail Defense", test_query_off_topic_blocked),
    ]

    passed = 0
    failed = 0
    t0 = time.time()

    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name} -> {e}")
            failed += 1

    duration = time.time() - t0
    print("=" * 70)
    print(f"Results: {passed} passed, {failed} failed in {duration:.2f}s")
    print("=" * 70 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = run_full_suite()
    sys.exit(0 if success else 1)

