import json
import os
import sys
import time
from typing import Dict, Any, List

sys.path.insert(0, os.path.abspath("."))

from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents


def evaluate_retrieval(dataset_path: str = "DATA/golden_dataset.json", top_k: int = 5) -> Dict[str, Any]:
    """
    Evaluates vector retrieval and FlashRank semantic reranking against the golden dataset.
    Computes Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Golden dataset not found at {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    benchmarks = data.get("retrieval_benchmarks", [])
    if not benchmarks:
        raise ValueError("No retrieval benchmarks found in golden dataset.")

    p_at_1 = []
    p_at_3 = []
    p_at_5 = []
    r_at_1 = []
    r_at_3 = []
    r_at_5 = []
    reciprocal_ranks = []
    latencies = []

    results_details = []

    print("\n" + "=" * 70)
    print("      ENTERPRISE AGENTIC RAG - RETRIEVAL EVALUATION SUITE")
    print("=" * 70)

    for item in benchmarks:
        q_id = item["id"]
        question = item["question"]
        expected_sources = [s.lower() for s in item["expected_sources"]]

        t0 = time.time()
        # Stage 1: Initial Vector Search
        raw_candidates = search_enterprise_knowledge(question, limit=15)
        # Stage 2: Cross-Encoder Reranking
        reranked = rerank_documents(question, raw_candidates, top_n=top_k)
        duration = (time.time() - t0) * 1000.0
        latencies.append(duration)

        retrieved_sources = [
            (doc.get("source", "").lower() if isinstance(doc, dict) else "")
            for doc in reranked
        ]

        # Calculate Rank of first relevant document for MRR
        rr = 0.0
        for rank, src in enumerate(retrieved_sources, 1):
            if any(exp in src for exp in expected_sources):
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        # Precision & Recall @ 1
        rel_1 = sum(1 for src in retrieved_sources[:1] if any(exp in src for exp in expected_sources))
        p_at_1.append(rel_1 / 1.0)
        r_at_1.append(min(1.0, rel_1 / max(1, len(expected_sources))))

        # Precision & Recall @ 3
        rel_3 = sum(1 for src in retrieved_sources[:3] if any(exp in src for exp in expected_sources))
        p_at_3.append(rel_3 / 3.0)
        r_at_3.append(min(1.0, rel_3 / max(1, len(expected_sources))))

        # Precision & Recall @ 5
        rel_5 = sum(1 for src in retrieved_sources[:5] if any(exp in src for exp in expected_sources))
        p_at_5.append(rel_5 / 5.0)
        r_at_5.append(min(1.0, rel_5 / max(1, len(expected_sources))))

        hit = rr > 0
        status_icon = "HIT" if hit else "MISS"
        top_src = retrieved_sources[0] if retrieved_sources else "None"
        print(f"[{status_icon}] Query {q_id}: Expected {expected_sources} | Top Retrieved: {top_src} (RR: {rr:.2f})")

        results_details.append({
            "id": q_id,
            "question": question,
            "expected_sources": expected_sources,
            "retrieved_sources": retrieved_sources,
            "mrr": rr,
            "latency_ms": round(duration, 2)
        })

    avg_mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    avg_p1 = sum(p_at_1) / len(p_at_1)
    avg_p3 = sum(p_at_3) / len(p_at_3)
    avg_p5 = sum(p_at_5) / len(p_at_5)
    avg_r1 = sum(r_at_1) / len(r_at_1)
    avg_r3 = sum(r_at_3) / len(r_at_3)
    avg_r5 = sum(r_at_5) / len(r_at_5)
    avg_lat = sum(latencies) / len(latencies)

    summary = {
        "mrr": round(avg_mrr, 4),
        "precision_at_1": round(avg_p1, 4),
        "precision_at_3": round(avg_p3, 4),
        "precision_at_5": round(avg_p5, 4),
        "recall_at_1": round(avg_r1, 4),
        "recall_at_3": round(avg_r3, 4),
        "recall_at_5": round(avg_r5, 4),
        "avg_latency_ms": round(avg_lat, 2),
        "queries_evaluated": len(benchmarks),
        "details": results_details
    }

    print("\n" + "=" * 70)
    print("                     RETRIEVAL METRICS SUMMARY")
    print("=" * 70)
    print(f"  Mean Reciprocal Rank (MRR):  {summary['mrr']:.4f}")
    print(f"  Precision@1:                 {summary['precision_at_1']:.4f}  |  Recall@1: {summary['recall_at_1']:.4f}")
    print(f"  Precision@3:                 {summary['precision_at_3']:.4f}  |  Recall@3: {summary['recall_at_3']:.4f}")
    print(f"  Precision@5:                 {summary['precision_at_5']:.4f}  |  Recall@5: {summary['recall_at_5']:.4f}")
    print(f"  Avg Retrieval Latency:       {summary['avg_latency_ms']:.2f} ms")
    print("=" * 70 + "\n")

    return summary


if __name__ == "__main__":
    evaluate_retrieval()

