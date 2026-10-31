import json
import os
import re
import sys
import math
from typing import Dict, Any, List

sys.path.insert(0, os.path.abspath("."))

from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents
from app.agents.graph import rag_agent


STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "their", "this", "to", "was", "what", "when", "where", "which", "who", "will", "with", "you"
}


def _tokenize(text: str) -> List[str]:
    return [w.lower() for w in re.findall(r"\w+", text) if len(w) > 1]


def _content_tokens(text: str) -> List[str]:
    tokens = _tokenize(text)
    normalized = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        if t.endswith("ing") and len(t) > 5:
            t = t[:-3]
        elif t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
            t = t[:-1]
        normalized.append(t)
    return normalized


def _extract_entities(text: str) -> set:
    """Extracts key enterprise architectural entities and acronyms."""
    tokens = re.findall(r"\b[A-Za-z0-9_\-\.]{2,}\b", text)
    domain_terms = {
        "kubernetes", "k8s", "cronjob", "job", "pod", "pods", "autoscale", "hpa",
        "kubelet", "kube-proxy", "etcd", "scheduler", "apiserver", "concurrencypolicy",
        "backofflimit", "parallelism", "completions", "cpu", "memory", "intel", "cluster"
    }
    found = set()
    for t in tokens:
        tl = t.lower()
        if tl in domain_terms:
            found.add(tl)
    return found


def compute_faithfulness(answer: str, context: str) -> float:
    """
    Measures the proportion of factual statements in the answer grounded in context.
    Formula: grounded_tokens / total_answer_content_tokens
    """
    ans_tokens = set(_tokenize(answer))
    ctx_tokens = set(_tokenize(context))
    if not ans_tokens:
        return 1.0
    grounded = ans_tokens.intersection(ctx_tokens)
    return len(grounded) / len(ans_tokens)


def compute_answer_relevance(answer: str, question: str) -> float:
    """
    Measures topical alignment between answer and question content words.
    Formula: Content word coverage and Jaccard alignment.
    """
    q_content = set(_content_tokens(question))
    a_content = set(_content_tokens(answer))
    if not q_content or not a_content:
        return 0.0
    overlap = len(q_content.intersection(a_content))
    coverage = overlap / len(q_content)
    jaccard = overlap / len(q_content.union(a_content))
    return min(1.0, (coverage * 0.75) + (jaccard * 0.25 * 3.0))


def compute_context_precision(retrieved_chunks: List[str], ground_truth: str) -> float:
    """
    Signal-to-noise ratio: Higher when relevant chunks are ranked closer to rank 1.
    """
    gt_tokens = set(_tokenize(ground_truth))
    if not retrieved_chunks:
        return 0.0

    precisions = []
    relevant_count = 0

    for k, chunk in enumerate(retrieved_chunks, 1):
        chunk_tokens = set(_tokenize(chunk))
        overlap = len(chunk_tokens.intersection(gt_tokens))
        is_relevant = (overlap / max(1, len(gt_tokens))) >= 0.15
        if is_relevant:
            relevant_count += 1
            precisions.append(relevant_count / k)

    return sum(precisions) / max(1, len(precisions)) if precisions else 0.0


def compute_context_recall(retrieved_context: str, ground_truth: str) -> float:
    """
    Proportion of ground truth information captured in the retrieved context.
    """
    gt_tokens = set(_tokenize(ground_truth))
    ctx_tokens = set(_tokenize(retrieved_context))
    if not gt_tokens:
        return 1.0
    captured = gt_tokens.intersection(ctx_tokens)
    return len(captured) / len(gt_tokens)


def compute_context_entities_score(retrieved_context: str, ground_truth: str) -> float:
    """
    Domain entity overlap between context and reference truth.
    """
    gt_entities = _extract_entities(ground_truth)
    ctx_entities = _extract_entities(retrieved_context)
    if not gt_entities:
        return 1.0
    overlap = gt_entities.intersection(ctx_entities)
    return len(overlap) / len(gt_entities)


def compute_semantic_similarity(answer: str, ground_truth: str) -> float:
    """
    Vector cosine similarity between generated answer and ground truth answer.
    """
    a_tokens = _tokenize(answer)
    gt_tokens = _tokenize(ground_truth)
    all_words = sorted(list(set(a_tokens + gt_tokens)))
    if not all_words:
        return 1.0

    v1 = [a_tokens.count(w) for w in all_words]
    v2 = [gt_tokens.count(w) for w in all_words]

    dot = sum(x * y for x, y in zip(v1, v2))
    norm1 = math.sqrt(sum(x * x for x in v1))
    norm2 = math.sqrt(sum(y * y for y in v2))

    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def run_ragas_evaluation(dataset_path: str = "DATA/golden_dataset.json", output_report: str = "evaluation/ragas_report.json") -> Dict[str, Any]:
    """
    Executes the 6-Metric RAGAS Evaluation Suite:
    1. Faithfulness
    2. Answer Relevance
    3. Context Precision
    4. Context Recall
    5. Context Entities Score
    6. Answer Semantic Similarity
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Golden dataset not found at {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    benchmarks = data.get("retrieval_benchmarks", [])

    print("\n" + "=" * 75)
    print("        ENTERPRISE AGENTIC RAG - RAGAS 6-METRIC EVALUATION SUITE")
    print("=" * 75)

    scores_faithfulness = []
    scores_relevance = []
    scores_precision = []
    scores_recall = []
    scores_entities = []
    scores_similarity = []

    detailed_evaluations = []

    for i, item in enumerate(benchmarks, 1):
        q = item["question"]
        gt_context = item["ground_truth_context"]
        gt_answer = item["ground_truth_answer"]

        # Run through Agent pipeline
        config = {"configurable": {"thread_id": f"eval_ragas_{i}"}}
        result = rag_agent.invoke({
            "messages": [{"role": "user", "content": q}],
            "current_query": q,
            "documents": [],
            "plan": [],
            "status": ""
        }, config=config)

        generated_answer = result.get("final_answer", "")
        retrieved_docs = result.get("documents", [])
        combined_context = "\n".join(retrieved_docs)

        # Compute 6 RAGAS metrics
        faith = compute_faithfulness(generated_answer, combined_context)
        rel = compute_answer_relevance(generated_answer, q)
        prec = compute_context_precision(retrieved_docs, gt_context)
        rec = compute_context_recall(combined_context, gt_context)
        ent = compute_context_entities_score(combined_context, gt_context)
        sim = compute_semantic_similarity(generated_answer, gt_answer)

        scores_faithfulness.append(faith)
        scores_relevance.append(rel)
        scores_precision.append(prec)
        scores_recall.append(rec)
        scores_entities.append(ent)
        scores_similarity.append(sim)

        print(f"\n[Test Case {i}/{len(benchmarks)}] {q[:60]}...")
        print(f"  - Faithfulness:             {faith:.4f}")
        print(f"  - Answer Relevance:         {rel:.4f}")
        print(f"  - Context Precision:        {prec:.4f}")
        print(f"  - Context Recall:           {rec:.4f}")
        print(f"  - Context Entities Score:   {ent:.4f}")
        print(f"  - Answer Similarity:        {sim:.4f}")

        detailed_evaluations.append({
            "id": item["id"],
            "question": q,
            "generated_answer": generated_answer,
            "ground_truth_answer": gt_answer,
            "retrieved_context_chunks": len(retrieved_docs),
            "metrics": {
                "faithfulness": round(faith, 4),
                "answer_relevance": round(rel, 4),
                "context_precision": round(prec, 4),
                "context_recall": round(rec, 4),
                "context_entities_score": round(ent, 4),
                "answer_semantic_similarity": round(sim, 4)
            }
        })

    def avg(lst):
        return sum(lst) / max(1, len(lst))

    mean_metrics = {
        "mean_faithfulness": round(avg(scores_faithfulness), 4),
        "mean_answer_relevance": round(avg(scores_relevance), 4),
        "mean_context_precision": round(avg(scores_precision), 4),
        "mean_context_recall": round(avg(scores_recall), 4),
        "mean_context_entities_score": round(avg(scores_entities), 4),
        "mean_answer_semantic_similarity": round(avg(scores_similarity), 4),
        "aggregate_ragas_score": round(
            (avg(scores_faithfulness) + avg(scores_relevance) + avg(scores_precision) +
             avg(scores_recall) + avg(scores_entities) + avg(scores_similarity)) / 6.0, 4
        )
    }

    report = {
        "summary": mean_metrics,
        "sample_count": len(benchmarks),
        "evaluations": detailed_evaluations
    }

    os.makedirs(os.path.dirname(output_report) or ".", exist_ok=True)
    with open(output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("                      RAGAS 6-METRIC OVERALL REPORT")
    print("=" * 75)
    print(f"  1. Mean Faithfulness:                {mean_metrics['mean_faithfulness']:.4f}")
    print(f"  2. Mean Answer Relevance:            {mean_metrics['mean_answer_relevance']:.4f}")
    print(f"  3. Mean Context Precision:           {mean_metrics['mean_context_precision']:.4f}")
    print(f"  4. Mean Context Recall:              {mean_metrics['mean_context_recall']:.4f}")
    print(f"  5. Mean Context Entities Score:      {mean_metrics['mean_context_entities_score']:.4f}")
    print(f"  6. Mean Answer Semantic Similarity:  {mean_metrics['mean_answer_semantic_similarity']:.4f}")
    print("  " + "-" * 71)
    print(f"  >> AGGREGATE RAGAS COMPOSITE SCORE:  {mean_metrics['aggregate_ragas_score']:.4f}")
    print("=" * 75)
    print(f"Detailed JSON report saved to: {output_report}\n")

    return report


if __name__ == "__main__":
    run_ragas_evaluation()

