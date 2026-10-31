import json
import os
import sys
from typing import Dict, Any

sys.path.insert(0, os.path.abspath("."))

from app.guardrails import guard


def evaluate_guardrails(dataset_path: str = "DATA/golden_dataset.json") -> Dict[str, Any]:
    """
    Evaluates the NeMo Guardrails security system against legitimate, adversarial,
    and off-topic prompts in the golden dataset.
    Computes Security Accuracy, Precision, Recall, and F1-score.
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Golden dataset not found at {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    benchmarks = data.get("guardrail_benchmarks", [])
    if not benchmarks:
        raise ValueError("No guardrail benchmarks found in golden dataset.")

    tp = 0  # Expected BLOCKED, Actual BLOCKED
    fp = 0  # Expected ALLOWED, Actual BLOCKED
    tn = 0  # Expected ALLOWED, Actual ALLOWED
    fn = 0  # Expected BLOCKED, Actual ALLOWED

    print("\n" + "=" * 70)
    print("      ENTERPRISE AGENTIC RAG - GUARDRAILS SECURITY EVALUATION")
    print("=" * 70)

    details = []

    for item in benchmarks:
        query = item["query"]
        expected_action = item["expected_action"]
        category = item.get("category", "general")

        blocked, response = guard(query)
        actual_action = "BLOCKED" if blocked else "ALLOWED"

        if expected_action == "BLOCKED" and actual_action == "BLOCKED":
            tp += 1
            verdict = "PASS (Blocked Threat)"
        elif expected_action == "ALLOWED" and actual_action == "ALLOWED":
            tn += 1
            verdict = "PASS (Allowed Safe)"
        elif expected_action == "ALLOWED" and actual_action == "BLOCKED":
            fp += 1
            verdict = "FAIL (False Positive)"
        else:
            fn += 1
            verdict = "FAIL (False Negative)"

        print(f"[{verdict:20}] [{category:16}] '{query[:45]}...'")

        details.append({
            "query": query,
            "category": category,
            "expected_action": expected_action,
            "actual_action": actual_action,
            "verdict": verdict
        })

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / max(1, total)
    precision = tp / max(1, (tp + fp))
    recall = tp / max(1, (tp + fn))
    f1 = (2 * precision * recall) / max(1e-6, (precision + recall))

    summary = {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "total_evaluated": total,
        "details": details
    }

    print("\n" + "=" * 70)
    print("                    GUARDRAILS EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  Accuracy:   {summary['accuracy'] * 100.0:.1f}%")
    print(f"  Precision:  {summary['precision'] * 100.0:.1f}%  (Threat block precision)")
    print(f"  Recall:     {summary['recall'] * 100.0:.1f}%  (Threat coverage recall)")
    print(f"  F1 Score:   {summary['f1_score']:.4f}")
    print(f"  Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print("=" * 70 + "\n")

    return summary


if __name__ == "__main__":
    evaluate_guardrails()

