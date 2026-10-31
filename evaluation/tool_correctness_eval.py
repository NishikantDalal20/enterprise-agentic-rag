import json
import os
import sys
from typing import Dict, Any

sys.path.insert(0, os.path.abspath("."))

from app.agents.nodes.planner import planner_node


def evaluate_tool_correctness(dataset_path: str = "DATA/golden_dataset.json") -> Dict[str, Any]:
    """
    Evaluates the LangGraph Planner node routing decisions against the golden benchmark.
    Tests whether the agent correctly routes conversational queries to memory
    and technical questions to knowledge retrieval.
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Golden dataset not found at {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    benchmarks = data.get("routing_benchmarks", [])
    correct = 0
    total = len(benchmarks)

    print("\n" + "=" * 70)
    print("      ENTERPRISE AGENTIC RAG - PLANNER TOOL CORRECTNESS EVALUATION")
    print("=" * 70)

    details = []

    for item in benchmarks:
        query = item["query"]
        expected_intent = item["expected_intent"]

        state = {
            "messages": [{"role": "user", "content": query}],
            "current_query": "",
            "documents": [],
            "plan": [],
            "status": ""
        }

        output = planner_node(state)
        decision = output.get("current_query", "")

        is_conversational_expected = expected_intent.upper() == "CONVERSATIONAL"
        is_conversational_actual = decision == "CONVERSATIONAL"

        matched = is_conversational_expected == is_conversational_actual
        if matched:
            correct += 1

        status_icon = "CORRECT" if matched else "MISMATCH"
        print(f"[{status_icon}] Query: '{query}'")
        print(f"          Expected: {expected_intent} | Planner Decision: {decision}")

        details.append({
            "query": query,
            "expected_intent": expected_intent,
            "actual_decision": decision,
            "matched": matched
        })

    accuracy = correct / max(1, total)

    print("\n" + "=" * 70)
    print("                PLANNER TOOL CORRECTNESS SUMMARY")
    print("=" * 70)
    print(f"  Routing Accuracy: {accuracy * 100.0:.1f}% ({correct}/{total} correct)")
    print("=" * 70 + "\n")

    return {
        "routing_accuracy": round(accuracy, 4),
        "total_queries": total,
        "correct_decisions": correct,
        "details": details
    }


if __name__ == "__main__":
    evaluate_tool_correctness()

