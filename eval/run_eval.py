"""
run_eval.py

Evaluation harness for TriageFlow.

Runs every ticket in eval_dataset.EVAL_SET through the compiled LangGraph
pipeline (as a fresh, standalone conversation with no prior history), compares
the pipeline's actual output against the hand-labeled ground truth, and reports
accuracy metrics for:
  - is_support_issue detection (small talk vs real ticket)
  - sentiment classification
  - category classification
  - routing decision (escalate vs resolve vs small_talk)

Also writes a per-ticket CSV report (eval_results.csv) so you can inspect
exactly which tickets the pipeline got wrong.

Usage:
    python run_eval.py
"""

import csv
import time
from collections import defaultdict

from schemas import TicketState, Ticket
from graph import graph
from eval_dataset import EVAL_SET


def get_actual_route(result: dict) -> str:
    """Derives the actual route taken from the graph's output dict."""
    ticket = result["ticket"]
    if not ticket.is_support_issue:
        return "small_talk"
    status = result["status"]
    return "escalate" if status.status == "escalated" else "resolve"


def run_evaluation():
    results = []

    issue_detection_correct = 0
    sentiment_correct = 0
    category_correct = 0
    route_correct = 0
    category_applicable_total = 0  # only counted for real support issues

    category_totals = defaultdict(int)
    category_hits = defaultdict(int)

    total = len(EVAL_SET)

    for i, item in enumerate(EVAL_SET, start=1):
        print(f"Running ticket {i}/{total}...")

        initial_state = TicketState(
            ticket=Ticket(
                raw_text=item["text"],
                is_support_issue=True,  # placeholder, intake_node determines the real value
                customer_sentiment="general",
                key_entities=[],
            ),
            chat_history=[],  # each eval ticket is evaluated as a fresh, standalone conversation
        )

        try:
            result = graph.invoke(initial_state)
        except Exception as e:
            print(f"  ERROR on ticket {i}: {e}")
            continue

        actual_ticket = result["ticket"]
        actual_route = get_actual_route(result)
        actual_sentiment = actual_ticket.customer_sentiment

        expected_route = item["expected_route"]
        expected_sentiment = item["expected_sentiment"]
        expected_category = item["expected_category"]

        # is_support_issue detection: correct if both agree on whether this was
        # treated as small talk or a real issue
        expected_is_issue = expected_route != "small_talk"
        actual_is_issue = actual_ticket.is_support_issue
        issue_match = expected_is_issue == actual_is_issue
        issue_detection_correct += issue_match

        sentiment_match = actual_sentiment == expected_sentiment
        sentiment_correct += sentiment_match

        route_match = actual_route == expected_route
        route_correct += route_match

        # Category is only meaningful for tickets that actually went through classification
        if actual_ticket.is_support_issue and expected_is_issue:
            actual_category = result["classification"].category
            actual_confidence = result["classification"].confidence_score
            category_match = actual_category == expected_category
            category_correct += category_match
            category_applicable_total += 1

            category_totals[expected_category] += 1
            category_hits[expected_category] += category_match
        else:
            actual_category = "N/A (small talk)"
            actual_confidence = None
            category_match = None

        results.append({
            "ticket": item["text"][:60] + ("..." if len(item["text"]) > 60 else ""),
            "expected_is_issue": expected_is_issue,
            "actual_is_issue": actual_is_issue,
            "issue_detection_ok": issue_match,
            "expected_sentiment": expected_sentiment,
            "actual_sentiment": actual_sentiment,
            "sentiment_ok": sentiment_match,
            "expected_category": expected_category if expected_is_issue else "N/A",
            "actual_category": actual_category,
            "category_ok": category_match,
            "confidence": round(actual_confidence, 2) if actual_confidence is not None else "N/A",
            "expected_route": expected_route,
            "actual_route": actual_route,
            "route_ok": route_match,
        })

        # Avoid hitting Groq's free-tier rate limit
        time.sleep(3)

    # ---------------- Print summary report ----------------
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Total tickets evaluated:     {total}")
    print(f"Issue-detection accuracy:    {issue_detection_correct}/{total} ({issue_detection_correct/total*100:.1f}%)")
    print(f"Sentiment accuracy:          {sentiment_correct}/{total} ({sentiment_correct/total*100:.1f}%)")
    if category_applicable_total:
        print(f"Category accuracy:           {category_correct}/{category_applicable_total} ({category_correct/category_applicable_total*100:.1f}%)  [real issues only]")
    print(f"Routing accuracy:            {route_correct}/{total} ({route_correct/total*100:.1f}%)")

    if category_totals:
        print("\nPer-category accuracy:")
        for cat, total_cat in category_totals.items():
            hits = category_hits[cat]
            print(f"  {cat:12s}: {hits}/{total_cat} ({hits/total_cat*100:.1f}%)")

    print("\nMisclassified / mismatched tickets:")
    any_miss = False
    for r in results:
        mismatches = []
        if not r["issue_detection_ok"]:
            mismatches.append("issue-detection")
        if not r["sentiment_ok"]:
            mismatches.append("sentiment")
        if r["category_ok"] is False:
            mismatches.append("category")
        if not r["route_ok"]:
            mismatches.append("route")

        if mismatches:
            any_miss = True
            print(f"  - \"{r['ticket']}\"  [{', '.join(mismatches)}]")
            if "issue-detection" in mismatches:
                print(f"      is_support_issue: expected {r['expected_is_issue']}, got {r['actual_is_issue']}")
            if "sentiment" in mismatches:
                print(f"      sentiment: expected '{r['expected_sentiment']}', got '{r['actual_sentiment']}'")
            if "category" in mismatches:
                print(f"      category:  expected '{r['expected_category']}', got '{r['actual_category']}'")
            if "route" in mismatches:
                print(f"      route:     expected '{r['expected_route']}', got '{r['actual_route']}' (confidence={r['confidence']})")
    if not any_miss:
        print("  None — all tickets matched expectations!")

    # ---------------- Write CSV ----------------
    if results:
        with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print("\nDetailed results written to eval_results.csv")


if __name__ == "__main__":
    run_evaluation()