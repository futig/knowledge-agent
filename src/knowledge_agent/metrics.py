"""Explicit metrics with denominators; missing annotations remain unknown."""

import math
from statistics import mean


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def retrieval_scores(ranked: list[str], relevant: list[str], k: int = 8) -> dict:
    if not relevant:
        return {"recall_at_8": None, "mrr_at_8": None, "empty_result_correct": not ranked[:k]}
    ranked = list(dict.fromkeys(ranked))[:k]
    gold = set(relevant)
    hits = gold.intersection(ranked)
    first = next((i for i, path in enumerate(ranked, 1) if path in gold), None)
    return {
        "recall_at_8": len(hits) / len(gold),
        "mrr_at_8": 1 / first if first else 0.0,
        "empty_result_correct": None,
    }


def percentile(values, q):
    """Nearest-rank percentile; reproducible and defined for n=1."""
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]


def average_available(values):
    available = [v for v in values if v is not None]
    return {"value": mean(available) if available else None, "n": len(available)}


REVIEW_PAIRS = {
    "groundedness": ("supported_claims", "checked_claims"),
    "citation_precision": ("supporting_citations", "checked_citations"),
    "novelty_precision": ("useful_new_items", "checked_proposed_items"),
    "new_fact_recall": ("covered_new_facts", "gold_new_facts"),
}


def summarize_run(cases: list[dict], reviews: dict | None = None) -> dict:
    reviews = reviews or {}
    ids = [case["id"] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case IDs: summarize each run separately")
    if set(reviews) - set(ids):
        raise ValueError("Review IDs do not belong to this run")
    successes = [reviews.get(c["id"], {}).get("task_success") for c in cases]
    if any(value is not None and type(value) is not bool for value in successes):
        raise ValueError("task_success must be true, false or null")
    summary = {
        "total_cases": len(cases),
        "automatic_check_pass_rate": fraction(
            sum(c.get("automatic_pass", False) for c in cases), len(cases)
        ),
        "agent_completion_rate": fraction(sum("answer" in c for c in cases), len(cases)),
        "task_success_rate": average_available(successes),
        "read_recall": average_available([c.get("read_recall") for c in cases]),
        "latency_p50_ms": percentile(
            [c["metrics"]["latency_ms"] for c in cases if "metrics" in c], 0.5
        ),
        "latency_p95_ms": percentile(
            [c["metrics"]["latency_ms"] for c in cases if "metrics" in c], 0.95
        ),
        "tool_calls_mean": average_available(
            [c.get("metrics", {}).get("tool_calls") for c in cases]
        ),
    }
    for name, (num_key, den_key) in REVIEW_PAIRS.items():
        numerator, denominator, annotated = 0, 0, 0
        for case in cases:
            item = reviews.get(case["id"], {})
            num, den = item.get(num_key), item.get(den_key)
            if num is None and den is None:
                continue
            if type(num) is not int or type(den) is not int or not 0 <= num <= den:
                raise ValueError(f"Invalid counts for {case['id']}: {num_key}/{den_key}")
            numerator += num
            denominator += den
            annotated += 1
        summary[name] = {
            "value": fraction(numerator, denominator),
            "numerator": numerator,
            "denominator": denominator,
            "annotated_cases": annotated,
        }
    known = [c.get("metrics", {}).get("token_usage") for c in cases]
    complete = [u for u in known if u is not None and u.get("usage_missing_calls", 0) == 0]
    summary["tokens"] = {
        "measured_cases": len(complete),
        "unmeasured_cases": len(cases) - len(complete),
        "input": sum(u["input_tokens"] for u in complete) if complete else None,
        "output": sum(u["output_tokens"] for u in complete) if complete else None,
    }
    return summary
