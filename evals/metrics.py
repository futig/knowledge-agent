"""Deterministic metric formulas for the public rubric suite."""

from statistics import mean


def fraction(numerator: int, denominator: int):
    """Return None for an empty denominator instead of a misleading 0 or 1."""
    return numerator / denominator if denominator else None


def retrieval_scores(ranked: list[str], relevant: list[str], k: int = 3) -> dict:
    """Recall@k, MRR@k and empty-result correctness for one search call."""
    ranked = list(dict.fromkeys(ranked))[:k]
    recall_key = f"recall_at_{k}"
    mrr_key = f"mrr_at_{k}"
    if not relevant:
        return {
            recall_key: None,
            mrr_key: None,
            "empty_result_correct": not ranked,
        }
    gold = set(relevant)
    hits = gold.intersection(ranked)
    first = next((index for index, path in enumerate(ranked, 1) if path in gold), None)
    return {
        recall_key: len(hits) / len(gold),
        mrr_key: 1 / first if first else 0.0,
        "empty_result_correct": None,
    }


def summarize_retrieval(queries: list[dict], k: int = 3) -> dict:
    """Average per-query metrics and keep empty-query accuracy separate."""
    recall_key = f"recall_at_{k}"
    mrr_key = f"mrr_at_{k}"
    recalls = [item[recall_key] for item in queries if item.get(recall_key) is not None]
    mrrs = [item[mrr_key] for item in queries if item.get(mrr_key) is not None]
    empty = [
        item["empty_result_correct"]
        for item in queries
        if item.get("empty_result_correct") is not None
    ]
    return {
        recall_key: {
            "value": mean(recalls) if recalls else None,
            "n": len(recalls),
            "queries": len(queries),
        },
        mrr_key: {
            "value": mean(mrrs) if mrrs else None,
            "n": len(mrrs),
        },
        "empty_result_correct": {
            "value": fraction(sum(bool(value) for value in empty), len(empty)),
            "numerator": sum(bool(value) for value in empty),
            "denominator": len(empty),
        },
    }
