"""Retrieval quality rubric: deterministic BM25 metrics on the public fixture."""

import json

from knowledge_agent.vault import Vault

from ..harness import FIXTURE_VAULT, RETRIEVAL_FILE, fixture_digest, rubric_result
from ..metrics import retrieval_scores, summarize_retrieval

RUBRIC_ID = "retrieval_quality"
TITLE = "Качество детерминированного поиска"
DESCRIPTION = (
    "BM25-поиск по публичному фикстурному корпусу с заранее заданными terms; без вызовов LLM."
)
RECALL_K = 3
RECALL_THRESHOLD = 0.90
MRR_THRESHOLD = 0.80


def run() -> dict:
    queries = json.loads(RETRIEVAL_FILE.read_text(encoding="utf-8"))
    vault = Vault(FIXTURE_VAULT)
    records = []
    try:
        for item in queries:
            result = vault.search(item["terms"])
            ranked = [entry["path"] for entry in result["results"]]
            records.append(
                {
                    "id": item["id"],
                    "query": item.get("query", ""),
                    "terms": item["terms"],
                    "relevant": item["relevant"],
                    "ranked": ranked,
                    **retrieval_scores(ranked, item["relevant"], RECALL_K),
                }
            )
    finally:
        vault.close()

    summary = summarize_retrieval(records, RECALL_K)
    recall_key = f"recall_at_{RECALL_K}"
    mrr_key = f"mrr_at_{RECALL_K}"
    recall = summary[recall_key]["value"]
    mrr = summary[mrr_key]["value"]
    empty = summary["empty_result_correct"]["value"]
    criteria = [
        {
            "id": "recall",
            "description": f"Recall@{RECALL_K} ≥ {RECALL_THRESHOLD:.2f} на фиксированном наборе",
            "passed": recall is not None and recall >= RECALL_THRESHOLD,
            "detail": f"{recall:.4f}" if recall is not None else "N/A",
        },
        {
            "id": "mrr",
            "description": f"MRR@{RECALL_K} ≥ {MRR_THRESHOLD:.2f} на фиксированном наборе",
            "passed": mrr is not None and mrr >= MRR_THRESHOLD,
            "detail": f"{mrr:.4f}" if mrr is not None else "N/A",
        },
        {
            "id": "empty",
            "description": "Все отрицательные запросы возвращают пустую выдачу",
            "passed": empty == 1.0,
            "detail": (
                f"{summary['empty_result_correct']['numerator']}/"
                f"{summary['empty_result_correct']['denominator']}"
            ),
        },
    ]
    return rubric_result(
        RUBRIC_ID,
        TITLE,
        DESCRIPTION,
        criteria,
        fixture_corpus_sha256=fixture_digest(),
        metrics=summary,
        queries=records,
    )
