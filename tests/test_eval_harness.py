"""Tests for the rubric harness itself (metric formulas and fixture smoke test).

The actual deterministic measurement of the agent is ``python -m evals.deterministic.run``.
These tests only keep ``evals/`` reliable alongside the regular test suite.
"""

from evals.deterministic.harness import fixture_digest
from evals.deterministic.metrics import retrieval_scores, summarize_retrieval
from evals.deterministic.rubrics import run_all


def test_retrieval_scores_handle_empty_and_multiple_relevant():
    result = retrieval_scores(["noise.md", "B.md", "A.md"], ["A.md", "B.md"], k=3)
    assert result["recall_at_3"] == 1.0
    assert result["mrr_at_3"] == 0.5
    empty = retrieval_scores([], [], k=3)
    assert empty["recall_at_3"] is None
    assert empty["mrr_at_3"] is None
    assert empty["empty_result_correct"] is True
    assert retrieval_scores(["A.md"], [], k=3)["empty_result_correct"] is False


def test_retrieval_summary_keeps_empty_queries_separate():
    queries = [
        {"relevant": ["A.md"], **retrieval_scores(["A.md"], ["A.md"])},
        {"relevant": ["A.md", "B.md"], **retrieval_scores(["A.md"], ["A.md", "B.md"])},
        {"relevant": [], **retrieval_scores([], [])},
    ]
    summary = summarize_retrieval(queries, k=3)
    assert summary["recall_at_3"] == {"value": 0.75, "n": 2, "queries": 3}
    assert summary["mrr_at_3"] == {"value": 1.0, "n": 2}
    assert summary["empty_result_correct"] == {
        "value": 1.0,
        "numerator": 1,
        "denominator": 1,
    }


def test_public_rubric_suite_passes():
    result = run_all()
    assert result["overall"] == {"status": "pass", "passed": 3, "total": 3}
    assert len(result["fixture_corpus_sha256"]) == 64
    assert fixture_digest() == result["fixture_corpus_sha256"]
    rubrics = {item["id"]: item for item in result["rubrics"]}
    assert set(rubrics) == {"approval_gate", "retrieval_quality", "citation_integrity"}
    for rubric in rubrics.values():
        assert rubric["status"] == "pass"
        assert rubric["score"]["passed"] == rubric["score"]["total"]
        assert all(item["passed"] for item in rubric["criteria"])
    retrieval = rubrics["retrieval_quality"]["metrics"]
    assert retrieval["recall_at_3"]["value"] == 1.0
    assert retrieval["mrr_at_3"]["value"] == 1.0
    assert retrieval["empty_result_correct"]["numerator"] == 3
