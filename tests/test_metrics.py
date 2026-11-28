import pytest

from knowledge_agent.metrics import percentile, retrieval_scores, summarize_run


def test_retrieval_counts_gold_docs_and_first_relevant_rank():
    result = retrieval_scores(["noise.md", "B.md", "B.md", "A.md"], ["A.md", "B.md"])
    assert result["recall_at_8"] == 1
    assert result["mrr_at_8"] == 0.5
    assert retrieval_scores(["A.md"], ["A.md", "B.md"])["recall_at_8"] == 0.5


def test_missing_evidence_is_unknown_not_perfect_score():
    assert retrieval_scores([], ["A.md"])["recall_at_8"] == 0
    assert retrieval_scores([], [])["recall_at_8"] is None
    assert retrieval_scores([], [])["empty_result_correct"] is True
    summary = summarize_run([{"id": "missing", "automatic_pass": True}])
    assert summary["groundedness"]["value"] is None
    assert summary["task_success_rate"] == {"value": None, "n": 0}


def test_manual_ratios_use_actual_denominators_and_missing_cases_visible():
    cases = [
        {
            "id": "a",
            "automatic_pass": True,
            "answer": "a",
            "read_recall": 0.5,
            "metrics": {"latency_ms": 100, "tool_calls": 3},
        },
        {"id": "b", "automatic_pass": False},
    ]
    reviews = {
        "a": {"task_success": True, "supported_claims": 3, "checked_claims": 4},
        "b": {"task_success": False, "supported_claims": 1, "checked_claims": 6},
    }
    result = summarize_run(cases, reviews)
    assert result["groundedness"]["value"] == 0.4  # micro: 4/10, not mean(3/4,1/6)
    assert result["task_success_rate"] == {"value": 0.5, "n": 2}
    assert result["agent_completion_rate"] == 0.5
    assert result["latency_p95_ms"] == 100


@pytest.mark.parametrize(
    "review",
    [
        {"task_success": "yes"},
        {"supported_claims": 5, "checked_claims": 4},
        {"supported_claims": -1, "checked_claims": 4},
        {"supported_claims": 2, "checked_claims": None},
    ],
)
def test_invalid_annotations_are_rejected(review):
    with pytest.raises(ValueError):
        summarize_run([{"id": "x"}], {"x": review})


def test_unknown_review_and_duplicate_case_ids_are_rejected():
    with pytest.raises(ValueError):
        summarize_run([{"id": "x"}], {"another": {}})
    with pytest.raises(ValueError):
        summarize_run([{"id": "x"}, {"id": "x"}])


def test_nearest_rank_percentile():
    assert percentile([], 0.95) is None
    assert percentile([1, 2, 3, 4], 0.5) == 2
    assert percentile([1, 2, 3, 4], 0.95) == 4
