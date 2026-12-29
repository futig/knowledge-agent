"""Offline tests for the live evaluation harness and judge parsers."""

import json

import pytest

from evals.live.harness import load_tasks, run_case
from evals.live.judge import JudgeError, parse_json_object, score_case
from evals.live.metrics import summarize_live
from evals.live.rubrics import groundedness, task_success


class ScriptedModel:
    def __init__(self, actions):
        self.actions = list(actions)

    def complete(self, messages, tools):
        name, arguments = self.actions.pop(0)
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-live-test",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            ],
        }

    def summarize(self, summary, turns):
        return ""

    def revise(self, draft, instruction, path="", *, allow_path_change=False):
        raise AssertionError("Unexpected revision")


def finish_answer(paths):
    return (
        "finish_answer",
        {
            "answer": (
                "## RAG\n\n"
                "RAG объединяет поиск и генерацию.\n\n"
                "### Как это работает\n\n"
                "- Поиск находит релевантные заметки.\n"
                "- Ответ опирается на прочитанные источники."
            ),
            "sources": [{"source_id": "note:" + path} for path in paths],
            "insufficient_evidence": False,
            "clarification": False,
        },
    )


def test_live_fixture_tasks_validate():
    tasks = load_tasks()
    assert len(tasks) == 4
    assert {task["id"] for task in tasks} == {
        "live-01-rag-basics",
        "live-02-search-compare",
        "live-03-missing-weather",
        "live-04-create-hybrid-note",
    }
    assert all(task["success_checks"] for task in tasks)


def test_live_collect_runs_isolated_answer_case_without_api():
    task = load_tasks()[0]
    model = ScriptedModel(
        [
            ("read_note", {"path": "rag/basics.md", "start_line": 1}),
            finish_answer(["rag/basics.md"]),
        ]
    )
    case = run_case(task, model=model)
    assert case["error"] is None
    assert "rag/basics.md" in case["answer"]
    assert case["read_paths"] == ["rag/basics.md"]
    assert case["read_fragments"][0]["raw_text"]
    assert case["tree_before"] == case["tree_after_ask"] == case["tree_after"]
    assert case["waiting"] is False


def test_live_collect_approves_proposed_create_in_isolated_copy():
    task = next(item for item in load_tasks() if item["action"] == "approve")
    model = ScriptedModel(
        [
            ("read_note", {"path": "search/bm25.md", "start_line": 1}),
            ("read_note", {"path": "search/embeddings.md", "start_line": 1}),
            (
                "prepare_change",
                {
                    "path": "rag/hybrid.md",
                    "operation": "create",
                    "heading": "",
                    "content": "# Гибридный поиск\n\nОбъединяет BM25 и эмбеддинги.\n",
                    "rationale": "Краткая заметка по прочитанным источникам.",
                    "citations": [
                        {"source_id": "note:search/bm25.md", "start_line": 1, "end_line": 3},
                        {
                            "source_id": "note:search/embeddings.md",
                            "start_line": 1,
                            "end_line": 3,
                        },
                    ],
                },
            ),
            finish_answer(["search/bm25.md", "search/embeddings.md"]),
        ]
    )
    case = run_case(task, model=model)
    assert case["error"] is None
    assert case["decisions"][0]["status"] == "applied"
    assert case["proposals"][0]["path"] == "rag/hybrid.md"
    assert "rag/hybrid.md" in case["tree_after"]
    assert "rag/hybrid.md" not in case["tree_before"]


class FakeJudge:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete_json(self, system, user):
        self.calls.append((system, user))
        return self.responses.pop(0)


def _sample_case():
    task = load_tasks()[0]
    case = run_case(
        task,
        model=ScriptedModel(
            [
                ("read_note", {"path": "rag/basics.md", "start_line": 1}),
                finish_answer(["rag/basics.md"]),
            ]
        ),
    )
    return task, case


def test_score_case_with_fake_judge_and_metrics():
    task, case = _sample_case()
    judge = FakeJudge(
        [
            {
                "task_success": True,
                "reason": "Критерии выполнены.",
                "checks": [{"name": "rag", "passed": True, "reason": "Поиск назван."}],
            },
            {
                "claims": [
                    {
                        "text": "RAG объединяет поиск и генерацию.",
                        "supported": True,
                        "source_id": "note:rag/basics.md",
                        "start_line": 1,
                        "end_line": 6,
                        "reason": "Прямо сказано в заметке.",
                    },
                    {
                        "text": "RAG всегда использует только BM25.",
                        "supported": False,
                        "source_id": None,
                        "start_line": None,
                        "end_line": None,
                        "reason": "В заметке этого нет.",
                    },
                ]
            },
        ]
    )
    scores = score_case(case, task, judge)
    assert len(judge.calls) == 2
    assert scores["task_success"]["value"] is True
    assert scores["groundedness"]["supported"] == 1
    assert scores["groundedness"]["checked"] == 2
    assert scores["groundedness"]["value"] == 0.5
    case["scores"] = scores
    summary = summarize_live([case])
    assert summary["task_success_rate"] == {
        "value": 1.0,
        "numerator": 1,
        "denominator": 1,
        "n": 1,
    }
    assert summary["groundedness"] == {
        "value": 0.5,
        "numerator": 1,
        "denominator": 2,
        "annotated_cases": 1,
    }
    assert summary["coverage"]["status"] == "final"


def test_error_case_scores_as_failed_task_success_and_no_groundedness():
    task = load_tasks()[0]
    case = {"id": task["id"], "error": "RuntimeError: provider unavailable"}
    scores = score_case(case, task, FakeJudge([]))
    case["scores"] = scores
    assert scores["task_success"]["value"] is False
    assert scores["groundedness"]["value"] is None
    assert scores["groundedness"]["checked"] == 0
    summary = summarize_live([case])
    assert summary["task_success_rate"]["value"] == 0.0
    assert summary["groundedness"]["value"] is None
    assert summary["errors"] == 1


def test_live_paid_commands_refuse_without_allow_paid():
    from evals.live.run import main

    for command in (
        ["collect", "--run", "x"],
        ["score", "--run", "x"],
        ["evaluate", "--run", "x"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(command)
        assert "--allow-paid" in str(exc.value)


def test_write_summary_creates_json_and_markdown(tmp_path):
    from evals.live.run import _write_summary

    manifest = {
        "run": "test",
        "app_version": "0.3.0",
        "git_commit": "abc",
        "model": "fake",
        "task_count": 1,
    }
    cases = [
        {
            "id": "case-1",
            "family": "exact",
            "scores": {
                "task_success": {"value": True},
                "groundedness": {
                    "value": 0.5,
                    "supported": 1,
                    "checked": 2,
                },
            },
            "error": None,
        }
    ]
    summary = _write_summary(tmp_path, manifest, cases)
    assert summary["task_success_rate"]["value"] == 1.0
    assert summary["groundedness"]["value"] == 0.5
    assert "Task Success Rate" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "1/2 (50.0%)" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert (tmp_path / "summary.json").is_file()


def test_judge_parsing_tolerates_code_fence_and_rejects_invalid():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object(' prefix {"a": 1} suffix ') == {"a": 1}
    with pytest.raises(JudgeError):
        parse_json_object("not json")
    with pytest.raises(ValueError):
        task_success.parse_verdict({"task_success": "yes", "checks": []})
    with pytest.raises(ValueError):
        groundedness.parse_verdict({"claims": [{"text": "x", "supported": "yes"}]})
    with pytest.raises(JudgeError):
        score_case(
            {"id": "x", "error": None},
            load_tasks()[0],
            FakeJudge([{"bad": True}]),
            rubrics=("task_success",),
        )
