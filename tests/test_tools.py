import pytest
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from knowledge_agent.models import AgentError, evidence_sha
from knowledge_agent.tools import build_tools
from knowledge_agent.vault import digest


def test_catalog_comes_from_decorated_functions_and_has_no_write_authority():
    catalog = build_tools()
    assert all(isinstance(t, BaseTool) for t in catalog.values())
    assert set(catalog) == {
        "search_notes",
        "read_note",
        "read_material",
        "prepare_create",
        "prepare_patch",
        "propose_preference",
        "propose_forget_preference",
        "finish_answer",
    }
    for t in catalog.values():
        properties = t.get_input_schema().model_json_schema()["properties"]
        assert not {"owner", "approved", "state", "agent", "call_id"} & properties.keys()


def test_docstrings_and_literal_enum_reach_the_schema():
    catalog = build_tools()
    change = catalog["prepare_create"]
    schema = change.get_input_schema().model_json_schema()
    assert change.description == "Предложить новую заметку без записи файла."
    assert set(schema["properties"]) == {"path", "content", "rationale", "citations"}
    assert schema["properties"]["content"]["description"] == "Новый Markdown-текст."
    assert schema["additionalProperties"] is False
    patch = catalog["prepare_patch"]
    patch_schema = patch.get_input_schema().model_json_schema()
    assert patch.description == (
        "Предложить точные правки строк существующей заметки без записи файла."
    )
    assert set(patch_schema["properties"]) == {"path", "edits", "rationale", "citations"}
    assert patch_schema["additionalProperties"] is False
    assert (
        catalog["search_notes"]
        .get_input_schema()
        .model_json_schema()["properties"]["terms"]["description"]
        .startswith("Слова")
    )


def test_prompt_redirects_catalog_and_file_views_to_commands():
    from knowledge_agent.agent import SYSTEM_PROMPT

    assert "/notes" in SYSTEM_PROMPT
    assert "/note <путь>" in SYSTEM_PROMPT
    assert "/tags" in SYSTEM_PROMPT and "/backlinks" in SYSTEM_PROMPT
    assert "/meta <путь>" in SYSTEM_PROMPT
    assert "/move" in SYSTEM_PROMPT
    assert "/remember" in SYSTEM_PROMPT
    assert "propose_preference" in SYSTEM_PROMPT
    assert "propose_forget_preference" in SYSTEM_PROMPT
    assert "/feedback" not in SYSTEM_PROMPT and "/history" not in SYSTEM_PROMPT
    assert "/help" in SYSTEM_PROMPT
    assert "list_notes" not in SYSTEM_PROMPT
    assert "inventory" not in SYSTEM_PROMPT


def test_finish_answer_schema_is_structured_and_file_level():
    schema = build_tools()["finish_answer"].get_input_schema().model_json_schema()
    assert set(schema["properties"]) == {
        "answer",
        "sources",
        "insufficient_evidence",
        "clarification",
    }
    assert "citations" not in schema["properties"]
    assert schema["properties"]["answer"]["maxLength"] == 8000
    assert schema["properties"]["sources"]["items"]["$ref"].endswith("SourceRef")


def test_tool_schema_rejects_injected_owner_and_approval(env):
    service, _, _ = env
    tool = build_tools(service.agent, {})["search_notes"]
    with pytest.raises(ValidationError):
        tool.invoke({"terms": ["RAG"], "owner": 99, "approved": True})


def test_vault_list_paths_filters_without_reading_content(env):
    service, _, vault = env
    (vault / "01_language").mkdir()
    (vault / "01_language" / "Functions.md").write_text("# Функции\n", encoding="utf-8")
    assert service.vault.list_paths() == [
        "Embeddings.md",
        "RAG.md",
        "01_language/Functions.md",
    ]
    assert service.vault.list_paths("01_language") == ["01_language/Functions.md"]
    assert service.vault.list_paths("RAG.md") == ["RAG.md"]
    with pytest.raises(AgentError):
        service.vault.list_paths("../outside")


def test_finish_answer_accepts_one_file_level_source(env):
    service, _, vault = env
    raw = (vault / "RAG.md").read_bytes()
    state = {
        "evidence": [
            {"source_id": "note:RAG.md", "start_line": 1, "end_line": 3, "sha256": digest(raw)}
        ],
        "owner": 42,
    }
    tool = build_tools(service.agent, state)["finish_answer"]
    result = tool.invoke(
        {
            "answer": "## Вывод\n\nКраткий ответ.",
            "sources": [{"source_id": "note:RAG.md"}, {"source_id": "note:RAG.md"}],
            "insufficient_evidence": False,
            "clarification": False,
        }
    )
    assert result["status"] == "finished"
    assert "### Источники" in state["answer"]
    assert state["answer"].count("note:RAG.md") == 1
    assert state["answer"].count("1. `note:RAG.md`") == 1
    assert ":L" not in state["answer"]


def test_finish_answer_rejects_truncated_markdown(env):
    service, _, vault = env
    raw = (vault / "RAG.md").read_bytes()
    state = {
        "evidence": [
            {"source_id": "note:RAG.md", "start_line": 1, "end_line": 3, "sha256": digest(raw)}
        ],
        "owner": 42,
    }
    tool = build_tools(service.agent, state)["finish_answer"]
    with pytest.raises(AgentError, match="незакрытую разметку.*inline-код"):
        tool.invoke(
            {
                "answer": "## Слайсы\n\nТекст.\n\nЕсли `len",
                "sources": [{"source_id": "note:RAG.md"}],
                "insufficient_evidence": False,
                "clarification": False,
            }
        )


def test_finish_answer_rejects_unread_source(env):
    service, _, _ = env
    state = {"evidence": [], "owner": 42}
    tool = build_tools(service.agent, state)["finish_answer"]
    with pytest.raises(AgentError, match="непрочитанные"):
        tool.invoke(
            {
                "answer": "## Вывод\n\nКраткий ответ.",
                "sources": [{"source_id": "note:RAG.md"}],
                "insufficient_evidence": False,
                "clarification": False,
            }
        )


def test_evidence_sha_requires_contiguous_read_ranges():
    sha = "a" * 64
    pages = [
        {"source_id": "note:RAG.md", "start_line": 1, "end_line": 3, "sha256": sha},
        {"source_id": "note:RAG.md", "start_line": 4, "end_line": 11, "sha256": sha},
    ]
    assert evidence_sha(pages, "note:RAG.md", 1, 11) == sha
    gap = [pages[0], {**pages[1], "start_line": 5}]
    assert evidence_sha(gap, "note:RAG.md", 1, 11) is None


def test_tool_replay_reuses_staged_proposal_id(env):
    service, _, vault = env
    raw = (vault / "RAG.md").read_bytes()

    def state():
        return {
            "owner": 42,
            "request_id": "a" * 32,
            "replan_count": 0,
            "proposals": [],
            "evidence": [
                {"source_id": "note:RAG.md", "start_line": 1, "end_line": 11, "sha256": digest(raw)}
            ],
        }

    args = {
        "path": "RAG.md",
        "edits": [
            {
                "start_line": 7,
                "end_line": 7,
                "expected_text": "BM25 — лексический поиск.\n",
                "replacement": "BM25: точные термины.\n",
            }
        ],
        "rationale": "Уточнение",
        "citations": [{"source_id": "note:RAG.md", "start_line": 7, "end_line": 7}],
    }
    first = build_tools(service.agent, state(), "same-call")["prepare_patch"].invoke(args)
    retried = build_tools(service.agent, state(), "same-call")["prepare_patch"].invoke(args)
    assert first["proposal_id"] == retried["proposal_id"]
    assert service.store.db.execute("SELECT count(*) FROM proposals").fetchone()[0] == 1
    assert (vault / "RAG.md").read_bytes() == raw


def test_prepare_patch_inserts_section_via_line_edit(env):
    service, _, vault = env
    raw = (vault / "RAG.md").read_bytes()
    total = len(raw.decode("utf-8").splitlines())
    state = {
        "owner": 42,
        "request_id": "b" * 32,
        "replan_count": 0,
        "proposals": [],
        "evidence": [
            {"source_id": "note:RAG.md", "start_line": 1, "end_line": total, "sha256": digest(raw)}
        ],
    }
    tool = build_tools(service.agent, state, "insert-call")["prepare_patch"]
    result = tool.invoke(
        {
            "path": "RAG.md",
            "edits": [
                {
                    "start_line": total + 1,
                    "end_line": total,
                    "expected_text": "",
                    "replacement": "\n## Новый раздел\n\nТекст дополнения.\n",
                }
            ],
            "rationale": "Дополнение раздела.",
            "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
        }
    )
    assert result["status"] == "draft"
    item = service.store.proposal(result["proposal_id"], 42)
    assert "## Новый раздел" in item["after_text"]
    assert (vault / "RAG.md").read_bytes() == raw
