import pytest
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from knowledge_agent.tools import build_tools
from knowledge_agent.vault import digest


def test_catalog_comes_from_decorated_functions_and_has_no_write_authority():
    catalog = build_tools()
    assert all(isinstance(t, BaseTool) for t in catalog.values())
    assert set(catalog) == {
        "search_notes",
        "read_note",
        "read_material",
        "prepare_change",
        "prepare_patch",
        "finish_answer",
    }
    for t in catalog.values():
        properties = t.get_input_schema().model_json_schema()["properties"]
        assert not {"owner", "approved", "state", "agent", "call_id"} & properties.keys()


def test_docstrings_and_literal_enum_reach_the_schema():
    catalog = build_tools()
    change = catalog["prepare_change"]
    schema = change.get_input_schema().model_json_schema()
    assert change.description == "Предложить новую заметку или дополнение раздела без записи файла."
    assert schema["properties"]["operation"]["enum"] == ["create", "append_section"]
    assert schema["properties"]["operation"]["description"].startswith("create")
    assert schema["properties"]["content"]["description"] == "Новый Markdown-текст."
    assert schema["additionalProperties"] is False
    assert (
        catalog["search_notes"]
        .get_input_schema()
        .model_json_schema()["properties"]["terms"]["description"]
        .startswith("Слова")
    )


def test_tool_schema_rejects_injected_owner_and_approval(env):
    service, _, _ = env
    tool = build_tools(service.agent, {})["search_notes"]
    with pytest.raises(ValidationError):
        tool.invoke({"terms": ["RAG"], "owner": 99, "approved": True})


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
