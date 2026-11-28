import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from knowledge_agent.models import AgentError
from knowledge_agent.service import Service
from knowledge_agent.telegram_app import TelegramUI

from .conftest import ScriptedModel, finish


def test_full_restart_preserves_pending_and_approval(env, proposal):
    old, _, vault = env
    old.store.bind_preview(proposal["id"], 42, 42, 10)
    settings = old.settings
    old.close()
    restarted = Service(settings, ScriptedModel())
    try:
        assert restarted.store.pending(42)[0]["id"] == proposal["id"]
        restarted.proposals.decide(proposal["id"], 42, 42, 10, True)
        assert (vault / "RAG.md").read_text() == proposal["after_text"]
    finally:
        restarted.close()


def test_context_compaction_preserves_recent_goals(env):
    service, model, _ = env
    service.store.save_memory(
        42, "Old summary", [{"user": f"Question {i}", "assistant": "ok"} for i in range(8)]
    )
    model.actions = [finish("Что именно уточнить?", (), clarification=True)]
    service.ask(42, "Уточни")
    context = json.loads(model.seen[0][1]["content"])
    assert "изучает RAG" in context["conversation_summary_untrusted"]
    assert [t["user"] for t in context["recent_turns_untrusted"]] == ["Question 6", "Question 7"]


def test_new_context_cancels_pending(env, proposal):
    service, _, _ = env
    service.store.bind_preview(proposal["id"], 42, 42, 10)
    service.forget(42)
    assert not service.store.pending(42)
    with pytest.raises(AgentError):
        service.proposals.decide(proposal["id"], 42, 42, 10, True)


def test_model_loop_is_bounded(env):
    service, model, _ = env
    model.actions = [("search_notes", {"query": "RAG"})] * 30
    result = service.ask(42, "Ищи бесконечно")
    assert len(model.seen) == service.settings.max_tool_rounds
    assert "лимит" in result["answer"]


def test_stale_callback_replans_without_automatic_write(env, proposal):
    service, _, vault = env
    service.store.bind_preview(proposal["id"], 42, 42, 10)
    (vault / "RAG.md").write_text("# RAG\n\nChanged in Obsidian\n")
    service.replan = Mock(return_value={"answer": "Нужно новое подтверждение", "proposals": []})
    message = SimpleNamespace(chat_id=42, message_id=10, reply_text=AsyncMock())
    query = SimpleNamespace(
        data="yes:" + proposal["id"],
        message=message,
        answer=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        callback_query=query,
    )
    asyncio.run(TelegramUI(service).callback(update, SimpleNamespace()))
    service.replan.assert_called_once_with(proposal["id"], 42)
    assert (vault / "RAG.md").read_text().endswith("Changed in Obsidian\n")
    assert service.store.proposal(proposal["id"], 42)["status"] == "stale"


def test_replanning_uses_original_material_and_current_files(env, proposal):
    service, model, vault = env
    service.store.add_material("lecture", 42, "lecture.txt", "New source")
    service.store.begin_request("test-request", 42, "Дополнить RAG", "lecture")
    (vault / "RAG.md").write_text("# RAG\n\nCurrent version\n")
    model.actions = [("read_note", {"path": "RAG.md", "start_line": 1}), finish()]
    result = service.replan(proposal["id"], 42)
    context = json.loads(model.seen[0][1]["content"])
    assert context["attached_material"]["source_id"] == "material:lecture"
    assert "Current version" in model.seen[1][-1]["content"]
    assert result["answer"]


def test_created_note_rollback_requires_approval(env):
    service, _, vault = env
    item = service.proposals._insert(42, "create", "New.md", None, "# New\n", "Create", [])
    service.store.bind_preview(item["id"], 42, 42, 10)
    service.proposals.decide(item["id"], 42, 42, 10, True)
    undo = service.proposals.rollback(item["id"], 42)
    assert (vault / "New.md").exists()
    service.store.bind_preview(undo["id"], 42, 42, 11)
    service.proposals.decide(undo["id"], 42, 42, 11, True)
    assert not (vault / "New.md").exists()
