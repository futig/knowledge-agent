import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from knowledge_agent.models import AgentError, Conflict
from knowledge_agent.service import Service
from knowledge_agent.telegram_app import TelegramUI

from .conftest import ScriptedModel, finish, run_ui


def test_full_restart_preserves_native_interrupt_and_approval(env, native_proposal):
    old, _, vault = env
    old.bind_preview(native_proposal["id"], 42, 42, 10)
    thread_id = old.snapshot(42).config["configurable"]["thread_id"]
    settings = old.settings
    old.close()
    restarted = Service(settings, ScriptedModel())
    try:
        snapshot = restarted.snapshot(42)
        assert snapshot.config["configurable"]["thread_id"] == thread_id
        assert snapshot.tasks[0].interrupts
        result = restarted.decide(native_proposal["id"], 42, 42, 10, True)
        assert result["completed"] and not restarted.pending(42)
        assert (vault / "RAG.md").read_text() == native_proposal["after_text"]
        assert "применено" in restarted.snapshot(42).values["history"][-1].content
    finally:
        restarted.close()


def test_apply_replaces_long_preview_answer_with_short_status(env, native_proposal):
    service, _, _ = env
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    result = service.decide(native_proposal["id"], 42, 42, 10, True)
    assert result["answer"].startswith("Готово.")
    assert "Ответ по базе." not in result["answer"]


def test_context_compaction_is_checkpointed_and_preserves_recent_goals(env):
    service, model, _ = env
    history = []
    for i in range(8):
        history += [
            HumanMessage(content=f"Question {i}", id=f"u{i}"),
            AIMessage(content="ok", id=f"a{i}"),
        ]
    config = service.snapshot(42).config
    service.agent.graph.update_state(
        config, {"history": history, "summary": "Old summary"}, as_node="finalize"
    )
    model.actions = [finish("Что именно уточнить?", (), clarification=True)]
    service.ask(42, "Уточни")
    context = json.loads(model.seen[0][1]["content"])
    assert "изучает RAG" in context["conversation_summary_untrusted"]
    assert [t["user"] for t in context["recent_turns_untrusted"]] == ["Question 6", "Question 7"]
    assert len(service.snapshot(42).values["history"]) == 6


def test_new_context_cancels_pending_and_rotates_thread(env, native_proposal):
    service, _, vault = env
    before = (vault / "RAG.md").read_bytes()
    old_thread = service.snapshot(42).config["configurable"]["thread_id"]
    service.forget(42)
    assert not service.pending(42)
    assert service.snapshot(42).config["configurable"]["thread_id"] != old_thread
    assert not service.snapshot(42).values["history"]
    assert old_thread not in {
        item.config["configurable"]["thread_id"] for item in service.agent.saver.list(None)
    }
    assert service.store.proposal(native_proposal["id"], 42)["status"] == "rejected"
    assert (vault / "RAG.md").read_bytes() == before
    with pytest.raises(AgentError):
        service.decide(native_proposal["id"], 42, 42, 10, True)


def test_forget_deletes_all_previous_threads(env):
    service, _, _ = env
    first = service.snapshot(42).config["configurable"]["thread_id"]
    service.forget(42)
    second = service.snapshot(42).config["configurable"]["thread_id"]
    service.forget(42)
    threads = {item.config["configurable"]["thread_id"] for item in service.agent.saver.list(None)}
    assert first not in threads and second not in threads


def test_model_loop_is_bounded(env):
    service, model, _ = env
    model.actions = [("search_notes", {"terms": ["RAG"]})] * 30
    result = service.ask(42, "Ищи бесконечно")
    assert len(model.seen) == service.settings.max_tool_rounds
    assert "лимит" in result["answer"]
    assert "/pending" not in result["answer"]
    assert "Остался последний раунд" in model.seen[-1][-1]["content"]


def test_revise_pending_diff_updates_text_without_writing(env, native_proposal):
    service, model, vault = env
    pid = native_proposal["id"]
    service.bind_preview(pid, 42, 42, 10)
    before = (vault / "RAG.md").read_bytes()
    revised = native_proposal["after_text"].replace(
        "Используйте точные термины.", "Используйте точные термины и синонимы."
    )
    model.revision = revised
    result = service.revise(pid, 42, "Добавь синонимы")
    assert result["old_message_id"] == 10
    assert model.revisions[-1]["instruction"] == "Добавь синонимы"
    item = service.store.proposal(pid, 42)
    assert item["after_text"] == revised
    assert item["message_id"] is None
    assert (vault / "RAG.md").read_bytes() == before
    assert service.pending(42)[0]["id"] == pid
    assert service.snapshot(42).next
    service.bind_preview(pid, 42, 42, 11)
    service.decide(pid, 42, 42, 11, True)
    assert (vault / "RAG.md").read_text() == revised


def test_revision_can_remove_citation_block_on_request(env):
    service, model, vault = env
    pid = _new_note_proposal(service, model)
    service.bind_preview(pid, 42, 42, 10)
    original = service.store.proposal(pid, 42)["after_text"]
    assert "Источники дополнения:" in original
    revised = original.split("\n\nИсточники дополнения:")[0] + "\n"
    revised = revised.replace("Текст заметки.", "Изменённый текст.")
    assert "Источники дополнения:" not in revised
    model.revision = revised
    result = service.revise(pid, 42, "Убери блок «Источники дополнения»")
    item = service.store.proposal(pid, 42)
    assert "Источники дополнения:" not in item["after_text"]
    assert "Изменённый текст." in item["after_text"]
    assert result["proposal"]["after_text"] == item["after_text"]
    assert json.loads(item["citations"])[0]["source_id"] == "note:RAG.md"
    assert not (vault / "New.md").exists()


def test_failed_revision_restores_old_diff_binding(env, native_proposal):
    service, model, vault = env
    pid = native_proposal["id"]
    service.bind_preview(pid, 42, 42, 10)
    before = (vault / "RAG.md").read_bytes()
    model.revise = Mock(side_effect=RuntimeError("boom"))
    with pytest.raises(AgentError) as error:
        service.revise(pid, 42, "Сломай")
    assert "обновить" in str(error.value)
    item = service.store.proposal(pid, 42)
    assert item["status"] == "pending"
    assert item["message_id"] == 10
    assert (vault / "RAG.md").read_bytes() == before


def test_revision_rejects_changed_base_without_model_call(env, native_proposal):
    service, model, vault = env
    pid = native_proposal["id"]
    service.bind_preview(pid, 42, 42, 10)
    model.revision = "# changed\n"
    (vault / "RAG.md").write_text("# changed outside the agent\n")
    with pytest.raises(AgentError) as error:
        service.revise(pid, 42, "Поправь")
    assert "изменился" in str(error.value)
    assert not model.revisions
    assert service.store.proposal(pid, 42)["message_id"] == 10


def test_revise_new_note_draft_and_create_on_confirmation(env):
    service, model, vault = env
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_change",
            {
                "path": "New.md",
                "operation": "create",
                "heading": "",
                "content": "# New\n\n## На собеседовании\n\nВопрос.\n",
                "rationale": "Новая заметка.",
                "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
            },
        ),
        finish(),
    ]
    result = service.ask(42, "Создай заметку")
    pid = result["proposals"][0]["id"]
    service.bind_preview(pid, 42, 42, 10)
    revised = "# New\n\nБез раздела.\n\nИсточники дополнения:\n- note:RAG.md:L1-L3\n"
    model.revision = revised
    service.revise(pid, 42, "Убери раздел «На собеседовании»")
    item = service.store.proposal(pid, 42)
    assert item["before_text"] is None and item["after_text"] == revised
    assert not (vault / "New.md").exists()
    service.bind_preview(pid, 42, 42, 11)
    service.decide(pid, 42, 42, 11, True)
    assert (vault / "New.md").read_text() == revised


def _new_note_proposal(service, model):
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_change",
            {
                "path": "New.md",
                "operation": "create",
                "heading": "",
                "content": "# New\n\nТекст заметки.\n",
                "rationale": "Новая заметка.",
                "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
            },
        ),
        finish(),
    ]
    result = service.ask(42, "Создай заметку")
    return result["proposals"][0]["id"]


def test_revise_new_note_can_change_path_without_changing_text(env):
    service, model, vault = env
    pid = _new_note_proposal(service, model)
    service.bind_preview(pid, 42, 42, 10)
    original = service.store.proposal(pid, 42)["after_text"]
    model.revision = {"draft": original, "path": "Topics/New.md"}
    service.revise(pid, 42, "Перенеси в Topics")
    assert model.revisions[-1]["allow_path_change"] is True
    item = service.store.proposal(pid, 42)
    assert item["path"] == "Topics/New.md"
    assert item["after_text"] == original
    assert item["message_id"] is None
    assert not (vault / "New.md").exists()
    assert not (vault / "Topics").exists()
    service.bind_preview(pid, 42, 42, 11)
    service.decide(pid, 42, 42, 11, True)
    assert (vault / "Topics" / "New.md").read_text() == original
    assert not (vault / "New.md").exists()


def test_revise_new_note_rejects_existing_target_path(env):
    service, model, _ = env
    pid = _new_note_proposal(service, model)
    service.bind_preview(pid, 42, 42, 10)
    original = service.store.proposal(pid, 42)["after_text"]
    model.revision = {"draft": original, "path": "RAG.md"}
    with pytest.raises(Conflict, match="уже существует"):
        service.revise(pid, 42, "Перенеси в RAG.md")
    item = service.store.proposal(pid, 42)
    assert item["path"] == "New.md"
    assert item["after_text"] == original
    assert item["message_id"] == 10


def test_revise_existing_note_cannot_change_path(env, native_proposal):
    service, model, _ = env
    pid = native_proposal["id"]
    service.bind_preview(pid, 42, 42, 10)
    model.revision = {"draft": native_proposal["after_text"], "path": "Moved.md"}
    with pytest.raises(AgentError, match="только у новой заметки"):
        service.revise(pid, 42, "Перенеси в Moved.md")
    item = service.store.proposal(pid, 42)
    assert item["path"] == "RAG.md"
    assert item["message_id"] == 10


def test_stale_callback_replans_without_automatic_write(env, native_proposal):
    service, model, vault = env
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    (vault / "RAG.md").write_text("# RAG\n\nChanged in Obsidian\n")
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_patch",
            {
                "path": "RAG.md",
                "edits": [
                    {
                        "start_line": 3,
                        "end_line": 3,
                        "expected_text": "Changed in Obsidian\n",
                        "replacement": "Changed in Obsidian; new.\n",
                    }
                ],
                "rationale": "Новая версия",
                "citations": [{"source_id": "note:RAG.md", "start_line": 3, "end_line": 3}],
            },
        ),
        finish(),
    ]
    message = SimpleNamespace(
        chat_id=42,
        message_id=10,
        reply_text=AsyncMock(),
        reply_document=AsyncMock(return_value=SimpleNamespace(chat_id=42, message_id=11)),
    )
    query = SimpleNamespace(
        data="yes:" + native_proposal["id"],
        message=message,
        answer=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        callback_query=query,
    )
    run_ui(TelegramUI(service), "callback", update, SimpleNamespace())
    assert (vault / "RAG.md").read_text().endswith("Changed in Obsidian\n")
    assert service.store.proposal(native_proposal["id"], 42)["status"] == "stale"
    fresh = service.pending(42)[0]
    assert fresh["id"] != native_proposal["id"]
    service.decide(fresh["id"], 42, 42, 11, True)
    assert "new." in (vault / "RAG.md").read_text()


def test_same_thread_separate_request_ids_and_durable_history(env):
    service, model, _ = env
    model.actions = [finish("Уточните?", (), clarification=True)]
    first = service.ask(42, "Помоги")
    model.actions = [finish("Да, уточните тему.", (), clarification=True)]
    second = service.ask(42, "Помнишь вопрос?")
    assert first["thread_id"] == second["thread_id"]
    assert first["request_id"] != second["request_id"]
    assert len(service.snapshot(42).values["history"]) == 4
    assert "Помоги" in model.seen[-1][1]["content"]
    assert not service.store.db.execute(
        "SELECT 1 FROM sqlite_master WHERE name IN ('conversations','requests')"
    ).fetchone()


def test_pending_blocks_new_task_and_wrong_callback_preserves_interrupt(env, native_proposal):
    service, model, _ = env
    calls = len(model.seen)
    with pytest.raises(AgentError, match="ожидает"):
        service.ask(42, "Да")
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    with pytest.raises(AgentError, match="не соответствует"):
        service.decide(native_proposal["id"], 42, 42, 11, True)
    assert service.pending(42)[0]["id"] == native_proposal["id"]
    assert len(model.seen) == calls


def test_reject_and_rollback_go_through_graph(env, native_proposal):
    service, _, vault = env
    before = (vault / "RAG.md").read_bytes()
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    result = service.decide(native_proposal["id"], 42, 42, 10, False)
    assert result["completed"] and (vault / "RAG.md").read_bytes() == before
    assert "отклонено" in service.snapshot(42).values["history"][-1].content


def test_cancel_keeps_conversation_and_never_writes(env, native_proposal):
    service, _, vault = env
    before = (vault / "RAG.md").read_bytes()
    service.cancel(42)
    assert not service.pending(42) and not service.snapshot(42).next
    assert len(service.snapshot(42).values["history"]) == 2
    assert (vault / "RAG.md").read_bytes() == before


def test_retry_continues_failed_graph_node(env):
    service, model, _ = env
    with pytest.raises(AgentError):
        service.ask(42, "Помоги")  # empty model script fails in model node
    assert service.snapshot(42).next == ("model",)
    model.actions = [finish("Уточните?", (), clarification=True)]
    result = service.retry(42)
    assert result["completed"] and len(service.snapshot(42).values["history"]) == 2


@pytest.mark.parametrize("after_write", [False, True])
def test_crash_in_apply_reconciles_then_never_reuses_an_uncommitted_confirmation(
    env, native_proposal, monkeypatch, after_write
):
    service, model, vault = env
    before = (vault / "RAG.md").read_bytes()
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    write = service.vault.write

    def fail(*args, **kwargs):
        if after_write:
            write(*args, **kwargs)
        raise OSError("simulated process failure")

    monkeypatch.setattr(service.vault, "write", fail)
    with pytest.raises(AgentError):
        service.decide(native_proposal["id"], 42, 42, 10, True)
    assert service.snapshot(42).next == ("apply",)
    settings = service.settings
    service.close()
    restarted = Service(settings, ScriptedModel())
    try:
        result = restarted.retry(42)
        if after_write:
            assert result["completed"]
            assert (vault / "RAG.md").read_text() == native_proposal["after_text"]
        else:
            assert result["waiting"] and (vault / "RAG.md").read_bytes() == before
            restarted.bind_preview(native_proposal["id"], 42, 42, 11)
            result = restarted.decide(native_proposal["id"], 42, 42, 11, True)
            assert result["completed"]
    finally:
        restarted.close()


@pytest.mark.parametrize("after_write, expected", [(False, "rejected"), (True, "applied")])
def test_cancel_reconciles_failed_apply(env, native_proposal, monkeypatch, after_write, expected):
    service, _, vault = env
    before = (vault / "RAG.md").read_bytes()
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    write = service.vault.write

    def fail(*args, **kwargs):
        if after_write:
            write(*args, **kwargs)
        raise OSError("simulated process failure")

    monkeypatch.setattr(service.vault, "write", fail)
    with pytest.raises(AgentError):
        service.decide(native_proposal["id"], 42, 42, 10, True)
    service.cancel(42)

    item = service.store.proposal(native_proposal["id"], 42)
    assert item["status"] == expected
    assert item["status"] != "applying"
    assert service.snapshot(42).next == ()
    assert not service.pending(42)
    if after_write:
        assert (vault / "RAG.md").read_text() == native_proposal["after_text"]
    else:
        assert (vault / "RAG.md").read_bytes() == before


def test_two_proposals_are_reviewed_sequentially_and_old_button_is_rejected(env):
    service, model, vault = env
    model.actions = []
    for path in ("RAG.md", "Embeddings.md"):
        raw = (vault / path).read_text()
        model.actions += [
            ("read_note", {"path": path, "start_line": 1}),
            (
                "prepare_patch",
                {
                    "path": path,
                    "edits": [
                        {
                            "start_line": 1,
                            "end_line": 1,
                            "expected_text": raw.splitlines(keepends=True)[0],
                            "replacement": raw.splitlines(keepends=True)[0]
                            + "\nAdded heading context.\n",
                        }
                    ],
                    "rationale": "Уточнение",
                    "citations": [{"source_id": "note:" + path, "start_line": 1, "end_line": 1}],
                },
            ),
        ]
    model.actions.append(finish(paths=("RAG.md", "Embeddings.md")))
    first = service.ask(42, "Уточни обе заметки")
    assert len(first["prepared_proposals"]) == 2 and len(first["proposals"]) == 1
    p = first["proposals"][0]
    service.bind_preview(p["id"], 42, 42, 10)
    second = service.decide(p["id"], 42, 42, 10, True)
    assert second["waiting"] and second["proposals"][0]["id"] != p["id"]
    with pytest.raises(AgentError):
        service.decide(p["id"], 42, 42, 10, True)
    q = second["proposals"][0]
    service.bind_preview(q["id"], 42, 42, 11)
    final = service.decide(q["id"], 42, 42, 11, False)
    assert final["completed"] and [o["status"] for o in final["outcomes"]] == [
        "applied",
        "rejected",
    ]


def test_cancel_failed_task_keeps_history_and_allows_next_question(env):
    service, model, _ = env
    with pytest.raises(AgentError):
        service.ask(42, "Первая задача")
    service.cancel(42)
    assert not service.snapshot(42).next
    model.actions = [finish("Уточните?", (), clarification=True)]
    assert service.ask(42, "Вторая задача")["completed"]


def test_legacy_history_imports_once_but_new_session_starts_empty(env, tmp_path):
    import sqlite3

    service, _, _ = env
    settings = service.settings.model_copy(update={"state_dir": tmp_path / "legacy-state"})
    settings.state_dir.mkdir()
    db = sqlite3.connect(settings.state_dir / "state.sqlite3")
    db.execute("CREATE TABLE conversations(owner INTEGER PRIMARY KEY, summary TEXT, turns TEXT)")
    db.execute(
        "INSERT INTO conversations VALUES (?,?,?)",
        (
            42,
            "Legacy summary",
            json.dumps([{"user": "Legacy question", "assistant": "Legacy answer"}]),
        ),
    )
    db.commit()
    db.close()
    migrated = Service(settings, ScriptedModel())
    try:
        state = migrated.snapshot(42).values
        assert state["summary"] == "Legacy summary" and len(state["history"]) == 2
        migrated.forget(42)
        assert not migrated.snapshot(42).values["history"]
    finally:
        migrated.close()
