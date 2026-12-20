import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from knowledge_agent.models import AgentError, Conflict
from knowledge_agent.telegram_app import TelegramUI

from .conftest import finish


def test_nested_create_waits_for_confirmation_and_creates_folders(env):
    service, model, vault = env
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_change",
            {
                "path": "New/Topic/Note.md",
                "operation": "create",
                "heading": "",
                "content": "# Note\n\nНовый материал.\n",
                "rationale": "Новая заметка.",
                "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
            },
        ),
        finish(),
    ]
    result = service.ask(42, "Создай заметку")
    assert not (vault / "New").exists()
    item = result["proposals"][0]
    service.bind_preview(item["id"], 42, 42, 10)
    applied = service.decide(item["id"], 42, 42, 10, True)
    assert applied["outcomes"][0]["status"] == "applied"
    assert (vault / "New" / "Topic" / "Note.md").read_text() == item["after_text"]
    assert (vault / "New" / "Topic").is_dir()


def test_rejected_nested_create_creates_no_folders(env):
    service, model, vault = env
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_change",
            {
                "path": "Rejected/Topic/Note.md",
                "operation": "create",
                "heading": "",
                "content": "# Note\n\nНовый материал.\n",
                "rationale": "Новая заметка.",
                "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
            },
        ),
        finish(),
    ]
    result = service.ask(42, "Создай заметку")
    item = result["proposals"][0]
    service.bind_preview(item["id"], 42, 42, 10)
    service.decide(item["id"], 42, 42, 10, False)
    assert not (vault / "Rejected").exists()
    assert service.vault.read("Rejected/Topic/Note.md") is None


def test_missing_parent_read_returns_none_but_symlinks_and_files_are_rejected(env, tmp_path):
    service, _, vault = env
    assert service.vault.read("Missing/Dir/Note.md") is None
    outside = tmp_path / "outside"
    outside.mkdir()
    (vault / "linkdir").symlink_to(outside, target_is_directory=True)
    with pytest.raises(AgentError):
        service.vault.write("linkdir/New/Note.md", b"x", None)
    assert not (outside / "New").exists()
    (vault / "afile.md").write_text("x", encoding="utf-8")
    with pytest.raises(AgentError):
        service.vault.write("afile.md/New/Note.md", b"x", None)


def test_failed_create_removes_new_empty_folders(env, monkeypatch):
    service, _, vault = env

    def fail_link(*args, **kwargs):
        raise FileExistsError

    monkeypatch.setattr("knowledge_agent.vault.os.link", fail_link)
    with pytest.raises(Conflict):
        service.vault.write("Temp/Nested/Note.md", b"# Note\n", None)
    assert not (vault / "Temp").exists()


def test_nested_create_rollback_removes_file(env):
    service, model, vault = env
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_change",
            {
                "path": "Roll/Topic/Note.md",
                "operation": "create",
                "heading": "",
                "content": "# Note\n\nНовый материал.\n",
                "rationale": "Новая заметка.",
                "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
            },
        ),
        finish(),
    ]
    result = service.ask(42, "Создай заметку")
    pid = result["proposals"][0]["id"]
    service.bind_preview(pid, 42, 42, 10)
    service.decide(pid, 42, 42, 10, True)
    undo_result = service.rollback(pid, 42)
    undo = undo_result["proposals"][0]
    service.bind_preview(undo["id"], 42, 42, 11)
    service.decide(undo["id"], 42, 42, 11, True)
    assert not (vault / "Roll" / "Topic" / "Note.md").exists()


def test_nested_create_works_through_telegram_callback(env):
    service, model, vault = env
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_change",
            {
                "path": "Tg/Nested/Note.md",
                "operation": "create",
                "heading": "",
                "content": "# Note\n\nТекст.\n",
                "rationale": "Новая заметка.",
                "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
            },
        ),
        finish(),
    ]
    result = service.ask(42, "Создай заметку")
    pid = result["proposals"][0]["id"]
    after_text = service.store.proposal(pid, 42)["after_text"]
    service.bind_preview(pid, 42, 42, 10)
    message = SimpleNamespace(
        chat_id=42,
        message_id=10,
        reply_text=AsyncMock(),
        reply_document=AsyncMock(),
    )
    query = SimpleNamespace(
        data="yes:" + pid,
        message=message,
        answer=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
        edit_message_caption=AsyncMock(),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        callback_query=query,
    )

    async def run():
        ui = TelegramUI(service)
        await ui.callback(update, SimpleNamespace())
        await ui.wait_background()

    asyncio.run(run())
    assert (vault / "Tg" / "Nested" / "Note.md").read_text() == after_text
