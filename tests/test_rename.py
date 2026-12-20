import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from knowledge_agent.models import AgentError
from knowledge_agent.telegram_app import TelegramUI


def _prepare_vault(vault):
    (vault / "Old.md").write_text(
        "---\ntags: [topic]\n---\n# Старая\n\nТекст и [[Old]].\n",
        encoding="utf-8",
    )
    (vault / "Ref.md").write_text(
        "# Ref\n\nСсылка [[Old#Раздел|алиас]] и [[Old.md|ext]].\n\n"
        "```md\n[[Old]]\n```\nКод `[[Old]]`.\n",
        encoding="utf-8",
    )


def test_rename_preview_then_apply_updates_wikilinks(env):
    service, _, vault = env
    _prepare_vault(vault)
    old_before = (vault / "Old.md").read_bytes()
    ref_before = (vault / "Ref.md").read_bytes()

    result = service.rename("Old.md", "Folder/New.md", 42)
    assert result["waiting"]
    item = result["proposals"][0]
    assert "Переименование: Old.md → Folder/New.md" in item["after_text"]
    assert "Обновление ссылок: Ref.md" in item["after_text"]
    assert (vault / "Old.md").read_bytes() == old_before
    assert (vault / "Ref.md").read_bytes() == ref_before
    assert not (vault / "Folder").exists()

    service.bind_preview(item["id"], 42, 42, 10)
    applied = service.decide(item["id"], 42, 42, 10, True)
    assert applied["outcomes"][0]["status"] == "applied"
    assert not (vault / "Old.md").exists()
    moved = (vault / "Folder" / "New.md").read_text()
    assert "[[New]]" in moved and "[[Old]]" not in moved
    ref = (vault / "Ref.md").read_text()
    assert "[[New#Раздел|алиас]]" in ref
    assert "[[New.md|ext]]" in ref
    assert "```md\n[[Old]]\n```" in ref
    assert "Код `[[Old]]`" in ref
    links = service.vault.note_links("Ref.md")["links"]
    assert all(link["resolved"] == "Folder/New.md" for link in links)
    assert not service.snapshot(42).next


def test_rename_uses_path_when_new_basename_is_ambiguous(env):
    service, _, vault = env
    (vault / "Old.md").write_text("# Old\n", encoding="utf-8")
    (vault / "Ref.md").write_text("# Ref\n\n[[Old]]\n", encoding="utf-8")
    (vault / "Other").mkdir()
    (vault / "Other" / "New.md").write_text("# Existing\n", encoding="utf-8")

    result = service.rename("Old.md", "Folder/New.md", 42)
    pid = result["proposals"][0]["id"]
    service.bind_preview(pid, 42, 42, 10)
    service.decide(pid, 42, 42, 10, True)
    assert "[[Folder/New]]" in (vault / "Ref.md").read_text()
    assert (vault / "Folder" / "New.md").exists()


def test_rename_rejects_existing_target(env):
    service, _, vault = env
    _prepare_vault(vault)
    with pytest.raises(AgentError, match="уже существует"):
        service.rename("Old.md", "Ref.md", 42)
    assert (vault / "Old.md").exists() and (vault / "Ref.md").exists()


def test_rename_changed_file_marks_stale_without_writes(env):
    service, _, vault = env
    _prepare_vault(vault)
    result = service.rename("Old.md", "Folder/New.md", 42)
    pid = result["proposals"][0]["id"]
    service.bind_preview(pid, 42, 42, 10)
    external = "# Ref\n\nВнешняя правка\n"
    (vault / "Ref.md").write_text(external, encoding="utf-8")

    decided = service.decide(pid, 42, 42, 10, True)
    assert decided["outcomes"][0]["status"] == "stale"
    assert (vault / "Old.md").exists()
    assert not (vault / "Folder").exists()
    assert (vault / "Ref.md").read_text() == external
    assert not service.snapshot(42).next


def test_rename_failure_rolls_back_changes(env, monkeypatch):
    service, _, vault = env
    _prepare_vault(vault)
    old_before = (vault / "Old.md").read_bytes()
    ref_before = (vault / "Ref.md").read_bytes()
    result = service.rename("Old.md", "Folder/New.md", 42)
    pid = result["proposals"][0]["id"]
    service.bind_preview(pid, 42, 42, 10)
    original_write = service.vault.write
    failed = {"once": False}

    def flaky_write(path, data, expected):
        if path == "Ref.md" and data is not None and not failed["once"]:
            failed["once"] = True
            raise OSError("disk full")
        return original_write(path, data, expected)

    monkeypatch.setattr(service.vault, "write", flaky_write)
    decided = service.decide(pid, 42, 42, 10, True)
    assert decided["outcomes"][0]["status"] == "failed"
    assert (vault / "Old.md").read_bytes() == old_before
    assert (vault / "Ref.md").read_bytes() == ref_before
    assert not (vault / "Folder").exists()


def test_rename_recovery_restores_partial_apply(env):
    service, _, vault = env
    _prepare_vault(vault)
    old_before = (vault / "Old.md").read_bytes()
    ref_before = (vault / "Ref.md").read_bytes()
    result = service.rename("Old.md", "Folder/New.md", 42)
    pid = result["proposals"][0]["id"]
    package = service.store.rename_package(pid, 42)
    # Simulate a crash after the new file and the first link rewrite were written.
    service.vault.write(package["new_path"], package["new_text"].encode(), None)
    update = package["updates"][0]
    service.vault.write(update["path"], update["after_text"].encode(), update["base_hash"])
    service.store.status(pid, "applying")

    service.proposals.recover()
    assert service.store.proposal(pid, 42)["status"] == "stale"
    assert (vault / "Old.md").read_bytes() == old_before
    assert (vault / "Ref.md").read_bytes() == ref_before
    assert not (vault / "Folder").exists()


def test_rename_recovery_marks_complete_apply_applied(env):
    service, _, vault = env
    _prepare_vault(vault)
    result = service.rename("Old.md", "Folder/New.md", 42)
    pid = result["proposals"][0]["id"]
    package = service.store.rename_package(pid, 42)
    service.vault.write(package["new_path"], package["new_text"].encode(), None)
    for update in package["updates"]:
        service.vault.write(update["path"], update["after_text"].encode(), update["base_hash"])
    service.vault.write(package["old_path"], None, package["old_hash"])
    service.store.status(pid, "applying")

    service.proposals.recover()
    assert service.store.proposal(pid, 42)["status"] == "applied"
    assert not (vault / "Old.md").exists()
    assert (vault / "Folder" / "New.md").exists()


def test_telegram_rename_command_shows_preview_and_confirms(env):
    service, _, vault = env
    _prepare_vault(vault)
    message = SimpleNamespace(
        reply_text=AsyncMock(),
        reply_document=AsyncMock(return_value=SimpleNamespace(chat_id=42, message_id=10)),
        chat_id=42,
        text="/rename Old.md Folder/New.md",
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        effective_message=message,
        callback_query=None,
    )
    context = SimpleNamespace(
        args=["Old.md", "Folder/New.md"],
        bot=SimpleNamespace(send_chat_action=AsyncMock()),
    )
    asyncio.run(TelegramUI(service).command(update, context))
    assert (vault / "Old.md").exists() and not (vault / "Folder").exists()
    document = message.reply_document.call_args.args[0]
    assert b"Folder/New.md" in document.input_file_content
    pending = service.pending(42)[0]
    service.decide(pending["id"], 42, 42, 10, True)
    assert (vault / "Folder" / "New.md").exists()
    assert not (vault / "Old.md").exists()
