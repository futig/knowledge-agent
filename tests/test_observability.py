import asyncio
import json
import logging
import sqlite3
import threading
import time
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from knowledge_agent.logs import JsonFormatter, log_event
from knowledge_agent.models import AgentError
from knowledge_agent.storage import Store
from knowledge_agent.telegram_app import TelegramUI

from .conftest import finish


def test_json_formatter_keeps_safe_fields_and_masks_content(caplog):
    logger = logging.getLogger("test.observability")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    try:
        log_event(
            logger,
            "test_event",
            request_id="abc123",
            count=2,
            payload={"secret": "content"},
        )
        try:
            raise ValueError("secret exception text")
        except ValueError:
            logger.error("failed", exc_info=True)
        lines = [json.loads(line) for line in stream.getvalue().splitlines()]
        assert lines[0]["event"] == "test_event"
        assert lines[0]["request_id"] == "abc123"
        assert lines[0]["count"] == 2
        assert lines[0]["payload"] == "dict"
        assert lines[1]["error_type"] == "ValueError"
        assert "secret" not in stream.getvalue()
    finally:
        logger.removeHandler(handler)


def test_service_logs_request_lifecycle_without_content(env, caplog):
    service, model, _ = env
    model.actions = [finish("Ответ по базе.", (), insufficient=True)]
    with caplog.at_level(logging.INFO, logger="knowledge_agent.service"):
        result = service.ask(42, "секретный вопрос пользователя")
    records = [r for r in caplog.records if r.name == "knowledge_agent.service"]
    events = [r.getMessage() for r in records]
    assert "request_started" in events and "request_finished" in events
    finished = next(r for r in records if r.getMessage() == "request_finished")
    assert finished.fields["request_id"] == result["request_id"]
    assert finished.fields["completed"] is True
    assert finished.fields["waiting"] is False
    assert finished.fields["proposals"] == 0
    assert "секретный вопрос" not in str([r.fields for r in records])


def test_service_status_reports_health_and_memory_counts(env):
    service, _, _ = env
    info = service.status(42)
    assert info["version"] == "0.3.0"
    assert info["uptime_seconds"] >= 0
    assert info["model"] == service.settings.llm_model
    assert info["active_task"] is None
    assert info["database_ok"] is True
    assert info["pending_proposals"] == 0
    assert info["pending_memory"] == 0
    assert info["preferences"] == 0
    service.remember(42, "Правило для статуса.")
    info = service.status(42)
    assert info["preferences"] == 1


def test_migrations_upgrade_legacy_schema(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE proposals (
          id TEXT PRIMARY KEY, owner INTEGER NOT NULL, request_id TEXT NOT NULL,
          path TEXT NOT NULL, before_text TEXT, after_text TEXT,
          base_hash TEXT, after_hash TEXT, rationale TEXT NOT NULL,
          citations TEXT NOT NULL, created REAL NOT NULL, expires REAL NOT NULL,
          status TEXT NOT NULL DEFAULT 'draft', chat_id INTEGER, message_id INTEGER,
          kind TEXT NOT NULL DEFAULT 'edit', parent_id TEXT
        );
        CREATE TABLE materials (
          id TEXT PRIMARY KEY, owner INTEGER NOT NULL, name TEXT NOT NULL,
          body TEXT NOT NULL, created REAL NOT NULL
        );
        CREATE TABLE sessions (
          owner INTEGER PRIMARY KEY, thread_id TEXT NOT NULL UNIQUE
        );
        CREATE TABLE feedback (id INTEGER PRIMARY KEY, owner INTEGER);
        CREATE TABLE dialogue_log (id INTEGER PRIMARY KEY, owner INTEGER);
        PRAGMA user_version=2;
        """
    )
    db.commit()
    db.close()
    store = Store(path)
    try:
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 7
        tables = {
            row[0]
            for row in store.db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"renames", "preferences", "memory_proposals"} <= tables
        assert "feedback" not in tables and "dialogue_log" not in tables
    finally:
        store.close()

    path5 = tmp_path / "legacy5.sqlite3"
    db = sqlite3.connect(path5)
    db.executescript(
        """
        CREATE TABLE memory_proposals (
          id TEXT PRIMARY KEY, owner INTEGER NOT NULL, request_id TEXT NOT NULL,
          text TEXT NOT NULL, rationale TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'pending', created REAL NOT NULL,
          chat_id INTEGER, message_id INTEGER
        );
        CREATE TABLE feedback (id INTEGER PRIMARY KEY, owner INTEGER);
        PRAGMA user_version=5;
        """
    )
    db.commit()
    db.close()
    store = Store(path5)
    try:
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 7
        columns = {row[1] for row in store.db.execute("PRAGMA table_info(memory_proposals)")}
        assert {"action", "preference_id"} <= columns
        tables = {
            row[0] for row in store.db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "feedback" not in tables
    finally:
        store.close()


def test_newer_schema_version_is_rejected(tmp_path):
    path = tmp_path / "newer.sqlite3"
    db = sqlite3.connect(path)
    db.execute("PRAGMA user_version=99")
    db.commit()
    db.close()
    with pytest.raises(AgentError, match="более новой версией"):
        Store(path)


def test_retention_cleanup_removes_only_expired_terminal_rows(env):
    service, _, _ = env
    old = time.time() - 40 * 86400
    recent = time.time()
    db = service.store.db
    with db:
        db.execute("INSERT INTO materials VALUES ('oldmat',42,'old.txt','body',?)", (old,))
        db.execute("INSERT INTO materials VALUES ('newmat',42,'new.txt','body',?)", (recent,))
        for row_id, status, created in (
            ("old_rejected", "rejected", old),
            ("old_applied", "applied", old),
            ("old_pending", "pending", old),
            ("new_rejected", "rejected", recent),
        ):
            db.execute(
                "INSERT INTO proposals (id, owner, request_id, path, rationale, "
                "citations, created, expires, status) VALUES (?,?,?,?,?,?,?,?,?)",
                (row_id, 42, "r", "X.md", "r", "[]", created, created + 3600, status),
            )
        db.execute("INSERT INTO renames VALUES ('old_rejected',42,'{}')")
        db.execute("INSERT INTO renames VALUES ('old_pending',42,'{}')")
        for row_id, action, status, created in (
            ("old_mem_applied", "add", "applied", old),
            ("old_mem_rejected", "forget", "rejected", old),
            ("old_mem_pending", "add", "pending", old),
            ("new_mem_applied", "add", "applied", recent),
        ):
            db.execute(
                "INSERT INTO memory_proposals (id, owner, request_id, text, rationale, "
                "action, status, created) VALUES (?,?,?,?,?,?,?,?)",
                (row_id, 42, "r", "текст", "r", action, status, created),
            )
    cleaned = service.cleanup_retention()
    assert cleaned == {
        "materials": 1,
        "proposals": 2,
        "renames": 1,
        "memory_proposals": 2,
    }
    materials = {row[0] for row in db.execute("SELECT id FROM materials")}
    assert materials == {"newmat"}
    proposals = {row[0] for row in db.execute("SELECT id FROM proposals")}
    assert proposals == {"old_pending", "new_rejected"}
    renames = {row[0] for row in db.execute("SELECT proposal_id FROM renames")}
    assert renames == {"old_pending"}
    memory = {row[0] for row in db.execute("SELECT id FROM memory_proposals")}
    assert memory == {"old_mem_pending", "new_mem_applied"}


def test_telegram_status_reports_version_health_and_counts(env):
    service, _, _ = env
    service.remember(42, "Правило для /status.")
    message = SimpleNamespace(
        reply_text=AsyncMock(),
        reply_document=AsyncMock(),
        chat_id=42,
        text="/status",
    )
    event = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        effective_message=message,
        callback_query=None,
    )
    asyncio.run(TelegramUI(service).command(event, SimpleNamespace(args=[])))
    text = message.reply_text.call_args.args[0]
    assert "Версия 0.3.0" in text
    assert "БД: ok" in text
    assert "Предложений diff: 0" in text
    assert "предпочтений: 1" in text


def test_close_cancels_and_waits_for_background_job(env):
    service, model, _ = env
    entered = threading.Event()
    release = threading.Event()
    original = model.complete

    def blocking(messages, tools):
        entered.set()
        release.wait(3)
        return original(messages, tools)

    model.complete = blocking
    model.actions = [finish("Не успеет.", (), insufficient=True)]
    job = service.start_job(42, "ask", lambda control: service.ask(42, "Вопрос", control=control))
    assert entered.wait(2)
    closer = threading.Thread(target=service.close)
    closer.start()
    time.sleep(0.05)
    release.set()
    closer.join(3)
    assert not closer.is_alive()
    assert job.done.wait(2)
    assert job.result is not None and job.result.get("aborted") == "cancelled"
