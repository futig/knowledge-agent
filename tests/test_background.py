import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from openai.types.chat import ChatCompletion
from pydantic import SecretStr

from knowledge_agent import telegram_app
from knowledge_agent.llm import APIModel
from knowledge_agent.models import AgentError
from knowledge_agent.runtime import TaskAborted, TaskControl, use_control
from knowledge_agent.telegram_app import TelegramUI

from .conftest import finish


def update(text=None, **fields):
    fields.setdefault("document", None)
    message = SimpleNamespace(
        reply_text=AsyncMock(), reply_document=AsyncMock(), chat_id=42, text=text, **fields
    )
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        effective_message=message,
        callback_query=None,
    )


def _blocking_model(model, *, calls_to_block=1):
    entered = threading.Event()
    release = threading.Event()
    original = model.complete
    count = 0

    def complete(messages, tools):
        nonlocal count
        count += 1
        if count == calls_to_block:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("release timeout")
        return original(messages, tools)

    model.complete = complete
    return entered, release


def test_background_job_reports_progress_and_cancels_cleanly(env):
    service, model, _ = env
    entered, release = _blocking_model(model)
    model.actions = [("search_notes", {"terms": ["RAG"]}), finish()]
    updates = []

    job = service.start_job(
        42,
        "ask",
        lambda control: service.ask(42, "Вопрос", control=control),
        on_progress=updates.append,
    )
    try:
        assert entered.wait(2)
        status = service.task_status(42)
        assert status["kind"] == "ask" and "мыслей: 1" in status["message"]
        assert any("мыслей: 1" in item["message"] for item in updates)
        with pytest.raises(AgentError, match="уже выполняется"):
            service.start_job(42, "ask", lambda control: None)
        assert service.cancel(42) is True
        assert service.task_status(42)["cancel_requested"] is True
    finally:
        release.set()
    assert job.done.wait(2)
    assert job.error is None
    result = job.result
    assert result["aborted"] == "cancelled"
    assert "отменена" in result["answer"]
    assert result["completed"] and not result["waiting"] and not result["proposals"]
    assert service.task_status(42) is None
    assert not service.snapshot(42).next
    model.actions = [finish("Новый ответ.", (), insufficient=True)]
    assert service.ask(42, "Ещё вопрос")["completed"]


def test_cancel_after_staged_proposal_rejects_it_without_writing(env):
    service, model, vault = env
    before = (vault / "RAG.md").read_bytes()
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_patch",
            {
                "path": "RAG.md",
                "edits": [
                    {
                        "start_line": 7,
                        "end_line": 7,
                        "expected_text": "BM25 — лексический поиск.\n",
                        "replacement": "BM25 — лексический поиск. Новое.\n",
                    }
                ],
                "rationale": "Уточнение",
                "citations": [{"source_id": "note:RAG.md", "start_line": 7, "end_line": 7}],
            },
        ),
        finish(),
    ]
    entered, release = _blocking_model(model, calls_to_block=3)
    job = service.start_job(42, "ask", lambda control: service.ask(42, "Дополни", control=control))
    try:
        assert entered.wait(2)
        assert service.cancel(42) is True
    finally:
        release.set()
    assert job.done.wait(2)
    assert job.error is None and job.result["aborted"] == "cancelled"
    rows = service.store.db.execute("SELECT status FROM proposals WHERE owner=42").fetchall()
    assert [row["status"] for row in rows] == ["rejected"]
    assert (vault / "RAG.md").read_bytes() == before
    assert not service.pending(42) and not service.snapshot(42).next


def test_timeout_aborts_between_steps_and_cleans_graph(env):
    service, model, _ = env
    original = model.complete
    control = TaskControl(timeout_seconds=60)

    def expire_during_call(messages, tools):
        control.deadline = time.monotonic() - 1
        return original(messages, tools)

    model.complete = expire_during_call
    model.actions = [("read_note", {"path": "RAG.md", "start_line": 1}), finish()]
    result = service.ask(42, "Вопрос", control=control)
    assert result["aborted"] == "timeout"
    assert "лимит времени" in result["answer"]
    assert len(model.seen) == 1
    assert not service.snapshot(42).next and not service.pending(42)


def test_token_budget_aborts_before_tool_execution(env):
    service, model, _ = env
    model.usage = {
        "api_calls": 1,
        "input_tokens": 90,
        "output_tokens": 20,
        "usage_missing_calls": 0,
    }
    model.actions = [("read_note", {"path": "RAG.md", "start_line": 1}), finish()]
    result = service.ask(42, "Вопрос", control=TaskControl(max_tokens=100))
    assert result["aborted"] == "token_budget"
    assert "лимит токенов" in result["answer"]
    assert len(model.seen) == 1
    assert not service.snapshot(42).next and not service.pending(42)


def test_cancel_during_revision_restores_old_diff_binding(env, native_proposal):
    service, model, _ = env
    pid = native_proposal["id"]
    service.bind_preview(pid, 42, 42, 10)
    entered = threading.Event()
    release = threading.Event()

    def slow_revise(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return native_proposal["after_text"]

    model.revise = slow_revise
    job = service.start_job(
        42,
        "revise",
        lambda control: service.revise(pid, 42, "Сократи", control=control),
    )
    assert entered.wait(2)
    assert service.task_status(42)["kind"] == "revise"
    assert service.cancel(42) is True
    release.set()
    assert job.done.wait(2)
    assert isinstance(job.error, AgentError)
    assert "отменено" in str(job.error)
    item = service.store.proposal(pid, 42)
    assert item["status"] == "pending" and item["message_id"] == 10


def test_api_adapter_checks_control_and_bounds_timeout(env):
    service, _, _ = env
    settings = service.settings.model_copy(update={"llm_api_key": SecretStr("test-not-a-secret")})
    model = APIModel(settings)
    try:
        completion = ChatCompletion.model_validate(
            {
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_notes",
                                        "arguments": json.dumps({"terms": ["RAG"]}),
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        )
        create = Mock(return_value=completion)
        model.client.chat.completions.create = create

        cancelled = TaskControl(timeout_seconds=60)
        cancelled.cancel()
        with pytest.raises(TaskAborted, match="cancelled"), use_control(cancelled):
            model.complete([{"role": "user", "content": "RAG"}], [])
        create.assert_not_called()

        bounded = TaskControl(timeout_seconds=10)
        with use_control(bounded):
            model.complete([{"role": "user", "content": "RAG"}], [])
        assert 0 < create.call_args.kwargs["timeout"] <= 10

        limited = TaskControl(max_tokens=1)
        with pytest.raises(TaskAborted, match="token_budget"), use_control(limited):
            model.complete([{"role": "user", "content": "RAG"}], [])
    finally:
        model.close()


def test_telegram_keeps_progress_and_cancel_responsive_while_running(env):
    service, model, _ = env
    entered, release = _blocking_model(model)
    model.actions = [("search_notes", {"terms": ["RAG"]}), finish()]
    event = update(text="Найди RAG")
    context = SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))
    busy_event = update(text="Ещё вопрос")
    cancel_event = update(text="/cancel")

    async def scenario():
        ui = TelegramUI(service)
        await ui.message(event, context)
        assert await asyncio.to_thread(entered.wait, 2)
        assert service.task_status(42) is not None

        await ui.message(busy_event, context)
        assert "выполняется задача" in busy_event.effective_message.reply_text.call_args.args[0]

        await ui.command(cancel_event, SimpleNamespace(args=[]))
        assert "Отмена запрошена" in cancel_event.effective_message.reply_text.call_args.args[0]

        release.set()
        await ui.wait_background()

    asyncio.run(scenario())
    assert service.task_status(42) is None
    sent = [call.args[0] for call in event.effective_message.reply_text.await_args_list]
    status_message = event.effective_message.reply_text.return_value
    edited = [call.args[0] for call in status_message.edit_text.await_args_list]
    assert any("отменена" in text for text in edited)
    assert any("мыслей: 1" in text for text in sent + edited)
    assert any(" · " in text and text.rsplit(" · ", 1)[1].endswith(" с") for text in sent + edited)
    assert "Отменено." not in edited
    status_message.delete.assert_not_awaited()


def test_completed_answer_reuses_status_message_and_sends_tail(env):
    service, model, _ = env
    points = ["Б" * 500, "В" * 500, "Г" * 500, "Д" * 500]
    long_answer = "А" * 700 + "\n\n" + "\n".join(f"- {point}" for point in points)
    model.actions = [
        (
            "finish_answer",
            {
                "conclusion": "А" * 700,
                "points": points,
                "sources": [],
                "insufficient_evidence": True,
                "clarification": False,
            },
        )
    ]
    event = update(text="Вопрос")
    context = SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))

    async def scenario():
        ui = TelegramUI(service)
        await ui.message(event, context)
        await ui.wait_background()

    asyncio.run(scenario())
    status_message = event.effective_message.reply_text.return_value
    edits = [call.args[0] for call in status_message.edit_text.await_args_list]
    assert edits[-1] == long_answer[:1800]
    sent = [call.args[0] for call in event.effective_message.reply_text.await_args_list]
    assert long_answer[1800:] in sent
    status_message.delete.assert_not_awaited()


def test_progress_accumulates_counters_without_per_tool_flashes(env):
    service, model, _ = env
    model.actions = [
        ("search_notes", {"terms": ["RAG"]}),
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        finish(),
    ]
    updates = []
    job = service.start_job(
        42,
        "ask",
        lambda control: service.ask(42, "Найди RAG", control=control),
        on_progress=updates.append,
    )
    assert job.done.wait(2)
    messages = [item["message"] for item in updates]
    assert any("мыслей: 1" in text for text in messages)
    assert any("поисков: 1" in text for text in messages)
    assert any("чтений: 1" in text for text in messages)
    assert not any("Читаю заметку" in text for text in messages)


def test_telegram_progress_button_cancels_running_task(env):
    service, model, _ = env
    entered, release = _blocking_model(model)
    model.actions = [("search_notes", {"terms": ["RAG"]}), finish()]
    event = update(text="Найди RAG")
    context = SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))

    async def scenario():
        ui = TelegramUI(service)
        await ui.message(event, context)
        assert await asyncio.to_thread(entered.wait, 2)
        calls = event.effective_message.reply_text.await_args_list
        markup = next(
            call.kwargs["reply_markup"] for call in calls if call.kwargs.get("reply_markup")
        )
        buttons = [button.callback_data for row in markup.inline_keyboard for button in row]
        assert buttons == ["cancel"]

        status_message = SimpleNamespace(reply_text=AsyncMock())
        callback_event = SimpleNamespace(
            effective_user=SimpleNamespace(id=42),
            effective_chat=SimpleNamespace(type="private"),
            effective_message=status_message,
            callback_query=SimpleNamespace(
                data="cancel",
                answer=AsyncMock(),
                message=status_message,
            ),
        )
        await ui.callback(callback_event, SimpleNamespace())
        assert "Отмена запрошена" in status_message.reply_text.call_args.args[0]
        release.set()
        await ui.wait_background()

    asyncio.run(scenario())


def test_progress_elapsed_format():
    assert TelegramUI._format_elapsed(0) == "0 с"
    assert TelegramUI._format_elapsed(59.9) == "59 с"
    assert TelegramUI._format_elapsed(60) == "1:00"
    assert TelegramUI._format_elapsed(125) == "2:05"


def test_progress_message_refreshes_elapsed_time_while_idle(env, monkeypatch):
    service, model, _ = env
    entered, release = _blocking_model(model)
    model.actions = [finish()]
    event = update(text="Вопрос")
    context = SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))
    real_monotonic = time.monotonic
    now = [real_monotonic()]
    monkeypatch.setattr(telegram_app, "PROGRESS_REFRESH_SECONDS", 0.02)
    monkeypatch.setattr(telegram_app, "time", SimpleNamespace(monotonic=lambda: now[0]))

    async def scenario():
        ui = TelegramUI(service)
        await ui.message(event, context)
        assert await asyncio.to_thread(entered.wait, 2)
        status_message = event.effective_message.reply_text.return_value
        now[0] += 70
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            texts = [call.args[0] for call in status_message.edit_text.await_args_list]
            if any(" · 1:" in text for text in texts):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("Elapsed time was not refreshed while idle")
        release.set()
        await ui.wait_background()

    asyncio.run(scenario())


def test_telegram_background_job_error_is_reported(env):
    service, model, _ = env
    model.complete = Mock(side_effect=RuntimeError("secret-token-should-not-leak"))
    event = update(text="Вопрос")
    context = SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))

    async def scenario():
        ui = TelegramUI(service)
        await ui.message(event, context)
        await ui.wait_background()

    asyncio.run(scenario())
    sent = [call.args[0] for call in event.effective_message.reply_text.await_args_list]
    assert any("остановлен" in text for text in sent)
    assert all("secret-token" not in text for text in sent)
    assert service.task_status(42) is None
