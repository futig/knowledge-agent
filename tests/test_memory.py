import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from knowledge_agent.models import AgentError
from knowledge_agent.telegram_app import TelegramUI
from knowledge_agent.tools import build_tools

from .conftest import finish


def _update(text, args, bot=None):
    message = SimpleNamespace(
        reply_text=AsyncMock(),
        reply_document=AsyncMock(),
        chat_id=42,
        message_id=10,
        text=text,
    )
    event = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        effective_message=message,
        callback_query=None,
    )
    context = SimpleNamespace(
        args=args,
        bot=bot or SimpleNamespace(send_chat_action=AsyncMock()),
    )
    return event, context, message


def _run_command(service, text, args):
    event, context, message = _update(text, args)

    async def run():
        await TelegramUI(service).command(event, context)

    asyncio.run(run())
    return message


def _preference_actions(text, *, second_text=None):
    actions = [
        (
            "propose_preference",
            {"text": text, "rationale": "Пользователь явно попросил запомнить."},
        )
    ]
    if second_text is not None:
        actions.append(
            (
                "propose_preference",
                {"text": second_text, "rationale": "Второе правило."},
            )
        )
    actions.append(finish("Предложение подготовлено.", (), insufficient=True))
    return actions


def test_preferences_crud_validation_and_limit(env):
    service, _, _ = env
    first = service.remember(42, "Пиши кратко и по делу.")
    assert first["id"] == 1
    assert [item["text"] for item in service.preferences(42)] == ["Пиши кратко и по делу."]
    with pytest.raises(AgentError, match="уже"):
        service.remember(42, "пиши кратко и по делу.")
    with pytest.raises(AgentError, match="пуст"):
        service.remember(42, "   ")
    with pytest.raises(AgentError, match="длиннее"):
        service.remember(42, "x" * 501)
    for index in range(29):
        service.remember(42, f"Правило {index}")
    with pytest.raises(AgentError, match="лимит 30"):
        service.remember(42, "Ещё одно правило")
    deleted = service.forget_preference(42, first["id"])
    assert deleted["id"] == 1
    assert len(service.preferences(42)) == 29
    with pytest.raises(AgentError, match="числом"):
        service.forget_preference(42, "not-a-number")
    with pytest.raises(AgentError, match="не найдено"):
        service.forget_preference(42, 9999)


def test_preferences_are_in_context_and_survive_new(env):
    service, model, _ = env
    service.remember(42, "Всегда указывай источники.")

    model.actions = [finish("Уточните?", (), clarification=True)]
    service.ask(42, "Первый вопрос")
    context = json.loads(model.seen[-1][1]["content"])
    assert context["saved_user_preferences"] == [
        {"id": service.preferences(42)[0]["id"], "text": "Всегда указывай источники."}
    ]
    assert "recent_user_feedback" not in context
    assert "Первый вопрос" in context["current_user_request"]

    service.forget(42)
    model.actions = [finish("Второй ответ.", (), insufficient=True)]
    service.ask(42, "Второй вопрос")
    context = json.loads(model.seen[-1][1]["content"])
    assert context["saved_user_preferences"] == [
        {"id": service.preferences(42)[0]["id"], "text": "Всегда указывай источники."}
    ]
    assert service.memory(42)["preferences"][0]["text"] == "Всегда указывай источники."


def test_propose_preference_requires_confirmation_and_saves(env):
    service, model, _ = env
    model.actions = _preference_actions("Всегда указывай источники.")
    result = service.ask(42, "Запомни: всегда указывай источники")
    proposals = result["memory_proposals"]
    assert len(proposals) == 1
    pid = proposals[0]["id"]
    assert proposals[0]["status"] == "pending"
    assert service.preferences(42) == []

    message = SimpleNamespace(
        reply_text=AsyncMock(return_value=SimpleNamespace(chat_id=42, message_id=77)),
        chat_id=42,
        message_id=10,
    )
    ui = TelegramUI(service)
    asyncio.run(ui.show_memory_proposal(message, proposals[0]))
    keyboard = message.reply_text.call_args.kwargs["reply_markup"]
    assert keyboard.inline_keyboard[0][0].callback_data == "mem_yes:" + pid
    assert keyboard.inline_keyboard[0][1].callback_data == "mem_no:" + pid
    bound = service.store.memory_proposal(pid, 42)
    assert bound["message_id"] == 77

    query = SimpleNamespace(
        data="mem_yes:" + pid,
        message=SimpleNamespace(chat_id=42, message_id=77, reply_text=AsyncMock()),
        answer=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    event = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        callback_query=query,
    )
    asyncio.run(ui.callback(event, SimpleNamespace()))
    assert service.preferences(42)[0]["text"] == "Всегда указывай источники."
    assert service.store.memory_proposal(pid, 42)["status"] == "applied"
    query.edit_message_text.assert_awaited_once_with("Предпочтение сохранено в память.")


def test_propose_preference_reject_and_binding_checks(env):
    service, model, _ = env
    model.actions = _preference_actions("Другое правило.")
    result = service.ask(42, "Запомни правило")
    pid = result["memory_proposals"][0]["id"]
    with pytest.raises(AgentError, match="соответствует"):
        service.decide_memory(pid, 42, 42, 99, True)
    service.bind_memory_preview(pid, 42, 42, 10)
    with pytest.raises(AgentError, match="соответствует"):
        service.decide_memory(pid, 42, 42, 11, True)
    rejected = service.decide_memory(pid, 42, 42, 10, False)
    assert rejected["status"] == "rejected"
    assert service.preferences(42) == []
    with pytest.raises(AgentError, match="уже обработано"):
        service.decide_memory(pid, 42, 42, 10, True)


def test_propose_preference_validates_duplicates_limits_and_replays(env):
    service, _, _ = env
    service.remember(42, "Уже есть.")
    state = {
        "owner": 42,
        "request_id": "b" * 32,
        "replan_count": 0,
        "proposals": [],
        "evidence": [],
    }
    with pytest.raises(AgentError, match="уже сохранено"):
        build_tools(service.agent, state, "dup")["propose_preference"].invoke(
            {"text": "уже есть.", "rationale": "Проверка."}
        )
    first = build_tools(service.agent, state, "call-1")["propose_preference"].invoke(
        {"text": "Правило 1", "rationale": "Причина."}
    )
    replay = build_tools(service.agent, state, "call-1")["propose_preference"].invoke(
        {"text": "Правило 1", "rationale": "Причина."}
    )
    assert first["memory_proposal_id"] == replay["memory_proposal_id"]
    with pytest.raises(AgentError, match="ожидает подтверждения"):
        build_tools(service.agent, state, "call-2")["propose_preference"].invoke(
            {"text": "правило 1", "rationale": "Дубль."}
        )
    build_tools(service.agent, state, "call-2")["propose_preference"].invoke(
        {"text": "Правило 2", "rationale": "Причина."}
    )
    build_tools(service.agent, state, "call-3")["propose_preference"].invoke(
        {"text": "Правило 3", "rationale": "Причина."}
    )
    with pytest.raises(AgentError, match="Лимит 3"):
        build_tools(service.agent, state, "call-4")["propose_preference"].invoke(
            {"text": "Правило 4", "rationale": "Причина."}
        )


def test_propose_forget_preference_requires_confirmation(env):
    service, model, _ = env
    first = service.remember(42, "Правило номер один.")
    second = service.remember(42, "Правило номер два.")
    model.actions = [
        (
            "propose_forget_preference",
            {
                "preference_id": first["id"],
                "rationale": "Пользователь попросил забыть это правило.",
            },
        ),
        finish("Предложение удаления подготовлено.", (), insufficient=True),
    ]
    result = service.ask(42, "Забудь первое правило")
    proposals = result["memory_proposals"]
    assert len(proposals) == 1
    item = proposals[0]
    assert item["action"] == "forget" and item["preference_id"] == first["id"]
    assert item["text"] == "Правило номер один."
    assert len(service.preferences(42)) == 2

    message = SimpleNamespace(
        reply_text=AsyncMock(return_value=SimpleNamespace(chat_id=42, message_id=78)),
        chat_id=42,
        message_id=10,
    )
    ui = TelegramUI(service)
    asyncio.run(ui.show_memory_proposal(message, item))
    assert "удалить предпочтение" in message.reply_text.call_args.args[0]
    keyboard = message.reply_text.call_args.kwargs["reply_markup"]
    assert keyboard.inline_keyboard[0][0].text == "Удалить из памяти"
    query = SimpleNamespace(
        data="mem_yes:" + item["id"],
        message=SimpleNamespace(chat_id=42, message_id=78, reply_text=AsyncMock()),
        answer=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    event = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        callback_query=query,
    )
    asyncio.run(ui.callback(event, SimpleNamespace()))
    assert [pref["id"] for pref in service.preferences(42)] == [second["id"]]
    assert service.store.memory_proposal(item["id"], 42)["status"] == "applied"
    query.edit_message_text.assert_awaited_once_with("Предпочтение удалено из памяти.")


def test_propose_forget_preference_reject_and_missing_preference(env):
    service, model, _ = env
    pref = service.remember(42, "Правило для отклонения.")
    model.actions = [
        (
            "propose_forget_preference",
            {"preference_id": pref["id"], "rationale": "Причина."},
        ),
        finish("Подготовлено.", (), insufficient=True),
    ]
    result = service.ask(42, "Забудь")
    pid = result["memory_proposals"][0]["id"]
    service.bind_memory_preview(pid, 42, 42, 10)
    rejected = service.decide_memory(pid, 42, 42, 10, False)
    assert rejected["status"] == "rejected"
    assert service.preferences(42)[0]["id"] == pref["id"]

    model.actions = [
        (
            "propose_forget_preference",
            {"preference_id": pref["id"], "rationale": "Причина."},
        ),
        finish("Подготовлено.", (), insufficient=True),
    ]
    result = service.ask(42, "Забудь ещё раз")
    pid = result["memory_proposals"][0]["id"]
    service.bind_memory_preview(pid, 42, 42, 11)
    service.forget_preference(42, pref["id"])
    with pytest.raises(AgentError, match="не найдено"):
        service.decide_memory(pid, 42, 42, 11, True)
    assert service.store.memory_proposal(pid, 42)["status"] == "failed"


def test_propose_forget_preference_validates_target_and_duplicates(env):
    service, _, _ = env
    pref = service.remember(42, "Единственное правило.")
    state = {
        "owner": 42,
        "request_id": "c" * 32,
        "replan_count": 0,
        "proposals": [],
        "evidence": [],
    }
    with pytest.raises(AgentError, match="не найдено"):
        build_tools(service.agent, state, "missing")["propose_forget_preference"].invoke(
            {"preference_id": 9999, "rationale": "Причина."}
        )
    first = build_tools(service.agent, state, "call-1")["propose_forget_preference"].invoke(
        {"preference_id": pref["id"], "rationale": "Причина."}
    )
    replay = build_tools(service.agent, state, "call-1")["propose_forget_preference"].invoke(
        {"preference_id": pref["id"], "rationale": "Причина."}
    )
    assert first["memory_proposal_id"] == replay["memory_proposal_id"]
    with pytest.raises(AgentError, match="ожидает подтверждения"):
        build_tools(service.agent, state, "call-2")["propose_forget_preference"].invoke(
            {"preference_id": pref["id"], "rationale": "Причина."}
        )


def test_new_rejects_pending_memory_proposals(env):
    service, model, _ = env
    model.actions = _preference_actions("Правило до /new.")
    result = service.ask(42, "Запомни")
    pid = result["memory_proposals"][0]["id"]
    service.forget(42)
    assert service.store.memory_proposal(pid, 42)["status"] == "rejected"


def test_telegram_memory_commands(env):
    service, _, _ = env
    message = _run_command(service, "/remember Всегда пиши кратко", [])
    assert "Предпочтение сохранено. ID: 1" in message.reply_text.call_args.args[0]
    message = _run_command(service, "/memory", [])
    text = message.reply_text.call_args.args[0]
    assert "1. Всегда пиши кратко" in text
    assert "Сохранённых предпочтений нет" not in text
    message = _run_command(service, "/forget 1", ["1"])
    assert "Предпочтение 1 удалено" in message.reply_text.call_args.args[0]
    message = _run_command(service, "/memory", [])
    text = message.reply_text.call_args.args[0]
    assert "Сохранённых предпочтений нет" in text
    message = _run_command(service, "/forget abc", ["abc"])
    assert "должен быть числом" in message.reply_text.call_args.args[0]
    message = _run_command(service, "/remember", [])
    assert "Используйте /remember" in message.reply_text.call_args.args[0]
