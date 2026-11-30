import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from openai.types.chat import ChatCompletion

from knowledge_agent.agent import TOOLS
from knowledge_agent.llm import APIModel
from knowledge_agent.models import AgentError
from knowledge_agent.telegram_app import TelegramUI, authorized, build_application

from .conftest import finish


def update(owner=42, chat_type="private", **message_fields):
    message = SimpleNamespace(
        reply_text=AsyncMock(), reply_document=AsyncMock(), chat_id=42, **message_fields
    )
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=owner),
        effective_chat=SimpleNamespace(type=chat_type),
        effective_message=message,
        callback_query=None,
    )


def test_auth_requires_exact_owner_and_private_chat():
    assert authorized(update(), 42)
    assert not authorized(update(owner=1), 42)
    assert not authorized(update(chat_type="group"), 42)


def test_unauthorized_upload_never_downloaded(env):
    service, _, _ = env
    document = SimpleNamespace(get_file=AsyncMock())
    event = update(owner=1, document=document)
    asyncio.run(TelegramUI(service).message(event, SimpleNamespace()))
    document.get_file.assert_not_called()


@pytest.mark.parametrize("filename,size", [("x.pdf", 10), ("x.md", 100000), ("x.txt", None)])
def test_bad_upload_rejected_before_download(env, filename, size):
    service, _, _ = env
    document = SimpleNamespace(file_name=filename, file_size=size, get_file=AsyncMock())
    event = update(document=document)
    asyncio.run(TelegramUI(service).message(event, SimpleNamespace()))
    document.get_file.assert_not_called()
    event.effective_message.reply_text.assert_awaited_once()


def test_valid_utf8_upload_enters_real_graph(env):
    service, model, _ = env
    model.actions = [finish("Нет достаточных сведений.", (), insufficient=True)]
    download = SimpleNamespace(
        download_as_bytearray=AsyncMock(return_value=bytearray("Конспект".encode()))
    )
    document = SimpleNamespace(
        file_name="../../lecture.md", file_size=16, get_file=AsyncMock(return_value=download)
    )
    event = update(document=document, caption="Сравни с базой")
    context = SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))
    asyncio.run(TelegramUI(service).message(event, context))
    row = service.store.db.execute("SELECT * FROM materials").fetchone()
    assert row["name"] == "lecture.md" and row["body"] == "Конспект"
    assert event.effective_message.reply_text.await_count >= 1


def test_preview_binds_to_actual_telegram_message(env, native_proposal):
    proposal = native_proposal
    service, _, _ = env
    message = SimpleNamespace(
        reply_document=AsyncMock(return_value=SimpleNamespace(chat_id=42, message_id=123))
    )
    asyncio.run(TelegramUI(service).show_proposal(message, proposal))
    item = service.store.proposal(proposal["id"], 42)
    assert item["status"] == "pending" and item["message_id"] == 123
    keyboard = message.reply_document.call_args.kwargs["reply_markup"]
    assert keyboard.inline_keyboard[0][0].callback_data == "yes:" + item["id"]


def test_failed_preview_never_enables_confirmation(env, native_proposal):
    proposal = native_proposal
    service, _, _ = env
    message = SimpleNamespace(reply_document=AsyncMock(side_effect=RuntimeError("network")))
    with pytest.raises(RuntimeError):
        asyncio.run(TelegramUI(service).show_proposal(message, proposal))
    assert service.store.proposal(proposal["id"], 42)["status"] == "draft"


def test_rollback_callback_does_not_suggest_another_rollback(env, native_proposal):
    service, _, _ = env
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    service.decide(native_proposal["id"], 42, 42, 10, True)
    undo = service.rollback(native_proposal["id"], 42)["proposals"][0]
    service.bind_preview(undo["id"], 42, 42, 11)
    message = SimpleNamespace(
        chat_id=42,
        message_id=11,
        reply_text=AsyncMock(),
        reply_document=AsyncMock(),
    )
    query = SimpleNamespace(
        data="yes:" + undo["id"],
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
    texts = [call.args[0] for call in message.reply_text.await_args_list]
    assert not any(text.startswith("Откат:") for text in texts)
    assert service.store.proposal(undo["id"], 42)["status"] == "applied"


def test_application_can_build_without_network(env):
    service, _, _ = env
    app = build_application(service)
    assert app.concurrent_updates == 1  # one update at a time in current PTB
    assert len(app.handlers[0]) == 12


def test_openai_adapter_passes_strict_function_schemas(env):
    service, _, _ = env
    settings = service.settings.model_copy(update={"llm_api_key": "unused"})
    from pydantic import SecretStr

    settings.llm_api_key = SecretStr("test-not-a-secret")
    model = APIModel(settings)
    try:
        completion = ChatCompletion.model_validate(
            {
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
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
        model.client.chat.completions.create = Mock(return_value=completion)
        result = model.complete([{"role": "user", "content": "RAG"}], TOOLS)
        assert result["tool_calls"][0]["function"]["name"] == "search_notes"
        kwargs = model.client.chat.completions.create.call_args.kwargs
        assert kwargs["tool_choice"] == "required" and not kwargs["parallel_tool_calls"]
        for tool in TOOLS:
            schema = tool["function"]["parameters"]
            assert schema["additionalProperties"] is False
            assert set(schema["required"]) == set(schema["properties"])
    finally:
        model.close()


def test_model_failure_is_sanitized_and_request_saved(env):
    service, model, _ = env
    model.complete = Mock(side_effect=RuntimeError("sk-this-must-not-leak"))
    with pytest.raises(AgentError) as error:
        service.ask(42, "Question")
    assert "sk-this" not in str(error.value)
    snapshot = service.snapshot(42)
    assert snapshot.next == ("model",)
    assert snapshot.values["input"] == "Question"


def test_unread_citation_is_rejected_then_clarification_succeeds(env):
    service, model, _ = env
    model.actions = [finish(), finish("Не хватает прочитанных источников.", (), insufficient=True)]
    result = service.ask(42, "RAG?")
    assert "непрочитанные" in model.seen[1][-1]["content"]
    assert "Не хватает" in result["answer"]


def test_changed_answer_source_must_be_reread(env):
    service, model, vault = env
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        finish(),
        finish("Файл изменился, нужно повторить поиск.", (), insufficient=True),
    ]
    original_complete = model.complete

    def complete(messages, tools):
        if len(model.seen) == 1:
            (vault / "RAG.md").write_text("Changed while model was answering")
        return original_complete(messages, tools)

    model.complete = complete
    result = service.ask(42, "RAG?")
    assert "изменился" in model.seen[2][-1]["content"]
    assert "Файл изменился" in result["answer"]
