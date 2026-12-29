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

from .conftest import finish, run_ui


def update(owner=42, chat_type="private", **message_fields):
    message_fields.setdefault("document", None)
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


def test_rich_markdown_is_sent_via_send_rich_message(env):
    service, _, _ = env
    bot = SimpleNamespace(do_api_request=AsyncMock())
    message = SimpleNamespace(
        chat_id=42,
        message_id=7,
        get_bot=lambda: bot,
        reply_text=AsyncMock(),
    )
    consumed = asyncio.run(TelegramUI(service)._send_answer(message, "## Итог\n\n**RAG** — поиск."))
    assert consumed is False
    call = bot.do_api_request.await_args
    assert call.args[0] == "sendRichMessage"
    payload = call.kwargs["api_kwargs"]
    assert payload["chat_id"] == 42
    assert payload["rich_message"] == {"markdown": "## Итог\n\n**RAG** — поиск."}
    assert payload["reply_parameters"].message_id == 7
    message.reply_text.assert_not_awaited()


def test_rich_markdown_reuses_status_message(env):
    service, _, _ = env
    bot = SimpleNamespace(do_api_request=AsyncMock(), edit_message_text=AsyncMock())
    status_message = SimpleNamespace(
        chat_id=42, message_id=8, get_bot=lambda: bot, edit_text=AsyncMock()
    )
    message = SimpleNamespace(
        chat_id=42,
        message_id=7,
        get_bot=lambda: bot,
        reply_text=AsyncMock(),
    )
    consumed = asyncio.run(
        TelegramUI(service)._send_answer(
            message, "## Ответ\n\n- **пункт**", status_message=status_message
        )
    )
    assert consumed is True
    call = bot.edit_message_text.await_args
    assert call.args[0] is None
    assert call.kwargs["chat_id"] == 42 and call.kwargs["message_id"] == 8
    assert call.kwargs["api_kwargs"]["rich_message"] == {"markdown": "## Ответ\n\n- **пункт**"}
    message.reply_text.assert_not_awaited()


def test_rich_markdown_falls_back_to_plain_text(env):
    service, _, _ = env
    bot = SimpleNamespace(do_api_request=AsyncMock(side_effect=RuntimeError("unsupported")))
    message = SimpleNamespace(
        chat_id=42,
        message_id=7,
        get_bot=lambda: bot,
        reply_text=AsyncMock(),
    )
    asyncio.run(TelegramUI(service)._send_answer(message, "**жирный**"))
    bot.do_api_request.assert_awaited_once()
    message.reply_text.assert_awaited_once_with("**жирный**", do_quote=False)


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
    run_ui(TelegramUI(service), "message", event, context)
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


def test_show_result_does_not_resend_bound_diff(env, native_proposal):
    service, _, _ = env
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    item = service.store.proposal(native_proposal["id"], 42)
    message = SimpleNamespace(reply_text=AsyncMock(), reply_document=AsyncMock())
    asyncio.run(
        TelegramUI(service).show_result(
            message,
            {"answer": "Ожидает подтверждения.", "proposals": [item]},
        )
    )
    message.reply_text.assert_awaited_once()
    message.reply_document.assert_not_awaited()


def test_text_while_pending_revises_current_diff(env, native_proposal):
    service, model, vault = env
    pid = native_proposal["id"]
    service.bind_preview(pid, 42, 42, 10)
    revised = native_proposal["after_text"].replace(
        "Используйте точные термины.", "Короткая версия."
    )
    model.revision = revised
    event = update(text="Сократи")
    event.effective_message.reply_document = AsyncMock(
        return_value=SimpleNamespace(chat_id=42, message_id=11)
    )
    bot = SimpleNamespace(
        send_chat_action=AsyncMock(),
        edit_message_caption=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    run_ui(TelegramUI(service), "message", event, SimpleNamespace(bot=bot))
    assert model.revisions[-1]["instruction"] == "Сократи"
    bot.edit_message_caption.assert_awaited_once()
    assert bot.edit_message_caption.await_args.kwargs["message_id"] == 10
    assert "Заменено новой версией" in bot.edit_message_caption.await_args.kwargs["caption"]
    bot.edit_message_reply_markup.assert_awaited_once()
    event.effective_message.reply_document.assert_awaited_once()
    item = service.store.proposal(pid, 42)
    assert item["message_id"] == 11 and item["after_text"] == revised
    assert (vault / "RAG.md").read_text() == native_proposal["before_text"]


def test_document_while_pending_is_rejected_without_download(env, native_proposal):
    service, _, _ = env
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    document = SimpleNamespace(file_name="lecture.md", file_size=10, get_file=AsyncMock())
    event = update(document=document)
    asyncio.run(
        TelegramUI(service).message(
            event, SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))
        )
    )
    document.get_file.assert_not_called()
    assert "Сначала подтвердите" in event.effective_message.reply_text.call_args.args[0]


def test_applied_callback_does_not_repeat_status(env, native_proposal):
    service, _, _ = env
    pid = native_proposal["id"]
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
    event = SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        callback_query=query,
    )
    run_ui(TelegramUI(service), "callback", event, SimpleNamespace())
    texts = [call.args[0] for call in message.reply_text.await_args_list]
    assert not any(text.startswith("Готово.") for text in texts)
    assert not any("Obsidian:" in text for text in texts)
    assert any(text.startswith("Откат:") for text in texts)
    assert service.store.proposal(pid, 42)["status"] == "applied"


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
    run_ui(TelegramUI(service), "callback", update, SimpleNamespace())
    texts = [call.args[0] for call in message.reply_text.await_args_list]
    assert not any(text.startswith("Откат:") for text in texts)
    assert service.store.proposal(undo["id"], 42)["status"] == "applied"


def test_application_can_build_without_network(env):
    service, _, _ = env
    app = build_application(service)
    assert app.concurrent_updates == 1  # one update at a time in current PTB
    assert len(app.handlers[0]) == 22


def test_notes_command_lists_and_filters_paths_without_model(env):
    service, model, vault = env
    (vault / "01_language").mkdir()
    (vault / "01_language" / "Functions.md").write_text("# Функции\n", encoding="utf-8")
    event = update(text="/notes")
    asyncio.run(TelegramUI(service).command(event, SimpleNamespace(args=[])))
    text = event.effective_message.reply_text.call_args.args[0]
    assert "RAG.md" in text and "Embeddings.md" in text and "01_language/Functions.md" in text
    event = update(text="/notes 01_language")
    asyncio.run(TelegramUI(service).command(event, SimpleNamespace(args=["01_language"])))
    text = event.effective_message.reply_text.call_args.args[0]
    assert "01_language/Functions.md" in text
    assert "RAG.md" not in text
    assert not model.seen


def test_note_command_sends_exact_markdown_without_model(env):
    service, model, vault = env
    event = update(text="/note RAG.md")
    context = SimpleNamespace(args=["RAG.md"])
    asyncio.run(TelegramUI(service).command(event, context))
    document = event.effective_message.reply_document.call_args.args[0]
    assert document.filename == "RAG.md"
    assert document.input_file_content == (vault / "RAG.md").read_bytes()
    assert "11 строк" in event.effective_message.reply_document.call_args.kwargs["caption"]
    assert not model.seen


def test_note_command_rejects_missing_path_and_unknown_note(env):
    service, _, _ = env
    event = update(text="/note")
    asyncio.run(TelegramUI(service).command(event, SimpleNamespace(args=[])))
    assert "Используйте /note" in event.effective_message.reply_text.call_args.args[0]
    event = update(text="/note missing.md")
    asyncio.run(TelegramUI(service).command(event, SimpleNamespace(args=["missing.md"])))
    assert "не найдена" in event.effective_message.reply_text.call_args.args[0]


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
        assert kwargs["max_completion_tokens"] == 16000
        for tool in TOOLS:
            schema = tool["function"]["parameters"]
            assert schema["additionalProperties"] is False
            assert set(schema["required"]) == set(schema["properties"])
    finally:
        model.close()


def test_openai_adapter_rejects_length_truncated_response(env):
    service, _, _ = env
    settings = service.settings.model_copy(update={"llm_api_key": "unused"})
    from pydantic import SecretStr

    settings.llm_api_key = SecretStr("test-not-a-secret")
    model = APIModel(settings)
    try:
        completion = ChatCompletion.model_validate(
            {
                "id": "test-truncated",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "частичный ответ"},
                    }
                ],
            }
        )
        model.client.chat.completions.create = Mock(return_value=completion)
        with pytest.raises(AgentError, match="обрезан"):
            model.complete([{"role": "user", "content": "Вопрос"}], TOOLS)
    finally:
        model.close()


def test_openai_adapter_revision_returns_draft_and_path(env):
    service, _, _ = env
    settings = service.settings.model_copy(update={"llm_api_key": "unused"})
    from pydantic import SecretStr

    settings.llm_api_key = SecretStr("test-not-a-secret")
    model = APIModel(settings)
    try:
        completion = ChatCompletion.model_validate(
            {
                "id": "test-revise",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"draft": "# New\n\nТекст.\n", "path": "Topics/New.md"}
                            ),
                        },
                    }
                ],
            }
        )
        model.client.chat.completions.create = Mock(return_value=completion)
        result = model.revise("# New\n", "Перенеси в Topics", "New.md", allow_path_change=True)
        assert result == {"draft": "# New\n\nТекст.\n", "path": "Topics/New.md"}
        kwargs = model.client.chat.completions.create.call_args.kwargs
        context = json.loads(kwargs["messages"][1]["content"])
        assert context["allow_path_change"] is True
        assert context["path"] == "New.md"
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


def test_unread_source_is_rejected_then_clarification_succeeds(env):
    service, model, _ = env
    model.actions = [finish(), finish("Не хватает прочитанных источников.", (), insufficient=True)]
    result = service.ask(42, "RAG?")
    assert "непрочитанные" in model.seen[1][-1]["content"]
    assert "note:RAG.md" in model.seen[1][-1]["content"]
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
