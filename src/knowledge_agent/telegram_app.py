import asyncio
import logging
from contextlib import suppress
from pathlib import PurePosixPath

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, InputFile, Update
from telegram.constants import ChatAction, ChatType
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .models import AgentError
from .proposals import preview
from .service import Service

HELP = """Я ищу и сопоставляю заметки в вашей Markdown-базе.

Отправьте вопрос или .md/.txt-файл с задачей в подписи.
Без подписи сравню материал с базой и предложу дополнения.
/ingest <текст> — сравнить вставленный конспект с базой.
/notes [папка] — список путей заметок, без участия модели.
/note <путь> — отправить заметку файлом без участия модели.
/pending — показать ожидающие предложения и полный diff.
/rollback <ID> — подготовить откат применённой правки.
/cancel — отменить текущую задачу.
/retry — продолжить задачу после ошибки.
/new — очистить историю диалога и checkpoint-и, отменить текущую задачу.
/status — проверить состояние.

Запись происходит только после кнопки «Применить этот diff».
Проверьте полный файл .diff перед подтверждением.
Пока diff ожидает решения, текстовая инструкция изменяет именно этот черновик;
новый запрос можно отправить после подтверждения или /cancel.
Ссылки note:путь:L1-L5 указывают строки исходной версии заметки.
Материалы material:ID сохраняются локально и доступны через /source <ID>.
"""
INGEST_TASK = (
    "Сравни приложенный материал с базой: что уже известно, что новое, "
    "есть ли противоречия. Предложи конкретные дополнения или новую заметку."
)


def authorized(update: Update, owner: int) -> bool:
    return bool(
        update.effective_user
        and update.effective_chat
        and update.effective_user.id == owner
        and update.effective_chat.type == ChatType.PRIVATE
    )


async def send_text(message, body: str):
    # Telegram counts UTF-16 units. 1800 Python codepoints <= 3600 UTF-16 units.
    for start in range(0, len(body), 1800):
        await message.reply_text(body[start : start + 1800], do_quote=False)


class TelegramUI:
    def __init__(self, service: Service):
        self.service = service
        self.owner = service.settings.allowed_user_id

    async def guard(self, update: Update) -> bool:
        if authorized(update, self.owner):
            return True
        if update.callback_query:
            await update.callback_query.answer("Нет доступа.", show_alert=True)
        elif update.effective_message:
            await update.effective_message.reply_text("Нет доступа.")
        return False

    async def show_proposal(self, message, item: dict):
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("Применить этот diff", callback_data="yes:" + item["id"]),
                    InlineKeyboardButton("Отклонить", callback_data="no:" + item["id"]),
                ]
            ]
        )
        shown = await message.reply_document(
            InputFile(preview(item).encode(), filename=f"change-{item['id'][:8]}.diff"),
            caption=f"{item['path']}\nID: {item['id']}\n"
            "Откройте полный diff. Кнопка подтвердит именно эти изменения.",
            reply_markup=keyboard,
        )
        with self.service.lock:
            self.service.bind_preview(item["id"], self.owner, shown.chat_id, shown.message_id)

    async def show_result(self, message, result: dict, *, announce: bool = True):
        if announce:
            await send_text(message, result["answer"])
        for item in result["proposals"]:
            # Do not send a second copy of a diff that is already bound to a
            # Telegram message. /pending still re-sends it explicitly.
            if item.get("message_id"):
                continue
            await self.show_proposal(message, item)

    async def revise(self, message, context, item: dict, instruction: str):
        await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)
        result = await asyncio.to_thread(self.service.revise, item["id"], self.owner, instruction)
        if result["old_message_id"] is not None:
            with suppress(Exception):
                await context.bot.edit_message_caption(
                    chat_id=result["old_chat_id"],
                    message_id=result["old_message_id"],
                    caption=f"{item['path']}\nID: {item['id']}\nЗаменено новой версией.",
                )
            with suppress(Exception):
                await context.bot.edit_message_reply_markup(
                    chat_id=result["old_chat_id"],
                    message_id=result["old_message_id"],
                    reply_markup=None,
                )
        await send_text(message, result["answer"])
        await self.show_proposal(message, result["proposal"])

    async def command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.guard(update):
            return
        message = update.effective_message
        name = message.text.split()[0].split("@")[0]
        try:
            if name in {"/start", "/help"}:
                await send_text(message, HELP)
            elif name == "/status":
                with self.service.lock:
                    count = len(self.service.pending(self.owner))
                await message.reply_text(f"Работаю. Ожидающих предложений: {count}.")
            elif name == "/pending":
                with self.service.lock:
                    items = self.service.pending(self.owner)
                if not items:
                    await message.reply_text("Ожидающих предложений нет.")
                for item in items:
                    await self.show_proposal(message, item)
            elif name == "/cancel":
                await asyncio.to_thread(self.service.cancel, self.owner)
                await message.reply_text(
                    "Текущая задача отменена. Уже применённые правки сохранены."
                )
            elif name == "/retry":
                result = await asyncio.to_thread(self.service.retry, self.owner)
                await self.show_result(message, result)
            elif name == "/new":
                self.service.forget(self.owner)
                await message.reply_text(
                    "История диалога и checkpoint-и очищены, ожидающие предложения отменены. "
                    "Файлы и журнал применённых правок сохранены."
                )
            elif name == "/rollback":
                if len(context.args) != 1:
                    raise AgentError("Используйте /rollback <ID применённой правки>.")
                with self.service.lock:
                    self.service.ensure_idle(self.owner)
                result = await asyncio.to_thread(self.service.rollback, context.args[0], self.owner)
                await self.show_result(message, result)
            elif name == "/source":
                if len(context.args) != 1:
                    raise AgentError("Используйте /source <ID материала>.")
                mid = context.args[0].removeprefix("material:")
                with self.service.lock:
                    material = self.service.store.material(mid, self.owner)
                await message.reply_document(
                    InputFile(material["body"].encode(), filename=f"material-{mid[:8]}.txt")
                )
            elif name == "/notes":
                if len(context.args) > 1:
                    raise AgentError("Используйте /notes [папка].")
                prefix = context.args[0] if context.args else ""
                with self.service.lock:
                    paths = self.service.vault.list_paths(prefix)
                if not paths:
                    await message.reply_text("Заметок не найдено.")
                else:
                    body = "\n".join(paths)
                    if len(body) <= 3500:
                        await send_text(message, body)
                    else:
                        await message.reply_document(
                            InputFile(body.encode(), filename="notes.txt"),
                            caption=f"{len(paths)} заметок",
                        )
            elif name == "/note":
                if len(context.args) != 1:
                    raise AgentError("Используйте /note <путь к .md>.")
                path = context.args[0].removeprefix("note:")
                with self.service.lock:
                    raw = self.service.vault.read(path)
                if raw is None:
                    raise AgentError("Заметка не найдена.")
                body = raw.decode("utf-8")
                await message.reply_document(
                    InputFile(raw, filename=PurePosixPath(path).name),
                    caption=f"{path}\n{len(body.splitlines())} строк\nИсходный файл без изменений.",
                )
            elif name == "/ingest":
                body = message.text.partition(" ")[2].strip()
                if not body:
                    raise AgentError("Используйте /ingest <текст конспекта> или отправьте файл.")
                await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)
                result = await asyncio.to_thread(
                    self.service.ask, self.owner, INGEST_TASK, body, "pasted-text"
                )
                await self.show_result(message, result)
        except AgentError as exc:
            await message.reply_text(str(exc))

    async def message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.guard(update):
            return
        message = update.effective_message
        try:
            pending = await asyncio.to_thread(self.service.pending, self.owner)
            if pending:
                if message.document:
                    raise AgentError(
                        "Сначала подтвердите или отклоните текущий diff; "
                        "новый материал можно отправить после этого."
                    )
                text = (message.text or "").strip()
                if not text:
                    raise AgentError(
                        "Ожидает подтверждения diff. Отправьте текстовую правку, "
                        "нажмите кнопку или используйте /cancel."
                    )
                await self.revise(message, context, pending[0], text)
                return
            self.service.ensure_idle(self.owner)
            body, name = None, "text"
            if message.document:
                document = message.document
                name = PurePosixPath((document.file_name or "").replace("\\", "/")).name
                if PurePosixPath(name).suffix.lower() not in {".md", ".txt"}:
                    raise AgentError("Принимаю только .md и .txt в UTF-8.")
                if (
                    not document.file_size
                    or document.file_size > self.service.settings.max_input_bytes
                ):
                    raise AgentError("Файл пуст, размер неизвестен или превышает лимит 48 КиБ.")
                remote = await document.get_file()
                raw = await remote.download_as_bytearray()
                if len(raw) > self.service.settings.max_input_bytes:
                    raise AgentError("Превышен лимит размера материала.")
                try:
                    body = bytes(raw).decode("utf-8-sig")
                except UnicodeDecodeError as exc:
                    raise AgentError("Сохраните файл в UTF-8.") from exc
                if "\x00" in body:
                    raise AgentError("Файл содержит бинарные данные.")
                text = message.caption or INGEST_TASK
            else:
                text = message.text or ""
            await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)
            result = await asyncio.to_thread(self.service.ask, self.owner, text, body, name)
            await self.show_result(message, result)
        except AgentError as exc:
            await message.reply_text(str(exc))

    async def callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.guard(update):
            return
        query = update.callback_query
        await query.answer()
        action, _, pid = (query.data or "").partition(":")
        if not query.message or not hasattr(query.message, "reply_text"):
            return
        try:
            result = await asyncio.to_thread(
                self.service.decide,
                pid,
                self.owner,
                query.message.chat_id,
                query.message.message_id,
                action == "yes",
            )
            with suppress(Exception):
                await query.edit_message_reply_markup(reply_markup=None)
            outcome = next(
                (item for item in result["outcomes"] if item["id"] == pid),
                None,
            )
            if outcome:
                label = {
                    "applied": "применено",
                    "rejected": "отклонено",
                    "expired": "истекло",
                    "stale": "устарело, не применено",
                    "failed": "не применено",
                    "rolled_back": "уже отменено откатом",
                }.get(outcome["status"], outcome["status"])
                with suppress(Exception):
                    await query.edit_message_caption(
                        caption=f"{outcome['path']}\nРешение: {label}."
                    )
            # The caption already states the decision. Do not repeat "Готово"
            # or "Изменения не применены" in a separate message; still show the
            # next proposal or a real error.
            quiet = bool(
                outcome
                and outcome["status"] in {"applied", "rejected", "rolled_back"}
                and not outcome.get("error")
            )
            await self.show_result(query.message, result, announce=not quiet)
            for outcome in result["outcomes"]:
                if (
                    outcome["id"] == pid
                    and outcome["status"] == "applied"
                    and outcome.get("kind") == "edit"
                ):
                    await query.message.reply_text(f"Откат: /rollback {pid}")
        except AgentError as exc:
            await query.message.reply_text(str(exc))
            with suppress(Exception):
                await query.edit_message_reply_markup(reply_markup=None)

    async def error(self, update: object, context: ContextTypes.DEFAULT_TYPE):
        # Never log exception strings: Telegram transport errors may contain a token URL.
        logging.getLogger(__name__).error(
            "Telegram handler error: %s", type(context.error).__name__
        )
        if (
            isinstance(update, Update)
            and authorized(update, self.owner)
            and update.effective_message
        ):
            await update.effective_message.reply_text(
                "Ошибка обработки. Проверьте /pending: предложение могло сохраниться."
            )


def build_application(service: Service) -> Application:
    ui = TelegramUI(service)
    app = (
        Application.builder()
        .token(service.settings.telegram_bot_token.get_secret_value())
        .concurrent_updates(False)
        .build()
    )
    for name in (
        "start",
        "help",
        "status",
        "pending",
        "new",
        "cancel",
        "retry",
        "rollback",
        "source",
        "notes",
        "note",
        "ingest",
    ):
        app.add_handler(CommandHandler(name, ui.command))
    app.add_handler(CallbackQueryHandler(ui.callback, pattern=r"^(yes|no):[a-f0-9]{32}$"))
    app.add_handler(
        MessageHandler((filters.TEXT & ~filters.COMMAND) | filters.Document.ALL, ui.message)
    )
    app.add_error_handler(ui.error)
    return app
