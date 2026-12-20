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

from .logs import log_event
from .models import AgentError
from .proposals import preview
from .service import Service

HELP = """Я ищу и сопоставляю заметки в вашей Markdown-базе.

Отправьте вопрос или .md/.txt-файл с задачей в подписи.
Без подписи сравню материал с базой и предложу дополнения.
/ingest <текст> — сравнить вставленный конспект с базой.
/notes [папка] — список путей заметок, без участия модели.
/note <путь> — отправить заметку файлом без участия модели.
/tags — список тегов базы без участия модели.
/tag <тег> — заметки с указанным тегом.
/links <путь> — исходящие wikilinks заметки.
/backlinks <путь> — заметки, ссылающиеся на указанную.
/meta <путь> — заголовок, теги, алиасы, статус и счётчики ссылок.
/rename <старый> <новый> — переименовать/переместить заметку и обновить [[ссылки]].
/move <старый> <новый> — то же, что /rename.
/remember <текст> — сохранить долговременное предпочтение или правило.
/memory — показать сохранённые предпочтения.
/forget <ID> — удалить сохранённое предпочтение.
/pending — показать ожидающие предложения и полный diff.
/rollback <ID> — подготовить откат применённой правки.
/cancel — отменить текущую задачу, включая выполняющуюся.
/retry — продолжить задачу после ошибки.
/new — очистить текущий контекст диалога и checkpoint-и, отменить задачу
       (сохранённые предпочтения остаются).
/status — проверить состояние и прогресс выполняющейся задачи.

Запись происходит только после кнопки «Применить этот diff».
Проверьте полный файл .diff перед подтверждением.
Пока задача выполняется, /status показывает прогресс, /cancel останавливает её;
остальные запросы ждут завершения или отмены.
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
        self._background: set[asyncio.Task] = set()

    def _require_idle_background(self):
        if self.service.task_status(self.owner):
            raise AgentError("Сейчас выполняется задача. /status — прогресс, /cancel — отменить.")

    async def wait_background(self):
        """Wait for jobs started by this UI (used by tests and graceful shutdown)."""
        while self._background:
            await asyncio.gather(*list(self._background))

    async def _edit_status(self, status_message, text: str):
        with suppress(Exception):
            await status_message.edit_text(text)

    @staticmethod
    def _final_status(result: dict) -> str:
        if result.get("aborted") == "cancelled":
            return "Отменено."
        if result.get("aborted"):
            return "Остановлено по лимиту."
        if result.get("waiting"):
            return "Ожидает подтверждения."
        if result.get("completed"):
            return "Готово."
        return "Завершено."

    async def _reply_error(self, message, exc: Exception, on_error):
        if on_error is not None:
            await on_error(exc)
        else:
            await message.reply_text(str(exc))

    def _schedule_job(
        self,
        message,
        kind: str,
        target,
        *,
        on_success=None,
        on_error=None,
    ):
        """Run a Service method in a worker thread and return from the handler.

        Progress events are relayed from the worker thread into the bot event
        loop through an asyncio.Queue; the handler itself never waits for the
        model, so /status and /cancel stay responsive.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        sentinel = object()

        def on_progress(update):
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(queue.put_nowait, update)

        def run(control):
            try:
                return target(control)
            finally:
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(queue.put_nowait, sentinel)

        job = self.service.start_job(self.owner, kind, run, on_progress=on_progress)
        task = asyncio.create_task(
            self._watch_job(
                message,
                job,
                queue,
                sentinel,
                on_success=on_success,
                on_error=on_error,
            )
        )
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _watch_job(
        self,
        message,
        job,
        queue: asyncio.Queue,
        sentinel,
        *,
        on_success=None,
        on_error=None,
    ):
        status_message = None
        last_text = None
        try:
            while True:
                update = await queue.get()
                if update is sentinel:
                    break
                text = str(update.get("message") or "").strip()
                if not text or text == last_text:
                    continue
                last_text = text
                if status_message is None:
                    with suppress(Exception):
                        status_message = await message.reply_text(text)
                else:
                    await self._edit_status(status_message, text)
            await asyncio.to_thread(job.done.wait)
            if status_message is not None:
                final = (
                    self._final_status(job.result)
                    if job.error is None and job.result is not None
                    else "Остановлено."
                )
                await self._edit_status(status_message, final)
            if job.error is not None:
                if isinstance(job.error, AgentError):
                    await self._reply_error(message, job.error, on_error)
                else:
                    logging.getLogger(__name__).error(
                        "Background job failed: %s", type(job.error).__name__
                    )
                    await self._reply_error(
                        message,
                        AgentError(
                            "Ошибка обработки. Проверьте /pending: предложение могло сохраниться."
                        ),
                        on_error,
                    )
                return
            try:
                if on_success is not None:
                    await on_success(job.result)
                else:
                    await self.show_result(message, job.result)
            except AgentError as exc:
                await self._reply_error(message, exc, on_error)
            except Exception as exc:
                logging.getLogger(__name__).error("Result delivery failed: %s", type(exc).__name__)
                await message.reply_text("Не удалось отправить результат. Проверьте /pending.")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).error("Background watcher failed: %s", type(exc).__name__)
            with suppress(Exception):
                await message.reply_text("Ошибка фоновой задачи. Проверьте /pending.")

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

    async def show_memory_proposal(self, message, item: dict):
        forget = item.get("action") == "forget"
        confirm_label = "Удалить из памяти" if forget else "Сохранить в память"
        header = "Предлагается удалить предпочтение:" if forget else "Предлагаемое предпочтение:"
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(confirm_label, callback_data="mem_yes:" + item["id"]),
                    InlineKeyboardButton("Отклонить", callback_data="mem_no:" + item["id"]),
                ]
            ]
        )
        shown = await message.reply_text(
            f"{header}\n{item['text']}\n\nОбоснование: {item['rationale']}",
            reply_markup=keyboard,
        )
        with self.service.lock:
            self.service.bind_memory_preview(
                item["id"], self.owner, shown.chat_id, shown.message_id
            )

    async def show_result(self, message, result: dict, *, announce: bool = True):
        if announce:
            await send_text(message, result["answer"])
        for item in result["proposals"]:
            # Do not send a second copy of a diff that is already bound to a
            # Telegram message. /pending still re-sends it explicitly.
            if item.get("message_id"):
                continue
            await self.show_proposal(message, item)
        for item in result.get("memory_proposals", []):
            if item.get("message_id"):
                continue
            await self.show_memory_proposal(message, item)

    async def _send_lines(self, message, body: str, filename: str):
        if len(body) <= 3500:
            await send_text(message, body)
        else:
            await message.reply_document(
                InputFile(body.encode(), filename=filename),
                caption=f"Список во вложении ({len(body.splitlines())} строк)",
            )

    async def revise(self, message, context, item: dict, instruction: str):
        await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)

        async def on_success(result):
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

        self._schedule_job(
            message,
            "revise",
            lambda control: self.service.revise(
                item["id"], self.owner, instruction, control=control
            ),
            on_success=on_success,
        )

    async def command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.guard(update):
            return
        message = update.effective_message
        name = message.text.split()[0].split("@")[0]
        try:
            if name in {"/start", "/help"}:
                await send_text(message, HELP)
            elif name == "/status":
                info = await asyncio.to_thread(self.service.status, self.owner)
                lines = [
                    f"Версия {info['version']}, uptime {info['uptime_seconds']:.0f} с, "
                    f"модель {info['model']}."
                ]
                active = info.get("active_task")
                if active:
                    lines.append(
                        f"Выполняется задача: {active['message']} "
                        f"({active['elapsed_seconds']:.1f} с)."
                    )
                    lines.append(
                        "Отмена запрошена…" if active["cancel_requested"] else "/cancel — отменить."
                    )
                else:
                    db = "ok" if info["database_ok"] else "недоступна"
                    lines.append(f"Состояние: ожидание. БД: {db}.")
                    lines.append(
                        f"Предложений diff: {info['pending_proposals']}, "
                        f"памяти: {info['pending_memory']}, "
                        f"предпочтений: {info['preferences']}."
                    )
                await send_text(message, "\n".join(lines))
            elif name == "/pending":
                self._require_idle_background()
                with self.service.lock:
                    items = self.service.pending(self.owner)
                if not items:
                    await message.reply_text("Ожидающих предложений нет.")
                for item in items:
                    await self.show_proposal(message, item)
            elif name == "/cancel":
                running = await asyncio.to_thread(self.service.cancel, self.owner)
                if running:
                    await message.reply_text("Отмена запрошена…")
                else:
                    await message.reply_text(
                        "Текущая задача отменена. Уже применённые правки сохранены."
                    )
            elif name == "/retry":
                self._require_idle_background()
                self._schedule_job(
                    message,
                    "retry",
                    lambda control: self.service.retry(self.owner, control=control),
                )
            elif name == "/new":
                self._require_idle_background()
                await asyncio.to_thread(self.service.forget, self.owner)
                await message.reply_text(
                    "Контекст диалога и checkpoint-и очищены, ожидающие предложения отменены. "
                    "Сохранённые предпочтения, файлы и журнал применённых правок сохранены."
                )
            elif name == "/rollback":
                if len(context.args) != 1:
                    raise AgentError("Используйте /rollback <ID применённой правки>.")
                self._require_idle_background()
                with self.service.lock:
                    self.service.ensure_idle(self.owner)
                result = await asyncio.to_thread(self.service.rollback, context.args[0], self.owner)
                await self.show_result(message, result)
            elif name == "/source":
                if len(context.args) != 1:
                    raise AgentError("Используйте /source <ID материала>.")
                self._require_idle_background()
                mid = context.args[0].removeprefix("material:")
                with self.service.lock:
                    material = self.service.store.material(mid, self.owner)
                await message.reply_document(
                    InputFile(material["body"].encode(), filename=f"material-{mid[:8]}.txt")
                )
            elif name == "/notes":
                if len(context.args) > 1:
                    raise AgentError("Используйте /notes [папка].")
                self._require_idle_background()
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
                self._require_idle_background()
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
            elif name == "/tags":
                if context.args:
                    raise AgentError("Используйте /tags без аргументов.")
                self._require_idle_background()
                with self.service.lock:
                    data = self.service.vault.tags()
                if not data["tags"]:
                    await message.reply_text("Тегов не найдено.")
                else:
                    lines = [f"{item['tag']} — {item['count']}" for item in data["tags"]]
                    if data["skipped"]:
                        lines.append(f"Пропущено заметок: {data['skipped']}")
                    await self._send_lines(message, "\n".join(lines), "tags.txt")
            elif name == "/tag":
                if len(context.args) != 1:
                    raise AgentError("Используйте /tag <тег>.")
                self._require_idle_background()
                with self.service.lock:
                    data = self.service.vault.notes_with_tag(context.args[0])
                if not data["paths"]:
                    await message.reply_text("Заметок с таким тегом не найдено.")
                else:
                    await self._send_lines(message, "\n".join(data["paths"]), "tagged.txt")
            elif name == "/links":
                if len(context.args) != 1:
                    raise AgentError("Используйте /links <путь к .md>.")
                self._require_idle_background()
                path = context.args[0].removeprefix("note:")
                with self.service.lock:
                    data = self.service.vault.note_links(path)
                if not data["links"]:
                    await message.reply_text("Исходящих ссылок нет.")
                else:
                    status_labels = {
                        "missing": "не найдена",
                        "ambiguous": "неоднозначно",
                    }
                    lines = []
                    for link in data["links"]:
                        heading = f"#{link['heading']}" if link["heading"] else ""
                        outcome = link["resolved"] or status_labels.get(
                            link["status"], link["status"]
                        )
                        line = f"L{link['line']}: [[{link['target']}{heading}]] → {outcome}"
                        if link["alias"]:
                            line += f" (alias: {link['alias']})"
                        lines.append(line)
                    await self._send_lines(message, "\n".join(lines), "links.txt")
            elif name == "/backlinks":
                if len(context.args) != 1:
                    raise AgentError("Используйте /backlinks <путь к .md>.")
                self._require_idle_background()
                path = context.args[0].removeprefix("note:")
                with self.service.lock:
                    data = self.service.vault.backlinks(path)
                if not data["backlinks"]:
                    await message.reply_text("Обратных ссылок нет.")
                else:
                    lines = []
                    for item in data["backlinks"]:
                        line = f"{item['path']}:L{item['line']}"
                        if item["heading"]:
                            line += f" → {item['heading']}"
                        if item["alias"]:
                            line += f" (alias: {item['alias']})"
                        lines.append(line)
                    if data["skipped"]:
                        lines.append(f"Пропущено заметок: {data['skipped']}")
                    await self._send_lines(message, "\n".join(lines), "backlinks.txt")
            elif name == "/meta":
                if len(context.args) != 1:
                    raise AgentError("Используйте /meta <путь к .md>.")
                self._require_idle_background()
                path = context.args[0].removeprefix("note:")
                with self.service.lock:
                    parsed = self.service.vault.read_note_info(path)
                lines = [
                    f"Путь: {path}",
                    f"Заголовок: {parsed.title or '—'}",
                    f"Теги: {', '.join(parsed.tags) or '—'}",
                    f"Алиасы: {', '.join(parsed.aliases) or '—'}",
                    f"Статус: {parsed.status or '—'}",
                    f"Исходящих ссылок: {len(parsed.links)}",
                ]
                if parsed.errors:
                    lines.append("Ошибки: " + "; ".join(parsed.errors[:3]))
                await send_text(message, "\n".join(lines))
            elif name in {"/rename", "/move"}:
                if len(context.args) != 2:
                    raise AgentError(f"Используйте {name} <старый путь.md> <новый путь.md>.")
                self._require_idle_background()
                old_path = context.args[0].removeprefix("note:")
                new_path = context.args[1].removeprefix("note:")
                await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)
                result = await asyncio.to_thread(
                    self.service.rename, old_path, new_path, self.owner
                )
                await self.show_result(message, result)
            elif name == "/remember":
                self._require_idle_background()
                body = message.text.partition(" ")[2].strip()
                if not body:
                    raise AgentError("Используйте /remember <текст>.")
                item = await asyncio.to_thread(self.service.remember, self.owner, body)
                await message.reply_text(f"Предпочтение сохранено. ID: {item['id']}.")
            elif name == "/memory":
                self._require_idle_background()
                data = await asyncio.to_thread(self.service.memory, self.owner)
                lines = []
                if data["preferences"]:
                    lines.append("Сохранённые предпочтения:")
                    lines.extend(f"{item['id']}. {item['text']}" for item in data["preferences"])
                else:
                    lines.append("Сохранённых предпочтений нет.")
                if data["pending"]:
                    lines.append("")
                    lines.append("Ожидают подтверждения:")
                    for item in data["pending"]:
                        action = "Удалить" if item.get("action") == "forget" else "Добавить"
                        lines.append(f"- {action}: {item['text']}")
                await self._send_lines(message, "\n".join(lines), "memory.txt")
            elif name == "/forget":
                if len(context.args) != 1:
                    raise AgentError("Используйте /forget <ID предпочтения>.")
                self._require_idle_background()
                item = await asyncio.to_thread(
                    self.service.forget_preference, self.owner, context.args[0]
                )
                await message.reply_text(f"Предпочтение {item['id']} удалено.")
            elif name == "/ingest":
                self._require_idle_background()
                body = message.text.partition(" ")[2].strip()
                if not body:
                    raise AgentError("Используйте /ingest <текст конспекта> или отправьте файл.")
                await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)
                self._schedule_job(
                    message,
                    "ask",
                    lambda control: self.service.ask(
                        self.owner, INGEST_TASK, body, "pasted-text", control=control
                    ),
                )
        except AgentError as exc:
            await message.reply_text(str(exc))

    async def message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.guard(update):
            return
        message = update.effective_message
        try:
            self._require_idle_background()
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
            self._schedule_job(
                message,
                "ask",
                lambda control: self.service.ask(self.owner, text, body, name, control=control),
            )
        except AgentError as exc:
            await message.reply_text(str(exc))

    async def callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.guard(update):
            return
        query = update.callback_query
        if self.service.task_status(self.owner):
            await query.answer(
                "Задача уже выполняется. Дождитесь завершения или /cancel.",
                show_alert=True,
            )
            return
        await query.answer()
        action, _, pid = (query.data or "").partition(":")
        if not query.message or not hasattr(query.message, "reply_text"):
            return
        message = query.message
        chat_id, message_id = message.chat_id, message.message_id
        if action in {"mem_yes", "mem_no"}:
            try:
                result = await asyncio.to_thread(
                    self.service.decide_memory,
                    pid,
                    self.owner,
                    chat_id,
                    message_id,
                    action == "mem_yes",
                )
                with suppress(Exception):
                    await query.edit_message_reply_markup(reply_markup=None)
                if result["status"] == "applied":
                    text = (
                        "Предпочтение удалено из памяти."
                        if result.get("action") == "forget"
                        else "Предпочтение сохранено в память."
                    )
                else:
                    text = "Предложение памяти отклонено."
                with suppress(Exception):
                    await query.edit_message_text(text)
            except AgentError as exc:
                await message.reply_text(str(exc))
                with suppress(Exception):
                    await query.edit_message_reply_markup(reply_markup=None)
            return

        async def on_success(result):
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
            await self.show_result(message, result, announce=not quiet)
            for outcome in result["outcomes"]:
                if (
                    outcome["id"] == pid
                    and outcome["status"] == "applied"
                    and outcome.get("kind") == "edit"
                ):
                    await message.reply_text(f"Откат: /rollback {pid}")

        async def on_error(exc):
            await message.reply_text(str(exc))
            with suppress(Exception):
                await query.edit_message_reply_markup(reply_markup=None)

        try:
            self._schedule_job(
                message,
                "decide",
                lambda control: self.service.decide(
                    pid,
                    self.owner,
                    chat_id,
                    message_id,
                    action == "yes",
                    control=control,
                ),
                on_success=on_success,
                on_error=on_error,
            )
        except AgentError as exc:
            await on_error(exc)

    async def error(self, update: object, context: ContextTypes.DEFAULT_TYPE):
        # Never log exception strings: Telegram transport errors may contain a token URL.
        log_event(
            logging.getLogger(__name__),
            "telegram_error",
            error_type=type(context.error).__name__,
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
        "tags",
        "tag",
        "links",
        "backlinks",
        "meta",
        "rename",
        "move",
        "remember",
        "memory",
        "forget",
        "ingest",
    ):
        app.add_handler(CommandHandler(name, ui.command))
    app.add_handler(
        CallbackQueryHandler(ui.callback, pattern=r"^(yes|no|mem_yes|mem_no):[a-f0-9]{32}$")
    )
    app.add_handler(
        MessageHandler((filters.TEXT & ~filters.COMMAND) | filters.Document.ALL, ui.message)
    )
    app.add_error_handler(ui.error)
    return app
