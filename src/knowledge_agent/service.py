"""Application boundary: routing/auth bindings; execution and memory live in LangGraph."""

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field

from filelock import FileLock, Timeout
from langchain_core.messages import AIMessage, HumanMessage

from .agent import Agent
from .config import Settings
from .llm import APIModel, Model
from .logs import log_event
from .models import AgentError
from .proposals import Proposals
from .runtime import TaskAborted, TaskControl, check_usage, report_progress, use_control
from .storage import MAX_PREFERENCE_CHARS, MAX_PREFERENCES, Store
from .telemetry import Telemetry
from .vault import Vault, digest

LOG = logging.getLogger(__name__)


@dataclass
class BackgroundJob:
    owner: int
    kind: str
    control: TaskControl
    started: float
    request_id: str | None = None
    progress: str = ""
    done: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: BaseException | None = None


def _clean_revision(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            value = "\n".join(lines[1:-1]).strip()
    return value.rstrip() + "\n"


def _parse_revision(raw, current_path: str) -> tuple[str, str]:
    if isinstance(raw, str):
        return current_path, raw
    if isinstance(raw, dict):
        draft = raw.get("draft")
        path = raw.get("path")
        if not isinstance(draft, str):
            raise AgentError("Не удалось разобрать ответ ревизии.")
        if path is None:
            path = current_path
        if not isinstance(path, str) or not path.strip():
            path = current_path
        return path.strip(), draft
    raise AgentError("Не удалось разобрать ответ ревизии.")


class Service:
    def __init__(self, settings: Settings, model: Model | None = None):
        self.settings = settings
        self._closed = False
        self._cleanup_stop = threading.Event()
        self._cleanup_thread: threading.Thread | None = None
        settings.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(settings.state_dir, 0o700)
        self.process_lock = FileLock(settings.state_dir / "agent.lock")
        try:
            self.process_lock.acquire(timeout=0)
        except Timeout as exc:
            raise AgentError("Уже запущен процесс с этим STATE_DIR.") from exc
        self.lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._active: dict[int, BackgroundJob] = {}
        try:
            self.store = Store(settings.state_dir / "state.sqlite3")
            cleaned = self.store.cleanup(settings.retention_days)
            if any(cleaned.values()):
                log_event(LOG, "retention_cleanup", **cleaned)
            self.checkpoints = sqlite3.connect(
                settings.state_dir / "checkpoints.sqlite3", check_same_thread=False
            )
            self.vault = Vault(settings.vault_path, settings.max_note_bytes)
            self.telemetry = Telemetry.from_settings(settings)
            self.model = model or APIModel(settings, self.telemetry)
            self.proposals = Proposals(
                self.store, self.vault, self.telemetry, settings.proposal_ttl_hours
            )
            self.proposals.recover()
            self.agent = Agent(
                self.model,
                self.vault,
                self.store,
                self.proposals,
                self.telemetry,
                self.checkpoints,
                settings.max_tool_rounds,
            )
            self._start_cleanup_thread()
        except BaseException:
            self.close()
            raise

    def _start_cleanup_thread(self):
        interval = self.settings.retention_cleanup_interval_seconds
        if interval <= 0:
            return
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            args=(interval,),
            name="knowledge-agent-retention",
            daemon=True,
        )
        self._cleanup_thread.start()

    def _cleanup_loop(self, interval: float):
        while not self._cleanup_stop.wait(interval):
            if self._closed:
                return
            try:
                self.cleanup_retention()
            except Exception as exc:
                if not self._closed:
                    log_event(LOG, "retention_cleanup_error", error_type=type(exc).__name__)

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._cleanup_stop.set()
        try:
            with self._state_lock:
                jobs = list(self._active.values())
            for job in jobs:
                job.control.cancel("cancelled")
            deadline = time.monotonic() + 2.0
            for job in jobs:
                remaining = max(0.0, deadline - time.monotonic())
                if job.done.wait(timeout=remaining):
                    continue
                log_event(LOG, "shutdown_job_timeout", kind=job.kind)
            cleanup_thread = self._cleanup_thread
            if cleanup_thread is not None and cleanup_thread is not threading.current_thread():
                cleanup_thread.join(timeout=2.0)
            for name in ("model", "telemetry", "vault", "store", "checkpoints"):
                value = getattr(self, name, None)
                if value is not None and hasattr(value, "close"):
                    value.close()
        finally:
            self.process_lock.release()

    def _new_control(self, on_progress=None) -> TaskControl:
        return TaskControl(
            timeout_seconds=self.settings.request_timeout_seconds,
            max_tokens=self.settings.max_request_tokens,
            on_progress=on_progress,
        )

    @contextmanager
    def _execution_scope(self, owner: int, rid: str, control: TaskControl | None):
        if control is None:
            control = self._new_control()
        else:
            with self._state_lock:
                job = self._active.get(owner)
                if job is not None and job.control is control:
                    job.request_id = rid
        with use_control(control):
            yield control

    def start_job(self, owner: int, kind: str, target, *, on_progress=None) -> BackgroundJob:
        """Run a blocking Service operation in a daemon thread.

        ``target(control)`` must pass ``control`` to a Service method so it can
        observe cancellation, deadline and token budget. Only one job per owner
        may run at a time.
        """
        with self._state_lock:
            if owner in self._active:
                raise AgentError("Задача уже выполняется. Дождитесь завершения или /cancel.")
            holder: dict = {}

            def progress(update):
                job = holder.get("job")
                if job is not None:
                    job.progress = str(update.get("message") or "")
                if on_progress is not None:
                    with suppress(Exception):
                        on_progress(update)

            control = self._new_control(on_progress=progress)
            job = BackgroundJob(owner=owner, kind=kind, control=control, started=time.monotonic())
            holder["job"] = job
            self._active[owner] = job
        log_event(LOG, "job_started", kind=kind, owner=owner)

        def run():
            try:
                job.result = target(control)
            except BaseException as exc:
                job.error = exc
                log_event(
                    LOG,
                    "job_finished",
                    kind=kind,
                    outcome="error",
                    error_type=type(exc).__name__,
                )
            else:
                log_event(
                    LOG,
                    "job_finished",
                    kind=kind,
                    outcome="aborted"
                    if (job.result or {}).get("aborted")
                    else "waiting"
                    if (job.result or {}).get("waiting")
                    else "completed",
                )
            finally:
                job.done.set()
                with self._state_lock:
                    if self._active.get(owner) is job:
                        del self._active[owner]

        thread = threading.Thread(target=run, name=f"knowledge-agent-{kind}", daemon=True)
        thread.start()
        return job

    def task_status(self, owner: int) -> dict | None:
        with self._state_lock:
            job = self._active.get(owner)
            if job is None:
                return None
            return {
                "kind": job.kind,
                "request_id": job.request_id,
                "message": job.progress or "выполняется",
                "elapsed_seconds": max(0.0, time.monotonic() - job.started),
                "cancel_requested": job.control.cancel_requested,
            }

    def cleanup_retention(self) -> dict:
        with self.lock:
            cleaned = self.store.cleanup(self.settings.retention_days)
        if any(cleaned.values()):
            log_event(LOG, "retention_cleanup", **cleaned)
        return cleaned

    def _aborted_answer(self, reason: str) -> str:
        if reason == "cancelled":
            return "Задача отменена пользователем. Уже применённые правки сохранены."
        if reason == "timeout":
            return (
                f"Задача остановлена: превышен лимит времени "
                f"({self.settings.request_timeout_seconds} с). Отправьте запрос заново."
            )
        if reason == "token_budget":
            return (
                f"Задача остановлена: превышен лимит токенов "
                f"({self.settings.max_request_tokens}). Отправьте запрос заново."
            )
        return "Задача остановлена."

    def _aborted_revision_error(self, reason: str) -> str:
        if reason == "cancelled":
            return "Обновление черновика отменено."
        if reason == "timeout":
            return "Обновление черновика остановлено: превышен лимит времени."
        if reason == "token_budget":
            return "Обновление черновика остановлено: превышен лимит токенов."
        return "Обновление черновика остановлено."

    def _finalize_aborted(self, owner: int, rid: str, reason: str) -> None:
        answer = self._aborted_answer(reason)
        config = self.agent.config(self._thread(owner))
        snapshot = self.agent.graph.get_state(config)
        state = snapshot.values or {}
        staged = list(state.get("proposals", []))
        for pid in staged:
            try:
                item = self.store.proposal(pid, owner)
            except AgentError:
                continue
            if item["status"] in {"draft", "pending"}:
                self.telemetry.event(
                    rid, "confirmation", proposal_id=pid, approve=False, cancelled=True
                )
                self.store.status(pid, "rejected")
        for item in self.store.pending(owner):
            self.store.status(item["id"], "rejected")
        history = list(state.get("history", []))
        new_messages = []
        if state.get("input") and not any(getattr(m, "id", None) == rid + ":user" for m in history):
            new_messages.append(
                HumanMessage(
                    content=state["input"][:4000],
                    id=rid + ":user",
                    additional_kwargs={"material": state.get("material")},
                )
            )
        new_messages.append(AIMessage(content=answer, id=rid + ":assistant"))
        self.agent.graph.update_state(
            config,
            {
                "completed": True,
                "proposals": [],
                "answer": answer,
                "needs_replan": False,
                "review_again": False,
                "history": new_messages,
            },
            as_node="finalize",
        )

    def _thread(self, owner: int) -> str:
        thread_id = self.store.session(owner)
        if not self.agent.graph.get_state(self.agent.config(thread_id)).values:
            summary, turns = self.store.legacy_memory(owner)
            history = []
            for i, turn in enumerate(turns):
                history += [
                    HumanMessage(
                        content=turn.get("user", ""),
                        id=f"legacy:{i}:user",
                        additional_kwargs={"material": turn.get("material")},
                    ),
                    AIMessage(content=turn.get("assistant", ""), id=f"legacy:{i}:assistant"),
                ]
            self.agent.graph.update_state(
                self.agent.config(thread_id),
                {"owner": owner, "history": history, "summary": summary, "completed": True},
                as_node="finalize",
            )
        return thread_id

    def snapshot(self, owner: int):
        with self.lock:
            return self.agent.graph.get_state(self.agent.config(self._thread(owner)))

    def ensure_idle(self, owner: int):
        snapshot = self.snapshot(owner)
        if snapshot.next:
            if any(task.interrupts for task in snapshot.tasks):
                raise AgentError(
                    "Задача ожидает подтверждения. Выберите кнопку, /pending или /cancel."
                )
            raise AgentError("Задача не завершена. Используйте /retry или /cancel.")

    def pending(self, owner: int) -> list[dict]:
        with self.lock:
            snapshot = self.snapshot(owner)
            if not any(task.interrupts for task in snapshot.tasks):
                return []
            state = snapshot.values
            return [self.store.proposal(state["proposals"][state["review_index"]], owner)]

    def bind_preview(self, pid: str, owner: int, chat: int, message: int):
        with self.lock:
            current = self.pending(owner)
            if not current or current[0]["id"] != pid:
                raise AgentError("Предложение не является текущим шагом подтверждения.")
            self.store.bind_preview(pid, owner, chat, message)

    def _execute(
        self,
        owner: int,
        rid: str,
        operation,
        *,
        resume=False,
        control: TaskControl | None = None,
    ):
        started = time.perf_counter()
        log_event(LOG, "request_started", request_id=rid, resume=resume)
        if hasattr(self.model, "reset_usage"):
            self.model.reset_usage()
        aborted_reason = None
        with self.telemetry.observe(
            "agent.resume" if resume else "agent.request",
            kind="agent",
            trace_id=rid,
            metadata={"request_id": rid},
        ) as span:
            callbacks = self.telemetry.callbacks(trace_id=rid, parent_span_id=span.span_id)
            try:
                with self._execution_scope(owner, rid, control) as active_control:
                    active_control.check()
                    operation(callbacks)
                    if not resume:
                        # A cancel that arrived while the graph paused on review
                        # must not leave an active pending diff behind.
                        active_control.check()
            except TaskAborted as exc:
                aborted_reason = exc.reason
                self.telemetry.event(rid, "request_aborted", error_type=aborted_reason)
                log_event(LOG, "request_aborted", request_id=rid, reason=aborted_reason)
                self._finalize_aborted(owner, rid, aborted_reason)
            except Exception as exc:
                self.telemetry.event(rid, "request_error", error_type=type(exc).__name__)
                log_event(LOG, "request_error", request_id=rid, error_type=type(exc).__name__)
                raise AgentError(
                    f"Запрос {rid[:8]} остановлен. Используйте /retry или /cancel; "
                    "для показанного предложения — /pending."
                ) from exc
            snapshot = self.snapshot(owner)
            state = snapshot.values
            tools = [m for m in state.get("messages", []) if m.get("role") == "tool"]
            metrics = {
                "latency_ms": (time.perf_counter() - started) * 1000,
                "tool_calls": len(tools),
                "tool_errors": sum("error" in json.loads(m["content"]) for m in tools),
                "token_usage": getattr(self.model, "usage", None),
            }
            result = {
                "request_id": rid,
                "thread_id": snapshot.config["configurable"]["thread_id"],
                "answer": state.get("answer", ""),
                "proposals": self.pending(owner),
                "prepared_proposals": [
                    self.store.proposal(pid, owner) for pid in state.get("proposals", [])
                ],
                "memory_proposals": self.store.pending_memory_proposals(owner, rid),
                "outcomes": state.get("outcomes", []),
                "waiting": bool(self.pending(owner)),
                "completed": state.get("completed", False),
                "metrics": metrics,
                "retrieved_paths": state.get("retrieved_paths", []),
                "read_paths": sorted(
                    {
                        e["source_id"][5:]
                        for e in state.get("evidence", [])
                        if e["source_id"].startswith("note:")
                    }
                ),
            }
            if aborted_reason is not None:
                result["aborted"] = aborted_reason
            usage = metrics.get("token_usage") or {}
            log_event(
                LOG,
                "request_finished",
                request_id=rid,
                resume=resume,
                latency_ms=round(metrics["latency_ms"], 1),
                tool_calls=metrics["tool_calls"],
                tool_errors=metrics["tool_errors"],
                token_input=usage.get("input_tokens"),
                token_output=usage.get("output_tokens"),
                waiting=result["waiting"],
                completed=result["completed"],
                aborted=aborted_reason,
                proposals=len(result["proposals"]),
                memory_proposals=len(result["memory_proposals"]),
            )
            span.update(output=result["answer"], metadata=metrics)
            return result

    def ask(
        self,
        owner: int,
        text: str,
        material_body: str | None = None,
        material_name: str = "text",
        material_id: str | None = None,
        *,
        control: TaskControl | None = None,
    ) -> dict:
        with self.lock:
            self.ensure_idle(owner)
            if not text.strip() or len(text.encode()) > self.settings.max_input_bytes:
                raise AgentError("Пустой запрос или превышен лимит текста.")
            if material_body is not None:
                if (
                    not material_body.strip()
                    or len(material_body.encode()) > self.settings.max_input_bytes
                ):
                    raise AgentError("Пустой материал или превышен лимит размера.")
                material_id = uuid.uuid4().hex
                self.store.add_material(material_id, owner, material_name, material_body)
            material = self.store.material(material_id, owner) if material_id else None
            metadata = (
                {
                    "source_id": "material:" + material_id,
                    "name": material["name"],
                    "lines": len(material["body"].splitlines()),
                }
                if material
                else None
            )
            rid, thread_id = uuid.uuid4().hex, self._thread(owner)
            return self._execute(
                owner,
                rid,
                lambda callbacks: self.agent.run(
                    owner, rid, text, thread_id, metadata, callbacks=callbacks
                ),
                control=control,
            )

    def revise(
        self,
        pid: str,
        owner: int,
        instruction: str,
        *,
        control: TaskControl | None = None,
    ) -> dict:
        """Rewrite the pending diff itself, without touching the vault.

        The proposal ID stays stable: the graph is paused in ``review`` and will
        apply whatever text is stored when the user finally confirms the new diff.
        """
        with self.lock:
            items = self.pending(owner)
            if not items or items[0]["id"] != pid:
                raise AgentError("Предложение уже обработано или не является текущим.")
            item = items[0]
            if item["kind"] == "rollback":
                raise AgentError("Это предложение отката; подтвердите или отклоните его.")
            if not item.get("after_text"):
                raise AgentError("У предложения нет текста для ревизии.")
            if not instruction.strip() or len(instruction.encode()) > self.settings.max_input_bytes:
                raise AgentError("Пустая инструкция или превышен лимит текста.")
            raw = self.vault.read(item["path"])
            if item["before_text"] is None:
                if raw is not None:
                    raise AgentError("Заметка уже существует; отправьте запрос заново.")
            elif raw is None or digest(raw) != item["base_hash"]:
                raise AgentError("Файл изменился после подготовки diff; отправьте запрос заново.")
            old_chat, old_message = item["chat_id"], item["message_id"]
            # Old buttons must not confirm a draft that is being replaced.
            self.store.unbind_preview(pid)
            if hasattr(self.model, "reset_usage"):
                self.model.reset_usage()
            try:
                with self._execution_scope(owner, item["request_id"], control) as active_control:
                    active_control.check()
                    report_progress("Обновляю черновик…", stage="revise")
                    with self.telemetry.observe(
                        "agent.revision",
                        kind="agent",
                        trace_id=item["request_id"],
                        metadata={"request_id": item["request_id"], "proposal_id": pid},
                    ) as span:
                        try:
                            raw = self.model.revise(
                                item["after_text"],
                                instruction,
                                item["path"],
                                allow_path_change=item["before_text"] is None,
                            )
                        except Exception as exc:
                            self.telemetry.event(
                                item["request_id"],
                                "request_error",
                                error_type=type(exc).__name__,
                            )
                            raise AgentError(
                                "Не удалось обновить черновик. Попробуйте ещё раз."
                            ) from exc
                        active_control.check()
                        check_usage(getattr(self.model, "usage", None))
                        revised_path, draft = _parse_revision(raw, item["path"])
                        revised = _clean_revision(draft)
                        if (
                            "Источники дополнения:" in item["after_text"]
                            and "Источники дополнения:" not in revised
                        ):
                            raise AgentError(
                                "Ревизия потеряла блок источников; попробуйте ещё раз."
                            )
                        updated = self.proposals.revise(pid, owner, revised, path=revised_path)
                        span.update(output=updated["after_text"], metadata={"proposal_id": pid})
            except TaskAborted as exc:
                self.telemetry.event(item["request_id"], "request_aborted", error_type=exc.reason)
                with suppress(Exception):
                    if old_chat is not None and old_message is not None:
                        self.store.bind_preview(pid, owner, old_chat, old_message)
                raise AgentError(self._aborted_revision_error(exc.reason)) from exc
            except BaseException:
                with suppress(Exception):
                    if old_chat is not None and old_message is not None:
                        self.store.bind_preview(pid, owner, old_chat, old_message)
                raise
            return {
                "request_id": item["request_id"],
                "answer": "Черновик обновлён. Проверьте новую версию diff; файл не изменён.",
                "proposal": updated,
                "old_chat_id": old_chat,
                "old_message_id": old_message,
            }

    def decide(
        self,
        pid: str,
        owner: int,
        chat: int,
        message: int,
        approve: bool,
        *,
        control: TaskControl | None = None,
    ) -> dict:
        with self.lock:
            items = self.pending(owner)
            if not items or items[0]["id"] != pid:
                raise AgentError("Предложение уже обработано или не является текущим.")
            item = items[0]
            if type(approve) is not bool or item["status"] != "pending":
                raise AgentError("Сначала откройте текущий diff через /pending.")
            if item["chat_id"] != chat or item["message_id"] != message:
                raise AgentError("Подтверждение не соответствует показанному предложению.")
            rid = self.snapshot(owner).values["request_id"]
            decision = {
                "proposal_id": pid,
                "approved": approve,
                "chat_id": chat,
                "message_id": message,
            }
            return self._execute(
                owner,
                rid,
                lambda callbacks: self.agent.resume(self._thread(owner), decision, callbacks),
                resume=True,
                control=control,
            )

    def retry(self, owner: int, *, control: TaskControl | None = None) -> dict:
        with self.lock:
            snapshot = self.snapshot(owner)
            if not snapshot.next:
                raise AgentError("Незавершённой задачи нет.")
            if self.pending(owner):
                raise AgentError("Задача ожидает решения. Используйте /pending или /cancel.")
            self.proposals.recover()
            rid = snapshot.values["request_id"]
            return self._execute(
                owner,
                rid,
                lambda callbacks: self.agent.resume(self._thread(owner), callbacks=callbacks),
                resume=True,
                control=control,
            )

    def rollback(self, pid: str, owner: int, *, control: TaskControl | None = None) -> dict:
        with self.lock:
            self.ensure_idle(owner)
            rid = uuid.uuid4().hex
            item = self.proposals.rollback(pid, owner, request_id=rid)
            return self._execute(
                owner,
                rid,
                lambda callbacks: self.agent.run(
                    owner,
                    rid,
                    f"Откат правки {pid}",
                    self._thread(owner),
                    proposal_id=item["id"],
                    callbacks=callbacks,
                ),
                control=control,
            )

    def rename(self, old_path: str, new_path: str, owner: int) -> dict:
        with self.lock:
            self.ensure_idle(owner)
            rid = uuid.uuid4().hex
            item = self.proposals.rename(old_path, new_path, owner, rid)
            return self._execute(
                owner,
                rid,
                lambda callbacks: self.agent.run(
                    owner,
                    rid,
                    f"Переименование {old_path} → {new_path}",
                    self._thread(owner),
                    proposal_id=item["id"],
                    callbacks=callbacks,
                    kind="rename",
                ),
            )

    def cancel(self, owner: int) -> bool:
        with self._state_lock:
            job = self._active.get(owner)
        if job is not None:
            job.control.cancel("cancelled")
            return True
        with self.lock:
            # A failed apply can leave a durable "applying" row. Reconcile it
            # against the file before clearing the graph state.
            self.proposals.recover()
            snapshot = self.snapshot(owner)
            if self.pending(owner):
                pid = self.pending(owner)[0]["id"]
                rid = snapshot.values["request_id"]
                self._execute(
                    owner,
                    rid,
                    lambda callbacks: self.agent.resume(
                        self._thread(owner),
                        {"proposal_id": pid, "approved": False, "cancel": True},
                        callbacks,
                    ),
                    resume=True,
                )
            elif snapshot.next:
                for item in self.store.pending(owner):
                    self.store.status(item["id"], "rejected")
                self.agent.graph.update_state(
                    self.agent.config(self._thread(owner)),
                    {
                        "completed": True,
                        "proposals": [],
                        "answer": "Задача отменена.",
                        "history": [
                            AIMessage(
                                content="Задача отменена пользователем.",
                                id=snapshot.values["request_id"] + ":assistant",
                            )
                        ],
                    },
                    as_node="finalize",
                )
        return False

    def remember(self, owner: int, text: str) -> dict:
        with self.lock:
            value = text.strip()
            if not value:
                raise AgentError("Текст предпочтения пуст.")
            if len(value) > MAX_PREFERENCE_CHARS:
                raise AgentError(f"Предпочтение длиннее {MAX_PREFERENCE_CHARS} символов.")
            preferences = self.store.preferences(owner)
            if any(item["text"].casefold() == value.casefold() for item in preferences):
                raise AgentError("Такое предпочтение уже сохранено.")
            if len(preferences) >= MAX_PREFERENCES:
                raise AgentError(
                    f"Достигнут лимит {MAX_PREFERENCES} предпочтений; удалите лишние через /forget."
                )
            return self.store.add_preference(owner, value)

    def preferences(self, owner: int) -> list[dict]:
        with self.lock:
            return self.store.preferences(owner)

    def forget_preference(self, owner: int, pref_id) -> dict:
        with self.lock:
            try:
                value = int(pref_id)
            except (TypeError, ValueError) as exc:
                raise AgentError("ID предпочтения должен быть числом.") from exc
            return self.store.delete_preference(owner, value)

    def memory(self, owner: int) -> dict:
        with self.lock:
            return {
                "preferences": self.store.preferences(owner),
                "pending": self.store.pending_memory_proposals(owner),
            }

    def bind_memory_preview(
        self, proposal_id: str, owner: int, chat_id: int, message_id: int
    ) -> None:
        with self.lock:
            self.store.bind_memory_preview(proposal_id, owner, chat_id, message_id)

    def decide_memory(
        self, proposal_id: str, owner: int, chat_id: int, message_id: int, approve: bool
    ) -> dict:
        with self.lock:
            item = self.store.memory_proposal(proposal_id, owner)
            if item["status"] != "pending":
                raise AgentError("Предложение памяти уже обработано.")
            if item["chat_id"] != chat_id or item["message_id"] != message_id:
                raise AgentError("Подтверждение не соответствует показанному предложению памяти.")
            if not approve:
                self.store.update_memory_status(proposal_id, owner, "rejected")
                return self.store.memory_proposal(proposal_id, owner)
            try:
                if item.get("action") == "forget":
                    if item.get("preference_id") is None:
                        raise AgentError("Предпочтение не найдено.")
                    self.forget_preference(owner, item["preference_id"])
                else:
                    self.remember(owner, item["text"])
            except AgentError:
                self.store.update_memory_status(proposal_id, owner, "failed")
                raise
            self.store.update_memory_status(proposal_id, owner, "applied")
            return self.store.memory_proposal(proposal_id, owner)

    def _agent_threads(self, owner: int) -> set[str]:
        prefix = f"telegram:{owner}:"
        return {
            item.config["configurable"]["thread_id"]
            for item in self.agent.saver.list(None)
            if item.config["configurable"]["thread_id"].startswith(prefix)
        }

    def forget(self, owner: int):
        with self.lock:
            old_threads = self._agent_threads(owner)
            self.cancel(owner)
            for pending in self.store.pending_memory_proposals(owner):
                self.store.update_memory_status(pending["id"], owner, "rejected")
            thread_id = self.store.new_session(owner)
            self.agent.graph.update_state(
                self.agent.config(thread_id),
                {"owner": owner, "history": [], "summary": "", "completed": True},
                as_node="finalize",
            )
            for old_thread in old_threads:
                try:
                    self.agent.saver.delete_thread(old_thread)
                except Exception as exc:
                    LOG.warning("Checkpoint cleanup failed: %s", type(exc).__name__)
