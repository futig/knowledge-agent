"""Application boundary: routing/auth bindings; execution and memory live in LangGraph."""

import json
import os
import sqlite3
import threading
import time
import uuid

from filelock import FileLock, Timeout
from langchain_core.messages import AIMessage, HumanMessage

from .agent import Agent
from .config import Settings
from .llm import APIModel, Model
from .models import AgentError
from .proposals import Proposals
from .storage import Store
from .telemetry import Telemetry
from .vault import Vault


class Service:
    def __init__(self, settings: Settings, model: Model | None = None):
        self.settings = settings
        settings.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(settings.state_dir, 0o700)
        self.process_lock = FileLock(settings.state_dir / "agent.lock")
        try:
            self.process_lock.acquire(timeout=0)
        except Timeout as exc:
            raise AgentError("Уже запущен процесс с этим STATE_DIR.") from exc
        self.lock = threading.RLock()
        try:
            self.store = Store(settings.state_dir / "state.sqlite3")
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
        except BaseException:
            self.close()
            raise

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            for name in ("model", "telemetry", "vault", "store", "checkpoints"):
                value = getattr(self, name, None)
                if value is not None and hasattr(value, "close"):
                    value.close()
        finally:
            self.process_lock.release()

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

    def _execute(self, owner: int, rid: str, operation, *, resume=False):
        started = time.perf_counter()
        if hasattr(self.model, "reset_usage"):
            self.model.reset_usage()
        with self.telemetry.observe(
            "agent.resume" if resume else "agent.request",
            kind="agent",
            trace_id=rid,
            metadata={"request_id": rid},
        ) as span:
            callbacks = self.telemetry.callbacks(trace_id=rid, parent_span_id=span.span_id)
            try:
                operation(callbacks)
            except Exception as exc:
                self.telemetry.event(rid, "request_error", error_type=type(exc).__name__)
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
            span.update(output=result["answer"], metadata=metrics)
            return result

    def ask(
        self,
        owner: int,
        text: str,
        material_body: str | None = None,
        material_name: str = "text",
        material_id: str | None = None,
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
            )

    def decide(self, pid: str, owner: int, chat: int, message: int, approve: bool) -> dict:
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
            )

    def retry(self, owner: int) -> dict:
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
            )

    def rollback(self, pid: str, owner: int) -> dict:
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
            )

    def cancel(self, owner: int):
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

    def forget(self, owner: int):
        with self.lock:
            self.cancel(owner)
            thread_id = self.store.new_session(owner)
            self.agent.graph.update_state(
                self.agent.config(thread_id),
                {"owner": owner, "history": [], "summary": "", "completed": True},
                as_node="finalize",
            )
