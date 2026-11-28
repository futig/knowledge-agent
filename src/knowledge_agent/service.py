import json
import os
import sqlite3
import threading
import time
import uuid

from filelock import FileLock, Timeout

from .agent import Agent
from .config import Settings
from .llm import APIModel, Model
from .models import AgentError
from .proposals import Proposals
from .storage import Store
from .telemetry import Telemetry
from .trace import Trace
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
        self.store = Store(settings.state_dir / "state.sqlite3")
        self.checkpoints = sqlite3.connect(
            settings.state_dir / "checkpoints.sqlite3", check_same_thread=False
        )
        self.vault = Vault(settings.vault_path, settings.max_note_bytes)
        self.telemetry = Telemetry.from_settings(settings)
        self.trace = Trace(
            settings.state_dir / "trace.jsonl",
            settings.trace_content,
            self.telemetry,
            enabled=settings.trace_enabled,
        )
        self.model = model or APIModel(settings, self.telemetry)
        self.proposals = Proposals(self.store, self.vault, self.trace, settings.proposal_ttl_hours)
        self.proposals.recover()
        self.agent = Agent(
            self.model,
            self.vault,
            self.store,
            self.proposals,
            self.trace,
            self.checkpoints,
            settings.max_tool_rounds,
        )

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.vault.close()
        self.store.close()
        self.checkpoints.close()
        if hasattr(self.model, "close"):
            self.model.close()
        self.telemetry.close()
        self.process_lock.release()

    def ask(
        self,
        owner: int,
        text: str,
        material_body: str | None = None,
        material_name: str = "text",
        material_id: str | None = None,
    ) -> dict:
        with self.lock:
            rid = uuid.uuid4().hex
            with self.telemetry.observe(
                "agent.request",
                kind="agent",
                trace_id=rid,
                input=text,
                metadata={"request_id": rid},
            ) as span:
                result = self._ask(owner, text, material_body, material_name, material_id, rid)
                span.update(output=result["answer"], metadata=result["metrics"])
                return result

    def _ask(
        self,
        owner: int,
        text: str,
        material_body: str | None = None,
        material_name: str = "text",
        material_id: str | None = None,
        request_id: str | None = None,
    ) -> dict:
        with self.lock:
            started = time.perf_counter()
            if hasattr(self.model, "reset_usage"):
                self.model.reset_usage()
            if not text.strip() or len(text.encode()) > self.settings.max_input_bytes:
                raise AgentError("Пустой запрос или превышен лимит текста.")
            if material_body is not None:
                if (
                    not material_body.strip()
                    or len(material_body.encode()) > self.settings.max_input_bytes
                ):
                    raise AgentError("Пустой материал или превышен лимит 48 КиБ (по умолчанию).")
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
            rid = request_id or uuid.uuid4().hex
            summary, turns = self.store.memory(owner)
            # Summaries are local conversational hints, never evidence or approval.
            if len(turns) > 6 or sum(len(str(t)) for t in turns) > 16000:
                try:
                    summary = self.model.summarize(summary, turns[:-2])
                except Exception:
                    self.trace.event(rid, "summary_error")
                    summary = "Предыдущая история сокращена. Для неясного запроса нужно уточнение."
                turns = turns[-2:]
                self.store.save_memory(owner, summary, turns)
            self.store.begin_request(rid, owner, text, material_id)
            self.trace.event(rid, "request_start", input=text, material_id=material_id)
            try:
                state = self.agent.run(owner, rid, text, summary, turns, metadata)
            except Exception as exc:
                self.store.finish_request(rid, "failed", type(exc).__name__)
                self.trace.event(rid, "request_error", error_type=type(exc).__name__)
                raise AgentError(
                    f"Запрос {rid[:8]} не завершён. Проверьте настройки API; "
                    "сохранённые предложения доступны в /pending."
                ) from exc
            turns += [
                {"user": text[:4000], "assistant": state["answer"][:4000], "material": metadata}
            ]
            self.store.save_memory(owner, summary, turns)
            self.store.finish_request(rid, "done", state["answer"])
            tools = [m for m in state["messages"] if m.get("role") == "tool"]
            metrics = {
                "latency_ms": (time.perf_counter() - started) * 1000,
                "tool_calls": len(tools),
                "tool_errors": sum("error" in json.loads(m["content"]) for m in tools),
                "token_usage": getattr(self.model, "usage", None),
            }
            self.trace.event(rid, "request_end", output=state["answer"], metrics=metrics)
            return {
                "request_id": rid,
                "answer": state["answer"],
                "proposals": [self.store.proposal(pid, owner) for pid in state["proposals"]],
                "metrics": metrics,
                "retrieved_paths": state["retrieved_paths"],
                "read_paths": sorted(
                    {
                        e["source_id"][5:]
                        for e in state["evidence"]
                        if e["source_id"].startswith("note:")
                    }
                ),
            }

    def replan(self, pid: str, owner: int) -> dict:
        with self.lock:
            item = self.store.proposal(pid, owner)
            if item["kind"] == "rollback":
                raise AgentError(
                    "Файл изменился после подготовки отката. "
                    "Автоматическое повторное планирование отката запрещено."
                )
            row = self.store.db.execute(
                "SELECT * FROM requests WHERE id=? AND owner=?", (item["request_id"], owner)
            ).fetchone()
            if row is None:
                raise AgentError("Отправьте исходный запрос заново.")
            return self.ask(
                owner,
                row["input"] + "\nФайл или источник изменился до подтверждения. "
                "Прочитай актуальные версии и подготовь новое предложение. "
                "Предыдущее подтверждение недействительно.",
                material_id=row["material_id"],
            )

    def forget(self, owner: int):
        with self.lock:
            self.store.save_memory(owner, "", [])
            with self.store.db:
                self.store.db.execute(
                    "UPDATE proposals SET status='rejected' WHERE owner=? "
                    "AND status IN ('draft','pending')",
                    (owner,),
                )
