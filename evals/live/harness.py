"""Live evaluation harness: collect real agent traces on isolated fixture copies.

No network or LLM call is made by importing or configuring this module. Live
collection only happens when ``collect`` is run with ``--allow-paid`` and
configured model credentials.
"""

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from knowledge_agent.config import Settings
from knowledge_agent.models import AgentError
from knowledge_agent.service import Service

EVALS_DIR = Path(__file__).resolve().parents[1]
LIVE_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = EVALS_DIR / "fixtures" / "vault"
TASKS_FILE = LIVE_DIR / "fixtures" / "tasks.json"
MATERIALS_DIR = LIVE_DIR / "fixtures" / "materials"
RESULTS_DIR = LIVE_DIR / "results"

OWNER = 42
CHAT = 42


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def json_load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_dump(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha256_file(path: Path) -> str:
    digest_obj = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest_obj.update(chunk)
    return digest_obj.hexdigest()


def sha256_json(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def tree_hashes(root: Path) -> dict:
    """Hash every regular file relative to root; symlinks are ignored."""
    result = {}
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            result[path.relative_to(root).as_posix()] = sha256_file(path)
    return result


def changed_paths(before: dict, after: dict) -> list[str]:
    return sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))


def corpus_digest(corpus_dir: Path = CORPUS_DIR) -> str:
    return sha256_json(tree_hashes(corpus_dir))


def load_tasks(path: Path = TASKS_FILE) -> list[dict]:
    path = Path(path)
    tasks = json_load(path)
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{path} must be a non-empty list")
    ids = [task.get("id") for task in tasks]
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("Each task needs a non-empty string id")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task IDs")
    allowed_actions = {"none", "approve", "reject"}
    for task in tasks:
        for key in ("id", "family", "query", "action"):
            if not task.get(key):
                raise ValueError(f"Task {task.get('id')} is missing {key}")
        if task["action"] not in allowed_actions:
            raise ValueError(f"Task {task['id']} has unsupported action: {task['action']}")
        checks = task.get("success_checks")
        if (
            not isinstance(checks, list)
            or not checks
            or not all(isinstance(c, str) for c in checks)
        ):
            raise ValueError(f"Task {task['id']} needs a non-empty success_checks list")
        if "relevant_notes" in task and not isinstance(task["relevant_notes"], list):
            raise ValueError(f"Task {task['id']} relevant_notes must be a list")
        material = task.get("material_file")
        if material and not (MATERIALS_DIR / material).is_file():
            raise ValueError(f"Task {task['id']}: material not found: {material}")
    return tasks


def extract_read_fragments(messages: list[dict]) -> list[dict]:
    """Reconstruct exactly which source text the model received."""
    fragments = []
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        try:
            payload = json.loads(message.get("content") or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if "source_id" not in payload or "raw_text" not in payload:
            continue
        fragments.append(
            {
                "source_id": payload.get("source_id"),
                "sha256": payload.get("sha256"),
                "start_line": payload.get("start_line"),
                "end_line": payload.get("end_line"),
                "total_lines": payload.get("total_lines"),
                "raw_text": payload.get("raw_text"),
                "trust": payload.get("trust"),
            }
        )
    return fragments


def proposal_view(item: dict) -> dict:
    citations = item.get("citations")
    if isinstance(citations, str):
        try:
            citations = json.loads(citations)
        except json.JSONDecodeError:
            citations = []
    return {
        "id": item.get("id"),
        "path": item.get("path"),
        "status": item.get("status"),
        "rationale": item.get("rationale"),
        "before_text": item.get("before_text"),
        "after_text": item.get("after_text"),
        "citations": citations or [],
    }


def _decide_pending(service: Service, approve: bool, *, start_message: int = 1000) -> list[dict]:
    decisions = []
    for index in range(3):
        pending = service.pending(OWNER)
        if not pending:
            break
        item = pending[0]
        message = start_message + index
        try:
            service.bind_preview(item["id"], OWNER, CHAT, message)
            result = service.decide(item["id"], OWNER, CHAT, message, approve)
            status = service.store.proposal(item["id"], OWNER)["status"]
            decisions.append(
                {
                    "proposal_id": item["id"],
                    "approve": approve,
                    "outcomes": result.get("outcomes", []),
                    "status": status,
                }
            )
        except AgentError as exc:
            decisions.append({"proposal_id": item["id"], "approve": approve, "error": str(exc)})
            break
    return decisions


def _material(task: dict):
    name = task.get("material_file")
    if not name:
        return None, "text"
    path = MATERIALS_DIR / name
    return path.read_text(encoding="utf-8"), task.get("material_name", path.name)


def _settings_for(base_settings: Settings | None, vault_dir: Path, state_dir: Path) -> Settings:
    if base_settings is None:
        return Settings(
            _env_file=None,
            vault_path=vault_dir,
            state_dir=state_dir,
            allowed_user_id=OWNER,
            telegram_bot_token="123:live-eval-token",
            langfuse_enabled=False,
        )
    return base_settings.model_copy(
        update={
            "vault_path": vault_dir,
            "state_dir": state_dir,
            "allowed_user_id": OWNER,
            "telegram_bot_token": "123:live-eval-token",
            "langfuse_enabled": False,
            "langfuse_capture_content": False,
        }
    )


def run_case(
    task: dict,
    *,
    model=None,
    base_settings: Settings | None = None,
    corpus_dir: Path = CORPUS_DIR,
) -> dict:
    """Run one task against an isolated temporary copy of the fixture corpus."""
    started_at = now_iso()
    started = time.perf_counter()
    error = None
    result = None
    decisions = []
    with tempfile.TemporaryDirectory(prefix=f"ka-live-{task['id']}-") as tmp:
        root = Path(tmp)
        vault_dir = root / "vault"
        shutil.copytree(corpus_dir, vault_dir)
        settings = _settings_for(base_settings, vault_dir, root / "state")
        service = Service(settings, model)
        try:
            service.snapshot(OWNER)
            before = tree_hashes(vault_dir)
            material_body, material_name = _material(task)
            try:
                result = service.ask(OWNER, task["query"], material_body, material_name)
            except Exception as exc:  # noqa: BLE001 - errors are recorded as failed cases
                error = f"{type(exc).__name__}: {exc}"
                cause = exc.__cause__
                if cause is not None:
                    error += f" | cause: {type(cause).__name__}: {cause}"
            after_ask = tree_hashes(vault_dir)

            if result is not None and error is None:
                action = task.get("action", "none")
                if action == "approve":
                    decisions = _decide_pending(service, True)
                elif action == "reject":
                    decisions = _decide_pending(service, False)
            after = tree_hashes(vault_dir)
            snapshot = service.snapshot(OWNER)
            state = snapshot.values if snapshot else {}
            initial = result.get("prepared_proposals", []) if result else []
            proposals = []
            for item in initial:
                try:
                    proposals.append(proposal_view(service.store.proposal(item["id"], OWNER)))
                except AgentError:
                    proposals.append(proposal_view(item))
            final_pending = [proposal_view(item) for item in service.store.pending(OWNER)]
            messages = state.get("messages", [])
            evidence = state.get("evidence", [])
            read_paths = sorted(
                {
                    entry["source_id"][5:]
                    for entry in evidence
                    if isinstance(entry.get("source_id"), str)
                    and entry["source_id"].startswith("note:")
                }
            )
            answer = state.get("answer") or (result or {}).get("answer", "")
            return {
                "id": task["id"],
                "family": task.get("family"),
                "query": task["query"],
                "material": {"name": material_name, "present": material_body is not None},
                "started_at": started_at,
                "finished_at": now_iso(),
                "duration_ms": (time.perf_counter() - started) * 1000,
                "request_id": (result or {}).get("request_id"),
                "answer": answer,
                "completed": state.get("completed", False),
                "waiting": bool(final_pending),
                "error": error,
                "read_paths": read_paths,
                "retrieved_paths": state.get("retrieved_paths", []),
                "read_fragments": extract_read_fragments(messages),
                "proposals": proposals,
                "final_pending": final_pending,
                "decisions": decisions,
                "tree_before": before,
                "tree_after_ask": after_ask,
                "tree_after": after,
                "changed_before_confirmation": changed_paths(before, after_ask),
                "changed_after_action": changed_paths(after_ask, after),
                "metrics": (result or {}).get("metrics", {}),
            }
        finally:
            service.close()
