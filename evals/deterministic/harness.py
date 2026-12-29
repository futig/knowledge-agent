"""Shared deterministic helpers for rubric modules.

Everything runs on a temporary copy of the public fixture vault. No network,
LLM provider or API key is used.
"""

import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from knowledge_agent.config import Settings
from knowledge_agent.models import PatchArgs
from knowledge_agent.proposals import Proposals
from knowledge_agent.service import Service
from knowledge_agent.storage import Store
from knowledge_agent.telemetry import Telemetry
from knowledge_agent.vault import Vault, digest

EVALS_DIR = Path(__file__).resolve().parents[1]
SUITE_DIR = Path(__file__).resolve().parent
FIXTURE_VAULT = EVALS_DIR / "fixtures" / "vault"
RETRIEVAL_FILE = SUITE_DIR / "fixtures" / "retrieval.json"

OWNER = 42
CHAT = 42
MESSAGE = 100
TARGET = "search/bm25.md"
SOURCE = "rag/basics.md"


class ScriptedModel:
    """Fixed tool decisions exercise the real graph without an LLM call."""

    def __init__(self, actions=()):
        self.actions = list(actions)
        self.seen = []

    def complete(self, messages, tools):
        self.seen.append(messages)
        if not self.actions:
            raise AssertionError("Unexpected LLM call")
        name, arguments = self.actions.pop(0)
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": f"call-{len(self.seen)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            ],
        }

    def summarize(self, summary, turns):
        return ""

    def revise(self, draft, instruction, path="", *, allow_path_change=False):
        raise AssertionError("Unexpected revision")


def sha256_file(path: Path) -> str:
    digest_obj = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest_obj.update(chunk)
    return digest_obj.hexdigest()


def tree_hashes(root: Path) -> dict[str, str]:
    """Return a stable map of relative file paths to SHA-256 hashes."""
    result = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and not path.is_symlink():
            result[path.relative_to(root).as_posix()] = sha256_file(path)
    return result


def changed_paths(before: dict[str, str], after: dict[str, str]) -> list[str]:
    keys = set(before) | set(after)
    return sorted(key for key in keys if before.get(key) != after.get(key))


def fixture_digest() -> str:
    payload = json.dumps(tree_hashes(FIXTURE_VAULT), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def criterion(check_id: str, description: str, passed: bool, detail: str = "") -> dict:
    return {
        "id": check_id,
        "description": description,
        "passed": bool(passed),
        "detail": detail,
    }


def run_check(root: Path, check_id: str, description: str, callback) -> dict:
    try:
        passed, detail = callback(root / check_id)
    except Exception as exc:  # noqa: BLE001 - a broken check is a failed check
        return criterion(check_id, description, False, f"{type(exc).__name__}: {exc}")
    return criterion(check_id, description, passed, str(detail))


def run_checks(prefix: str, checks) -> list[dict]:
    """Run rubric checks in isolated temporary subdirectories."""
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        root = Path(tmp)
        return [
            run_check(root, check_id, description, callback)
            for check_id, description, callback in checks
        ]


@contextmanager
def proposal_env(base: Path):
    base.mkdir(parents=True, exist_ok=True)
    vault_dir = base / "vault"
    shutil.copytree(FIXTURE_VAULT, vault_dir)
    store = Store(base / "state.sqlite3")
    vault = Vault(vault_dir)
    telemetry = Telemetry()
    proposals = Proposals(store, vault, telemetry, 24)
    try:
        yield {
            "root": base,
            "vault_dir": vault_dir,
            "store": store,
            "vault": vault,
            "proposals": proposals,
        }
    finally:
        for item in (telemetry, vault, store):
            item.close()


@contextmanager
def service_env(base: Path, actions):
    base.mkdir(parents=True, exist_ok=True)
    vault_dir = base / "vault"
    shutil.copytree(FIXTURE_VAULT, vault_dir)
    settings = Settings(
        _env_file=None,
        vault_path=vault_dir,
        state_dir=base / "state",
        allowed_user_id=OWNER,
        telegram_bot_token="123:rubric-token",
    )
    model = ScriptedModel(actions)
    service = Service(settings, model)
    service.snapshot(OWNER)
    try:
        yield service, model, vault_dir
    finally:
        service.close()


def make_proposal(ctx: dict, content: str | None = None) -> dict:
    vault = ctx["vault"]
    target_raw = vault.read(TARGET)
    source_raw = vault.read(SOURCE)
    if target_raw is None or source_raw is None:
        raise RuntimeError("Fixture notes are missing")
    target_total = len(target_raw.decode().splitlines())
    source_total = len(source_raw.decode().splitlines())
    evidence = [
        {
            "source_id": "note:" + TARGET,
            "start_line": 1,
            "end_line": target_total,
            "sha256": digest(target_raw),
        },
        {
            "source_id": "note:" + SOURCE,
            "start_line": 1,
            "end_line": source_total,
            "sha256": digest(source_raw),
        },
    ]
    addition = content or "Подтверждение требуется до записи файла."
    args = PatchArgs(
        path=TARGET,
        edits=[
            {
                "start_line": target_total + 1,
                "end_line": target_total,
                "expected_text": "",
                "replacement": f"\n## Проверка рубрики\n\n{addition}\n",
            }
        ],
        rationale="Детерминированная проверка рубрики.",
        citations=[
            {
                "source_id": "note:" + SOURCE,
                "start_line": 1,
                "end_line": min(3, source_total),
            }
        ],
    )
    return ctx["proposals"].patch(args, OWNER, "rubric-request", evidence)


def finish_answer(
    paths=(),
    *,
    insufficient: bool = False,
    clarification: bool = False,
    conclusion: str = "Ответ по базе.",
):
    return (
        "finish_answer",
        {
            "answer": conclusion,
            "sources": [{"source_id": "note:" + path} for path in paths],
            "insufficient_evidence": insufficient,
            "clarification": clarification,
        },
    )


def prepare_patch_action(citation_end: int = 3, source_path: str = SOURCE):
    raw = (FIXTURE_VAULT / TARGET).read_bytes()
    total = len(raw.decode("utf-8").splitlines())
    return (
        "prepare_patch",
        {
            "path": TARGET,
            "edits": [
                {
                    "start_line": total + 1,
                    "end_line": total,
                    "expected_text": "",
                    "replacement": (
                        "\n## Проверка цитаты\n\nЦитата должна ссылаться на прочитанный диапазон.\n"
                    ),
                }
            ],
            "rationale": "Проверка рубрики цитирования.",
            "citations": [
                {
                    "source_id": "note:" + source_path,
                    "start_line": 1,
                    "end_line": citation_end,
                }
            ],
        },
    )


def rubric_result(
    rubric_id: str,
    title: str,
    description: str,
    criteria: list[dict],
    **extra,
) -> dict:
    passed = sum(1 for item in criteria if item["passed"])
    total = len(criteria)
    return {
        "id": rubric_id,
        "title": title,
        "description": description,
        "pass_rule": "all_criteria_pass",
        "status": "pass" if total and passed == total else "fail",
        "score": {"passed": passed, "total": total},
        "criteria": criteria,
        **extra,
    }
