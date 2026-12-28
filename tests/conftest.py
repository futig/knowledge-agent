import asyncio
import json

import pytest

from knowledge_agent.config import Settings
from knowledge_agent.models import ProposalArgs
from knowledge_agent.service import Service
from knowledge_agent.vault import digest


@pytest.fixture(autouse=True)
def offline_clients(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    # Client construction must be deterministic on machines with a system proxy.
    for name in (
        "ALL_PROXY",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "all_proxy",
        "https_proxy",
        "http_proxy",
    ):
        monkeypatch.delenv(name, raising=False)


class ScriptedModel:
    """Fixed tool decisions exercise the real graph/storage, without API cost."""

    def __init__(self, actions=()):
        self.actions = list(actions)
        self.seen = []
        self.revisions = []
        self.revision = None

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
        return "Пользователь изучает RAG; нужно уточнить открытый вопрос."

    def revise(self, draft, instruction, path="", *, allow_path_change=False):
        self.revisions.append(
            {
                "draft": draft,
                "instruction": instruction,
                "path": path,
                "allow_path_change": allow_path_change,
            }
        )
        if self.revision is None:
            raise AssertionError("Unexpected revision call")
        return self.revision


@pytest.fixture
def env(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "RAG.md").write_text(
        "# RAG\n\nRAG связывает поиск документов и генерацию ответа.\n\n"
        "## Поиск\n\nBM25 — лексический поиск.\n\n## Оценка\n\nПроверяем полноту.\n",
        encoding="utf-8",
    )
    (vault / "Embeddings.md").write_text(
        "# Эмбеддинги\n\nВекторы помогают искать семантически близкие тексты.\n",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        vault_path=vault,
        state_dir=tmp_path / "state",
        allowed_user_id=42,
        telegram_bot_token="123:test-token",
    )
    model = ScriptedModel()
    service = Service(settings, model)
    service.snapshot(42)
    yield service, model, vault
    service.close()


@pytest.fixture
def proposal(env):
    service, _, vault = env
    raw = (vault / "RAG.md").read_bytes()
    args = ProposalArgs(
        path="RAG.md",
        operation="append_section",
        heading="Поиск",
        content="Переранжирование улучшает порядок найденных фрагментов.",
        rationale="Дополнение по материалу.",
        citations=[{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
    )
    evidence = [
        {"source_id": "note:RAG.md", "start_line": 1, "end_line": 11, "sha256": digest(raw)}
    ]
    return service.proposals.create(args, 42, "test-request", evidence)


def finish(
    answer="Ответ по базе.",
    paths=("RAG.md",),
    insufficient=False,
    clarification=False,
):
    points = [] if (insufficient or clarification) else ["Пункт один.", "Пункт два."]
    return "finish_answer", {
        "conclusion": answer,
        "points": points,
        "sources": [{"source_id": "note:" + p} for p in paths],
        "insufficient_evidence": insufficient,
        "clarification": clarification,
    }


def run_ui(ui, method: str, *args):
    async def runner():
        await getattr(ui, method)(*args)
        await ui.wait_background()

    asyncio.run(runner())


@pytest.fixture
def native_proposal(env):
    service, model, _ = env
    return stage_patch(service, model)["proposals"][0]


def stage_patch(service, model, *, text="Дополни заметку", material=None):
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_patch",
            {
                "path": "RAG.md",
                "edits": [
                    {
                        "start_line": 7,
                        "end_line": 7,
                        "expected_text": "BM25 — лексический поиск.\n",
                        "replacement": "BM25 — лексический поиск. Используйте точные термины.\n",
                    }
                ],
                "rationale": "Уточнение практики поиска.",
                "citations": [{"source_id": "note:RAG.md", "start_line": 7, "end_line": 7}],
            },
        ),
        finish(),
    ]
    return service.ask(42, text, material)
