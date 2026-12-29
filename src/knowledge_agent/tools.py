"""Decorated model-facing tools. Closures bind trusted services/state, not LLM arguments."""

import re
import time
import uuid
from typing import Annotated

from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field

from .models import (
    AgentError,
    Citation,
    Conflict,
    LineEdit,
    PatchArgs,
    ProposalArgs,
    SourceRef,
)
from .storage import MAX_PREFERENCE_CHARS, MAX_PREFERENCES
from .vault import digest

_FENCE_START = re.compile(r"^\s*(`{3,}|~{3,})")


def _markdown_errors(text: str) -> list[str]:
    fence = None
    for line in text.splitlines():
        match = _FENCE_START.match(line)
        if match:
            marker = match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            continue
        if fence is None and line.count("`") % 2:
            return ["незакрытый inline-код (`)"]
    if fence is not None:
        return ["незакрытый блок кода"]
    return []


def _strict(input_schema) -> None:
    """Keep runtime validation as strict as the OpenAI schema generated below."""
    if isinstance(input_schema, type) and issubclass(input_schema, BaseModel):
        input_schema.model_config = ConfigDict(extra="forbid")
        input_schema.model_rebuild(force=True)


def build_tools(agent=None, state=None, call_id: str = ""):
    """Build schema-only tools at startup, or bind them to one node's working state.

    No shared mutable request state on the Agent object; every execution gets closures
    over its own state copy. Owner and approval cannot be supplied by the model.
    """

    @tool(parse_docstring=True)
    def search_notes(
        terms: Annotated[list[str], Field(min_length=1, max_length=20)],
    ) -> dict:
        """Лексический поиск по заметкам.

        Args:
            terms: Слова, синонимы и английские варианты; до 20 терминов.
        """
        result = agent.vault.search(terms)
        state["retrieved_paths"] = sorted(
            set(state["retrieved_paths"]) | {r["path"] for r in result["results"]}
        )
        return result

    @tool(parse_docstring=True)
    def read_note(
        path: Annotated[str, Field(min_length=1, max_length=240)],
        start_line: Annotated[int, Field(ge=1)],
    ) -> dict:
        """Прочитать страницу заметки.

        Args:
            path: Относительный путь .md внутри vault.
            start_line: Первая строка страницы, нумерация с 1.
        """
        raw = agent.vault.read(path)
        if raw is None:
            raise AgentError("Заметка не найдена.")
        result, evidence = agent._read_page("note:" + path, raw.decode(), start_line)
        state["evidence"].append(evidence)
        return result

    @tool(parse_docstring=True)
    def read_material(
        path: Annotated[str, Field(min_length=1, max_length=240)],
        start_line: Annotated[int, Field(ge=1)],
    ) -> dict:
        """Прочитать страницу исходного материала.

        Args:
            path: Идентификатор вида material:ID.
            start_line: Первая строка страницы, нумерация с 1.
        """
        if not path.startswith("material:"):
            raise AgentError("Используйте material:ID.")
        material = agent.store.material(path[9:], state["owner"])
        result, evidence = agent._read_page(path, material["body"], start_line)
        state["evidence"].append(evidence)
        return result

    def stage(args, prepare):
        if len(state["proposals"]) >= 3:
            raise AgentError("Лимит 3 предложений на запрос.")
        if any(
            agent.store.proposal(pid, state["owner"])["path"] == args.path
            for pid in state["proposals"]
        ):
            raise AgentError("Объедините правки одной заметки в одно предложение.")
        item = prepare(
            args,
            state["owner"],
            state["request_id"],
            state["evidence"],
            proposal_id=uuid.uuid5(
                uuid.NAMESPACE_URL,
                state["request_id"] + ":" + str(state["replan_count"]) + ":" + call_id,
            ).hex,
        )
        state["proposals"].append(item["id"])
        return {
            "proposal_id": item["id"],
            "path": item["path"],
            "status": "draft",
            "notice": "Файл не изменён. Пользователь должен подтвердить точный diff.",
        }

    @tool(parse_docstring=True)
    def prepare_create(
        path: Annotated[str, Field(min_length=1, max_length=240)],
        content: Annotated[str, Field(min_length=1, max_length=12000)],
        rationale: Annotated[str, Field(min_length=1, max_length=1500)],
        citations: Annotated[list[Citation], Field(min_length=1, max_length=12)],
    ) -> dict:
        """Предложить новую заметку без записи файла.

        Args:
            path: Относительный путь .md новой заметки.
            content: Новый Markdown-текст.
            rationale: Краткое обоснование для пользователя.
            citations: Прочитанные источники, подтверждающие изменение.
        """
        args = ProposalArgs(
            path=path,
            content=content,
            rationale=rationale,
            citations=citations,
        )
        return stage(args, agent.proposals.create)

    @tool(parse_docstring=True)
    def prepare_patch(
        path: Annotated[str, Field(min_length=1, max_length=240)],
        edits: Annotated[list[LineEdit], Field(min_length=1, max_length=20)],
        rationale: Annotated[str, Field(min_length=1, max_length=1500)],
        citations: Annotated[list[Citation], Field(min_length=1, max_length=12)],
    ) -> dict:
        """Предложить точные правки строк существующей заметки без записи файла.

        Args:
            path: Относительный путь .md существующей заметки.
            edits: Непересекающиеся диапазоны строк; вставка задаётся диапазоном
                с expected_text="".
            rationale: Краткое обоснование для пользователя.
            citations: Прочитанные источники, подтверждающие изменение.
        """
        return stage(
            PatchArgs(path=path, edits=edits, rationale=rationale, citations=citations),
            agent.proposals.patch,
        )

    @tool(parse_docstring=True)
    def propose_preference(
        text: Annotated[str, Field(min_length=1, max_length=MAX_PREFERENCE_CHARS)],
        rationale: Annotated[str, Field(min_length=1, max_length=500)],
    ) -> dict:
        """Предложить сохранить долговременное предпочтение пользователя без немедленной записи.

        Args:
            text: Короткое правило или предпочтение в одно-два предложения.
            rationale: Почему это следует сохранить; подтвердит пользователь.
        """
        value = text.strip()
        reason = rationale.strip()
        if not value:
            raise AgentError("Текст предпочтения пуст.")
        if not reason:
            raise AgentError("Обоснование предпочтения пусто.")
        owner = state["owner"]
        store = agent.store
        proposal_id = uuid.uuid5(
            uuid.NAMESPACE_URL,
            state["request_id"] + ":" + str(state.get("replan_count", 0)) + ":" + call_id,
        ).hex
        try:
            existing_proposal = store.memory_proposal(proposal_id, owner)
        except AgentError:
            pass
        else:
            return {
                "memory_proposal_id": proposal_id,
                "status": existing_proposal["status"],
                "notice": "Предпочтение не сохранено; пользователь должен подтвердить его кнопкой.",
            }
        existing = store.preferences(owner)
        if any(item["text"].casefold() == value.casefold() for item in existing):
            raise AgentError("Такое предпочтение уже сохранено.")
        if len(existing) >= MAX_PREFERENCES:
            raise AgentError(f"Достигнут лимит {MAX_PREFERENCES} предпочтений.")
        pending = store.pending_memory_proposals(owner)
        if any(item["text"].casefold() == value.casefold() for item in pending):
            raise AgentError("Такое предпочтение уже ожидает подтверждения.")
        if sum(1 for item in pending if item["request_id"] == state["request_id"]) >= 3:
            raise AgentError("Лимит 3 предложений памяти на запрос.")
        store.insert_memory_proposal(
            {
                "id": proposal_id,
                "owner": owner,
                "request_id": state["request_id"],
                "text": value,
                "rationale": reason,
                "action": "add",
                "preference_id": None,
                "status": "pending",
                "created": time.time(),
                "chat_id": None,
                "message_id": None,
            }
        )
        return {
            "memory_proposal_id": proposal_id,
            "status": "pending",
            "notice": "Предпочтение не сохранено; пользователь должен подтвердить его кнопкой.",
        }

    @tool(parse_docstring=True)
    def propose_forget_preference(
        preference_id: Annotated[int, Field(ge=1)],
        rationale: Annotated[str, Field(min_length=1, max_length=500)],
    ) -> dict:
        """Предложить удалить сохранённое предпочтение пользователя без немедленного удаления.

        Args:
            preference_id: ID предпочтения из saved_user_preferences.
            rationale: Почему его следует удалить; подтвердит пользователь.
        """
        reason = rationale.strip()
        if not reason:
            raise AgentError("Обоснование удаления пусто.")
        owner = state["owner"]
        store = agent.store
        proposal_id = uuid.uuid5(
            uuid.NAMESPACE_URL,
            state["request_id"] + ":" + str(state.get("replan_count", 0)) + ":" + call_id,
        ).hex
        try:
            existing_proposal = store.memory_proposal(proposal_id, owner)
        except AgentError:
            pass
        else:
            return {
                "memory_proposal_id": proposal_id,
                "status": existing_proposal["status"],
                "action": existing_proposal["action"],
                "notice": "Предпочтение не удалено; пользователь должен подтвердить кнопкой.",
            }
        preference = store.preference(owner, preference_id)
        pending = store.pending_memory_proposals(owner)
        if any(
            item.get("action") == "forget" and item.get("preference_id") == preference_id
            for item in pending
        ):
            raise AgentError("Удаление этого предпочтения уже ожидает подтверждения.")
        if sum(1 for item in pending if item["request_id"] == state["request_id"]) >= 3:
            raise AgentError("Лимит 3 предложений памяти на запрос.")
        store.insert_memory_proposal(
            {
                "id": proposal_id,
                "owner": owner,
                "request_id": state["request_id"],
                "text": preference["text"],
                "rationale": reason,
                "action": "forget",
                "preference_id": preference_id,
                "status": "pending",
                "created": time.time(),
                "chat_id": None,
                "message_id": None,
            }
        )
        return {
            "memory_proposal_id": proposal_id,
            "status": "pending",
            "action": "forget",
            "notice": "Предпочтение не удалено; пользователь должен подтвердить кнопкой.",
        }

    @tool(parse_docstring=True)
    def finish_answer(
        answer: Annotated[str, Field(min_length=1, max_length=8000)],
        sources: Annotated[list[SourceRef], Field(max_length=20)],
        insufficient_evidence: bool,
        clarification: bool,
    ) -> dict:
        """Завершить исследование с проверенными источниками или признанием нехватки сведений.

        Args:
            answer: Полный Markdown-ответ по правилам формата, без раздела «Источники».
            sources: Реально прочитанные source_id, по одному на файл; диапазоны строк не нужны.
            insufficient_evidence: В базе недостаточно сведений для ответа.
            clarification: Нужен уточняющий вопрос или действие пользователя.
        """
        unique = []
        seen = set()
        for source in sources:
            if source.source_id not in seen:
                seen.add(source.source_id)
                unique.append(source)
        missing = []
        found = {}
        for source in unique:
            matches = [e for e in state["evidence"] if e["source_id"] == source.source_id]
            if matches:
                found[source.source_id] = matches
            else:
                missing.append(source.source_id)
        if missing:
            shown = ", ".join(missing[:3])
            more = f" и ещё {len(missing) - 3}" if len(missing) > 3 else ""
            raise AgentError(
                f"Ответ ссылается на непрочитанные источники: {shown}{more}. "
                "Прочитайте их через read_note/read_material или уберите из sources."
            )
        for source_id, matches in found.items():
            if source_id.startswith("note:"):
                raw = agent.vault.read(source_id[5:])
                if raw is None or not any(e.get("sha256") == digest(raw) for e in matches):
                    raise Conflict("Источник ответа изменился; прочитайте его заново.")
            elif source_id.startswith("material:"):
                try:
                    body = agent.store.material(source_id[9:], state["owner"])["body"]
                except AgentError as exc:
                    raise Conflict("Источник ответа изменился; прочитайте его заново.") from exc
                if not any(e.get("sha256") == digest(body.encode()) for e in matches):
                    raise Conflict("Источник ответа изменился; прочитайте его заново.")
        if not unique and not (insufficient_evidence or clarification):
            raise AgentError("Фактическому ответу нужны источники или признание нехватки данных.")
        text = answer.strip()
        if not text:
            raise AgentError("Пустой ответ.")
        problems = _markdown_errors(text)
        if problems:
            raise AgentError(
                "Ответ обрезан или содержит незакрытую разметку: "
                + "; ".join(problems)
                + ". Проверьте полноту ответа и отправьте его заново."
            )
        if unique:
            refs = "\n".join(
                f"{index}. `{source.source_id}`" for index, source in enumerate(unique, 1)
            )
            text += "\n\n### Источники\n" + refs
        state["answer"] = text
        state["done"] = True
        return {"status": "finished"}

    tools = (
        search_notes,
        read_note,
        read_material,
        prepare_create,
        prepare_patch,
        propose_preference,
        propose_forget_preference,
        finish_answer,
    )
    for item in tools:
        _strict(item.args_schema)
    return {item.name: item for item in tools}


# The schemas and executable tools come from the same decorated functions.
TOOLS = [convert_to_openai_tool(t, strict=True) for t in build_tools().values()]
