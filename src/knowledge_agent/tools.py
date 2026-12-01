"""Decorated model-facing tools. Closures bind trusted services/state, not LLM arguments."""

import uuid
from typing import Annotated, Literal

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
from .vault import digest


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
    def prepare_change(
        path: Annotated[str, Field(min_length=1, max_length=240)],
        operation: Literal["create", "append_section"],
        heading: Annotated[str, Field(max_length=160)],
        content: Annotated[str, Field(min_length=1, max_length=12000)],
        rationale: Annotated[str, Field(min_length=1, max_length=1500)],
        citations: Annotated[list[Citation], Field(min_length=1, max_length=12)],
    ) -> dict:
        """Предложить новую заметку или дополнение раздела без записи файла.

        Args:
            path: Относительный путь .md.
            operation: create — новая заметка; append_section — дополнение раздела.
            heading: Заголовок раздела для append_section.
            content: Новый Markdown-текст.
            rationale: Краткое обоснование для пользователя.
            citations: Прочитанные источники, подтверждающие изменение.
        """
        args = ProposalArgs(
            path=path,
            operation=operation,
            heading=heading,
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
        """Предложить точные правки строк без записи файла.

        Args:
            path: Относительный путь .md.
            edits: Непересекающиеся диапазоны одной исходной версии файла.
            rationale: Краткое обоснование для пользователя.
            citations: Прочитанные источники, подтверждающие изменение.
        """
        return stage(
            PatchArgs(path=path, edits=edits, rationale=rationale, citations=citations),
            agent.proposals.patch,
        )

    @tool(parse_docstring=True)
    def finish_answer(
        conclusion: Annotated[str, Field(min_length=1, max_length=800)],
        points: Annotated[
            list[Annotated[str, Field(min_length=1, max_length=500)]], Field(max_length=7)
        ],
        sources: Annotated[list[SourceRef], Field(max_length=20)],
        insufficient_evidence: bool,
        clarification: bool,
    ) -> dict:
        """Завершить исследование с проверенными источниками или признанием нехватки сведений.

        Args:
            conclusion: Короткий ответ по существу вопроса; не описание заметки.
            points: 3–7 конкретных фактов; каждый станет отдельным пунктом "- ".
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
        clean_points = [point.strip() for point in points if point.strip()]
        if not clarification and not insufficient_evidence and len(clean_points) < 2:
            raise AgentError("Для фактического ответа нужно минимум 2 пункта в points.")
        answer = conclusion.strip()
        if clean_points:
            answer += "\n\n" + "\n".join(f"- {point}" for point in clean_points)
        refs = "\n".join(f"- {source.source_id}" for source in unique)
        state["answer"] = answer + ("\n\nИсточники:\n" + refs if refs else "")
        state["done"] = True
        return {"status": "finished"}

    tools = (
        search_notes,
        read_note,
        read_material,
        prepare_change,
        prepare_patch,
        finish_answer,
    )
    for item in tools:
        _strict(item.args_schema)
    return {item.name: item for item in tools}


# The schemas and executable tools come from the same decorated functions.
TOOLS = [convert_to_openai_tool(t, strict=True) for t in build_tools().values()]
