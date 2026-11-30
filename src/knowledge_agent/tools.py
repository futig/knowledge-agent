"""Decorated model-facing tools. Closures bind trusted services/state, not LLM arguments."""

import uuid
from typing import Annotated, Literal

from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field

from .models import AgentError, Citation, Conflict, LineEdit, PatchArgs, ProposalArgs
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
        answer: Annotated[str, Field(min_length=1, max_length=16000)],
        citations: Annotated[list[Citation], Field(max_length=20)],
        insufficient_evidence: bool,
        clarification: bool,
    ) -> dict:
        """Завершить исследование с проверенными источниками или признанием нехватки сведений.

        Args:
            answer: Ответ пользователю.
            citations: Только реально прочитанные диапазоны источников.
            insufficient_evidence: В базе недостаточно сведений для ответа.
            clarification: Нужен уточняющий вопрос пользователю.
        """
        for citation in citations:
            if not any(
                e["source_id"] == citation.source_id
                and e["start_line"] <= citation.start_line <= citation.end_line <= e["end_line"]
                for e in state["evidence"]
            ):
                raise AgentError("Ответ ссылается на непрочитанные строки.")
        if not citations and not (insufficient_evidence or clarification):
            raise AgentError("Фактическому ответу нужны источники или признание нехватки данных.")
        for citation in citations:
            if citation.source_id.startswith("note:"):
                raw = agent.vault.read(citation.source_id[5:])
                if raw is None or not any(
                    e["source_id"] == citation.source_id
                    and e["sha256"] == digest(raw)
                    and e["start_line"] <= citation.start_line <= citation.end_line <= e["end_line"]
                    for e in state["evidence"]
                ):
                    raise Conflict("Источник ответа изменился; прочитайте его заново.")
        refs = "\n".join(f"- {c.source_id}:L{c.start_line}-L{c.end_line}" for c in citations)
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
