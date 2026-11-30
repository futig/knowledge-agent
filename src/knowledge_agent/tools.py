"""Decorated model-facing tools. Closures bind trusted services/state, not LLM arguments."""

import uuid

from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool

from .models import (
    AgentError,
    AnswerArgs,
    Citation,
    Conflict,
    LineEdit,
    PatchArgs,
    ProposalArgs,
    ReadArgs,
    SearchArgs,
)
from .vault import digest


def build_tools(agent=None, state=None, call_id: str = ""):
    """Build schema-only tools at startup, or bind them to one node's working state.

    No shared mutable request state on the Agent object; every execution gets closures
    over its own state copy. Owner and approval cannot be supplied by the model.
    """

    @tool(args_schema=SearchArgs)
    def search_notes(terms: list[str]) -> dict:
        """Лексический поиск по terms: словам, синонимам и английским вариантам, до 20."""
        result = agent.vault.search(terms)
        state["retrieved_paths"] = sorted(
            set(state["retrieved_paths"]) | {r["path"] for r in result["results"]}
        )
        return result

    @tool(args_schema=ReadArgs)
    def read_note(path: str, start_line: int) -> dict:
        """Прочитать страницу .md с start_line (с 1); raw_text сохраняет точные переводы строк."""
        raw = agent.vault.read(path)
        if raw is None:
            raise AgentError("Заметка не найдена.")
        result, evidence = agent._read_page("note:" + path, raw.decode(), start_line)
        state["evidence"].append(evidence)
        return result

    @tool(args_schema=ReadArgs)
    def read_material(path: str, start_line: int) -> dict:
        """Прочитать исходный материал: path=material:ID; start_line с 1."""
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

    @tool(args_schema=ProposalArgs)
    def prepare_change(
        path: str,
        operation: str,
        heading: str,
        content: str,
        rationale: str,
        citations: list[Citation],
    ) -> dict:
        """Предложить новую заметку (create) или дополнение раздела (append_section)."""
        args = ProposalArgs(
            path=path,
            operation=operation,
            heading=heading,
            content=content,
            rationale=rationale,
            citations=citations,
        )
        return stage(args, agent.proposals.create)

    @tool(args_schema=PatchArgs)
    def prepare_patch(
        path: str, edits: list[LineEdit], rationale: str, citations: list[Citation]
    ) -> dict:
        """Предложить замену/вставку/удаление строк с точным expected_text, без записи файла."""
        return stage(
            PatchArgs(path=path, edits=edits, rationale=rationale, citations=citations),
            agent.proposals.patch,
        )

    @tool(args_schema=AnswerArgs)
    def finish_answer(
        answer: str, citations: list[Citation], insufficient_evidence: bool, clarification: bool
    ) -> dict:
        """Завершить исследование с проверенными источниками или признанием нехватки сведений."""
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

    return {
        t.name: t
        for t in (
            search_notes,
            read_note,
            read_material,
            prepare_change,
            prepare_patch,
            finish_answer,
        )
    }


# The schemas and executable tools come from the same decorated functions.
TOOLS = [convert_to_openai_tool(t, strict=True) for t in build_tools().values()]
