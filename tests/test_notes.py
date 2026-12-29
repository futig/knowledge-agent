import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from knowledge_agent.models import AgentError, ProposalArgs
from knowledge_agent.notes import parse_note, resolve_wikilink, validate_note
from knowledge_agent.telegram_app import TelegramUI
from knowledge_agent.vault import digest


def _update(text):
    message = SimpleNamespace(
        reply_text=AsyncMock(),
        reply_document=AsyncMock(),
        chat_id=42,
        text=text,
    )
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=42),
        effective_chat=SimpleNamespace(type="private"),
        effective_message=message,
        callback_query=None,
    )


def test_parse_note_reads_frontmatter_and_wikilinks():
    text = """---
title: RAG заметка
tags: [go/rag, "search", "#extra"]
aliases:
  - retrieval
  - поиск
status: active
---
# Заголовок
См. [[Note]], [[Other#Section|алиас]] и ![[Embed]].
Код: `[[inline]]` и \\[[escaped]].
```go
[[fenced]]
```
"""
    parsed = parse_note(text)
    assert parsed.errors == ()
    assert parsed.title == "RAG заметка"
    assert parsed.tags == ("go/rag", "search", "extra")
    assert parsed.aliases == ("retrieval", "поиск")
    assert parsed.status == "active"
    assert parsed.body_start_line == 8
    assert parsed.body.startswith("# Заголовок\n")
    assert [
        (link.target, link.heading, link.alias, link.line, link.embed) for link in parsed.links
    ] == [
        ("Note", None, None, 10, False),
        ("Other", "Section", "алиас", 10, False),
        ("Embed", None, None, 10, True),
    ]


def test_parse_note_title_falls_back_to_h1():
    parsed = parse_note("# Заголовок\n\nТекст со ссылкой [[A]].\n")
    assert parsed.title == "Заголовок"
    assert parsed.body_start_line == 0
    assert parsed.links[0].line == 3


@pytest.mark.parametrize(
    "text, expected",
    [
        ("---\ntags: [a\n---\n# X\n", "YAML"),
        ("---\ntags: [a]\n# X\n", "не закрыт"),
        ("---\ntags: 123\n---\n# X\n", "tags"),
        ("# X\n```go\ncode\n", "Незакрытый"),
        ("# X\n[[#heading]]\n", "пустой wikilink"),
    ],
)
def test_validate_note_reports_structural_errors(text, expected):
    errors = validate_note(text)
    assert any(expected in error for error in errors)


def test_validate_note_accepts_valid_markdown():
    assert validate_note("---\ntags: [go, rag]\n---\n# X\n\n[[A]]\n\n```go\ncode\n```\n") == []


def test_resolve_wikilink_modes():
    paths = {"a.md", "dir/a.md", "dir/b.md", "x/y.md", "dir/Case.md"}
    assert resolve_wikilink("a", "root.md", paths) == ("a.md", "ok")
    assert resolve_wikilink("b", "dir/a.md", paths) == ("dir/b.md", "ok")
    assert resolve_wikilink("y", "root.md", paths) == ("x/y.md", "ok")
    assert resolve_wikilink("case", "root.md", paths) == ("dir/Case.md", "ok")
    assert resolve_wikilink("missing", "root.md", paths) == (None, "missing")
    assert resolve_wikilink("../a", "root.md", paths) == (None, "missing")
    ambiguous = {"x/same.md", "y/same.md"}
    assert resolve_wikilink("same", "root.md", ambiguous) == (None, "ambiguous")


def test_vault_metadata_links_and_backlinks(env):
    service, _, vault = env
    (vault / "A.md").write_text(
        "---\ntags: [go/rag]\naliases: [alpha]\n---\n# Alpha\n\n"
        "Ссылки: [[B]] и [[Sub/C#Часть|alias]].\n",
        encoding="utf-8",
    )
    (vault / "B.md").write_text(
        "---\ntags: [go/rag, other]\n---\n# Beta\n\nНазад: [[A]].\n",
        encoding="utf-8",
    )
    (vault / "Sub").mkdir()
    (vault / "Sub" / "C.md").write_text("# C\n", encoding="utf-8")

    info = service.vault.read_note_info("A.md")
    assert info.title == "Alpha" and info.tags == ("go/rag",) and info.aliases == ("alpha",)
    links = service.vault.note_links("A.md")["links"]
    assert [(item["target"], item["resolved"], item["status"]) for item in links] == [
        ("B", "B.md", "ok"),
        ("Sub/C", "Sub/C.md", "ok"),
    ]
    assert links[1]["heading"] == "Часть" and links[1]["alias"] == "alias"

    assert service.vault.backlinks("A.md")["backlinks"] == [
        {"path": "B.md", "line": 6, "heading": None, "alias": None, "embed": False}
    ]
    assert service.vault.backlinks("Sub/C.md")["backlinks"][0]["path"] == "A.md"

    tags = {item["tag"]: item["count"] for item in service.vault.tags()["tags"]}
    assert tags == {"go/rag": 2, "other": 1}
    assert service.vault.notes_with_tag("go/rag")["paths"] == ["A.md", "B.md"]
    assert service.vault.notes_with_tag("#GO/RAG")["paths"] == ["A.md", "B.md"]
    assert service.vault.notes_with_tag("missing")["paths"] == []


def test_search_uses_frontmatter_title_tags_and_aliases(env):
    service, _, vault = env
    (vault / "MetaOnly.md").write_text(
        "---\ntitle: Retrieval Systems\ntags: [go/embed]\n"
        "aliases: [семантический поиск]\n---\n# Заголовок\n\n"
        "Текст без нужных слов.\n",
        encoding="utf-8",
    )
    assert service.vault.search(["retrieval"])["results"][0]["path"] == "MetaOnly.md"
    assert service.vault.search(["семантический поиск"])["results"][0]["path"] == "MetaOnly.md"
    assert service.vault.search(["go/embed"])["results"][0]["path"] == "MetaOnly.md"


def test_proposals_reject_invalid_frontmatter_fences_and_link_targets(env):
    service, _, vault = env
    raw = (vault / "RAG.md").read_bytes()
    line_count = len(raw.decode("utf-8").splitlines())
    evidence = [
        {
            "source_id": "note:RAG.md",
            "start_line": 1,
            "end_line": line_count,
            "sha256": digest(raw),
        }
    ]
    bad_args = {
        "path": "Bad.md",
        "content": "---\ntags: [a\n---\n# Bad\n",
        "rationale": "Проверка",
        "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 1}],
    }
    with pytest.raises(AgentError, match="Проверка заметки"):
        service.proposals.create(ProposalArgs(**bad_args), 42, "bad-1", evidence)
    assert not (vault / "Bad.md").exists()

    bad_args["content"] = "# Bad\n\n```go\ncode\n"
    with pytest.raises(AgentError, match="Незакрытый"):
        service.proposals.create(ProposalArgs(**bad_args), 42, "bad-2", evidence)

    bad_args["content"] = "# Bad\n\n[[#heading]]\n"
    with pytest.raises(AgentError, match="пустой wikilink"):
        service.proposals.create(ProposalArgs(**bad_args), 42, "bad-3", evidence)

    bad_args["content"] = "# Bad\n\nТекст с `незакрытым кодом\n"
    with pytest.raises(AgentError, match="inline-код"):
        service.proposals.create(ProposalArgs(**bad_args), 42, "bad-4", evidence)

    good_args = {
        **bad_args,
        "path": "Good.md",
        "content": "---\ntags: [go]\n---\n# Good\n\nТекст.\n",
    }
    item = service.proposals.create(ProposalArgs(**good_args), 42, "good", evidence)
    assert item["status"] == "draft"


def test_telegram_metadata_link_commands(env):
    service, _, vault = env
    (vault / "A.md").write_text(
        "---\ntags: [go/rag]\naliases: [alpha]\n---\n# Alpha\n\n"
        "Ссылки: [[B]] и [[Sub/C#Часть|alias]].\n",
        encoding="utf-8",
    )
    (vault / "B.md").write_text(
        "---\ntags: [go/rag, other]\n---\n# Beta\n\nНазад: [[A]].\n",
        encoding="utf-8",
    )
    (vault / "Sub").mkdir()
    (vault / "Sub" / "C.md").write_text("# C\n", encoding="utf-8")

    async def run(text, args):
        event = _update(text)
        await TelegramUI(service).command(event, SimpleNamespace(args=args))
        return event.effective_message

    message = asyncio.run(run("/tags", []))
    assert "go/rag — 2" in message.reply_text.call_args.args[0]
    message = asyncio.run(run("/tag go/rag", ["go/rag"]))
    text = message.reply_text.call_args.args[0]
    assert "A.md" in text and "B.md" in text
    message = asyncio.run(run("/links A.md", ["A.md"]))
    text = message.reply_text.call_args.args[0]
    assert "[[B]] → B.md" in text and "[[Sub/C#Часть]] → Sub/C.md" in text
    message = asyncio.run(run("/backlinks A.md", ["A.md"]))
    assert "B.md:L6" in message.reply_text.call_args.args[0]
    message = asyncio.run(run("/meta A.md", ["A.md"]))
    text = message.reply_text.call_args.args[0]
    assert "Теги: go/rag" in text and "Алиасы: alpha" in text
    assert "Исходящих ссылок: 2" in text
    message = asyncio.run(run("/links missing.md", ["missing.md"]))
    assert "не найдена" in message.reply_text.call_args.args[0]
