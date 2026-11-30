import json
import os
import time

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from knowledge_agent.models import AgentError, Conflict
from knowledge_agent.proposals import append_section
from knowledge_agent.storage import Store
from knowledge_agent.vault import digest


@pytest.mark.parametrize(
    "path",
    [
        "../outside.md",
        "/tmp/outside.md",
        "a/../../x.md",
        ".obsidian/config.md",
        "a/.hidden/x.md",
        "a//b.md",
        "a/./b.md",
        "x.txt",
        "..\\outside.md",
        "a\x00.md",
        "x\n.md",
    ],
)
def test_path_escape_rejected(env, path):
    service, _, _ = env
    with pytest.raises(AgentError):
        service.vault.read(path)


def test_symlink_file_and_directory_and_hardlink_rejected(env, tmp_path):
    service, _, vault = env
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "secret.md"
    target.write_text("secret")
    (vault / "link.md").symlink_to(target)
    (vault / "linkdir").symlink_to(outside, target_is_directory=True)
    os.link(target, vault / "hard.md")
    for path in ("link.md", "linkdir/secret.md", "hard.md"):
        with pytest.raises(AgentError):
            service.vault.read(path)
        with pytest.raises(AgentError):
            service.vault.write(path, b"overwrite", digest(b"secret"))
    assert target.read_text() == "secret"


def test_binary_and_large_note_rejected(env):
    service, _, vault = env
    (vault / "binary.md").write_bytes(b"\xff\xfe")
    (vault / "large.md").write_bytes(b"x" * (service.vault.max_bytes + 1))
    for path in ("binary.md", "large.md"):
        with pytest.raises(AgentError):
            service.vault.read(path)
    assert service.vault.search(["RAG"])["skipped"] == 2


def test_search_normalizes_terms_and_rejects_empty(env):
    service, _, _ = env
    result = service.vault.search([" RAG ", "rag", ""])
    assert result["terms"] == ["rag"]
    assert result["results"][0]["path"] == "RAG.md"
    with pytest.raises(AgentError, match="непустой термин"):
        service.vault.search(["", "   "])
    with pytest.raises(AgentError, match="длиннее"):
        service.vault.search(["x" * 201])


def test_expired_approval_rejected(env, proposal):
    service, _, vault = env
    before = (vault / "RAG.md").read_bytes()
    service.store.bind_preview(proposal["id"], 42, 42, 10)
    with service.store.db:
        service.store.db.execute("UPDATE proposals SET expires=?", (time.time() - 1,))
    with pytest.raises(AgentError, match="истекло"):
        service.proposals.decide(proposal["id"], 42, 42, 10, True)
    assert (vault / "RAG.md").read_bytes() == before


def test_wrong_owner_cannot_read_or_approve(env, proposal):
    service, _, _ = env
    service.store.bind_preview(proposal["id"], 42, 42, 10)
    with pytest.raises(AgentError):
        service.proposals.decide(proposal["id"], 99, 42, 10, True)


def test_rollback_is_gated_and_byte_exact(env, proposal):
    service, _, vault = env
    before = (vault / "RAG.md").read_bytes()
    service.store.bind_preview(proposal["id"], 42, 42, 10)
    service.proposals.decide(proposal["id"], 42, 42, 10, True)
    undo = service.proposals.rollback(proposal["id"], 42)
    assert (vault / "RAG.md").read_bytes() != before
    service.store.bind_preview(undo["id"], 42, 42, 11)
    service.proposals.decide(undo["id"], 42, 42, 11, True)
    assert (vault / "RAG.md").read_bytes() == before
    assert service.store.proposal(proposal["id"], 42)["status"] == "rolled_back"


def test_rollback_after_external_edit_is_rejected(env, proposal):
    service, _, vault = env
    service.store.bind_preview(proposal["id"], 42, 42, 10)
    service.proposals.decide(proposal["id"], 42, 42, 10, True)
    (vault / "RAG.md").write_text("Changed")
    with pytest.raises(Conflict):
        service.proposals.rollback(proposal["id"], 42)


def test_sources_are_rechecked_before_apply(env, proposal):
    service, _, vault = env
    # Simulate an independently cited note changing while target is untouched.
    source = vault / "Embeddings.md"
    refs = [
        {
            "source_id": "note:Embeddings.md",
            "start_line": 1,
            "end_line": 3,
            "sha256": digest(source.read_bytes()),
        }
    ]
    with service.store.db:
        service.store.db.execute(
            "UPDATE proposals SET citations=? WHERE id=?", (json.dumps(refs), proposal["id"])
        )
    source.write_text("Changed source")
    service.store.bind_preview(proposal["id"], 42, 42, 10)
    with pytest.raises(Conflict):
        service.proposals.decide(proposal["id"], 42, 42, 10, True)


@pytest.mark.parametrize("wrote,expected", [(False, "draft"), (True, "applied")])
def test_crash_reconciliation_never_replays_write(env, proposal, wrote, expected):
    service, _, vault = env
    service.store.status(proposal["id"], "applying")
    if wrote:
        service.vault.write(
            proposal["path"], proposal["after_text"].encode(), proposal["base_hash"]
        )
    before = (vault / "RAG.md").read_bytes()
    service.proposals.recover()
    assert service.store.proposal(proposal["id"], 42)["status"] == expected
    assert (vault / "RAG.md").read_bytes() == before


def test_persistence_and_json_only_checkpoints(env, proposal):
    service, model, _ = env
    from .conftest import finish

    model.actions = [finish("Уточните вопрос?", (), clarification=True)]
    result = service.ask(42, "Помоги")
    service.store.bind_preview(proposal["id"], 42, 42, 10)
    other = Store(service.settings.state_dir / "state.sqlite3")
    try:
        assert other.proposal(proposal["id"], 42)["status"] == "pending"
        assert service.snapshot(42).values["history"][0].content == "Помоги"
    finally:
        other.close()
    snapshot = service.agent.graph.get_state({"configurable": {"thread_id": result["thread_id"]}})
    assert snapshot.values["done"]
    with pytest.raises((ValueError, NotImplementedError)):
        JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=None).loads_typed(
            ("pickle", b"unsafe")
        )


def test_trace_hides_bodies_by_default(env):
    service, model, _ = env
    from .conftest import finish

    model.actions = [finish("Уточните?", (), clarification=True)]
    service.ask(42, "secret phrase from personal notes")
    text = (service.settings.state_dir / "trace.jsonl").read_text()
    assert "secret phrase" not in text
    records = [json.loads(line) for line in text.splitlines()]
    assert {"request_start", "tool_call", "tool_result", "request_end"} <= {
        r["event"] for r in records
    }
    assert len({r["request_id"] for r in records}) == 1


def test_jsonl_trace_can_be_disabled(tmp_path):
    from knowledge_agent.config import Settings
    from knowledge_agent.service import Service

    from .conftest import ScriptedModel, finish

    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "RAG.md").write_text("# RAG\n\nRAG.\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        vault_path=vault,
        state_dir=tmp_path / "state",
        trace_enabled=False,
        langfuse_enabled=False,
    )
    service = Service(settings, ScriptedModel([finish("Уточните?", (), clarification=True)]))
    try:
        service.ask(42, "RAG?")
    finally:
        service.close()
    assert not (settings.state_dir / "trace.jsonl").exists()


def test_fenced_headings_and_crlf_are_preserved():
    original = "# Test\r\n\r\n## Topic\r\n\r\n```md\r\n## Fake\r\n```\r\n\r\n## Next\r\nKeep\r\n"
    after = append_section(original, "Topic", "New text")
    assert "```md\r\n## Fake\r\n```" in after
    assert after.index("New text") < after.index("## Next")
    assert after.endswith("## Next\r\nKeep\r\n")
    assert "\n" not in after.replace("\r\n", "")


def test_atomic_create_does_not_overwrite(env):
    service, _, vault = env
    (vault / "new.md").write_text("User-created")
    with pytest.raises(Conflict):
        service.vault.write("new.md", b"agent", expected=None)
    assert (vault / "new.md").read_text() == "User-created"


def test_one_process_per_state_dir(env):
    service, model, _ = env
    from knowledge_agent.service import Service

    with pytest.raises(AgentError, match="Уже запущен"):
        Service(service.settings, model)
