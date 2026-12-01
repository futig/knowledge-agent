import pytest

from knowledge_agent.models import AgentError, Conflict, LineEdit, PatchArgs
from knowledge_agent.proposals import replace_lines
from knowledge_agent.vault import digest


def edit(start, end, old, new):
    return LineEdit(start_line=start, end_line=end, expected_text=old, replacement=new)


def test_multiple_edits_refer_to_original_lines_and_preserve_other_bytes():
    before = "# Title\n\none\ntwo\nthree\nlast\n"
    after = replace_lines(
        before, [edit(3, 3, "one\n", "ONE\nINSERTED\n"), edit(5, 5, "three\n", "THREE\n")]
    )
    assert after == "# Title\n\nONE\nINSERTED\ntwo\nTHREE\nlast\n"


def test_insert_delete_and_eof_without_rewriting_other_sections():
    before = "# T\n\n## A\nold\n## B\nkeep\n"
    assert replace_lines(before, [edit(4, 4, "old\n", ""), edit(7, 6, "", "tail\n")]) == (
        "# T\n\n## A\n## B\nkeep\ntail\n"
    )
    assert replace_lines(before, [edit(4, 3, "", "new\n")]) == before.replace("old\n", "new\nold\n")


def test_crlf_and_no_terminal_newline_are_byte_preserved():
    before = "# T\r\n\r\nold\r\nkeep"
    assert replace_lines(before, [edit(3, 3, "old\r\n", "new\r\n")]) == "# T\r\n\r\nnew\r\nkeep"
    assert replace_lines("old", [edit(1, 1, "old", "new")]) == "new"


@pytest.mark.parametrize(
    "edits",
    [
        [edit(1, 2, "a\nb\n", "x\n"), edit(2, 2, "b\n", "y\n")],
        [edit(2, 1, "", "x\n"), edit(2, 1, "", "y\n")],
        [edit(9, 9, "", "x\n")],
        [edit(1, 1, "a\n", "x")],  # would silently merge the following original line
    ],
)
def test_invalid_or_overlapping_ranges_rejected(edits):
    with pytest.raises(AgentError):
        replace_lines("a\nb\nc\n", edits)


def test_expected_text_must_match_exactly_including_line_endings():
    with pytest.raises(Conflict):
        replace_lines("a\r\nb\r\n", [edit(1, 1, "a\n", "new\r\n")])


def test_patch_cannot_modify_unread_ranges_or_stale_snapshot(env):
    service, _, vault = env
    raw = (vault / "RAG.md").read_bytes()
    args = PatchArgs(
        path="RAG.md",
        edits=[edit(7, 7, "BM25 — лексический поиск.\n", "new\n")],
        rationale="Уточнение",
        citations=[{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
    )
    evidence = [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3, "sha256": digest(raw)}]
    with pytest.raises(AgentError, match="не был прочитан"):
        service.proposals.patch(args, 42, "test", evidence)
    (vault / "RAG.md").write_bytes(raw + b"Changed\n")
    with pytest.raises(Conflict):
        service.proposals.patch(args, 42, "test", evidence)


def test_native_patch_exact_diff_then_approved_rollback(env, native_proposal):
    service, _, vault = env
    before = (vault / "RAG.md").read_bytes()
    assert native_proposal["before_text"].encode() == before
    service.bind_preview(native_proposal["id"], 42, 42, 10)
    service.decide(native_proposal["id"], 42, 42, 10, True)
    assert (vault / "RAG.md").read_text() == native_proposal["after_text"]
    undo = service.rollback(native_proposal["id"], 42)["proposals"][0]
    service.bind_preview(undo["id"], 42, 42, 11)
    service.decide(undo["id"], 42, 42, 11, True)
    assert (vault / "RAG.md").read_bytes() == before


def test_eof_insertion_without_separator_is_rejected():
    with pytest.raises(AgentError, match="разделителя"):
        replace_lines("last", [edit(2, 1, "", "new\n")])
    assert replace_lines("last", [edit(2, 1, "", "\nnew\n")]) == "last\nnew\n"


def test_diff_marks_missing_terminal_newline(env):
    import json

    from knowledge_agent.proposals import preview

    item = {
        "id": "test",
        "path": "x.md",
        "before_text": "old",
        "after_text": "new",
        "rationale": "Fix",
        "citations": json.dumps([]),
    }
    diff = preview(item)
    assert "-old\n\\ No newline at end of file\n+new\n" in diff


def test_empty_file_can_be_read_and_patched_with_external_source(env):
    service, model, vault = env
    (vault / "Empty.md").write_bytes(b"")
    model.actions = [
        ("read_note", {"path": "Empty.md", "start_line": 1}),
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "prepare_patch",
            {
                "path": "Empty.md",
                "edits": [
                    {
                        "start_line": 1,
                        "end_line": 0,
                        "expected_text": "",
                        "replacement": "# Empty\n\nRAG.\n",
                    }
                ],
                "rationale": "Создать содержание",
                "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
            },
        ),
        (
            "finish_answer",
            {
                "conclusion": "Подготовлено.",
                "points": ["Пункт один.", "Пункт два."],
                "sources": [{"source_id": "note:RAG.md"}],
                "insufficient_evidence": False,
                "clarification": False,
            },
        ),
    ]
    result = service.ask(42, "Заполни пустую заметку")
    p = result["proposals"][0]
    service.bind_preview(p["id"], 42, 42, 10)
    service.decide(p["id"], 42, 42, 10, True)
    assert (vault / "Empty.md").read_text() == "# Empty\n\nRAG.\n"
