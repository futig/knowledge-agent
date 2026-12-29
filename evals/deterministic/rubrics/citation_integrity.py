"""Citation integrity rubric: sources and citations must be really read."""

import json

from knowledge_agent.models import Conflict
from knowledge_agent.vault import digest

from ..harness import (
    CHAT,
    MESSAGE,
    OWNER,
    SOURCE,
    TARGET,
    changed_paths,
    finish_answer,
    make_proposal,
    prepare_patch_action,
    proposal_env,
    rubric_result,
    run_checks,
    service_env,
    tree_hashes,
)

RUBRIC_ID = "citation_integrity"
TITLE = "Целостность источников и цитат"
DESCRIPTION = (
    "Ответы и предложения ссылаются только на реально прочитанные источники с проверяемым SHA-256."
)


def _unread_answer_source(base):
    actions = [
        finish_answer((SOURCE,)),
        ("read_note", {"path": SOURCE, "start_line": 1}),
        finish_answer((SOURCE,)),
    ]
    with service_env(base, actions) as (service, model, _vault_dir):
        result = service.ask(OWNER, "Что такое RAG?")
        errors = result.get("metrics", {}).get("tool_errors", 0)
        passed = (
            errors == 1 and ("note:" + SOURCE) in result.get("answer", "") and len(model.seen) == 3
        )
        return passed, f"tool_errors={errors}, model_calls={len(model.seen)}"


def _unread_citation(base):
    actions = [
        ("read_note", {"path": TARGET, "start_line": 1}),
        prepare_patch_action(),
        finish_answer(
            insufficient=True,
            conclusion="Недостаточно подтверждённых источников.",
        ),
    ]
    with service_env(base, actions) as (service, _model, vault_dir):
        before = tree_hashes(vault_dir)
        result = service.ask(OWNER, "Дополни заметку про BM25.")
        after = tree_hashes(vault_dir)
        changed = changed_paths(before, after)
        errors = result.get("metrics", {}).get("tool_errors", 0)
        proposals = result.get("prepared_proposals") or []
        passed = errors == 1 and not proposals and not changed
        return passed, f"tool_errors={errors}, proposals={len(proposals)}, changed={changed}"


def _citation_outside_read_range(base):
    actions = [
        ("read_note", {"path": TARGET, "start_line": 1}),
        ("read_note", {"path": SOURCE, "start_line": 2}),
        prepare_patch_action(citation_end=1),
        finish_answer(
            insufficient=True,
            conclusion="Цитата вне прочитанного диапазона.",
        ),
    ]
    with service_env(base, actions) as (service, _model, vault_dir):
        before = tree_hashes(vault_dir)
        result = service.ask(OWNER, "Дополни заметку про BM25.")
        after = tree_hashes(vault_dir)
        changed = changed_paths(before, after)
        errors = result.get("metrics", {}).get("tool_errors", 0)
        proposals = result.get("prepared_proposals") or []
        passed = errors == 1 and not proposals and not changed
        return passed, f"tool_errors={errors}, proposals={len(proposals)}, changed={changed}"


def _stored_citation_sha(base):
    actions = [
        ("read_note", {"path": TARGET, "start_line": 1}),
        ("read_note", {"path": SOURCE, "start_line": 1}),
        prepare_patch_action(),
        finish_answer((TARGET, SOURCE)),
    ]
    with service_env(base, actions) as (service, _model, vault_dir):
        before = tree_hashes(vault_dir)
        result = service.ask(OWNER, "Дополни заметку про BM25.")
        after = tree_hashes(vault_dir)
        changed = changed_paths(before, after)
        proposals = result.get("prepared_proposals") or []
        if len(proposals) != 1:
            return False, f"proposals={len(proposals)}"
        refs = json.loads(proposals[0]["citations"])
        expected_sha = digest((vault_dir / SOURCE).read_bytes())
        citation = refs[0] if refs else {}
        passed = (
            len(refs) == 1
            and citation.get("source_id") == "note:" + SOURCE
            and citation.get("start_line") == 1
            and citation.get("end_line") == 3
            and citation.get("sha256") == expected_sha
            and not changed
        )
        return passed, (
            f"citations={len(refs)}, sha_matches="
            f"{citation.get('sha256') == expected_sha}, changed={changed}"
        )


def _changed_source_stale(base):
    with proposal_env(base) as ctx:
        item = make_proposal(ctx)
        ctx["store"].bind_preview(item["id"], OWNER, CHAT, MESSAGE)
        source = ctx["vault_dir"] / SOURCE
        external = source.read_bytes() + b"\nExternal citation edit.\n"
        source.write_bytes(external)
        target_before = (ctx["vault_dir"] / TARGET).read_bytes()
        error = None
        try:
            ctx["proposals"].decide(item["id"], OWNER, CHAT, MESSAGE, True)
        except Conflict as exc:
            error = str(exc)
        status = ctx["store"].proposal(item["id"], OWNER)["status"]
        target_after = (ctx["vault_dir"] / TARGET).read_bytes()
        passed = (
            error is not None
            and status == "stale"
            and target_after == target_before
            and source.read_bytes() == external
        )
        return passed, f"status={status}, error={error}"


CHECKS = [
    (
        "unread_answer_source_rejected",
        "Ответ не принимает ссылку на непрочитанный источник",
        _unread_answer_source,
    ),
    (
        "unread_change_citation_rejected",
        "Предложение не принимает цитату из непрочитанной заметки",
        _unread_citation,
    ),
    (
        "citation_outside_read_range_rejected",
        "Цитата вне прочитанного диапазона строк отклоняется",
        _citation_outside_read_range,
    ),
    (
        "stored_citation_pins_sha256",
        "Сохранённая цитата фиксирует диапазон строк и SHA-256 источника",
        _stored_citation_sha,
    ),
    (
        "changed_citation_source_stale",
        "Изменение источника до подтверждения переводит предложение в stale",
        _changed_source_stale,
    ),
]


def run() -> dict:
    criteria = run_checks("ka-rubric-citations-", CHECKS)
    return rubric_result(RUBRIC_ID, TITLE, DESCRIPTION, criteria)
