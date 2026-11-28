import difflib
import json
import re
import time
import uuid

from .models import AgentError, Conflict, ProposalArgs
from .storage import Store
from .trace import Trace
from .vault import Vault, digest, validate_path


def append_section(before: str, heading: str, content: str) -> str:
    if not heading.strip() or any(c in heading for c in "\r\n#"):
        raise AgentError("Заголовок раздела должен быть одной строкой без #.")
    if content.strip().casefold() in before.casefold():
        raise AgentError("Такое дополнение уже есть в заметке.")
    newline = "\r\n" if "\r\n" in before else "\n"

    def separator(text):
        if not text or text.endswith(newline * 2):
            return ""
        return newline if text.endswith(newline) else newline * 2

    content = content.replace("\r\n", "\n").replace("\n", newline).strip()
    lines = before.splitlines(keepends=True)
    headings, fence = [], None
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        marker = re.match(r"^(`{3,}|~{3,})", stripped)
        if marker:
            value = marker.group(1)
            if fence is None:
                fence = value
            elif value[0] == fence[0] and len(value) >= len(fence):
                fence = None
            continue
        if fence is None and (match := re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)):
            headings.append((i, len(match.group(1)), match.group(2).strip()))
    matches = [i for i, level, title in headings if level == 2 and title == heading.strip()]
    if len(matches) > 1:
        raise AgentError("В заметке несколько разделов с таким заголовком; уточните название.")
    if matches:
        start = matches[0]
        end = next((i for i, level, _ in headings if i > start and level <= 2), len(lines))
        prefix, suffix = "".join(lines[:end]), "".join(lines[end:])
        return prefix + separator(prefix) + content + (newline * 2 if suffix else newline) + suffix
    return before + separator(before) + f"## {heading.strip()}" + (newline * 2 + content + newline)


def preview(item: dict) -> str:
    diff = "".join(
        difflib.unified_diff(
            (item["before_text"] or "").splitlines(keepends=True),
            (item["after_text"] or "").splitlines(keepends=True),
            fromfile="a/" + item["path"],
            tofile="b/" + item["path"],
        )
    )
    return f"Предложение: {item['id']}\n{item['rationale']}\n\n{diff}"


class Proposals:
    def __init__(self, store: Store, vault: Vault, trace: Trace, ttl_hours: int = 24):
        self.store, self.vault, self.trace, self.ttl_hours = store, vault, trace, ttl_hours

    def create(self, args: ProposalArgs, owner: int, rid: str, evidence: list[dict]) -> dict:
        validate_path(args.path)
        raw = self.vault.read(args.path)
        before = raw.decode("utf-8") if raw is not None else None
        if args.operation == "create":
            if before is not None:
                raise Conflict("Заметка уже существует; прочитайте её и предложите дополнение.")
            after = args.content.strip() + "\n"
        else:
            if before is None:
                raise AgentError("Заметка не найдена.")
            if not any(
                e["source_id"] == "note:" + args.path and e["sha256"] == digest(raw)
                for e in evidence
            ):
                raise Conflict("Сначала прочитайте текущую версию заметки через read_note.")
            after = append_section(before, args.heading, args.content)
        refs = []
        for c in args.citations:
            ref = next(
                (
                    e
                    for e in evidence
                    if e["source_id"] == c.source_id
                    and e["start_line"] <= c.start_line <= c.end_line <= e["end_line"]
                ),
                None,
            )
            if ref is None:
                raise AgentError("Источник или диапазон строк не был прочитан в этом запросе.")
            refs.append({**c.model_dump(), "sha256": ref["sha256"]})
        citation_text = "\n".join(
            f"- {c['source_id']}:L{c['start_line']}-L{c['end_line']} (sha256:{c['sha256']})"
            for c in refs
        )
        # Provenance is part of the exact, user-approved diff.
        addition = "\n\nИсточники дополнения:\n" + citation_text + "\n"
        if args.operation == "create":
            after += addition
        else:
            after = append_section(before, args.heading, args.content + addition)
        if len(after.encode()) > self.vault.max_bytes:
            raise AgentError("Результат превышает лимит размера заметки.")
        item = self._insert(owner, rid, args.path, before, after, args.rationale, refs)
        self.trace.event(rid, "proposal_created", proposal_id=item["id"], path=args.path)
        return item

    def _insert(self, owner, rid, path, before, after, rationale, refs, **extra):
        now = time.time()
        item = {
            "id": uuid.uuid4().hex,
            "owner": owner,
            "request_id": rid,
            "path": path,
            "before_text": before,
            "after_text": after,
            "base_hash": digest(before.encode()) if before is not None else None,
            "after_hash": digest(after.encode()) if after is not None else None,
            "rationale": rationale,
            "citations": json.dumps(refs, ensure_ascii=False),
            "created": now,
            "expires": now + self.ttl_hours * 3600,
            **extra,
        }
        self.store.insert_proposal(item)
        return self.store.proposal(item["id"], owner)

    def _validate_sources(self, item: dict):
        for source in json.loads(item["citations"]):
            if source["source_id"].startswith("note:"):
                raw = self.vault.read(source["source_id"][5:])
                if raw is None or digest(raw) != source["sha256"]:
                    raise Conflict("Один из источников изменился. Нужно новое предложение.")

    def decide(self, pid: str, owner: int, chat: int, message: int, approve: bool) -> dict:
        item = self.store.proposal(pid, owner)
        if item["status"] != "pending":
            raise AgentError(f"Предложение уже обработано или не показано: {item['status']}.")
        if item["chat_id"] != chat or item["message_id"] != message:
            raise AgentError("Подтверждение не соответствует показанному предложению.")
        if item["expires"] < time.time():
            self.store.status(pid, "expired")
            raise AgentError("Предложение истекло. Отправьте запрос заново.")
        self.trace.event(item["request_id"], "confirmation", proposal_id=pid, approve=approve)
        if not approve:
            self.store.status(pid, "rejected")
            return self.store.proposal(pid, owner)
        try:
            self._validate_sources(item)
            # Persist intent + original content BEFORE the filesystem mutation.
            self.store.status(pid, "applying")
            self.vault.write(
                item["path"],
                item["after_text"].encode() if item["after_text"] is not None else None,
                item["base_hash"],
            )
        except Conflict:
            self.store.status(pid, "stale")
            raise
        self.store.status(pid, "applied")
        if item["kind"] == "rollback":
            self.store.status(item["parent_id"], "rolled_back")
        self.trace.event(item["request_id"], "applied", proposal_id=pid, path=item["path"])
        return self.store.proposal(pid, owner)

    def rollback(self, pid: str, owner: int) -> dict:
        item = self.store.proposal(pid, owner)
        if item["status"] != "applied" or item["kind"] != "edit":
            raise AgentError("Откат доступен только для применённой правки.")
        raw = self.vault.read(item["path"])
        if raw is None or digest(raw) != item["after_hash"]:
            raise Conflict("После правки файл изменился. Автоматический откат запрещён.")
        return self._insert(
            owner,
            item["request_id"],
            item["path"],
            raw.decode(),
            item["before_text"],
            f"Откат правки {pid}",
            [],
            kind="rollback",
            parent_id=pid,
        )

    def recover(self):
        """Reconcile the durable write intent after a crash; never replay a write."""
        rows = self.store.db.execute("SELECT * FROM proposals WHERE status='applying'").fetchall()
        for row in rows:
            item = dict(row)
            try:
                raw = self.vault.read(item["path"])
                current = digest(raw) if raw is not None else None
                status = (
                    "applied"
                    if current == item["after_hash"]
                    else "draft"
                    if current == item["base_hash"]
                    else "stale"
                )
            except AgentError:
                status = "stale"
            self.store.status(item["id"], status)
            if status == "applied" and item["kind"] == "rollback":
                self.store.status(item["parent_id"], "rolled_back")
            self.trace.event(item["request_id"], "recovered", proposal_id=item["id"], status=status)
