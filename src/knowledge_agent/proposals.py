import difflib
import json
import re
import time
import uuid

from .models import AgentError, Conflict, LineEdit, PatchArgs, ProposalArgs
from .notes import validate_note
from .rename import (
    apply_rename_package,
    build_rename_package,
    recover_rename_package,
    rename_preview,
)
from .storage import Store
from .telemetry import Telemetry
from .vault import Vault, digest, validate_path


def _reject_nul(*values: str) -> None:
    if any("\x00" in value for value in values):
        raise AgentError("Нулевые байты в Markdown запрещены.")


def append_section(before: str, heading: str, content: str) -> str:
    _reject_nul(heading, content)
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


def replace_lines(before: str, edits: list[LineEdit]) -> str:
    """All ranges refer to the SAME source. 1-based inclusive, end=start-1 inserts.

    expected_text is exact text including its original newline bytes, as read_note.raw_text.
    """
    lines = before.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    changes = []
    for edit in edits:
        start, end = edit.start_line, edit.end_line
        if not (1 <= start <= len(lines) + 1 and start - 1 <= end <= len(lines)):
            raise AgentError("Диапазон строк вне файла. Вставка: end_line=start_line-1.")
        left, right = offsets[start - 1], offsets[end]
        if before[left:right] != edit.expected_text:
            raise Conflict("Исходный текст диапазона не совпал. Перечитайте заметку.")
        if "\x00" in edit.replacement:
            raise AgentError("Нулевые байты в Markdown запрещены.")
        replacement = edit.replacement
        if replacement and right < len(before) and not replacement.endswith(("\n", "\r")):
            raise AgentError(
                "Перед следующей строкой replacement должен завершаться переводом строки."
            )
        if (
            replacement
            and left == right == len(before)
            and before
            and not before.endswith(("\n", "\r"))
            and not replacement.startswith(("\n", "\r"))
        ):
            raise AgentError(
                "Вставка после последней строки без перевода строки требует явного разделителя."
            )
        changes.append((left, right, replacement))
    changes.sort()
    for previous, current in zip(changes, changes[1:], strict=False):
        if current[0] < previous[1] or current[0] == previous[0]:
            raise AgentError("Диапазоны пересекаются или задают неоднозначную вставку.")
    after = before
    for left, right, replacement in reversed(changes):
        after = after[:left] + replacement + after[right:]
    if after == before:
        raise AgentError("Правки не меняют содержимое заметки.")
    return after


def preview(item: dict) -> str:
    if item.get("kind") == "rename":
        return item["after_text"] or ""
    diff = "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in difflib.unified_diff(
            (item["before_text"] or "").splitlines(keepends=True),
            (item["after_text"] or "").splitlines(keepends=True),
            fromfile="a/" + item["path"],
            tofile="b/" + item["path"],
        )
    )
    refs = "\n".join(
        f"- {c['source_id']}:L{c['start_line']}-L{c['end_line']}"
        for c in json.loads(item["citations"])
    )
    return f"Предложение: {item['id']}\n{item['rationale']}\nИсточники:\n{refs}\n\n{diff}"


class Proposals:
    def __init__(self, store: Store, vault: Vault, telemetry: Telemetry, ttl_hours: int = 24):
        self.store, self.vault, self.telemetry, self.ttl_hours = (
            store,
            vault,
            telemetry,
            ttl_hours,
        )

    def create(
        self,
        args: ProposalArgs,
        owner: int,
        rid: str,
        evidence: list[dict],
        proposal_id: str | None = None,
    ) -> dict:
        if proposal_id:
            try:
                existing = self.store.proposal(proposal_id, owner)
            except AgentError:
                pass
            else:
                return existing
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
        self._validate_markdown(after, args.path)
        if len(after.encode()) > self.vault.max_bytes:
            raise AgentError("Результат превышает лимит размера заметки.")
        item = self._insert(
            owner, rid, args.path, before, after, args.rationale, refs, proposal_id=proposal_id
        )
        self.telemetry.event(rid, "proposal_created", proposal_id=item["id"], path=args.path)
        return item

    def patch(
        self,
        args: PatchArgs,
        owner: int,
        rid: str,
        evidence: list[dict],
        proposal_id: str | None = None,
    ) -> dict:
        if proposal_id:
            try:
                return self.store.proposal(proposal_id, owner)
            except AgentError:
                pass
        raw = self.vault.read(args.path)
        if raw is None:
            raise AgentError("Для создания заметки используйте prepare_change с operation=create.")
        if not any(
            e["source_id"] == "note:" + args.path and e["sha256"] == digest(raw) for e in evidence
        ):
            raise Conflict("Сначала прочитайте текущую версию заметки через read_note.")
        refs = []
        for citation in args.citations:
            ref = next(
                (
                    e
                    for e in evidence
                    if e["source_id"] == citation.source_id
                    and e["start_line"] <= citation.start_line <= citation.end_line <= e["end_line"]
                ),
                None,
            )
            if ref is None:
                raise AgentError("Источник или диапазон строк не был прочитан в этом запросе.")
            refs.append({**citation.model_dump(), "sha256": ref["sha256"]})
        # Also require every replaced range to have actually been read, not just another page.
        for edit in args.edits:
            if edit.end_line >= edit.start_line and not any(
                e["source_id"] == "note:" + args.path
                and e["sha256"] == digest(raw)
                and e["start_line"] <= edit.start_line <= edit.end_line <= e["end_line"]
                for e in evidence
            ):
                raise AgentError("Заменяемый диапазон не был прочитан через read_note.")
        before = raw.decode("utf-8")
        after = replace_lines(before, args.edits)
        self._validate_markdown(after, args.path)
        if len(after.encode()) > self.vault.max_bytes:
            raise AgentError("Результат превышает лимит размера заметки.")
        item = self._insert(
            owner, rid, args.path, before, after, args.rationale, refs, proposal_id=proposal_id
        )
        self.telemetry.event(rid, "proposal_created", proposal_id=item["id"], path=args.path)
        return item

    def rename(self, old_path: str, new_path: str, owner: int, rid: str) -> dict:
        package = build_rename_package(self.vault, old_path, new_path)
        preview_text = rename_preview(package)
        item = self._insert(
            owner,
            rid,
            old_path,
            package["old_text"],
            preview_text,
            f"Переименование: {old_path} → {new_path}",
            [],
            kind="rename",
            base_hash=package["old_hash"],
            after_hash=package["new_hash"],
        )
        self.store.save_rename(item["id"], owner, package)
        self.telemetry.event(rid, "proposal_created", proposal_id=item["id"], path=old_path)
        return item

    def revise(self, pid: str, owner: int, after_text: str, *, path: str | None = None) -> dict:
        """Replace a pending draft with a user-requested revision.

        The file is not touched: only the approved diff changes. The same proposal
        ID keeps the paused graph valid; the old Telegram document is rebound by UI.
        A new note's path may be changed; existing notes use /move.
        """
        item = self.store.proposal(pid, owner)
        if item["status"] not in {"draft", "pending"}:
            raise AgentError("Обновлять можно только текущее предложение.")
        _reject_nul(after_text)
        if not after_text.strip():
            raise AgentError("Пустой результат ревизии.")
        target_path = item["path"] if path is None else path.strip()
        path_changed = target_path != item["path"]
        if path_changed:
            if item["before_text"] is not None:
                raise AgentError(
                    "Менять путь можно только у новой заметки; для существующей используйте /move."
                )
            if self.vault.read(target_path) is not None:
                raise Conflict("Заметка уже существует по выбранному пути.")
        if after_text == item["after_text"] and not path_changed:
            raise AgentError("Черновик не изменился; уточните инструкцию.")
        if len(after_text.encode()) > self.vault.max_bytes:
            raise AgentError("Результат превышает лимит размера заметки.")
        self._validate_markdown(after_text, target_path)
        self.store.revise_proposal(
            pid,
            target_path,
            after_text,
            digest(after_text.encode()),
            time.time() + self.ttl_hours * 3600,
        )
        self.telemetry.event(item["request_id"], "proposal_revised", proposal_id=pid)
        return self.store.proposal(pid, owner)

    @staticmethod
    def _validate_markdown(after: str, path: str) -> None:
        errors = validate_note(after)
        if errors:
            raise AgentError(f"Проверка заметки {path} не пройдена: " + "; ".join(errors[:3]))

    def _insert(self, owner, rid, path, before, after, rationale, refs, proposal_id=None, **extra):
        if after is not None:
            _reject_nul(after)
        now = time.time()
        item = {
            "id": proposal_id or uuid.uuid4().hex,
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
        self.telemetry.event(item["request_id"], "confirmation", proposal_id=pid, approve=approve)
        if not approve:
            self.store.status(pid, "rejected")
            return self.store.proposal(pid, owner)
        if item["kind"] == "rename":
            try:
                package = self.store.rename_package(pid, owner)
                self.store.status(pid, "applying")
                apply_rename_package(self.vault, package)
            except Conflict:
                self.store.status(pid, "stale")
                raise
            except AgentError:
                self.store.status(pid, "failed")
                raise
            self.store.status(pid, "applied")
            self.telemetry.event(item["request_id"], "applied", proposal_id=pid, path=item["path"])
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
        except AgentError:
            self.store.status(pid, "failed")
            raise
        self.store.status(pid, "applied")
        if item["kind"] == "rollback":
            self.store.status(item["parent_id"], "rolled_back")
        self.telemetry.event(item["request_id"], "applied", proposal_id=pid, path=item["path"])
        return self.store.proposal(pid, owner)

    def rollback(self, pid: str, owner: int, request_id: str | None = None) -> dict:
        item = self.store.proposal(pid, owner)
        if item["status"] != "applied" or item["kind"] != "edit":
            raise AgentError("Откат доступен только для применённой правки.")
        raw = self.vault.read(item["path"])
        if raw is None or digest(raw) != item["after_hash"]:
            raise Conflict("После правки файл изменился. Автоматический откат запрещён.")
        return self._insert(
            owner,
            request_id or item["request_id"],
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
            if item["kind"] == "rename":
                try:
                    package = self.store.rename_package(item["id"], item["owner"])
                    status = recover_rename_package(self.vault, package)
                except AgentError:
                    status = "failed"
            else:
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
            self.telemetry.event(
                item["request_id"], "recovered", proposal_id=item["id"], status=status
            )
