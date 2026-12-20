"""Multi-file rename/move package with wikilink rewriting and recovery."""

import difflib
import hashlib
import logging

from .models import AgentError, Conflict
from .notes import parse_note, resolve_wikilink, rewrite_wikilinks, validate_note
from .vault import Vault, validate_path

LOG = logging.getLogger(__name__)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _diff(before: str, after: str, from_path: str, to_path: str) -> str:
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="a/" + from_path,
            tofile="b/" + to_path,
        )
    )


def build_rename_package(vault: Vault, old_path: str, new_path: str) -> dict:
    validate_path(old_path)
    validate_path(new_path)
    if old_path == new_path:
        raise AgentError("Старый и новый путь совпадают.")
    old_raw = vault.read(old_path)
    if old_raw is None:
        raise AgentError("Заметка не найдена.")
    if vault.read(new_path) is not None:
        raise AgentError("Новая заметка уже существует; выберите другой путь.")
    new_missing_dirs = vault.missing_dirs(new_path)
    paths_before = set(vault.paths())
    if old_path not in paths_before:
        raise AgentError("Заметка не найдена.")
    paths_after = (paths_before - {old_path}) | {new_path}
    old_text = old_raw.decode("utf-8")
    new_text = rewrite_wikilinks(old_text, old_path, old_path, new_path, paths_before, paths_after)
    errors = validate_note(new_text)
    if errors:
        raise AgentError(f"Проверка заметки {new_path} не пройдена: " + "; ".join(errors[:3]))
    updates = []
    skipped = 0
    for source in sorted(paths_before):
        if source == old_path:
            continue
        try:
            raw = vault.read(source)
            if raw is None:
                continue
            text = raw.decode("utf-8")
        except AgentError:
            skipped += 1
            continue
        if "[[" not in text:
            continue
        parsed = parse_note(text)
        relevant = False
        for link in parsed.links:
            resolved, status = resolve_wikilink(link.target, source, paths_before)
            if status == "ok" and resolved == old_path:
                relevant = True
                break
        if not relevant:
            continue
        after = rewrite_wikilinks(text, source, old_path, new_path, paths_before, paths_after)
        if after == text:
            continue
        errors = validate_note(after)
        if errors:
            raise AgentError(f"Проверка заметки {source} не пройдена: " + "; ".join(errors[:3]))
        updates.append(
            {
                "path": source,
                "before_text": text,
                "after_text": after,
                "base_hash": digest(raw),
                "after_hash": digest(after.encode()),
            }
        )
    return {
        "old_path": old_path,
        "new_path": new_path,
        "old_text": old_text,
        "new_text": new_text,
        "old_hash": digest(old_raw),
        "new_hash": digest(new_text.encode()),
        "updates": updates,
        "skipped": skipped,
        "new_missing_dirs": new_missing_dirs,
    }


def rename_preview(package: dict) -> str:
    updates = package["updates"]
    lines = [
        f"Переименование: {package['old_path']} → {package['new_path']}",
        f"Обновляемых заметок: {len(updates)}",
    ]
    if package.get("skipped"):
        lines.append(f"Пропущено при сканировании: {package['skipped']}")
    lines.append("")
    if package["old_text"] == package["new_text"]:
        lines.append("Содержимое перемещаемой заметки не меняется.")
    else:
        lines.append("Изменения в перемещаемой заметке:")
        lines.append(
            _diff(
                package["old_text"],
                package["new_text"],
                package["old_path"],
                package["new_path"],
            )
        )
    for update in updates:
        lines.append("")
        lines.append(f"Обновление ссылок: {update['path']}")
        lines.append(
            _diff(update["before_text"], update["after_text"], update["path"], update["path"])
        )
    return "\n".join(lines).rstrip() + "\n"


def _restore_before(vault: Vault, package: dict) -> bool:
    ok = True
    new_path = package["new_path"]
    try:
        raw = vault.read(new_path)
        if raw is not None:
            if digest(raw) == package["new_hash"]:
                vault.write(new_path, None, package["new_hash"])
            else:
                ok = False
    except Exception:
        ok = False
    for update in reversed(package["updates"]):
        try:
            raw = vault.read(update["path"])
            if raw is None:
                ok = False
                continue
            current = digest(raw)
            if current == update["after_hash"]:
                vault.write(
                    update["path"],
                    update["before_text"].encode("utf-8"),
                    update["after_hash"],
                )
            elif current != update["base_hash"]:
                ok = False
        except Exception:
            ok = False
    try:
        raw = vault.read(package["old_path"])
        if raw is None:
            vault.write(package["old_path"], package["old_text"].encode("utf-8"), None)
        elif digest(raw) != package["old_hash"]:
            ok = False
    except Exception:
        ok = False
    if package.get("new_missing_dirs"):
        vault.remove_empty_dirs(package["new_missing_dirs"])
    return ok


def apply_rename_package(vault: Vault, package: dict) -> None:
    old_path = package["old_path"]
    new_path = package["new_path"]
    old_raw = vault.read(old_path)
    if old_raw is None or digest(old_raw) != package["old_hash"]:
        raise Conflict("Исходная заметка изменилась или отсутствует.")
    if vault.read(new_path) is not None:
        raise Conflict("Новая заметка уже существует; переименование не применено.")
    for update in package["updates"]:
        raw = vault.read(update["path"])
        if raw is None or digest(raw) != update["base_hash"]:
            raise Conflict(f"Заметка {update['path']} изменилась; переименование не применено.")
    try:
        vault.write(new_path, package["new_text"].encode("utf-8"), None)
        for update in package["updates"]:
            vault.write(
                update["path"],
                update["after_text"].encode("utf-8"),
                update["base_hash"],
            )
        vault.write(old_path, None, package["old_hash"])
    except Exception as exc:
        if not _restore_before(vault, package):
            LOG.warning("Rename rollback incomplete")
        if isinstance(exc, (Conflict, AgentError)):
            raise
        raise AgentError("Переименование не применено из-за ошибки записи.") from exc


def recover_rename_package(vault: Vault, package: dict) -> str:
    try:
        old_raw = vault.read(package["old_path"])
        new_raw = vault.read(package["new_path"])
        if old_raw is None and new_raw is not None and digest(new_raw) == package["new_hash"]:
            complete = True
            for update in package["updates"]:
                raw = vault.read(update["path"])
                if raw is None or digest(raw) != update["after_hash"]:
                    complete = False
                    break
            if complete:
                return "applied"
        return "stale" if _restore_before(vault, package) else "failed"
    except Exception:
        return "failed"
