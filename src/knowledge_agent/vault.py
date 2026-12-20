import hashlib
import os
import stat
import uuid
from collections import Counter
from contextlib import suppress
from pathlib import Path, PurePosixPath

from .models import AgentError, Conflict
from .notes import ParsedNote, parse_note, resolve_wikilink
from .search import (
    PHRASE_BOOST,
    QueryTerm,
    bm25_term_score,
    contains_phrase,
    document_title_tokens,
    idf,
    normalize_term,
    parse_query_terms,
    tokenize,
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_path(path: str) -> tuple[str, ...]:
    p = PurePosixPath(path)
    if (
        not path
        or len(path) > 240
        or p.is_absolute()
        or str(p) != path
        or "\\" in path
        or any(ord(c) < 32 or ord(c) == 127 for c in path)
        or any(part in {"..", "."} or part.startswith(".") for part in p.parts)
        or p.suffix.lower() != ".md"
    ):
        raise AgentError("Разрешены только относительные .md-пути без скрытых компонентов.")
    return p.parts


class Vault:
    def __init__(self, root: Path, max_bytes: int = 262144):
        self.root = root
        self.max_bytes = max_bytes
        self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def close(self):
        os.close(self.fd)

    def _open_parent_fd(self, parts: tuple[str, ...], *, create: bool):
        """Open the parent directory through directory fds, never following links.

        Missing intermediate directories are created only when ``create`` is true
        (new-note creation). On failure, directories created by this call are
        removed again if they are still empty.
        """
        fd = os.dup(self.fd)
        created: list[str] = []
        ok = False
        try:
            for index, part in enumerate(parts[:-1]):
                try:
                    child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        return None
                    try:
                        os.mkdir(part, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                    except OSError as exc:
                        raise AgentError("Не удалось создать папку для заметки.") from exc
                    else:
                        created.append("/".join(parts[: index + 1]))
                        with suppress(OSError):
                            os.fsync(fd)
                    try:
                        child = os.open(
                            part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd
                        )
                    except OSError as exc:
                        raise AgentError("Путь недоступен; ссылки и не-папки запрещены.") from exc
                except OSError as exc:
                    raise AgentError("Путь недоступен; ссылки и не-папки запрещены.") from exc
                os.close(fd)
                fd = child
            result = (fd, parts[-1], created)
            fd = None
            ok = True
            return result
        finally:
            if fd is not None:
                os.close(fd)
            if created and not ok:
                self._remove_created_dirs(created)

    def missing_dirs(self, path: str) -> list[str]:
        """Relative parent directories that do not exist yet for a valid path."""
        parts = validate_path(path)
        fd = os.dup(self.fd)
        missing: list[str] = []
        try:
            for index, part in enumerate(parts[:-1]):
                try:
                    child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                except FileNotFoundError:
                    missing = [
                        "/".join(parts[:position]) for position in range(index + 1, len(parts))
                    ]
                    break
                except OSError as exc:
                    raise AgentError("Путь недоступен; ссылки и не-папки запрещены.") from exc
                os.close(fd)
                fd = child
            return missing
        finally:
            os.close(fd)

    def remove_empty_dirs(self, relative_paths: list[str]) -> None:
        for relative in reversed(relative_paths):
            parts = relative.split("/")
            fd = os.dup(self.fd)
            try:
                for part in parts[:-1]:
                    child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    os.close(fd)
                    fd = child
                os.rmdir(parts[-1], dir_fd=fd)
            except OSError:
                pass
            finally:
                os.close(fd)

    def _remove_created_dirs(self, created: list[str]) -> None:
        self.remove_empty_dirs(created)

    def _read_at(self, fd: int, name: str) -> bytes | None:
        try:
            file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise AgentError("Заметка недоступна или является символической ссылкой.") from exc
        try:
            info = os.fstat(file_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise AgentError("Разрешены только обычные файлы без жёстких ссылок.")
            if info.st_size > self.max_bytes:
                raise AgentError("Заметка превышает лимит размера.")
            data = b""
            while chunk := os.read(file_fd, min(65536, self.max_bytes + 1 - len(data))):
                data += chunk
                if len(data) > self.max_bytes:
                    raise AgentError("Заметка превышает лимит размера.")
            try:
                data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise AgentError("Заметка должна быть в UTF-8.") from exc
            return data
        finally:
            os.close(file_fd)

    def read(self, path: str) -> bytes | None:
        parts = validate_path(path)
        opened = self._open_parent_fd(parts, create=False)
        if opened is None:
            return None
        fd, name, _ = opened
        try:
            return self._read_at(fd, name)
        finally:
            os.close(fd)

    def write(self, path: str, data: bytes | None, expected: str | None):
        """Atomic visibility + optimistic version guard. Caller holds the process lock.

        Missing parent directories are created only for ``expected is None``
        (a new note), through directory fds with O_NOFOLLOW. A concurrent
        external editor is not part of this lock protocol; see SECURITY.md.
        """
        if data is not None and len(data) > self.max_bytes:
            raise AgentError("Новая заметка превышает лимит размера.")
        parts = validate_path(path)
        opened = self._open_parent_fd(parts, create=data is not None and expected is None)
        if opened is None:
            raise AgentError("Путь недоступен; ссылки и отсутствующие папки запрещены.")
        fd, name, created = opened
        success = False
        temp = f".agent-{uuid.uuid4().hex}.tmp"
        try:
            try:
                if data is not None:
                    out = os.open(
                        temp,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=fd,
                    )
                    with os.fdopen(out, "wb") as f:
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
                current = self._read_at(fd, name)
                if (digest(current) if current is not None else None) != expected:
                    raise Conflict("Файл изменился. Требуется новое предложение и подтверждение.")
                if data is None:
                    os.unlink(name, dir_fd=fd)
                elif expected is None:
                    # Atomic create-if-absent, so a newly created file cannot be overwritten.
                    os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                    os.unlink(temp, dir_fd=fd)
                else:
                    os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
                os.fsync(fd)
                success = True
            except FileExistsError as exc:
                raise Conflict("Файл уже существует. Требуется новое предложение.") from exc
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(temp, dir_fd=fd)
        finally:
            os.close(fd)
            if created and not success:
                self._remove_created_dirs(created)

    def paths(self):
        """Never follow symlink directories; skip hidden trees, bound scan size."""
        count = 0
        for base, dirs, files in os.walk(self.root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                if name.startswith(".") or not name.lower().endswith(".md"):
                    continue
                count += 1
                if count > 5000:
                    raise AgentError("База превышает лимит 5000 заметок.")
                yield (Path(base) / name).relative_to(self.root).as_posix()

    def list_paths(self, prefix: str = "") -> list[str]:
        """Return visible note paths, optionally under one directory or exact file."""
        value = prefix.strip()
        if value:
            if (
                "\\" in value
                or value.startswith("/")
                or any(ord(c) < 32 or ord(c) == 127 for c in value)
            ):
                raise AgentError("Недопустимый префикс пути.")
            parts = [part for part in value.split("/") if part]
            if any(part in {".", ".."} or part.startswith(".") for part in parts):
                raise AgentError("Разрешены только видимые пути внутри базы.")
            value = value if value.endswith(".md") else "/".join(parts) + "/"
        return [path for path in self.paths() if path.startswith(value)]

    def search(self, terms: list[str]) -> dict:
        normalized = []
        seen = set()
        for term in terms:
            value = normalize_term(term)
            if not value:
                continue
            if len(value) > 200:
                raise AgentError("Поисковый термин длиннее 200 символов.")
            if value not in seen:
                seen.add(value)
                normalized.append(value)
        if not normalized:
            raise AgentError("Поиску нужен хотя бы один непустой термин.")
        if len(normalized) > 20:
            raise AgentError("Слишком много поисковых терминов.")
        query_terms = parse_query_terms(normalized)
        query_stems = {token for term in query_terms for token in term.unique}
        documents = []
        df: Counter = Counter()
        skipped = 0
        readable = 0
        total_length = 0
        for path in self.paths():
            try:
                raw = self.read(path)
                if raw is None:
                    continue
                text = raw.decode("utf-8")
            except AgentError:
                skipped += 1
                continue
            readable += 1
            parsed = parse_note(text)
            doc_tokens = tokenize(parsed.body)
            path_tokens = tokenize(path)
            lines = parsed.body.splitlines()
            title_tokens = document_title_tokens(lines, path)
            meta_tokens = tokenize("\n".join([parsed.title or "", *parsed.aliases, *parsed.tags]))
            title_tokens = list(dict.fromkeys([*title_tokens, *meta_tokens]))
            total_length += len(doc_tokens)
            doc_tf = Counter(token for token in doc_tokens if token in query_stems)
            path_tf = Counter(token for token in path_tokens if token in query_stems)
            title_tf = Counter(token for token in title_tokens if token in query_stems)
            present = set(doc_tf) | set(path_tf) | set(title_tf)
            for token in present:
                df[token] += 1
            matched = [
                term
                for term in query_terms
                if term.matches(present, doc_tokens, path_tokens, title_tokens)
            ]
            if not matched:
                continue
            documents.append(
                {
                    "path": path,
                    "sha256": digest(raw),
                    "doc_len": len(doc_tokens),
                    "doc_tf": doc_tf,
                    "path_tf": path_tf,
                    "title_tf": title_tf,
                    "matched": matched,
                }
            )
        avg_len = total_length / readable if readable else 1.0
        results = []
        for item in documents:
            score = 0.0
            for term in item["matched"]:
                for token in term.unique:
                    score += bm25_term_score(
                        token=token,
                        doc_tf=item["doc_tf"],
                        path_tf=item["path_tf"],
                        title_tf=item["title_tf"],
                        doc_len=item["doc_len"],
                        avg_doc_len=avg_len,
                        doc_count=readable,
                        df=df,
                    )
                if len(term.tokens) >= 2:
                    score += PHRASE_BOOST * sum(idf(token, readable, df) for token in term.unique)
            results.append((score, item))
        results.sort(key=lambda pair: (-pair[0], pair[1]["path"]))
        top = results[:8]
        output = []
        for score, item in top:
            output.append(
                {
                    "path": item["path"],
                    "score": round(score, 6),
                    "sha256": item["sha256"],
                    "snippets": self._snippets(item["path"], item["sha256"], item["matched"]),
                }
            )
        return {
            "terms": normalized,
            "results": output,
            "matched": len(results),
            "skipped": skipped,
            "notice": "Лексический BM25-поиск с нормализацией и стеммингом по переданным "
            "терминам; отсутствие совпадений не доказывает отсутствие факта.",
        }

    def _snippets(
        self, path: str, expected_sha: str, terms: list[QueryTerm], limit: int = 3
    ) -> list[dict]:
        try:
            raw = self.read(path)
        except AgentError:
            return []
        if raw is None or digest(raw) != expected_sha:
            return []
        lines = raw.decode("utf-8").splitlines()
        snippets = []
        for number, line in enumerate(lines, 1):
            line_tokens = tokenize(line)
            if not any(
                contains_phrase(line_tokens, term.tokens)
                if len(term.tokens) >= 2
                else term.unique[0] in line_tokens
                for term in terms
            ):
                continue
            snippets.append({"line": number, "text": line[:500]})
            if len(snippets) >= limit:
                break
        return snippets

    def read_note_info(self, path: str) -> ParsedNote:
        raw = self.read(path)
        if raw is None:
            raise AgentError("Заметка не найдена.")
        return parse_note(raw.decode("utf-8"))

    def note_links(self, path: str) -> dict:
        parsed = self.read_note_info(path)
        paths = set(self.paths())
        links = []
        for link in parsed.links:
            resolved, status = resolve_wikilink(link.target, path, paths)
            links.append(
                {
                    "line": link.line,
                    "target": link.target,
                    "heading": link.heading,
                    "alias": link.alias,
                    "embed": link.embed,
                    "resolved": resolved,
                    "status": status,
                }
            )
        return {
            "path": path,
            "title": parsed.title,
            "tags": list(parsed.tags),
            "aliases": list(parsed.aliases),
            "status": parsed.status,
            "links": links,
            "errors": list(parsed.errors),
        }

    def backlinks(self, path: str) -> dict:
        raw = self.read(path)
        if raw is None:
            raise AgentError("Заметка не найдена.")
        paths = list(self.paths())
        path_set = set(paths)
        found = []
        skipped = 0
        for source in paths:
            try:
                source_raw = self.read(source)
                if source_raw is None:
                    continue
                parsed = parse_note(source_raw.decode("utf-8"))
            except AgentError:
                skipped += 1
                continue
            for link in parsed.links:
                resolved, status = resolve_wikilink(link.target, source, path_set)
                if status == "ok" and resolved == path:
                    found.append(
                        {
                            "path": source,
                            "line": link.line,
                            "heading": link.heading,
                            "alias": link.alias,
                            "embed": link.embed,
                        }
                    )
        found.sort(key=lambda item: (item["path"], item["line"]))
        return {"path": path, "backlinks": found, "skipped": skipped}

    def tags(self) -> dict:
        counts: Counter = Counter()
        total = 0
        skipped = 0
        for path in self.paths():
            try:
                raw = self.read(path)
                if raw is None:
                    continue
                parsed = parse_note(raw.decode("utf-8"))
            except AgentError:
                skipped += 1
                continue
            total += 1
            for tag in parsed.tags:
                counts[tag] += 1
        return {
            "tags": [
                {"tag": tag, "count": count}
                for tag, count in sorted(counts.items(), key=lambda pair: pair[0].casefold())
            ],
            "notes": total,
            "skipped": skipped,
        }

    def notes_with_tag(self, tag: str) -> dict:
        needle = tag.strip().lstrip("#").strip()
        if not needle:
            raise AgentError("Укажите тег.")
        key = needle.casefold()
        paths = []
        skipped = 0
        for path in self.paths():
            try:
                raw = self.read(path)
                if raw is None:
                    continue
                parsed = parse_note(raw.decode("utf-8"))
            except AgentError:
                skipped += 1
                continue
            if any(item.casefold() == key for item in parsed.tags):
                paths.append(path)
        return {"tag": needle, "paths": paths, "skipped": skipped}
