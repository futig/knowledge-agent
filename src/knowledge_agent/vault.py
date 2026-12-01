import hashlib
import os
import stat
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath

from .models import AgentError, Conflict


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

    @contextmanager
    def parent(self, path: str):
        parts = validate_path(path)
        fd = os.dup(self.fd)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd, parts[-1]
        except OSError as exc:
            raise AgentError("Путь недоступен; ссылки и отсутствующие папки запрещены.") from exc
        finally:
            os.close(fd)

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
        with self.parent(path) as (fd, name):
            return self._read_at(fd, name)

    def write(self, path: str, data: bytes | None, expected: str | None):
        """Atomic visibility + optimistic version guard. Caller holds the process lock.

        A concurrent external editor is not part of this lock protocol; see SECURITY.md.
        """
        if data is not None and len(data) > self.max_bytes:
            raise AgentError("Новая заметка превышает лимит размера.")
        with self.parent(path) as (fd, name):
            temp = f".agent-{uuid.uuid4().hex}.tmp"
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
            except FileExistsError as exc:
                raise Conflict("Файл уже существует. Требуется новое предложение.") from exc
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(temp, dir_fd=fd)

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
            value = term.strip().casefold()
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
        results, skipped = [], 0
        for path in self.paths():
            try:
                raw = self.read(path)
                if raw is None:
                    continue
                lines = raw.decode("utf-8").splitlines()
            except AgentError:
                skipped += 1
                continue
            title_score = sum(5 for t in normalized if t in path.casefold())
            hits = [
                (i, line)
                for i, line in enumerate(lines, 1)
                if any(t in line.casefold() for t in normalized)
            ]
            score = title_score + len(hits)
            if score:
                results.append(
                    {
                        "path": path,
                        "score": score,
                        "sha256": digest(raw),
                        "snippets": [{"line": i, "text": s[:500]} for i, s in hits[:3]],
                    }
                )
        results.sort(key=lambda item: (-item["score"], item["path"]))
        return {
            "terms": normalized,
            "results": results[:8],
            "matched": len(results),
            "skipped": skipped,
            "notice": "Лексический поиск по переданным терминам; "
            "отсутствие совпадений не доказывает отсутствие факта.",
        }
