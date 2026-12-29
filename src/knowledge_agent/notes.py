"""Frontmatter, wikilinks and basic Markdown validation."""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import yaml

_LINK_RE = re.compile(r"(?<!\\)(!?)\[\[([^\[\]\n]+?)\]\]")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"(`+)([^`\n]*?)\1")


@dataclass(frozen=True)
class WikiLink:
    target: str
    heading: str | None
    alias: str | None
    line: int
    embed: bool = False


@dataclass(frozen=True)
class ParsedNote:
    frontmatter: dict[str, Any]
    body: str
    body_start_line: int
    title: str | None
    tags: tuple[str, ...]
    aliases: tuple[str, ...]
    status: str | None
    links: tuple[WikiLink, ...]
    errors: tuple[str, ...]


def _split_frontmatter(text: str) -> tuple[dict, str, int, str | None]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].lstrip("\ufeff").strip() != "---":
        return {}, text, 0, None
    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() in {"---", "..."}:
            closing = index
            break
    if closing is None:
        return {}, text, 0, "Frontmatter не закрыт: нет завершающей строки ---."
    raw = "".join(lines[1:closing])
    body = "".join(lines[closing + 1 :])
    try:
        data = yaml.safe_load(raw) if raw.strip() else {}
    except yaml.YAMLError:
        return {}, body, closing + 1, "Некорректный YAML во frontmatter."
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return {}, body, closing + 1, "Frontmatter должен быть YAML-словарём."
    return data, body, closing + 1, None


def _string_list(value: Any, field_name: str, errors: list[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        errors.append(f"Поле frontmatter «{field_name}» должно быть строкой или списком строк.")
        return ()
    result = []
    for item in values:
        if not isinstance(item, str):
            errors.append(f"Элементы frontmatter «{field_name}» должны быть строками.")
            continue
        cleaned = item.strip()
        if cleaned.startswith("#"):
            cleaned = cleaned[1:].strip()
        if cleaned:
            result.append(cleaned)
    return tuple(dict.fromkeys(result))


def _parse_links(body: str, start_line: int) -> tuple[tuple[WikiLink, ...], list[str]]:
    links = []
    errors = []
    fence = None
    for offset, line in enumerate(body.splitlines(), 1):
        marker = _FENCE_RE.match(line)
        if marker:
            value = marker.group(1)
            if fence is None:
                fence = value
            elif value[0] == fence[0] and len(value) >= len(fence):
                fence = None
            continue
        if fence is not None:
            continue
        cleaned = _INLINE_CODE_RE.sub(lambda match: " " * len(match.group(0)), line)
        for match in _LINK_RE.finditer(cleaned):
            embed = bool(match.group(1))
            inner = match.group(2)
            if "|" in inner:
                link_part, alias_part = inner.split("|", 1)
                alias = alias_part.strip() or None
            else:
                link_part, alias = inner, None
            target_part, has_heading, heading_part = link_part.partition("#")
            target = target_part.strip()
            heading = heading_part.strip() if has_heading and heading_part.strip() else None
            if not target:
                errors.append(f"Строка {start_line + offset - 1}: пустой wikilink [[{inner}]].")
                continue
            links.append(
                WikiLink(
                    target=target,
                    heading=heading,
                    alias=alias,
                    line=start_line + offset - 1,
                    embed=embed,
                )
            )
    return tuple(links), errors


def parse_note(text: str) -> ParsedNote:
    frontmatter, body, body_start_line, error = _split_frontmatter(text)
    errors = [error] if error else []
    tags = _string_list(frontmatter.get("tags"), "tags", errors)
    aliases = _string_list(frontmatter.get("aliases"), "aliases", errors)
    if "alias" in frontmatter:
        aliases = tuple(
            dict.fromkeys(aliases + _string_list(frontmatter.get("alias"), "alias", errors))
        )
    title_value = frontmatter.get("title")
    title = None
    if title_value is not None:
        if isinstance(title_value, (str, int, float)):
            title = str(title_value).strip() or None
        else:
            errors.append("Поле frontmatter «title» должно быть строкой.")
    if title is None:
        for line in body.splitlines():
            if line.startswith("# "):
                title = line[2:].strip() or None
                break
    status_value = frontmatter.get("status")
    status = None
    if status_value is not None:
        if isinstance(status_value, (str, int, float, bool)):
            status = str(status_value).strip() or None
        else:
            errors.append("Поле frontmatter «status» должно быть скалярным значением.")
    links, link_errors = _parse_links(body, body_start_line + 1)
    errors.extend(link_errors)
    return ParsedNote(
        frontmatter=frontmatter,
        body=body,
        body_start_line=body_start_line,
        title=title,
        tags=tags,
        aliases=aliases,
        status=status,
        links=links,
        errors=tuple(dict.fromkeys(errors)),
    )


def markdown_code_errors(text: str) -> list[str]:
    fence = None
    errors: list[str] = []
    for line in text.splitlines():
        marker = _FENCE_RE.match(line)
        if marker:
            value = marker.group(1)
            if fence is None:
                fence = value
            elif value[0] == fence[0] and len(value) >= len(fence):
                fence = None
            continue
        if fence is None and line.count("`") % 2:
            errors.append("Незакрытый inline-код (`).")
    if fence is not None:
        errors.append("Незакрытый блок кода (``` или ~~~).")
    return list(dict.fromkeys(errors))


def validate_note(text: str) -> list[str]:
    parsed = parse_note(text)
    errors = [*parsed.errors, *markdown_code_errors(text)]
    return list(dict.fromkeys(errors))


def _link_target_for_move(original_target: str, new_path: str, paths_after: set[str]) -> str:
    original = original_target.strip()
    keep_extension = original.lower().endswith(".md")
    new_name = PurePosixPath(new_path).name
    new_stem = new_name[:-3] if new_name.lower().endswith(".md") else new_name
    use_basename = "/" not in original
    if use_basename:
        matches = [
            path
            for path in paths_after
            if PurePosixPath(path).name.casefold() == new_name.casefold()
        ]
        if len(matches) != 1:
            use_basename = False
    if use_basename:
        value = new_stem
    else:
        value = new_path[:-3] if new_path.lower().endswith(".md") else new_path
    return value + ".md" if keep_extension else value


def _rewrite_line(
    line: str,
    source_path: str,
    old_path: str,
    new_path: str,
    paths_before: set[str],
    paths_after: set[str],
) -> str:
    inline_ranges = [(match.start(), match.end()) for match in _INLINE_CODE_RE.finditer(line)]
    pieces = []
    last = 0
    for match in _LINK_RE.finditer(line):
        if any(left <= match.start() < right for left, right in inline_ranges):
            continue
        inner = match.group(2)
        cut = len(inner)
        for separator in ("#", "|"):
            position = inner.find(separator)
            if position != -1:
                cut = min(cut, position)
        target = inner[:cut].strip()
        if not target:
            continue
        resolved, status = resolve_wikilink(target, source_path, paths_before)
        if status != "ok" or resolved != old_path:
            continue
        new_target = _link_target_for_move(target, new_path, paths_after)
        replacement = ("!" if match.group(1) else "") + "[[" + new_target + inner[cut:] + "]]"
        pieces.append(line[last : match.start()])
        pieces.append(replacement)
        last = match.end()
    if not pieces:
        return line
    pieces.append(line[last:])
    return "".join(pieces)


def rewrite_wikilinks(
    text: str,
    source_path: str,
    old_path: str,
    new_path: str,
    paths_before: set[str],
    paths_after: set[str],
) -> str:
    lines = text.splitlines(keepends=True)
    skip_frontmatter = 0
    if lines and lines[0].lstrip("\ufeff").strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() in {"---", "..."}:
                skip_frontmatter = index + 1
                break
    output = []
    fence = None
    for index, line in enumerate(lines):
        if index < skip_frontmatter:
            output.append(line)
            continue
        marker = _FENCE_RE.match(line)
        if marker:
            value = marker.group(1)
            if fence is None:
                fence = value
            elif value[0] == fence[0] and len(value) >= len(fence):
                fence = None
            output.append(line)
            continue
        if fence is not None:
            output.append(line)
            continue
        output.append(
            _rewrite_line(line, source_path, old_path, new_path, paths_before, paths_after)
        )
    return "".join(output)


def resolve_wikilink(target: str, source_path: str, paths: set[str]) -> tuple[str | None, str]:
    raw = target.strip().replace("\\", "/")
    if not raw or "\x00" in raw or raw.startswith(("http://", "https://")):
        return None, "missing"
    raw = raw.lstrip("/")
    parts = [part for part in raw.split("/") if part]
    if not parts or any(part in {".", ".."} for part in parts):
        return None, "missing"
    name = parts[-1]
    if not name.lower().endswith(".md"):
        name += ".md"
    candidate = "/".join([*parts[:-1], name])
    if candidate in paths:
        return candidate, "ok"
    parent = PurePosixPath(source_path).parent
    relative = (parent / candidate).as_posix()
    if relative in paths:
        return relative, "ok"
    suffix_matches = sorted(path for path in paths if path.endswith("/" + candidate))
    if suffix_matches:
        if len(suffix_matches) == 1:
            return suffix_matches[0], "ok"
        return None, "ambiguous"
    base = PurePosixPath(candidate).name
    matches = sorted(path for path in paths if PurePosixPath(path).name == base)
    if not matches:
        folded = base.casefold()
        matches = sorted(path for path in paths if PurePosixPath(path).name.casefold() == folded)
    if len(matches) == 1:
        return matches[0], "ok"
    if len(matches) > 1:
        return None, "ambiguous"
    lowered = {path.casefold(): path for path in paths}
    for key in (candidate.casefold(), relative.casefold()):
        if key in lowered:
            return lowered[key], "ok"
    return None, "missing"
