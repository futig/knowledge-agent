from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentError(Exception):
    """A safe, user-displayable domain error (never contains credentials)."""


class Conflict(AgentError):
    pass


def evidence_sha(
    evidence: list[dict],
    source_id: str,
    start_line: int,
    end_line: int,
    *,
    sha256: str | None = None,
) -> str | None:
    """Return a digest whose contiguous read ranges cover the citation, if any."""
    if start_line > end_line:
        return None
    by_sha: dict[str, list[tuple[int, int]]] = {}
    for item in evidence:
        if item.get("source_id") == source_id:
            by_sha.setdefault(item.get("sha256"), []).append((item["start_line"], item["end_line"]))
    for digest, ranges in by_sha.items():
        if not digest or (sha256 is not None and digest != sha256):
            continue
        cursor = start_line
        for left, right in sorted(ranges):
            if right < cursor:
                continue
            if left > cursor:
                break
            cursor = max(cursor, right + 1)
            if cursor > end_line:
                return digest
    return None


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Citation(StrictModel):
    source_id: str = Field(min_length=1, max_length=300)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class SourceRef(StrictModel):
    """File-level source for an answer; line ranges are optional and not needed."""

    source_id: str = Field(min_length=1, max_length=300)


class ProposalArgs(StrictModel):
    path: str = Field(min_length=1, max_length=240)
    operation: Literal["create", "append_section"]
    heading: str = Field(max_length=160)
    content: str = Field(min_length=1, max_length=12000)
    rationale: str = Field(min_length=1, max_length=1500)
    citations: list[Citation] = Field(min_length=1, max_length=12)


class LineEdit(StrictModel):
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=0)
    expected_text: str = Field(max_length=24000)
    replacement: str = Field(max_length=24000)


class PatchArgs(StrictModel):
    path: str = Field(min_length=1, max_length=240)
    edits: list[LineEdit] = Field(min_length=1, max_length=20)
    rationale: str = Field(min_length=1, max_length=1500)
    citations: list[Citation] = Field(min_length=1, max_length=12)
