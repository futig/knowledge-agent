from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentError(Exception):
    """A safe, user-displayable domain error (never contains credentials)."""


class Conflict(AgentError):
    pass


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(StrictModel):
    query: str = Field(min_length=1, max_length=200)


class ReadArgs(StrictModel):
    path: str = Field(min_length=1, max_length=240)
    start_line: int = Field(ge=1)


class Citation(StrictModel):
    source_id: str = Field(min_length=1, max_length=300)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class ProposalArgs(StrictModel):
    path: str = Field(min_length=1, max_length=240)
    operation: Literal["create", "append_section"]
    heading: str = Field(max_length=160)
    content: str = Field(min_length=1, max_length=12000)
    rationale: str = Field(min_length=1, max_length=1500)
    citations: list[Citation] = Field(min_length=1, max_length=12)


class AnswerArgs(StrictModel):
    answer: str = Field(min_length=1, max_length=16000)
    citations: list[Citation] = Field(max_length=20)
    insufficient_evidence: bool
    clarification: bool
