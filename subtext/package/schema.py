"""Task package schema (gate G7). Every row in tasks.jsonl / blind/questions.jsonl must validate."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

AnswerType = Literal["number", "set", "bool", "enum", "date"]


class CaptureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: Literal["clean", "scan", "fax", "phone", "fold", "lowlight", "crop"]
    strength: float
    seed: int


class Gate(BaseModel):
    ok: bool
    detail: list[str] = []


class Task(BaseModel):
    """One question about one captured claim file. Contains the answer: lives in the private tasks.jsonl."""

    model_config = ConfigDict(extra="forbid")
    id: str
    file_id: str
    family: str
    variant: str
    capture: CaptureSpec
    pages: list[str]
    template: str
    question: str
    answer_type: AnswerType
    answer: str
    original_answer: str  # solver answer before any G4 relabel
    relabelled: bool
    options: list[str]
    reasoning: str
    channels: list[str]
    pack: str
    pack_sha: str
    trace: list[str]
    survival: dict[str, float]
    gates: dict[str, Gate]


class BlindQuestion(BaseModel):
    """What a model under test sees: no answer, no trace, no gate info."""

    model_config = ConfigDict(extra="forbid")
    id: str
    pages: list[str]
    question: str
    answer_type: AnswerType
    options: list[str]
