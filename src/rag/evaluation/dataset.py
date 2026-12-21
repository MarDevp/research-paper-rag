"""Evaluation dataset: item schema and JSONL loader (PROJECT_GUIDE.md, section 3.5)."""

import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

QuestionType = Literal["factual", "explanatory", "unanswerable"]

# Questions are asked without the source chunk in view, so they must stand alone.
FORBIDDEN_PHRASES = (
    "the text",
    "the passage",
    "the context",
    "according to the above",
    "the above",
    "this text",
    "this passage",
    "the excerpt",
)
_FORBIDDEN_RE = re.compile(
    "|".join(rf"\b{re.escape(phrase)}\b" for phrase in FORBIDDEN_PHRASES),
    re.IGNORECASE,
)


class EvalItem(BaseModel):
    """One evaluation question. Retrieval ground truth is (doc_id, pages)."""

    model_config = ConfigDict(extra="forbid")  # a typo in a key fails loudly

    id: str
    question: str
    reference_answer: str
    doc_id: str | None
    pages: list[int]
    question_type: QuestionType
    reviewed: bool

    @field_validator("id")
    @classmethod
    def _id_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("id is empty")
        return value.strip()

    @field_validator("question")
    @classmethod
    def _question_is_standalone(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question is empty")
        match = _FORBIDDEN_RE.search(value)
        if match:
            raise ValueError(
                f'question refers to a source text ("{match.group(0)}"): '
                "rewrite it so it stands alone"
            )
        return value

    @field_validator("pages")
    @classmethod
    def _pages_are_one_based(cls, value: list[int]) -> list[int]:
        if any(page < 1 for page in value):
            raise ValueError("pages are 1-based: every page must be >= 1")
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.question_type == "unanswerable":
            if self.reference_answer or self.doc_id is not None or self.pages:
                raise ValueError(
                    'unanswerable items need reference_answer "", doc_id null and pages []'
                )
        else:
            if not self.doc_id:
                raise ValueError("answerable items need a doc_id")
            if not self.pages:
                raise ValueError("answerable items need at least one page")
            if not self.reference_answer.strip():
                raise ValueError("answerable items need a reference_answer")
        return self


def _short_errors(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        where = ".".join(str(part) for part in error["loc"]) or "item"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)


def load_dataset(path: Path) -> list[EvalItem]:
    """Read a JSONL file and validate every line. Raises ValueError naming the bad line."""
    path = Path(path)
    items: list[EvalItem] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = EvalItem.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"{path.name}, line {line_number}: {_short_errors(exc)}") from exc
            if item.id in seen:
                raise ValueError(f"{path.name}, line {line_number}: duplicate id {item.id!r}")
            seen.add(item.id)
            items.append(item)
    return items
