"""LLM-as-judge (faithfulness, correctness) and LLM-free answer metrics (Step 5.1)."""

import hashlib
import json
import logging
import math
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from google.genai import types
from pydantic import BaseModel
from tenacity import (
    RetryCallState,
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from rag.embeddings import _is_retryable, _with_server_hint
from rag.generator import is_refusal
from rag.prompts import (
    CORRECTNESS_SYSTEM_PROMPT,
    CORRECTNESS_TEMPLATE,
    FAITHFULNESS_SYSTEM_PROMPT,
    FAITHFULNESS_TEMPLATE,
    JUDGE_PROMPT_VERSION,
)
from rag.schemas import Answer, RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_CACHE_PATH = Path("data/cache/judge.sqlite")
MIN_SCORE, MAX_SCORE = 1, 5
# Also matches "[1, 3]": the prompt forbids it, but its numbers must still be checked.
_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class JudgeError(RuntimeError):
    """The judge gave no usable verdict after all attempts."""


class JudgeResult(BaseModel):
    """One verdict."""

    score: int
    reasoning: str


class _JudgeSchema(BaseModel):
    """Response schema sent to Gemini. Reasoning comes first so it precedes the score."""

    reasoning: str
    score: int


def parse_verdict(text: str) -> JudgeResult:
    """Parse the judge's JSON and clamp the score to 1..5. Raises ValueError if unusable."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    data = json.loads(cleaned)  # JSONDecodeError is a ValueError
    if not isinstance(data, dict):
        raise ValueError("verdict is not a JSON object")
    raw = data.get("score")
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
        raise ValueError(f"score is missing or not a number: {raw!r}")
    reasoning = data.get("reasoning")
    if not isinstance(reasoning, str):
        raise ValueError("reasoning is missing or not a string")
    score = min(MAX_SCORE, max(MIN_SCORE, round(raw)))
    return JudgeResult(score=score, reasoning=reasoning.strip())


def context_blocks(sources: list[RetrievedChunk]) -> list[str]:
    """Contexts for the faithfulness judge, with the title and page the generator saw."""
    return [f"({s.chunk.title}, p.{s.chunk.page})\n{s.chunk.text}" for s in sources]


class Judge:
    """Score answers with Gemini (JSON mode, temperature 0), cached on disk."""

    def __init__(
        self,
        model: str,
        client: Any,
        cache_path: Path = DEFAULT_CACHE_PATH,
        max_attempts: int = 6,
        parse_attempts: int = 3,
        retry_wait: Callable[[RetryCallState], float] | None = None,
    ) -> None:
        if parse_attempts < 1:
            raise ValueError("parse_attempts must be >= 1")
        self._model = model
        self._client = client
        self._cache_path = Path(cache_path)
        self._max_attempts = max_attempts
        self._parse_attempts = parse_attempts
        self._retry_wait = _with_server_hint(
            retry_wait or wait_exponential(multiplier=2, min=2, max=60)
        )
        self.api_calls = 0
        self._init_cache()

    # ---- public API -------------------------------------------------------

    def judge_faithfulness(self, question: str, answer: str, contexts: list[str]) -> JudgeResult:
        """Is every claim of the answer supported by the retrieved contexts?"""
        context = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(contexts, start=1))
        prompt = FAITHFULNESS_TEMPLATE.format(question=question, context=context, answer=answer)
        return self._judge(FAITHFULNESS_SYSTEM_PROMPT, prompt)

    def judge_correctness(self, question: str, reference_answer: str, answer: str) -> JudgeResult:
        """Does the answer match the reference answer in substance?"""
        prompt = CORRECTNESS_TEMPLATE.format(
            question=question, reference_answer=reference_answer, answer=answer
        )
        return self._judge(CORRECTNESS_SYSTEM_PROMPT, prompt)

    # ---- internals --------------------------------------------------------

    def _judge(self, system: str, prompt: str) -> JudgeResult:
        key = self._key(system, prompt)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        error: ValueError | None = None
        for attempt in range(1, self._parse_attempts + 1):
            text = self._call(system, prompt)
            try:
                result = parse_verdict(text)
            except ValueError as exc:
                error = exc
                logger.warning("Unusable judge reply (attempt %d): %s", attempt, exc)
                continue
            self._cache_put(key, result)
            return result
        # Never invent a score: it would silently distort the averages.
        raise JudgeError(f"No usable verdict after {self._parse_attempts} attempts: {error}")

    def _call(self, system: str, prompt: str) -> str:
        """One request with retry and exponential backoff on 429/5xx."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=_JudgeSchema,
        )
        for attempt in Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._retry_wait,
            retry=retry_if_exception(_is_retryable),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        ):
            with attempt:
                self.api_calls += 1
                response = self._client.models.generate_content(
                    model=self._model, contents=prompt, config=config
                )
        return response.text or ""

    def _key(self, system: str, prompt: str) -> str:
        raw = json.dumps([self._model, JUDGE_PROMPT_VERSION, system, prompt])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # ---- SQLite cache -----------------------------------------------------

    def _init_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._cache_path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS verdicts (key TEXT PRIMARY KEY, result TEXT NOT NULL)"
            )

    def _cache_get(self, key: str) -> JudgeResult | None:
        with closing(sqlite3.connect(self._cache_path)) as conn:
            row = conn.execute("SELECT result FROM verdicts WHERE key = ?", (key,)).fetchone()
        return None if row is None else JudgeResult.model_validate_json(row[0])

    def _cache_put(self, key: str, result: JudgeResult) -> None:
        with closing(sqlite3.connect(self._cache_path)) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO verdicts (key, result) VALUES (?, ?)",
                (key, result.model_dump_json()),
            )


# ---- metrics without an LLM -------------------------------------------------


def has_valid_citations(answer: Answer) -> bool:
    """True if the answer cites at least once and every cited number is an existing source."""
    numbers = [
        int(number)
        for group in _CITATION_GROUP_RE.findall(answer.answer)
        for number in group.split(",")
    ]
    return bool(numbers) and all(1 <= n <= len(answer.sources) for n in numbers)


def citation_validity_rate(answers: list[Answer]) -> float | None:
    """Share of non-refusal answers with valid citations; None if there are none."""
    answered = [a for a in answers if not is_refusal(a.answer)]
    if not answered:
        return None
    return sum(has_valid_citations(a) for a in answered) / len(answered)


def abstention_accuracy(unanswerable: list[Answer]) -> float | None:
    """Share of unanswerable questions that were refused; None if the list is empty."""
    if not unanswerable:
        return None
    return sum(is_refusal(a.answer) for a in unanswerable) / len(unanswerable)


def over_refusal_rate(answerable: list[Answer]) -> float | None:
    """Share of answerable questions that were wrongly refused; None if the list is empty."""
    if not answerable:
        return None
    return sum(is_refusal(a.answer) for a in answerable) / len(answerable)
