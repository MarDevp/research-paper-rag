"""Grounded answer generation with Gemini: prompt, retries, latency, citation parsing."""

import logging
import re
import time
from collections.abc import Callable
from typing import Any

from google.genai import types
from tenacity import (
    RetryCallState,
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from rag.embeddings import _is_retryable, _with_server_hint
from rag.prompts import PROMPT_VERSION, REFUSAL_PHRASE, SYSTEM_PROMPT, build_user_prompt
from rag.schemas import Answer, RetrievedChunk

logger = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[(\d+)\]")
DEFAULT_TEMPERATURE = 0.2


def _normalize(text: str) -> str:
    """Lowercase, straighten curly apostrophes, trim spaces, quotes and markdown stars."""
    return text.replace("\u2019", "'").strip().strip("\"'`*").strip().casefold()


def is_refusal(answer: str) -> bool:
    """True if the answer is the refusal phrase (extra text after it is tolerated)."""
    return _normalize(answer).startswith(_normalize(REFUSAL_PHRASE))


def parse_citations(text: str, n_sources: int) -> list[int]:
    """Return the distinct ``[n]`` indices in order of appearance, keeping only 1..n_sources."""
    cited: list[int] = []
    for match in CITATION_RE.finditer(text):
        index = int(match.group(1))
        if 1 <= index <= n_sources and index not in cited:
            cited.append(index)
    return cited


def _empty_reason(response: Any) -> str:
    """Why a response has no text: the finish and block reasons reported by the API."""
    candidates = getattr(response, "candidates", None) or []
    finish = getattr(candidates[0], "finish_reason", None) if candidates else None
    block = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
    return (
        f"finish_reason={getattr(finish, 'name', finish)}, "
        f"block_reason={getattr(block, 'name', block)}"
    )


class Generator:
    """Answer a question from retrieved chunks, with citations and an explicit refusal."""

    def __init__(
        self,
        model: str,
        client: Any,
        temperature: float = DEFAULT_TEMPERATURE,
        max_attempts: int = 6,
        retry_wait: Callable[[RetryCallState], float] | None = None,
    ) -> None:
        self._model = model
        self._client = client
        self._temperature = temperature
        self._max_attempts = max_attempts
        self._retry_wait = _with_server_hint(
            retry_wait or wait_exponential(multiplier=2, min=2, max=60)
        )

    def generate(self, question: str, sources: list[RetrievedChunk]) -> Answer:
        """Build the prompt, call Gemini and return the answer with its metadata."""
        started = time.perf_counter()
        if sources:
            text = self._call(build_user_prompt(question, sources))
        else:
            text = REFUSAL_PHRASE  # nothing to ground an answer on: do not call the API
        latency_ms = (time.perf_counter() - started) * 1000

        cited = [] if is_refusal(text) else parse_citations(text, len(sources))
        return Answer(
            question=question,
            answer=text,
            sources=sources,
            cited_indices=cited,
            model=self._model,
            latency_ms=latency_ms,
            prompt_version=PROMPT_VERSION,
        )

    def _call(self, prompt: str) -> str:
        """One generation request with retry and exponential backoff on 429/5xx."""
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self._temperature,
        )
        for attempt in Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._retry_wait,
            retry=retry_if_exception(_is_retryable),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        ):
            with attempt:
                response = self._client.models.generate_content(
                    model=self._model, contents=prompt, config=config
                )
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError(f"Gemini returned an empty response ({_empty_reason(response)}).")
        return text
