"""Gemini embeddings with batching, retries, throttling and a SQLite disk cache."""

import hashlib
import json
import logging
import re
import sqlite3
import time
from collections import deque
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from tenacity import (
    RetryCallState,
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

DOC_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"
MAX_BATCH_SIZE = 100
DEFAULT_CACHE_PATH = Path("data/cache/embeddings.sqlite")
WINDOW_SECONDS = 60.0
MAX_SERVER_HINT = 120.0


def make_client(api_key: str) -> genai.Client:
    """Create the Gemini client."""
    return genai.Client(api_key=api_key)


def _is_retryable(exc: BaseException) -> bool:
    """Retry on rate limits (429) and server errors (5xx) only."""
    code = getattr(exc, "code", None)
    return code == 429 or (isinstance(code, int) and code >= 500)


def _server_hint(exc: BaseException) -> float:
    """Seconds the API asked us to wait ("Please retry in 58.6s"), or 0."""
    match = re.search(r"retry in ([\d.]+)s", str(exc))
    if match is None:
        return 0.0
    return min(float(match.group(1)) + 1.0, MAX_SERVER_HINT)


def _with_server_hint(
    base: Callable[[RetryCallState], float],
) -> Callable[[RetryCallState], float]:
    """Wait for whichever is longer: our backoff or the server's hint."""

    def wait(retry_state: RetryCallState) -> float:
        delay = base(retry_state)
        outcome = retry_state.outcome
        exc = outcome.exception() if outcome is not None else None
        hint = _server_hint(exc) if exc is not None else 0.0
        return max(delay, hint)

    return wait


class GeminiEmbedder:
    """Embed texts with Gemini: batched, throttled, retried and cached on disk."""

    def __init__(
        self,
        client: Any,
        model: str,
        dim: int,
        cache_path: Path = DEFAULT_CACHE_PATH,
        batch_size: int = MAX_BATCH_SIZE,
        sleep_between_batches: float = 0.5,
        max_attempts: int = 6,
        retry_wait: Callable[[RetryCallState], float] | None = None,
        max_texts_per_minute: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not 1 <= batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
        if max_texts_per_minute is not None:
            if max_texts_per_minute < 1:
                raise ValueError("max_texts_per_minute must be >= 1")
            batch_size = min(batch_size, max_texts_per_minute)
        self._client = client
        self._model = model
        self._dim = dim
        self._cache_path = Path(cache_path)
        self._batch_size = batch_size
        self._sleep = sleep_between_batches
        self._max_attempts = max_attempts
        self._retry_wait = _with_server_hint(
            retry_wait or wait_exponential(multiplier=2, min=2, max=60)
        )
        self._max_per_minute = max_texts_per_minute
        self._clock = clock
        self._sleeper = sleeper
        self._sent: deque[tuple[float, int]] = deque()  # (time, texts) per request
        self.api_calls = 0  # number of requests sent to the API (for logging)
        self._init_cache()

    # ---- public API -------------------------------------------------------

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks (task type RETRIEVAL_DOCUMENT)."""
        return self._embed(texts, DOC_TASK)

    def embed_query(self, text: str) -> list[float]:
        """Embed a question (task type RETRIEVAL_QUERY)."""
        return self._embed([text], QUERY_TASK)[0]

    # ---- internals --------------------------------------------------------

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        keys = [self._key(task_type, t) for t in texts]
        vectors = self._cache_get(keys)

        # Unique texts that are not cached yet, in their original order.
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in vectors and key not in missing:
                missing[key] = text
        items = list(missing.items())
        logger.info(
            "Embedding %d texts (%d cached, %d to request)",
            len(texts),
            len(texts) - len(items),
            len(items),
        )

        for start in range(0, len(items), self._batch_size):
            batch = items[start : start + self._batch_size]
            new_vectors = self._request([text for _, text in batch], task_type)
            new = {key: vec for (key, _), vec in zip(batch, new_vectors, strict=True)}
            self._cache_put(new)
            vectors.update(new)
            if self._sleep > 0 and start + self._batch_size < len(items):
                time.sleep(self._sleep)

        return [vectors[key] for key in keys]

    def _throttle(self, n_texts: int) -> None:
        """Wait until sending ``n_texts`` keeps us under the per-minute limit."""
        limit = self._max_per_minute
        if limit is None:
            return
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0][0] >= WINDOW_SECONDS:
                self._sent.popleft()
            used = sum(count for _, count in self._sent)
            if used + n_texts <= limit:
                break
            wait = WINDOW_SECONDS - (now - self._sent[0][0]) + 0.5
            logger.warning("Rate limit: waiting %.0fs to stay under %d texts/minute", wait, limit)
            self._sleeper(wait)
        self._sent.append((self._clock(), n_texts))

    def _request(self, texts: list[str], task_type: str) -> list[list[float]]:
        """One API request with throttling, retry and exponential backoff."""
        self._throttle(len(texts))
        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self._dim)
        for attempt in Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._retry_wait,
            retry=retry_if_exception(_is_retryable),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        ):
            with attempt:
                self.api_calls += 1
                response = self._client.models.embed_content(
                    model=self._model, contents=texts, config=config
                )
        vectors = [list(e.values) for e in response.embeddings]
        if len(vectors) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
        return vectors

    def _key(self, task_type: str, text: str) -> str:
        raw = f"{self._model}|{task_type}|{self._dim}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # ---- SQLite cache -----------------------------------------------------

    def _init_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._cache_path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector TEXT NOT NULL)"
            )

    def _cache_get(self, keys: list[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        with closing(sqlite3.connect(self._cache_path)) as conn:
            for key in set(keys):
                row = conn.execute("SELECT vector FROM embeddings WHERE key = ?", (key,)).fetchone()
                if row is not None:
                    found[key] = json.loads(row[0])
        return found

    def _cache_put(self, items: dict[str, list[float]]) -> None:
        rows = [(key, json.dumps(vec)) for key, vec in items.items()]
        with closing(sqlite3.connect(self._cache_path)) as conn, conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                rows,
            )
