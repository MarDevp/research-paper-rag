"""Gemini embeddings with batching, retries and a SQLite disk cache."""

import hashlib
import json
import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

logger = logging.getLogger(__name__)

DOC_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"
MAX_BATCH_SIZE = 100
DEFAULT_CACHE_PATH = Path("data/cache/embeddings.sqlite")


def make_client(api_key: str) -> genai.Client:
    """Create the Gemini client."""
    return genai.Client(api_key=api_key)


def _is_retryable(exc: BaseException) -> bool:
    """Retry on rate limits (429) and server errors (5xx) only."""
    code = getattr(exc, "code", None)
    return code == 429 or (isinstance(code, int) and code >= 500)


class GeminiEmbedder:
    """Embed texts with Gemini: batched, retried and cached on disk."""

    def __init__(
        self,
        client: Any,
        model: str,
        dim: int,
        cache_path: Path = DEFAULT_CACHE_PATH,
        batch_size: int = MAX_BATCH_SIZE,
        sleep_between_batches: float = 0.5,
        max_attempts: int = 5,
        retry_wait: wait_base | None = None,
    ) -> None:
        if not 1 <= batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
        self._client = client
        self._model = model
        self._dim = dim
        self._cache_path = Path(cache_path)
        self._batch_size = batch_size
        self._sleep = sleep_between_batches
        self._max_attempts = max_attempts
        self._retry_wait = retry_wait or wait_exponential(multiplier=2, min=2, max=60)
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

    def _request(self, texts: list[str], task_type: str) -> list[list[float]]:
        """One API request with retry and exponential backoff."""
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
