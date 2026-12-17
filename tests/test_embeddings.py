"""Tests for rag.embeddings. No network: a fake client is used."""

import zlib
from types import SimpleNamespace

import pytest
from tenacity import wait_none

from rag.embeddings import DOC_TASK, QUERY_TASK, GeminiEmbedder

DIM = 4


class FakeAPIError(Exception):
    """Mimics the SDK error: it has an HTTP status in ``code``."""

    def __init__(self, code: int) -> None:
        super().__init__(f"HTTP {code}")
        self.code = code


def fake_vector(text: str, dim: int) -> list[float]:
    base = zlib.crc32(text.encode("utf-8"))
    return [float(base + i) for i in range(dim)]


class FakeModels:
    def __init__(self, failures: list[int] | None = None) -> None:
        self.calls: list[dict] = []
        self.failures = list(failures or [])

    def embed_content(self, model, contents, config):
        self.calls.append(
            {
                "model": model,
                "contents": list(contents),
                "task_type": config.task_type,
                "dim": config.output_dimensionality,
            }
        )
        if self.failures:
            raise FakeAPIError(self.failures.pop(0))
        embeddings = [
            SimpleNamespace(values=fake_vector(t, config.output_dimensionality)) for t in contents
        ]
        return SimpleNamespace(embeddings=embeddings)


def make_embedder(tmp_path, models=None, **kwargs):
    models = models or FakeModels()
    embedder = GeminiEmbedder(
        client=SimpleNamespace(models=models),
        model="fake-model",
        dim=DIM,
        cache_path=tmp_path / "cache.sqlite",
        sleep_between_batches=0,
        retry_wait=wait_none(),
        **kwargs,
    )
    return embedder, models


def test_batching_and_order(tmp_path):
    texts = [f"text {i}" for i in range(250)]
    embedder, models = make_embedder(tmp_path)
    vectors = embedder.embed_documents(texts)
    assert [len(c["contents"]) for c in models.calls] == [100, 100, 50]
    assert vectors == [fake_vector(t, DIM) for t in texts]
    assert all(len(v) == DIM for v in vectors)


def test_cache_hit_makes_no_api_call(tmp_path):
    embedder, models = make_embedder(tmp_path)
    first = embedder.embed_documents(["a", "b", "c"])
    assert len(models.calls) == 1
    second = embedder.embed_documents(["a", "b", "c"])
    assert second == first
    assert len(models.calls) == 1


def test_cache_persists_across_instances(tmp_path):
    embedder1, _ = make_embedder(tmp_path)
    first = embedder1.embed_documents(["a", "b"])
    embedder2, models2 = make_embedder(tmp_path)
    assert embedder2.embed_documents(["a", "b"]) == first
    assert models2.calls == []
    assert embedder2.api_calls == 0


def test_only_missing_texts_are_requested(tmp_path):
    embedder, models = make_embedder(tmp_path)
    embedder.embed_documents(["a", "b"])
    embedder.embed_documents(["a", "b", "c"])
    assert models.calls[1]["contents"] == ["c"]


def test_duplicate_texts_are_sent_once(tmp_path):
    embedder, models = make_embedder(tmp_path)
    vectors = embedder.embed_documents(["a", "a"])
    assert models.calls[0]["contents"] == ["a"]
    assert vectors[0] == vectors[1]


def test_task_types_and_dimension(tmp_path):
    embedder, models = make_embedder(tmp_path)
    embedder.embed_documents(["same text"])
    embedder.embed_query("same text")  # different task type = different cache key
    assert [c["task_type"] for c in models.calls] == [DOC_TASK, QUERY_TASK]
    assert all(c["dim"] == DIM for c in models.calls)


def test_retry_then_success(tmp_path):
    embedder, models = make_embedder(tmp_path, FakeModels(failures=[429, 503]))
    vectors = embedder.embed_documents(["a"])
    assert len(models.calls) == 3
    assert vectors == [fake_vector("a", DIM)]


def test_retry_gives_up_after_max_attempts(tmp_path):
    models = FakeModels(failures=[429] * 10)
    embedder, _ = make_embedder(tmp_path, models, max_attempts=3)
    with pytest.raises(FakeAPIError):
        embedder.embed_documents(["a"])
    assert len(models.calls) == 3


def test_non_retryable_error_fails_immediately(tmp_path):
    models = FakeModels(failures=[400])
    embedder, _ = make_embedder(tmp_path, models)
    with pytest.raises(FakeAPIError):
        embedder.embed_documents(["a"])
    assert len(models.calls) == 1


def test_empty_input(tmp_path):
    embedder, models = make_embedder(tmp_path)
    assert embedder.embed_documents([]) == []
    assert models.calls == []
