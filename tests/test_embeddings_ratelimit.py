"""Tests for the proactive throttle and the server retry hint (no network, no real sleeping)."""

import pytest

from rag.embeddings import MAX_SERVER_HINT, GeminiEmbedder, _server_hint


class FakeClock:
    """A clock whose sleep() just moves time forward."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeModels:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def embed_content(self, model, contents, config):
        self.batch_sizes.append(len(contents))
        embeddings = [type("E", (), {"values": [1.0, 2.0]})() for _ in contents]
        return type("R", (), {"embeddings": embeddings})()


def make_embedder(tmp_path, clock, models, **kwargs):
    client = type("C", (), {"models": models})()
    return GeminiEmbedder(
        client=client,
        model="fake",
        dim=2,
        cache_path=tmp_path / "cache.sqlite",
        sleep_between_batches=0,
        clock=clock,
        sleeper=clock.sleep,
        **kwargs,
    )


def test_throttle_waits_when_window_is_full(tmp_path):
    clock, models = FakeClock(), FakeModels()
    embedder = make_embedder(tmp_path, clock, models, batch_size=5, max_texts_per_minute=10)
    embedder.embed_documents([f"text {i}" for i in range(20)])
    assert models.batch_sizes == [5, 5, 5, 5]
    assert clock.sleeps == [pytest.approx(60.5)]


def test_batch_size_is_capped_by_the_limit(tmp_path):
    clock, models = FakeClock(), FakeModels()
    embedder = make_embedder(tmp_path, clock, models, batch_size=100, max_texts_per_minute=10)
    embedder.embed_documents([f"text {i}" for i in range(25)])
    assert max(models.batch_sizes) <= 10


def test_no_throttle_by_default(tmp_path):
    clock, models = FakeClock(), FakeModels()
    embedder = make_embedder(tmp_path, clock, models)
    embedder.embed_documents([f"text {i}" for i in range(150)])
    assert models.batch_sizes == [100, 50]
    assert clock.sleeps == []


def test_server_hint_is_parsed():
    message = "429 RESOURCE_EXHAUSTED. Please retry in 58.675915886s."
    assert _server_hint(Exception(message)) == pytest.approx(59.675915886)


def test_server_hint_absent_gives_zero():
    assert _server_hint(Exception("HTTP 429")) == 0.0


def test_server_hint_is_capped():
    assert _server_hint(Exception("Please retry in 9999s.")) == MAX_SERVER_HINT
