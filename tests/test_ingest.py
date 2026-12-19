"""Tests for rag.ingest with a fake embedder and fake pages (no network, no PDFs)."""

from pathlib import Path

import pytest

from rag import ingest as ingest_module
from rag.ingest import ingest
from rag.schemas import Page
from rag.vectorstore import VectorStore


class FakeEmbedder:
    def __init__(self) -> None:
        self.api_calls = 0

    def embed_documents(self, texts):
        self.api_calls += 1
        return [[float(len(t)), float(sum(map(ord, t)) % 97 + 1), 1.0, 2.0] for t in texts]


def numbered_words(n: int) -> str:
    return " ".join(f"w{i:04d}" for i in range(n))


@pytest.fixture
def fake_pages(monkeypatch):
    pages = [
        Page(doc_id="1111.00001", title="A", page=1, text=numbered_words(60)),
        Page(doc_id="1111.00001", title="A", page=2, text=numbered_words(60)),
        Page(doc_id="2222.00002", title="B", page=1, text=numbered_words(60)),
    ]
    monkeypatch.setattr(ingest_module, "load_corpus", lambda *a, **k: pages)
    return pages


def run(store, embedder, reset=False):
    return ingest(
        raw_dir=Path("unused"),
        papers_csv=Path("unused.csv"),
        store=store,
        embedder=embedder,
        chunk_size=100,
        chunk_overlap=20,
        reset=reset,
    )


@pytest.fixture
def store(tmp_path):
    return VectorStore(str(tmp_path / "chroma"), "ingest_test")


def test_summary_matches_store(fake_pages, store):
    summary = run(store, FakeEmbedder())
    assert summary.docs == 2
    assert summary.pages == 3
    assert summary.chunks > 3
    assert summary.stored == summary.chunks == store.count()
    assert summary.api_calls >= 1


def test_second_run_is_idempotent(fake_pages, store):
    first = run(store, FakeEmbedder())
    second = run(store, FakeEmbedder())
    assert second.stored == first.stored


def test_reset_starts_from_empty(fake_pages, store):
    run(store, FakeEmbedder())
    summary = run(store, FakeEmbedder(), reset=True)
    assert summary.stored == summary.chunks


def test_empty_corpus_raises(monkeypatch, store):
    monkeypatch.setattr(ingest_module, "load_corpus", lambda *a, **k: [])
    with pytest.raises(RuntimeError):
        run(store, FakeEmbedder())
