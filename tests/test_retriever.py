"""Retriever tests: fake embedder and fake store, no network, no Chroma."""

import pytest

from rag.retriever import Retriever
from rag.schemas import Chunk, RetrievedChunk


def _hit(index: int, score: float) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"1706.03762_p1_c{index}",
        doc_id="1706.03762",
        title="Attention Is All You Need",
        page=1,
        chunk_index=index,
        text=f"chunk number {index}",
    )
    return RetrievedChunk(chunk=chunk, score=score)


class FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.1, 0.2, 0.3]


class FakeStore:
    """Returns the first ``k`` of a fixed list, like a store would."""

    def __init__(self, results: list[RetrievedChunk]) -> None:
        self._results = results
        self.calls: list[tuple[list[float], int]] = []

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]:
        self.calls.append((embedding, k))
        return self._results[:k]


def _store(n: int = 8) -> FakeStore:
    return FakeStore([_hit(i, 0.9 - i * 0.05) for i in range(n)])


def test_uses_default_top_k() -> None:
    store = _store()
    results = Retriever(FakeEmbedder(), store, top_k=3).retrieve("what is attention?")
    assert len(results) == 3
    assert store.calls[0][1] == 3


def test_explicit_k_overrides_default() -> None:
    store = _store()
    results = Retriever(FakeEmbedder(), store, top_k=3).retrieve("what is attention?", k=6)
    assert len(results) == 6
    assert store.calls[0][1] == 6


def test_embeds_question_as_query_and_passes_vector_to_store() -> None:
    embedder = FakeEmbedder()
    store = _store()
    Retriever(embedder, store, top_k=2).retrieve("what is attention?")
    assert embedder.queries == ["what is attention?"]
    assert store.calls[0][0] == [0.1, 0.2, 0.3]


def test_results_sorted_by_descending_score() -> None:
    unsorted = FakeStore([_hit(0, 0.2), _hit(1, 0.9), _hit(2, 0.5)])
    results = Retriever(FakeEmbedder(), unsorted, top_k=3).retrieve("q")
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert scores == [0.9, 0.5, 0.2]


def test_empty_question_rejected() -> None:
    with pytest.raises(ValueError):
        Retriever(FakeEmbedder(), _store(), top_k=3).retrieve("   ")


def test_invalid_k_rejected() -> None:
    retriever = Retriever(FakeEmbedder(), _store(), top_k=3)
    with pytest.raises(ValueError):
        retriever.retrieve("q", k=0)
    with pytest.raises(ValueError):
        Retriever(FakeEmbedder(), _store(), top_k=0)
