"""Tests for rag.vectorstore (uses a temporary directory)."""

import pytest

from rag.schemas import Chunk
from rag.vectorstore import VectorStore


def make_chunk(doc_id: str, page: int, index: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_p{page}_c{index}",
        doc_id=doc_id,
        title=f"Title {doc_id}",
        page=page,
        chunk_index=index,
        text=text,
    )


@pytest.fixture
def store(tmp_path):
    return VectorStore(str(tmp_path / "chroma"), "test_collection")


@pytest.fixture
def chunks():
    return [
        make_chunk("1111.00001", 1, 0, "alpha text"),
        make_chunk("1111.00001", 2, 0, "beta text"),
        make_chunk("2222.00002", 3, 1, "gamma text"),
    ]


VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.9, 0.1, 0.0]]


def test_count_after_add(store, chunks):
    store.add_chunks(chunks, VECTORS)
    assert store.count() == 3


def test_add_is_idempotent(store, chunks):
    store.add_chunks(chunks, VECTORS)
    store.add_chunks(chunks, VECTORS)
    assert store.count() == 3


def test_query_returns_itself_with_score_near_one(store, chunks):
    store.add_chunks(chunks, VECTORS)
    results = store.query([1.0, 0.0, 0.0], k=1)
    assert len(results) == 1
    assert results[0].chunk.chunk_id == chunks[0].chunk_id
    assert results[0].score == pytest.approx(1.0, abs=1e-4)


def test_results_ordered_best_first(store, chunks):
    store.add_chunks(chunks, VECTORS)
    results = store.query([1.0, 0.0, 0.0], k=3)
    ids = [r.chunk.chunk_id for r in results]
    assert ids == [chunks[0].chunk_id, chunks[2].chunk_id, chunks[1].chunk_id]
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_metadata_roundtrip(store, chunks):
    store.add_chunks(chunks, VECTORS)
    found = store.query([0.0, 0.0, 1.0], k=3)
    by_id = {r.chunk.chunk_id: r.chunk for r in found}
    assert by_id["2222.00002_p3_c1"] == chunks[2]


def test_k_larger_than_count_is_capped(store, chunks):
    store.add_chunks(chunks, VECTORS)
    assert len(store.query([1.0, 0.0, 0.0], k=50)) == 3


def test_query_on_empty_store(store):
    assert store.query([1.0, 0.0, 0.0], k=5) == []


def test_reset_empties_store(store, chunks):
    store.add_chunks(chunks, VECTORS)
    store.reset()
    assert store.count() == 0
    store.add_chunks(chunks, VECTORS)
    assert store.count() == 3


def test_mismatched_lengths_raise(store, chunks):
    with pytest.raises(ValueError):
        store.add_chunks(chunks, VECTORS[:2])


def test_data_persists_across_instances(tmp_path, chunks):
    path = str(tmp_path / "chroma")
    VectorStore(path, "persist_test").add_chunks(chunks, VECTORS)
    assert VectorStore(path, "persist_test").count() == 3
