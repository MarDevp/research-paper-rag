"""Retriever: embed a question and fetch the most similar chunks from the store."""

from typing import Protocol

from rag.schemas import RetrievedChunk


class _QueryEmbedder(Protocol):
    """Anything that can embed a question (GeminiEmbedder or a test fake)."""

    def embed_query(self, text: str) -> list[float]: ...


class _ChunkStore(Protocol):
    """Anything that can return the nearest chunks (VectorStore or a test fake)."""

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]: ...


class Retriever:
    """Top-k semantic retrieval: question -> query embedding -> nearest chunks."""

    def __init__(self, embedder: _QueryEmbedder, store: _ChunkStore, top_k: int) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self._embedder = embedder
        self._store = store
        self._top_k = top_k

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        """Return the ``k`` most similar chunks (default: ``top_k``), best score first."""
        if not question.strip():
            raise ValueError("question must not be empty")
        k = self._top_k if k is None else k
        if k < 1:
            raise ValueError("k must be >= 1")
        embedding = self._embedder.embed_query(question)
        results = self._store.query(embedding, k)
        # Chroma already orders by distance; sorting again makes the contract explicit.
        return sorted(results, key=lambda r: r.score, reverse=True)
