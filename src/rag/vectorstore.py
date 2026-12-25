"""Persistent vector store on top of ChromaDB (cosine similarity)."""

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag.schemas import Chunk, RetrievedChunk

UPSERT_BATCH = 1000


class VectorStore:
    """Store chunks with their embeddings and search them by similarity."""

    def __init__(self, persist_dir: str, collection_name: str) -> None:
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._name = collection_name
        self._collection = self._open_collection()

    def _open_collection(self):
        return self._client.get_or_create_collection(
            name=self._name, metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Upsert chunks by chunk_id (running it twice changes nothing)."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        for start in range(0, len(chunks), UPSERT_BATCH):
            part = chunks[start : start + UPSERT_BATCH]
            self._collection.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=embeddings[start : start + UPSERT_BATCH],
                documents=[c.text for c in part],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "page": c.page,
                        "chunk_index": c.chunk_index,
                    }
                    for c in part
                ],
            )

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]:
        """Return the k most similar chunks, best first (score = cosine sim)."""
        total = self.count()
        if total == 0 or k <= 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            chunk = Chunk(
                chunk_id=chunk_id,
                doc_id=str(meta["doc_id"]),
                title=str(meta["title"]),
                page=int(meta["page"]),
                chunk_index=int(meta["chunk_index"]),
                text=text,
            )
            retrieved.append(RetrievedChunk(chunk=chunk, score=1.0 - distance))
        return retrieved

    def count(self) -> int:
        """Number of chunks stored in the collection."""
        return self._collection.count()

    def list_documents(self) -> list[dict[str, str | int]]:
        """One entry per indexed paper (doc_id, title, chunks), sorted by doc_id."""
        documents: dict[str, dict[str, str | int]] = {}
        for meta in self._collection.get(include=["metadatas"])["metadatas"]:
            doc_id = str(meta["doc_id"])
            entry = documents.setdefault(
                doc_id, {"doc_id": doc_id, "title": str(meta["title"]), "chunks": 0}
            )
            entry["chunks"] += 1
        return [documents[doc_id] for doc_id in sorted(documents)]

    def reset(self) -> None:
        """Drop the collection and recreate it empty."""
        try:
            self._client.delete_collection(self._name)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass
        self._collection = self._open_collection()
