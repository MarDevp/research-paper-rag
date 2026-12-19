"""Check that a chunk's own text retrieves that chunk (needs `rag ingest` first).

Run from the repo root:
    python scripts\\check_self_query.py
"""

import random
from pathlib import Path

from rag.chunking import chunk_pages
from rag.config import get_settings
from rag.embeddings import GeminiEmbedder, make_client
from rag.loader import load_corpus
from rag.vectorstore import VectorStore


def main() -> None:
    settings = get_settings()
    embedder = GeminiEmbedder(
        make_client(settings.require_api_key()),
        settings.embedding_model,
        settings.embedding_dim,
    )
    store = VectorStore(settings.chroma_dir, settings.collection_name)

    pages = load_corpus(Path("data/raw"), Path("data/papers.csv"), settings.strip_references)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    print(f"chunks in corpus: {len(chunks)} | chunks in store: {store.count()}")

    ok = True
    for chunk in random.Random(42).sample(chunks, 5):
        doc_vec = embedder.embed_documents([chunk.text])[0]  # cached: 0 API calls
        by_doc = store.query(doc_vec, k=1)[0]
        query_vec = embedder.embed_query(chunk.text)  # real call the first time
        by_query = store.query(query_vec, k=1)[0]
        good = by_doc.chunk.chunk_id == chunk.chunk_id and by_query.chunk.chunk_id == chunk.chunk_id
        ok = ok and good
        print(
            f"{chunk.chunk_id:<24} doc-vector score={by_doc.score:.4f} "
            f"query-vector score={by_query.score:.4f} top1_ok={good}"
        )
    print("ALL OK" if ok else "SOMETHING IS WRONG")


if __name__ == "__main__":
    main()
