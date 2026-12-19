"""Ingestion pipeline: load PDFs, chunk, embed, store."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from rag.chunking import chunk_pages
from rag.loader import load_corpus
from rag.vectorstore import VectorStore

# Texts sent to the embedder per call. The embedder splits them into API
# requests of <= 100 and sleeps between requests, so keep this above 100.
INGEST_BATCH = 500


@dataclass
class IngestSummary:
    docs: int
    pages: int
    chunks: int
    stored: int  # store.count() after ingestion
    api_calls: int
    seconds: float


def ingest(
    *,
    raw_dir: Path,
    papers_csv: Path,
    store: VectorStore,
    embedder: Any,
    chunk_size: int,
    chunk_overlap: int,
    strip_references: bool = True,
    reset: bool = False,
) -> IngestSummary:
    """Load, chunk, embed and store the whole corpus (idempotent)."""
    started = time.perf_counter()
    if reset:
        store.reset()

    pages = load_corpus(raw_dir, papers_csv, strip_references=strip_references)
    if not pages:
        raise RuntimeError(f"No pages loaded from {raw_dir}. Did you download the PDFs?")
    chunks = chunk_pages(pages, chunk_size, chunk_overlap)
    if not chunks:
        raise RuntimeError("Chunking produced no chunks.")

    calls_before = getattr(embedder, "api_calls", 0)
    with tqdm(total=len(chunks), desc="Embedding and storing", unit="chunk") as bar:
        for start in range(0, len(chunks), INGEST_BATCH):
            batch = chunks[start : start + INGEST_BATCH]
            vectors = embedder.embed_documents([c.text for c in batch])
            store.add_chunks(batch, vectors)  # saved batch by batch
            bar.update(len(batch))

    return IngestSummary(
        docs=len({p.doc_id for p in pages}),
        pages=len(pages),
        chunks=len(chunks),
        stored=store.count(),
        api_calls=getattr(embedder, "api_calls", 0) - calls_before,
        seconds=time.perf_counter() - started,
    )
