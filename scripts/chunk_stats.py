"""Print chunking statistics for the whole corpus.

Run from the repo root:
    python scripts\\chunk_stats.py
    python scripts\\chunk_stats.py --chunk-size 500 --chunk-overlap 75
"""

import argparse
import statistics
from collections import Counter
from pathlib import Path

from rag.chunking import chunk_pages
from rag.loader import load_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunking statistics")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--papers-csv", type=Path, default=Path("data/papers.csv"))
    args = parser.parse_args()

    pages = load_corpus(args.raw_dir, args.papers_csv, strip_references=True)
    chunks = chunk_pages(pages, args.chunk_size, args.chunk_overlap)
    if not chunks:
        print("No chunks produced. Is data/raw filled?")
        return

    lengths = [len(c.text) for c in chunks]
    ids = [c.chunk_id for c in chunks]
    oversize = sum(1 for n in lengths if n > args.chunk_size)

    print(f"chunk_size={args.chunk_size} chunk_overlap={args.chunk_overlap}")
    print(f"pages in:            {len(pages)}")
    print(f"total chunks:        {len(chunks)}")
    print(f"length mean/min/max: {statistics.mean(lengths):.0f} / {min(lengths)} / {max(lengths)}")
    print(f"unique chunk_ids:    {len(set(ids)) == len(ids)} ({len(set(ids))}/{len(ids)})")
    print(f"chunks > chunk_size: {oversize}")
    print("chunks per doc:")
    for doc_id, n in sorted(Counter(c.doc_id for c in chunks).items()):
        print(f"  {doc_id}: {n}")


if __name__ == "__main__":
    main()
