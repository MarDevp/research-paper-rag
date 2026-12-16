"""Print corpus statistics and optionally show random pages for a manual quality check."""

import argparse
import random
import sys
from pathlib import Path

from rag.config import get_settings
from rag.loader import load_corpus, read_papers

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PAPERS_CSV = ROOT / "data" / "papers.csv"
SHORT_PAGE_CHARS = 50


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # safe printing on Windows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", type=int, default=0, help="print N random pages")
    parser.add_argument("--seed", type=int, default=None, help="seed for the random pages")
    parser.add_argument(
        "--keep-references", action="store_true", help="do not strip the references section"
    )
    args = parser.parse_args()

    strip = get_settings().strip_references and not args.keep_references
    pages = load_corpus(RAW_DIR, PAPERS_CSV, strip_references=strip)

    by_doc: dict[str, list] = {}
    for page in pages:
        by_doc.setdefault(page.doc_id, []).append(page)

    print(f"strip_references = {strip}\n")
    print(f"{'doc_id':<12}{'pages':>6}{'chars':>9}  title")
    for doc_id, doc_pages in by_doc.items():
        chars = sum(len(p.text) for p in doc_pages)
        print(f"{doc_id:<12}{len(doc_pages):>6}{chars:>9}  {doc_pages[0].title[:60]}")

    missing = [p["arxiv_id"] for p in read_papers(PAPERS_CSV) if p["arxiv_id"] not in by_doc]
    if missing:
        print(f"\nWARNING: no pages extracted for: {', '.join(missing)}")

    total_chars = sum(len(p.text) for p in pages)
    print(f"\nDocuments: {len(by_doc)}")
    print(f"Pages: {len(pages)}")
    print(f"Average characters per page: {total_chars / max(len(pages), 1):.0f}")

    short = [p for p in pages if len(p.text) < SHORT_PAGE_CHARS]
    print(f"Pages under {SHORT_PAGE_CHARS} characters: {len(short)}")
    for page in short:
        print(f"  {page.doc_id} p.{page.page}: {page.text!r}")

    if args.show:
        sample = random.Random(args.seed).sample(pages, min(args.show, len(pages)))
        for page in sample:
            print("\n" + "=" * 80)
            print(f"{page.doc_id} | {page.title} | page {page.page}")
            print("=" * 80)
            print(page.text[:1500])


if __name__ == "__main__":
    main()
