"""Check eval/dataset.jsonl against the Step 4.1 Definition of Done.

Run from the repo root:  python scripts/check_dataset.py
"""

from collections import Counter
from pathlib import Path

from rag.config import get_settings
from rag.evaluation.dataset import load_dataset
from rag.loader import load_corpus

DATASET = Path("eval/dataset.jsonl")
RAW_DIR = Path("data/raw")
PAPERS_CSV = Path("data/papers.csv")

MIN_ANSWERABLE = 28
MIN_DOCS = 6
MIN_UNANSWERABLE = 6


def main() -> int:
    """Print every check as OK/FAIL and return a process exit code."""
    try:
        items = load_dataset(DATASET)
    except (OSError, ValueError) as exc:
        print(f"FAIL  dataset does not load: {exc}")
        return 1
    print(f"OK    all {len(items)} lines validate (schema, ids, standalone questions)")

    answerable = [i for i in items if i.question_type != "unanswerable"]
    unanswerable = [i for i in items if i.question_type == "unanswerable"]
    docs = {i.doc_id for i in answerable}
    unreviewed = [i.id for i in items if not i.reviewed]

    pages = load_corpus(RAW_DIR, PAPERS_CSV, strip_references=get_settings().strip_references)
    known_pages = {(p.doc_id, p.page) for p in pages}
    bad_pages = [
        f"{i.id} ({i.doc_id} p.{page})"
        for i in answerable
        for page in i.pages
        if (i.doc_id, page) not in known_pages
    ]

    checks = [
        (
            len(answerable) >= MIN_ANSWERABLE,
            f"{len(answerable)} answerable (need >= {MIN_ANSWERABLE})",
        ),
        (len(docs) >= MIN_DOCS, f"{len(docs)} documents covered (need >= {MIN_DOCS})"),
        (
            len(unanswerable) >= MIN_UNANSWERABLE,
            f"{len(unanswerable)} unanswerable (need >= {MIN_UNANSWERABLE})",
        ),
        (not unreviewed, f"{len(items) - len(unreviewed)}/{len(items)} reviewed"),
        (not bad_pages, "every (doc_id, page) exists in the corpus"),
    ]
    ok = True
    for passed, message in checks:
        print(f"{'OK  ' if passed else 'FAIL'}  {message}")
        ok = ok and passed

    if unreviewed:
        print(f"      not reviewed: {', '.join(unreviewed)}")
    if bad_pages:
        print(f"      unknown pages: {', '.join(bad_pages)}")

    print("\nBy type:", dict(Counter(i.question_type for i in items)))
    print("By document:", dict(sorted(Counter(i.doc_id for i in answerable).items())))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
