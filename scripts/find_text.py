"""Find where a phrase appears in the indexed pages (helps write and verify eval questions).

Examples:
    python scripts/find_text.py "multi-head attention"
    python scripts/find_text.py "diffusion" --max 10
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from rag.config import get_settings
from rag.loader import load_corpus

RAW_DIR = Path("data/raw")
PAPERS_CSV = Path("data/papers.csv")


def main() -> None:
    """Search all pages (same text the index sees) and print matches with page numbers."""
    # Windows consoles may use a legacy encoding that cannot print math symbols.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pattern", help="Text to look for (case-insensitive).")
    parser.add_argument("--regex", action="store_true", help="Treat the pattern as a regex.")
    parser.add_argument("--context", type=int, default=70, help="Characters around each match.")
    parser.add_argument("--max", type=int, default=25, dest="max_hits", help="Matches to print.")
    args = parser.parse_args()

    pattern = args.pattern if args.regex else re.escape(args.pattern)
    regex = re.compile(pattern, re.IGNORECASE)
    pages = load_corpus(RAW_DIR, PAPERS_CSV, strip_references=get_settings().strip_references)

    total = 0
    per_doc: Counter[str] = Counter()
    for page in pages:
        flat = " ".join(page.text.split())
        for match in regex.finditer(flat):
            per_doc[page.doc_id] += 1
            if total < args.max_hits:
                start = max(0, match.start() - args.context)
                end = min(len(flat), match.end() + args.context)
                print(f"{page.doc_id}  p.{page.page:<3} ...{flat[start:end]}...")
            total += 1

    print(f"\n{total} match(es) in {len(per_doc)} document(s).")
    for doc_id, count in sorted(per_doc.items()):
        print(f"  {doc_id}: {count}")
    if total == 0:
        print("No match: a good sign for an unanswerable question.")


if __name__ == "__main__":
    main()
