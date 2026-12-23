"""Print the chunking-experiment table (markdown) from the saved retrieval reports.

Run from the repo root:  python scripts/experiments_table.py
"""

from pathlib import Path

from rag.evaluation.experiments import load_rows, to_markdown

RESULTS_DIR = Path("eval/results")


def main() -> None:
    """Print the table and the configuration with the best MRR."""
    rows = load_rows(RESULTS_DIR, k=10)
    if not rows:
        print("No experiment reports found in eval/results (collections papers_cs*_ov*).")
        return
    print(to_markdown(rows))
    best = max(rows, key=lambda r: (r.mrr, r.hit_at_5))
    print(f"\nBest MRR@10: {best.chunk_size}/{best.chunk_overlap} ({best.mrr:.3f})")


if __name__ == "__main__":
    main()
