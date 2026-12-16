import csv
import re
from pathlib import Path

PAPERS_CSV = Path(__file__).resolve().parents[1] / "data" / "papers.csv"
ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$")


def load_rows() -> list[dict[str, str]]:
    with PAPERS_CSV.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_papers_csv_has_expected_columns_and_rows():
    rows = load_rows()
    assert 8 <= len(rows) <= 15
    assert set(rows[0].keys()) == {"arxiv_id", "title"}


def test_arxiv_ids_are_valid_and_unique():
    ids = [row["arxiv_id"] for row in load_rows()]
    assert all(ARXIV_ID.match(i) for i in ids)
    assert len(ids) == len(set(ids))


def test_titles_are_not_empty():
    assert all(row["title"].strip() for row in load_rows())
