"""Download the papers listed in data/papers.csv from arXiv into data/raw/."""

import csv
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PAPERS_CSV = ROOT / "data" / "papers.csv"
RAW_DIR = ROOT / "data" / "raw"

PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"
HEADERS = {"User-Agent": "research-paper-rag/0.1 (educational project)"}
SLEEP_SECONDS = 3
MIN_SIZE_BYTES = 100_000


def read_papers(csv_path: Path) -> list[dict[str, str]]:
    """Read the paper list (columns: arxiv_id, title)."""
    with csv_path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def download_pdf(arxiv_id: str, dest: Path) -> int:
    """Download one PDF to `dest` and return its size in bytes."""
    response = requests.get(PDF_URL.format(arxiv_id=arxiv_id), headers=HEADERS, timeout=60)
    response.raise_for_status()
    content = response.content
    if not content.startswith(b"%PDF"):
        raise ValueError("response is not a PDF")

    # Write to a temp file first so an interrupted download never leaves a broken PDF.
    tmp = dest.with_suffix(".pdf.part")
    tmp.write_bytes(content)
    tmp.replace(dest)
    return len(content)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    papers = read_papers(PAPERS_CSV)

    downloaded, skipped, failed = 0, 0, []
    made_request = False

    for paper in papers:
        arxiv_id = paper["arxiv_id"].strip()
        dest = RAW_DIR / f"{arxiv_id}.pdf"

        if dest.exists():
            print(f"[skipped]    {arxiv_id}  {paper['title']}")
            skipped += 1
            continue

        if made_request:
            time.sleep(SLEEP_SECONDS)
        made_request = True

        try:
            size = download_pdf(arxiv_id, dest)
        except (requests.RequestException, ValueError) as exc:
            print(f"[FAILED]     {arxiv_id}  {exc}")
            failed.append(arxiv_id)
            continue

        note = "  (WARNING: small file)" if size < MIN_SIZE_BYTES else ""
        print(f"[downloaded] {arxiv_id}  {size / 1024:.0f} KB{note}")
        downloaded += 1

    print(f"\nDone: {downloaded} downloaded, {skipped} skipped, {len(failed)} failed.")
    if failed:
        print("Failed ids:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
