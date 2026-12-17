"""Extract and clean text from PDF files (one `Page` per PDF page)."""

import csv
import re
import unicodedata
from pathlib import Path

import pymupdf

from rag.schemas import Page

# A line that is only "References" / "Bibliography", optionally numbered ("7 References").
REFERENCES_HEADING = re.compile(
    r"^[ \t]*(?:\d+\.?[ \t]*)?(?:references|bibliography)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

# A references heading is only trusted if bibliography-like text follows it.
MIN_REFERENCES_PAGE_INDEX = 2  # references never start on the first 2 pages
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
MIN_YEARS_AFTER_HEADING = 5
LOOKAHEAD_CHARS = 3000

_HYPHEN_JOIN = re.compile(r"([a-z])-\n([a-z])")  # "knowl-\nedge" -> "knowledge"
_HYPHEN_KEEP = re.compile(r"([A-Za-z])-\n([A-Z])")  # "Self-\nAttention" -> "Self-Attention"
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0e-\x1f]")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize raw extracted text; paragraphs are separated by a blank line."""
    text = unicodedata.normalize("NFKC", text)  # ligatures, non-breaking spaces, ...
    text = text.replace("\xad", "")  # soft hyphens
    text = _CONTROL_CHARS.sub("", text)

    paragraphs = []
    for paragraph in _PARAGRAPH_SPLIT.split(text):
        paragraph = _HYPHEN_JOIN.sub(r"\1\2", paragraph)
        paragraph = _HYPHEN_KEEP.sub(r"\1-\2", paragraph)
        paragraph = _WHITESPACE.sub(" ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)


def _extract_raw_text(page: pymupdf.Page) -> str:
    """Return the page's text blocks in PDF order, separated by blank lines."""
    blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, block_type)
    texts = [block[4].strip() for block in blocks if block[6] == 0 and block[4].strip()]
    return "\n\n".join(texts)


def _looks_like_bibliography(text: str) -> bool:
    """True if `text` starts with several citation years (a bibliography, not prose)."""
    return len(_YEAR.findall(text[:LOOKAHEAD_CHARS])) >= MIN_YEARS_AFTER_HEADING


def strip_references_section(raw_pages: list[str]) -> list[str]:
    """Cut the document at the "References" heading.

    The page containing the heading keeps the text before it; later pages (including any
    appendix) are dropped. Returns the pages unchanged if no real bibliography is found.
    """
    for index in range(MIN_REFERENCES_PAGE_INDEX, len(raw_pages)):
        match = REFERENCES_HEADING.search(raw_pages[index])
        if not match:
            continue

        following = raw_pages[index][match.end() :]
        if index + 1 < len(raw_pages):
            following += "\n" + raw_pages[index + 1]

        if _looks_like_bibliography(following):
            kept = raw_pages[index][: match.start()].rstrip()
            return [*raw_pages[:index], kept]
    return raw_pages


def load_pdf(path: Path, doc_id: str, title: str, strip_references: bool = True) -> list[Page]:
    """Load one PDF as a list of cleaned pages. Empty pages are skipped (numbers are kept)."""
    with pymupdf.open(str(path)) as doc:
        raw_pages = [_extract_raw_text(page) for page in doc]

    if strip_references:
        raw_pages = strip_references_section(raw_pages)

    pages = []
    for number, raw in enumerate(raw_pages, start=1):
        text = clean_text(raw)
        if text:
            pages.append(Page(doc_id=doc_id, title=title, page=number, text=text))
    return pages


def read_papers(papers_csv: Path) -> list[dict[str, str]]:
    """Read data/papers.csv (columns: arxiv_id, title)."""
    with papers_csv.open(encoding="utf-8", newline="") as f:
        return [{key: value.strip() for key, value in row.items()} for row in csv.DictReader(f)]


def load_corpus(raw_dir: Path, papers_csv: Path, strip_references: bool = True) -> list[Page]:
    """Load every paper listed in `papers_csv` from `raw_dir`."""
    pages: list[Page] = []
    for paper in read_papers(papers_csv):
        pdf_path = raw_dir / f"{paper['arxiv_id']}.pdf"
        if not pdf_path.exists():
            raise FileNotFoundError(f"{pdf_path} not found. Run: python scripts/download_papers.py")
        pages.extend(load_pdf(pdf_path, paper["arxiv_id"], paper["title"], strip_references))
    return pages
