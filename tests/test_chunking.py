"""Tests for rag.chunking."""

import pytest

from rag.chunking import MIN_CHUNK_CHARS, chunk_pages
from rag.schemas import Page


def make_page(text: str, page: int = 1, doc_id: str = "1706.03762") -> Page:
    return Page(doc_id=doc_id, title="Test Paper", page=page, text=text)


def numbered_words(n: int) -> str:
    """Unique 5-character tokens, so overlap can be detected exactly."""
    return " ".join(f"w{i:04d}" for i in range(n))


def test_empty_input_gives_no_chunks():
    assert chunk_pages([], 100, 20) == []


def test_short_page_is_dropped():
    assert len("too short") < MIN_CHUNK_CHARS
    assert chunk_pages([make_page("too short")], 100, 20) == []


def test_size_limit_respected():
    chunks = chunk_pages([make_page(numbered_words(200))], 100, 20)
    assert len(chunks) > 2
    assert all(len(c.text) <= 100 for c in chunks)


def test_overlap_present():
    chunks = chunk_pages([make_page(numbered_words(200))], 100, 20)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        first_token = nxt.text.split()[0]
        assert first_token in prev.text.split()


def test_metadata_and_id_format():
    chunks = chunk_pages([make_page(numbered_words(200), page=7)], 100, 20)
    for c in chunks:
        assert c.doc_id == "1706.03762"
        assert c.title == "Test Paper"
        assert c.page == 7
        assert c.chunk_id == f"{c.doc_id}_p{c.page}_c{c.chunk_index}"


def test_chunk_index_restarts_per_page_and_ids_unique():
    pages = [
        make_page(numbered_words(200), page=1),
        make_page(numbered_words(200), page=2),
    ]
    chunks = chunk_pages(pages, 100, 20)
    for page_number in (1, 2):
        indices = [c.chunk_index for c in chunks if c.page == page_number]
        assert indices == list(range(len(indices)))
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)


def test_paragraph_boundary_is_preferred():
    para = ("lorem ipsum " * 5).strip()  # 59 characters
    chunks = chunk_pages([make_page(f"{para}\n\n{para}")], 100, 20)
    assert [c.text for c in chunks] == [para, para]


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([make_page("x" * 200)], size, overlap)
