import pymupdf
import pytest

from rag.loader import clean_text, load_corpus, load_pdf, strip_references_section


def make_pdf(path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()


# ---- clean_text -------------------------------------------------------------------------

BIBLIOGRAPHY = "\n".join(f"[{i}] A. Author. Some title. {2014 + i}." for i in range(1, 8))


def test_clean_text_rejoins_hyphenated_words():
    assert clean_text("knowl-\nedge graphs") == "knowledge graphs"


def test_clean_text_keeps_hyphen_before_capital_letter():
    assert clean_text("Self-\nAttention is key") == "Self-Attention is key"


def test_clean_text_collapses_whitespace():
    assert clean_text("Hello   world\nsecond   line") == "Hello world second line"


def test_clean_text_keeps_paragraph_breaks():
    assert clean_text("Para one\nline.\n\nPara two.") == "Para one line.\n\nPara two."


def test_clean_text_normalizes_ligatures_and_soft_hyphens():
    assert clean_text("\ufb01ne \ufb02ow") == "fine flow"
    assert clean_text("re\u00adtrieval") == "retrieval"


def test_clean_text_returns_empty_string_for_blank_input():
    assert clean_text("  \n\n  ") == ""


# ---- strip_references_section -----------------------------------------------------------


def test_strip_references_truncates_heading_page_and_drops_the_rest():
    pages = [
        "Intro text",
        "Body text",
        f"Conclusion.\n\nReferences\n\n{BIBLIOGRAPHY}",
        "[2] More references",
    ]
    assert strip_references_section(pages) == ["Intro text", "Body text", "Conclusion."]


def test_strip_references_when_heading_starts_a_page():
    pages = ["a", "b", "c", f"References\n\n{BIBLIOGRAPHY}", "[2] y"]
    assert strip_references_section(pages) == ["a", "b", "c", ""]


@pytest.mark.parametrize("heading", ["References", "REFERENCES", "7 References", "8. Bibliography"])
def test_strip_references_heading_variants(heading):
    pages = ["x", "x", "x", f"Text\n\n{heading}\n\n{BIBLIOGRAPHY}"]
    assert strip_references_section(pages)[-1] == "Text"


def test_strip_references_finds_heading_in_a_paper_with_a_long_appendix():
    # Regression: 43-page paper, references on page 10, then a 33-page appendix.
    pages = ["body"] * 9 + [f"References\n\n{BIBLIOGRAPHY}"] + ["appendix"] * 33
    result = strip_references_section(pages)
    assert len(result) == 10
    assert result[-1] == ""


def test_strip_references_heading_at_the_bottom_of_a_page():
    pages = ["x", "x", "Conclusion.\n\nReferences", BIBLIOGRAPHY, "appendix"]
    assert strip_references_section(pages) == ["x", "x", "Conclusion."]


def test_strip_references_ignores_headings_on_the_first_pages():
    pages = [f"References\n\n{BIBLIOGRAPHY}"] + ["x"] * 9
    assert strip_references_section(pages) == pages


def test_strip_references_ignores_a_heading_not_followed_by_a_bibliography():
    pages = ["x", "x", "References\n\nNo citations here, just prose.", "y"]
    assert strip_references_section(pages) == pages


def test_strip_references_ignores_the_word_inside_a_sentence():
    pages = ["The references are listed below."] + ["x"] * 4
    assert strip_references_section(pages) == pages


# ---- load_pdf / load_corpus -------------------------------------------------------------


def test_load_pdf_extracts_pages_and_strips_references(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_pdf(
        pdf,
        [
            "Page one text about retrieval.",
            "Page two text.",
            f"Page three conclusion.\nReferences\n{BIBLIOGRAPHY}",
        ],
    )

    pages = load_pdf(pdf, "1234.56789", "My Paper")

    assert [p.page for p in pages] == [1, 2, 3]
    assert all(p.doc_id == "1234.56789" and p.title == "My Paper" for p in pages)
    assert "retrieval" in pages[0].text
    assert "Some title" not in pages[2].text


def test_load_pdf_keeps_references_when_disabled(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_pdf(pdf, ["Intro.", "Body.", f"Conclusion.\nReferences\n{BIBLIOGRAPHY}"])

    pages = load_pdf(pdf, "1234.56789", "My Paper", strip_references=False)

    assert "Some title" in pages[2].text


def test_load_pdf_skips_empty_pages_but_keeps_page_numbers(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_pdf(pdf, ["Hello world text.", "", "Last page."])

    pages = load_pdf(pdf, "1234.56789", "My Paper")

    assert [p.page for p in pages] == [1, 3]


def test_load_corpus_reads_the_paper_list(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    make_pdf(raw_dir / "1111.11111.pdf", ["First paper text."])
    make_pdf(raw_dir / "2222.22222.pdf", ["Second paper text."])
    papers_csv = tmp_path / "papers.csv"
    papers_csv.write_text(
        "arxiv_id,title\n1111.11111,First paper\n2222.22222,Second paper\n", encoding="utf-8"
    )

    pages = load_corpus(raw_dir, papers_csv)

    assert [(p.doc_id, p.title) for p in pages] == [
        ("1111.11111", "First paper"),
        ("2222.22222", "Second paper"),
    ]


def test_load_corpus_fails_clearly_when_a_pdf_is_missing(tmp_path):
    papers_csv = tmp_path / "papers.csv"
    papers_csv.write_text("arxiv_id,title\n9999.99999,Missing\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="download_papers"):
        load_corpus(tmp_path, papers_csv)
