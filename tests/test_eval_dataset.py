"""Tests for the evaluation dataset schema, the loader and the chunk sampler."""

import json
from pathlib import Path

import pytest

from rag.evaluation.dataset import load_dataset
from rag.evaluation.generate_dataset import is_eligible, sample_chunks
from rag.schemas import Chunk


def _item(**overrides: object) -> dict:
    base = {
        "id": "q001",
        "question": "How many attention heads does the base Transformer model use?",
        "reference_answer": "Eight parallel attention heads.",
        "doc_id": "1706.03762",
        "pages": [4],
        "question_type": "factual",
        "reviewed": True,
    }
    base.update(overrides)
    return base


def _unanswerable(**overrides: object) -> dict:
    return _item(
        id="q900",
        question="How does the Mamba state space model process long sequences?",
        reference_answer="",
        doc_id=None,
        pages=[],
        question_type="unanswerable",
        **overrides,
    )


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_load_valid_dataset_ignores_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    rows = [_item(), _item(id="q002", question_type="explanatory", pages=[3, 4]), _unanswerable()]
    path.write_text("\n\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    items = load_dataset(path)
    assert [i.id for i in items] == ["q001", "q002", "q900"]
    assert items[1].pages == [3, 4]
    assert items[2].doc_id is None


def test_unanswerable_must_be_empty(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "d.jsonl", [_unanswerable(), _item(id="q2", question_type="unanswerable")]
    )
    with pytest.raises(ValueError, match="line 2"):
        load_dataset(path)


@pytest.mark.parametrize(
    "override",
    [{"doc_id": None}, {"pages": []}, {"reference_answer": "  "}, {"pages": [0]}],
)
def test_answerable_needs_doc_pages_and_answer(tmp_path: Path, override: dict) -> None:
    path = _write(tmp_path / "d.jsonl", [_item(**override)])
    with pytest.raises(ValueError, match="line 1"):
        load_dataset(path)


@pytest.mark.parametrize(
    "question",
    [
        "What does the text say about attention heads in the Transformer?",
        "Summarize the passage about BERT masking.",
        "In the context of this paper, what is LoRA rank?",
        "According to the above, what is the learning rate?",
    ],
)
def test_forbidden_phrases_are_rejected(tmp_path: Path, question: str) -> None:
    path = _write(tmp_path / "d.jsonl", [_item(question=question)])
    with pytest.raises(ValueError, match="stands alone"):
        load_dataset(path)


def test_similar_words_are_not_rejected(tmp_path: Path) -> None:
    question = "What textual entailment benchmark does BERT report results on?"
    items = load_dataset(_write(tmp_path / "d.jsonl", [_item(question=question)]))
    assert len(items) == 1


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "d.jsonl", [_item(), _item()])
    with pytest.raises(ValueError, match="duplicate id"):
        load_dataset(path)


def test_unknown_field_and_bad_json_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="line 1"):
        load_dataset(_write(tmp_path / "a.jsonl", [_item(extra_field=1)]))
    bad = tmp_path / "b.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_dataset(bad)


def _chunk(doc_id: str, index: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_p1_c{index}",
        doc_id=doc_id,
        title=doc_id,
        page=1,
        chunk_index=index,
        text=text,
    )


GOOD = "word " * 100  # 500 characters, mostly letters


def test_is_eligible_skips_short_and_numeric_chunks() -> None:
    assert is_eligible(_chunk("a", 0, GOOD))
    assert not is_eligible(_chunk("a", 1, "too short"))
    assert not is_eligible(_chunk("a", 2, "1234 " * 100))


def test_sample_chunks_is_stratified_and_reproducible() -> None:
    chunks = [_chunk(doc, i, GOOD) for doc in ("a", "b", "c") for i in range(10)]
    first = sample_chunks(chunks, per_doc=2, seed=1)
    second = sample_chunks(chunks, per_doc=2, seed=1)
    assert first == second
    assert len(first) == 6
    assert {doc: sum(c.doc_id == doc for c in first) for doc in "abc"} == {"a": 2, "b": 2, "c": 2}


def test_sample_chunks_takes_all_when_few_are_eligible() -> None:
    chunks = [_chunk("a", 0, GOOD), _chunk("a", 1, "short"), _chunk("b", 0, GOOD)]
    picked = sample_chunks(chunks, per_doc=4, seed=0)
    assert [c.chunk_id for c in picked] == ["a_p1_c0", "b_p1_c0"]
