"""Tests for Hit@k, reciprocal rank, aggregation and the report writer (toy data)."""

import json
from pathlib import Path

import pytest

from rag.evaluation.dataset import EvalItem
from rag.evaluation.retrieval_metrics import (
    aggregate,
    evaluate_retrieval,
    first_hit_rank,
    hit_at_k,
    is_hit,
    reciprocal_rank,
    save_report,
)
from rag.schemas import Chunk, RetrievedChunk


def _retrieved(doc_id: str, page: int, score: float = 0.9) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"{doc_id}_p{page}_c0",
        doc_id=doc_id,
        title=doc_id,
        page=page,
        chunk_index=0,
        text="x" * 60,
    )
    return RetrievedChunk(chunk=chunk, score=score)


def _item(qid: str = "q1", doc_id: str = "d1", pages: tuple[int, ...] = (3, 4)) -> EvalItem:
    return EvalItem(
        id=qid,
        question=f"What does paper {doc_id} explain about topic {qid}?",
        reference_answer="Some reference answer.",
        doc_id=doc_id,
        pages=list(pages),
        question_type="factual",
        reviewed=True,
    )


def _unanswerable() -> EvalItem:
    return EvalItem(
        id="u1",
        question="How does the Mamba state space model work?",
        reference_answer="",
        doc_id=None,
        pages=[],
        question_type="unanswerable",
        reviewed=True,
    )


@pytest.mark.parametrize(
    ("doc_id", "page", "expected"),
    [("d1", 3, True), ("d1", 4, True), ("d1", 5, False), ("d2", 3, False)],
)
def test_is_hit_needs_same_doc_and_a_listed_page(doc_id: str, page: int, expected: bool) -> None:
    assert is_hit(_retrieved(doc_id, page), _item()) is expected


def test_rank_reciprocal_rank_and_hit_at_k() -> None:
    item = _item()
    rank3 = [_retrieved("d2", 3), _retrieved("d1", 9), _retrieved("d1", 4)]
    assert first_hit_rank(rank3, item) == 3
    assert reciprocal_rank(rank3, item) == pytest.approx(1 / 3)
    assert not hit_at_k(rank3, item, 2)
    assert hit_at_k(rank3, item, 3)

    rank1 = [_retrieved("d1", 3), _retrieved("d2", 1)]
    assert first_hit_rank(rank1, item) == 1
    assert reciprocal_rank(rank1, item) == 1.0

    miss = [_retrieved("d2", 3), _retrieved("d1", 9)]
    assert first_hit_rank(miss, item) is None
    assert reciprocal_rank(miss, item) == 0.0
    assert not hit_at_k(miss, item, 5)


def test_aggregate_matches_hand_computed_values() -> None:
    """Ranks 1, 3 and a miss: Hit@1=1/3, Hit@3=Hit@5=2/3, MRR=(1 + 1/3 + 0)/3."""
    items = [_item("q1"), _item("q2"), _item("q3"), _unanswerable()]
    by_question = {
        items[0].question: [_retrieved("d1", 3), _retrieved("d2", 1)],
        items[1].question: [_retrieved("d2", 3), _retrieved("d1", 9), _retrieved("d1", 4)],
        items[2].question: [_retrieved("d2", 3), _retrieved("d1", 9)],
    }
    results = evaluate_retrieval(items, lambda q, k: by_question[q], k=5)
    metrics = aggregate(results)

    assert metrics.n_questions == 3  # the unanswerable item is skipped
    assert metrics.hit_at_1 == pytest.approx(1 / 3)
    assert metrics.hit_at_3 == pytest.approx(2 / 3)
    assert metrics.hit_at_5 == pytest.approx(2 / 3)
    assert metrics.mrr == pytest.approx((1 + 1 / 3) / 3)
    assert metrics.hit_at_1 <= metrics.hit_at_3 <= metrics.hit_at_5
    assert [r.first_hit_rank for r in results] == [1, 3, None]
    assert results[1].retrieved[2].hit is True


def test_evaluate_passes_k_to_the_retriever_and_rejects_small_k() -> None:
    calls: list[int] = []

    def retrieve(question: str, k: int) -> list[RetrievedChunk]:
        calls.append(k)
        return []

    evaluate_retrieval([_item()], retrieve, k=10)
    assert calls == [10]
    with pytest.raises(ValueError, match="at least 5"):
        evaluate_retrieval([_item()], retrieve, k=3)


def test_aggregate_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="No answerable"):
        aggregate([])


def test_save_report_writes_named_json_file(tmp_path: Path) -> None:
    path = save_report(tmp_path / "results", "papers", "20261221_101500", {"k": 10})
    assert path.name == "retrieval_papers_20261221_101500.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"k": 10}
