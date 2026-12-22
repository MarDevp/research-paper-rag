"""Retrieval metrics: Hit@k and MRR against the (doc_id, pages) ground truth."""

import json
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from rag.evaluation.dataset import EvalItem
from rag.schemas import RetrievedChunk

HIT_KS = (1, 3, 5)


class RetrievedSummary(BaseModel):
    """One retrieved chunk, reduced to what error analysis needs."""

    doc_id: str
    page: int
    score: float
    hit: bool


class QuestionResult(BaseModel):
    """Retrieval outcome for one answerable question."""

    id: str
    question: str
    question_type: str
    doc_id: str
    pages: list[int]
    first_hit_rank: int | None  # 1-based, None = miss within the retrieved k
    reciprocal_rank: float
    hit_at: dict[int, bool]
    retrieved: list[RetrievedSummary]


class RetrievalMetrics(BaseModel):
    """Aggregated scores over all answerable questions."""

    n_questions: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float


def is_hit(retrieved: RetrievedChunk, item: EvalItem) -> bool:
    """True if the chunk comes from the right paper and one of the right pages."""
    return retrieved.chunk.doc_id == item.doc_id and retrieved.chunk.page in item.pages


def first_hit_rank(results: list[RetrievedChunk], item: EvalItem) -> int | None:
    """1-based rank of the first hit, or None if there is no hit."""
    for rank, retrieved in enumerate(results, start=1):
        if is_hit(retrieved, item):
            return rank
    return None


def hit_at_k(results: list[RetrievedChunk], item: EvalItem, k: int) -> bool:
    """True if at least one of the first k results is a hit."""
    return first_hit_rank(results[:k], item) is not None


def reciprocal_rank(results: list[RetrievedChunk], item: EvalItem) -> float:
    """1 / rank of the first hit over all given results, 0.0 if there is none."""
    rank = first_hit_rank(results, item)
    return 0.0 if rank is None else 1.0 / rank


def evaluate_retrieval(
    items: list[EvalItem],
    retrieve: Callable[[str, int], list[RetrievedChunk]],
    k: int,
) -> list[QuestionResult]:
    """Run ``retrieve(question, k)`` for every answerable item and score it."""
    if k < max(HIT_KS):
        raise ValueError(f"k must be at least {max(HIT_KS)} to compute Hit@{max(HIT_KS)}")
    results: list[QuestionResult] = []
    for item in items:
        if item.question_type == "unanswerable":
            continue
        retrieved = retrieve(item.question, k)
        results.append(
            QuestionResult(
                id=item.id,
                question=item.question,
                question_type=item.question_type,
                doc_id=item.doc_id or "",
                pages=item.pages,
                first_hit_rank=first_hit_rank(retrieved, item),
                reciprocal_rank=reciprocal_rank(retrieved, item),
                hit_at={n: hit_at_k(retrieved, item, n) for n in HIT_KS},
                retrieved=[
                    RetrievedSummary(
                        doc_id=r.chunk.doc_id,
                        page=r.chunk.page,
                        score=r.score,
                        hit=is_hit(r, item),
                    )
                    for r in retrieved
                ],
            )
        )
    return results


def mean_hit_at_k(results: list[QuestionResult], k: int) -> float:
    """Share of questions with a hit in the top k."""
    return sum(r.hit_at[k] for r in results) / len(results)


def mean_reciprocal_rank(results: list[QuestionResult]) -> float:
    """Mean of the reciprocal ranks (MRR)."""
    return sum(r.reciprocal_rank for r in results) / len(results)


def aggregate(results: list[QuestionResult]) -> RetrievalMetrics:
    """Mean Hit@1/3/5 and MRR over the evaluated questions."""
    if not results:
        raise ValueError("No answerable questions to evaluate.")
    return RetrievalMetrics(
        n_questions=len(results),
        hit_at_1=mean_hit_at_k(results, 1),
        hit_at_3=mean_hit_at_k(results, 3),
        hit_at_5=mean_hit_at_k(results, 5),
        mrr=mean_reciprocal_rank(results),
    )


def save_report(directory: Path, collection: str, timestamp: str, report: dict) -> Path:
    """Write ``retrieval_<collection>_<timestamp>.json`` and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"retrieval_{collection}_{timestamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
