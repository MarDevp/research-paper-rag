"""Evaluation runner tests: fake Gemini client and retriever, no network."""

import json
from pathlib import Path

from rag.evaluation.dataset import EvalItem
from rag.evaluation.judge import Judge
from rag.evaluation.run_eval import AnswerCache, Throttle, evaluate, save_run
from rag.generator import Generator
from rag.prompts import REFUSAL_PHRASE
from rag.schemas import Chunk, RetrievedChunk


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeClient:
    """Answers, refuses questions about "Mars", and grades everything 4."""

    def __init__(self) -> None:
        self.calls = 0
        self.models = self

    def generate_content(self, *, model: str, contents: str, config) -> FakeResponse:
        self.calls += 1
        if config.response_mime_type == "application/json":
            return FakeResponse('{"reasoning": "ok", "score": 4}')
        return FakeResponse(REFUSAL_PHRASE if "Mars" in contents else "It is so [1].")


def _retrieve(question: str, k: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id=f"d_p{page}_c0",
                doc_id="d",
                title="Paper",
                page=page,
                chunk_index=0,
                text=f"text {page}",
            ),
            score=1.0 - page / 100,
        )
        for page in range(1, k + 1)
    ]


def _item(item_id: str, question: str, page: int | None) -> EvalItem:
    answerable = page is not None
    return EvalItem(
        id=item_id,
        question=question,
        reference_answer="ref" if answerable else "",
        doc_id="d" if answerable else None,
        pages=[page] if answerable else [],
        question_type="factual" if answerable else "unanswerable",
        reviewed=True,
    )


ITEMS = [
    _item("q1", "What is A?", 1),
    _item("q2", "What is on Mars?", 2),  # answerable but refused
    _item("q3", "Who lives on Mars?", None),
]


def _run(tmp_path: Path, client: FakeClient):
    return evaluate(
        ITEMS,
        _retrieve,
        Generator("fake", client),
        "fake",
        Judge("fake", client, cache_path=tmp_path / "judge.sqlite"),
        AnswerCache(tmp_path / "answers.sqlite"),
        top_k=5,
    )


def test_run_scores_and_writes_reports(tmp_path: Path) -> None:
    results = _run(tmp_path, FakeClient())
    json_path, md_path, metrics = save_run(tmp_path, "run", {"top_k": 5}, results)

    assert metrics["hit_at_1"] == 0.5
    assert metrics["mrr"] == 0.75
    assert metrics["faithfulness"] == 4
    assert metrics["n_correctness"] == 1  # refusals are not judged
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["over_refusal_rate"] == 0.5
    assert metrics["citation_validity"] == 1.0
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["config"] == {"top_k": 5}
    assert report["worst"] == ["q2", "q1"]
    assert "sources" not in report["questions"][0]["answer"]
    assert "## Config" in md_path.read_text(encoding="utf-8")


def test_second_run_makes_no_calls_and_gives_same_results(tmp_path: Path) -> None:
    first = _run(tmp_path, FakeClient())
    client = FakeClient()
    second = _run(tmp_path, client)

    assert client.calls == 0
    assert second == first


def test_throttle_spaces_requests() -> None:
    now = [100.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    throttle = Throttle(FakeClient(), 30, clock=lambda: now[0], sleeper=sleep)
    generator = Generator("fake", throttle)
    for _ in range(3):
        generator.generate("q", _retrieve("q", 1))

    assert throttle.requests == 3
    assert throttle.slept == 4.0
