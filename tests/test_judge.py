"""Judge tests: fake Gemini client, temporary cache, no network."""

from pathlib import Path

import pytest

from rag.evaluation.judge import (
    Judge,
    JudgeError,
    abstention_accuracy,
    citation_validity_rate,
    context_blocks,
    has_valid_citations,
    over_refusal_rate,
    parse_verdict,
)
from rag.prompts import REFUSAL_PHRASE
from rag.schemas import Answer, Chunk, RetrievedChunk

GOOD = '{"reasoning": "Supported.", "score": 5}'


class FakeApiError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"error {code}")
        self.code = code


class FakeResponse:
    def __init__(self, text: str | None) -> None:
        self.text = text


class FakeModels:
    def __init__(self, outcomes: list) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: str, config) -> FakeResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)


class FakeClient:
    def __init__(self, outcomes: list) -> None:
        self.models = FakeModels(outcomes)


def _judge(tmp_path: Path, *outcomes, model: str = "fake-judge") -> tuple[Judge, FakeClient]:
    client = FakeClient(list(outcomes))
    judge = Judge(
        model,
        client,
        cache_path=tmp_path / "judge.sqlite",
        max_attempts=3,
        retry_wait=lambda _state: 0.0,
    )
    return judge, client


def _source() -> RetrievedChunk:
    chunk = Chunk(
        chunk_id="d_p3_c0", doc_id="d", title="Paper", page=3, chunk_index=0, text="alpha"
    )
    return RetrievedChunk(chunk=chunk, score=0.8)


def _answer(text: str, n_sources: int = 2) -> Answer:
    return Answer(
        question="q",
        answer=text,
        sources=[_source()] * n_sources,
        model="m",
        latency_ms=1.0,
        prompt_version="v1",
    )


# ---- parsing ----------------------------------------------------------------


def test_parse_verdict_reads_json_and_code_fences() -> None:
    assert parse_verdict(GOOD).score == 5
    assert parse_verdict(f"```json\n{GOOD}\n```").reasoning == "Supported."


@pytest.mark.parametrize(("raw", "expected"), [(0, 1), (-3, 1), (9, 5), (3.6, 4)])
def test_parse_verdict_clamps_and_rounds(raw: float, expected: int) -> None:
    assert parse_verdict(f'{{"reasoning": "r", "score": {raw}}}').score == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[5]",
        '{"reasoning": "r"}',
        '{"reasoning": "r", "score": "5"}',
        '{"reasoning": "r", "score": true}',
        '{"reasoning": "r", "score": NaN}',
        '{"score": 5}',
    ],
)
def test_parse_verdict_rejects_unusable_replies(text: str) -> None:
    with pytest.raises(ValueError):
        parse_verdict(text)


# ---- judge ------------------------------------------------------------------


def test_faithfulness_sends_numbered_context_in_json_mode(tmp_path: Path) -> None:
    judge, client = _judge(tmp_path, GOOD)
    result = judge.judge_faithfulness("Why?", "Because [1].", context_blocks([_source()]))

    assert result.score == 5
    call = client.models.calls[0]
    assert call["model"] == "fake-judge"
    assert "[1] (Paper, p.3)\nalpha" in call["contents"]
    assert call["config"].temperature == 0.0
    assert call["config"].response_mime_type == "application/json"


def test_correctness_sends_reference_and_answer(tmp_path: Path) -> None:
    judge, client = _judge(tmp_path, GOOD)
    judge.judge_correctness("Why?", "the reference {x}", "the answer")

    contents = client.models.calls[0]["contents"]
    assert "the reference {x}" in contents
    assert "the answer" in contents


def test_verdict_is_cached_across_instances(tmp_path: Path) -> None:
    first, _ = _judge(tmp_path, GOOD)
    first.judge_correctness("q", "ref", "ans")

    second, client = _judge(tmp_path)
    assert second.judge_correctness("q", "ref", "ans").score == 5
    assert client.models.calls == []
    assert second.api_calls == 0


def test_cache_depends_on_inputs_and_model(tmp_path: Path) -> None:
    judge, client = _judge(tmp_path, GOOD, GOOD)
    judge.judge_correctness("q", "ref", "ans")
    judge.judge_correctness("q", "ref", "other answer")
    other, other_client = _judge(tmp_path, GOOD, model="other-model")
    other.judge_correctness("q", "ref", "ans")

    assert len(client.models.calls) == 2
    assert len(other_client.models.calls) == 1


def test_malformed_reply_is_retried(tmp_path: Path) -> None:
    judge, client = _judge(tmp_path, "oops", None, GOOD)
    assert judge.judge_correctness("q", "ref", "ans").score == 5
    assert len(client.models.calls) == 3


def test_persistent_malformed_reply_raises_and_is_not_cached(tmp_path: Path) -> None:
    judge, _ = _judge(tmp_path, "oops", "oops", "oops")
    with pytest.raises(JudgeError):
        judge.judge_correctness("q", "ref", "ans")

    again, client = _judge(tmp_path, GOOD)
    assert again.judge_correctness("q", "ref", "ans").score == 5
    assert len(client.models.calls) == 1


def test_rate_limit_is_retried(tmp_path: Path) -> None:
    judge, _ = _judge(tmp_path, FakeApiError(429), GOOD)
    assert judge.judge_correctness("q", "ref", "ans").score == 5
    assert judge.api_calls == 2


def test_client_error_is_not_retried(tmp_path: Path) -> None:
    judge, client = _judge(tmp_path, FakeApiError(400))
    with pytest.raises(FakeApiError):
        judge.judge_correctness("q", "ref", "ans")
    assert len(client.models.calls) == 1


# ---- metrics without an LLM -------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A [1] B [2].", True),
        ("A [1, 2].", True),
        ("A [1] B [3].", False),
        ("A [1] B [2, 9].", False),
        ("A [0].", False),
        ("No citation.", False),
    ],
)
def test_has_valid_citations(text: str, expected: bool) -> None:
    assert has_valid_citations(_answer(text)) is expected


def test_citation_validity_rate_skips_refusals() -> None:
    answers = [_answer("A [1]."), _answer("B [7]."), _answer(REFUSAL_PHRASE)]
    assert citation_validity_rate(answers) == 0.5
    assert citation_validity_rate([_answer(REFUSAL_PHRASE)]) is None


def test_abstention_and_over_refusal() -> None:
    answers = [_answer(REFUSAL_PHRASE), _answer("A [1]."), _answer("B [1]."), _answer("C [1].")]
    assert abstention_accuracy(answers) == 0.25
    assert over_refusal_rate(answers) == 0.25
    assert abstention_accuracy([]) is None
    assert over_refusal_rate([]) is None
