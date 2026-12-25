"""Generator tests: fake Gemini client, no network."""

from types import SimpleNamespace

import pytest

from rag.generator import Generator, _empty_reason, is_refusal, parse_citations
from rag.prompts import PROMPT_VERSION, REFUSAL_PHRASE, SYSTEM_PROMPT, format_context
from rag.schemas import Chunk, RetrievedChunk


def _hit(index: int, text: str = "some text", page: int = 1) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"1706.03762_p{page}_c{index}",
        doc_id="1706.03762",
        title="Attention Is All You Need",
        page=page,
        chunk_index=index,
        text=text,
    )
    return RetrievedChunk(chunk=chunk, score=0.8)


class FakeApiError(Exception):
    """Mimics the google-genai APIError: it only needs a ``code`` attribute."""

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


def _generator(*outcomes) -> tuple[Generator, FakeClient]:
    client = FakeClient(list(outcomes))
    generator = Generator("fake-model", client, max_attempts=3, retry_wait=lambda _state: 0.0)
    return generator, client


# ---- parse_citations --------------------------------------------------------


def test_parse_citations_in_order_without_duplicates() -> None:
    assert parse_citations("A [2] and B [1][2] and C [3].", 3) == [2, 1, 3]


def test_parse_citations_ignores_invalid_indices() -> None:
    assert parse_citations("Wrong [0] and [9] but right [2].", 3) == [2]


def test_parse_citations_without_citations() -> None:
    assert parse_citations("No citation here.", 3) == []


# ---- is_refusal -------------------------------------------------------------


def test_is_refusal_exact_phrase() -> None:
    assert is_refusal(REFUSAL_PHRASE)


def test_is_refusal_tolerates_spaces_quotes_and_curly_apostrophe() -> None:
    assert is_refusal('  "I don\u2019t know based on the provided papers."\n')


def test_is_refusal_false_for_normal_answers() -> None:
    assert not is_refusal("LoRA freezes the weights [1].")
    assert not is_refusal("The paper says I don't know based on the provided papers.")


# ---- prompt formatting ------------------------------------------------------


def test_format_context_numbers_blocks_with_title_and_page() -> None:
    context = format_context([_hit(0, "first", page=7), _hit(1, "second", page=8)])
    assert context.startswith("[1] (Attention Is All You Need, p.7)\nfirst")
    assert "\n\n[2] (Attention Is All You Need, p.8)\nsecond" in context


# ---- generate ---------------------------------------------------------------


def test_generate_returns_answer_with_valid_citations_and_metadata() -> None:
    generator, client = _generator("Multi-head attention attends to several subspaces [2] [1].")
    sources = [_hit(0, "alpha"), _hit(1, "beta")]
    answer = generator.generate("Why multi-head?", sources)

    assert answer.question == "Why multi-head?"
    assert answer.answer.startswith("Multi-head attention")
    assert answer.cited_indices == [2, 1]
    assert answer.sources == sources
    assert answer.model == "fake-model"
    assert answer.prompt_version == PROMPT_VERSION
    assert answer.latency_ms >= 0

    call = client.models.calls[0]
    assert call["model"] == "fake-model"
    assert "[1] (Attention Is All You Need, p.1)\nalpha" in call["contents"]
    assert "Question: Why multi-head?" in call["contents"]
    assert call["config"].temperature == 0.2
    assert call["config"].system_instruction == SYSTEM_PROMPT


def test_generate_ignores_citation_indices_that_do_not_exist() -> None:
    generator, _ = _generator("Claim [1] and invented claim [7].")
    answer = generator.generate("q", [_hit(0), _hit(1)])
    assert answer.cited_indices == [1]


def test_generate_refusal_has_no_citations() -> None:
    generator, _ = _generator(REFUSAL_PHRASE)
    answer = generator.generate("What is the capital of Australia?", [_hit(0)])
    assert answer.answer == REFUSAL_PHRASE
    assert is_refusal(answer.answer)
    assert answer.cited_indices == []


def test_generate_without_sources_refuses_without_calling_the_api() -> None:
    generator, client = _generator()
    answer = generator.generate("anything", [])
    assert answer.answer == REFUSAL_PHRASE
    assert answer.cited_indices == []
    assert client.models.calls == []


def test_generate_retries_on_rate_limit_then_succeeds() -> None:
    generator, client = _generator(FakeApiError(429), FakeApiError(503), "Fine [1].")
    answer = generator.generate("q", [_hit(0)])
    assert answer.cited_indices == [1]
    assert len(client.models.calls) == 3


def test_generate_gives_up_after_max_attempts() -> None:
    generator, client = _generator(FakeApiError(429), FakeApiError(429), FakeApiError(429))
    with pytest.raises(FakeApiError):
        generator.generate("q", [_hit(0)])
    assert len(client.models.calls) == 3


def test_generate_does_not_retry_client_errors() -> None:
    generator, client = _generator(FakeApiError(400))
    with pytest.raises(FakeApiError):
        generator.generate("q", [_hit(0)])
    assert len(client.models.calls) == 1


def test_generate_raises_on_empty_response() -> None:
    generator, _ = _generator(None)
    with pytest.raises(RuntimeError):
        generator.generate("q", [_hit(0)])


def test_empty_reason_reports_finish_and_block_reasons() -> None:
    response = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="RECITATION"))],
        prompt_feedback=None,
    )
    assert _empty_reason(response) == "finish_reason=RECITATION, block_reason=None"
