"""Pipeline tests: fake retriever and fake generator, no network."""

import pytest

from rag.pipeline import RAGPipeline
from rag.schemas import Answer, Chunk, RetrievedChunk


def _hit(index: int) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"2106.09685_p1_c{index}",
        doc_id="2106.09685",
        title="LoRA",
        page=1,
        chunk_index=index,
        text=f"text {index}",
    )
    return RetrievedChunk(chunk=chunk, score=0.8)


class FakeRetriever:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self._results = results
        self.calls: list[tuple[str, int | None]] = []

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        self.calls.append((question, k))
        return self._results


class FailingRetriever:
    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        raise ValueError("question must not be empty")


class FakeGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[RetrievedChunk]]] = []

    def generate(self, question: str, sources: list[RetrievedChunk]) -> Answer:
        self.calls.append((question, sources))
        return Answer(
            question=question,
            answer="Fine [1].",
            sources=sources,
            cited_indices=[1],
            model="fake-model",
            latency_ms=1e9,  # absurdly large: the pipeline must replace it
            prompt_version="v1",
        )


def test_ask_passes_question_and_top_k_to_retriever() -> None:
    retriever = FakeRetriever([_hit(0)])
    RAGPipeline(retriever, FakeGenerator()).ask("what is LoRA?", top_k=7)
    assert retriever.calls == [("what is LoRA?", 7)]


def test_ask_uses_default_top_k_when_not_given() -> None:
    retriever = FakeRetriever([_hit(0)])
    RAGPipeline(retriever, FakeGenerator()).ask("what is LoRA?")
    assert retriever.calls == [("what is LoRA?", None)]


def test_ask_passes_retrieved_sources_to_generator_and_returns_its_answer() -> None:
    sources = [_hit(0), _hit(1)]
    generator = FakeGenerator()
    answer = RAGPipeline(FakeRetriever(sources), generator).ask("what is LoRA?")
    assert generator.calls == [("what is LoRA?", sources)]
    assert answer.answer == "Fine [1]."
    assert answer.sources == sources
    assert answer.cited_indices == [1]
    assert answer.model == "fake-model"
    assert answer.prompt_version == "v1"


def test_ask_reports_end_to_end_latency() -> None:
    answer = RAGPipeline(FakeRetriever([_hit(0)]), FakeGenerator()).ask("q")
    assert 0 <= answer.latency_ms < 1e9


def test_retriever_errors_propagate_and_generator_is_not_called() -> None:
    generator = FakeGenerator()
    with pytest.raises(ValueError):
        RAGPipeline(FailingRetriever(), generator).ask("")
    assert generator.calls == []
