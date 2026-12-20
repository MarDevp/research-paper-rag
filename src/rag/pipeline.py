"""RAGPipeline: retrieve the best chunks, then generate a grounded answer."""

import time
from typing import Protocol

from rag.schemas import Answer, RetrievedChunk


class _Retriever(Protocol):
    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]: ...


class _Generator(Protocol):
    def generate(self, question: str, sources: list[RetrievedChunk]) -> Answer: ...


class RAGPipeline:
    """Question -> retrieval -> generation -> Answer (with citations and metadata)."""

    def __init__(self, retriever: _Retriever, generator: _Generator) -> None:
        self._retriever = retriever
        self._generator = generator

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        """Answer a question. ``latency_ms`` covers retrieval and generation together."""
        started = time.perf_counter()
        sources = self._retriever.retrieve(question, top_k)
        answer = self._generator.generate(question, sources)
        total_ms = (time.perf_counter() - started) * 1000
        return answer.model_copy(update={"latency_ms": total_ms})
