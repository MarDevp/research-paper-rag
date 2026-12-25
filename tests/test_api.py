"""API tests with a fake pipeline and store (no network, no lifespan)."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from rag.api.main import app, get_model_name, get_pipeline, get_store
from rag.schemas import Answer, Chunk, RetrievedChunk


class FakeStore:
    def __init__(self, chunks: int = 2) -> None:
        self.chunks = chunks

    def count(self) -> int:
        return self.chunks

    def list_documents(self) -> list[dict[str, str | int]]:
        return [{"doc_id": "2106.09685", "title": "LoRA", "chunks": self.chunks}]


class FakePipeline:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, int | None]] = []

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        self.calls.append((question, top_k))
        if self.error:
            raise self.error
        chunk = Chunk(
            chunk_id="2106.09685_p1_c0",
            doc_id="2106.09685",
            title="LoRA",
            page=1,
            chunk_index=0,
            text="LoRA freezes the pre-trained weights.",
        )
        return Answer(
            question=question,
            answer="LoRA is a low-rank adaptation method [1].",
            sources=[RetrievedChunk(chunk=chunk, score=0.8)],
            cited_indices=[1],
            model="fake-model",
            latency_ms=12.0,
            prompt_version="v1",
        )


def make_client(pipeline: FakePipeline | None, store: FakeStore) -> TestClient:
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_model_name] = lambda: "fake-model"
    return TestClient(app)


@pytest.fixture(autouse=True)
def clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.clear()


def test_ask_returns_answer_and_sources() -> None:
    pipeline = FakePipeline()
    client = make_client(pipeline, FakeStore())

    response = client.post("/ask", json={"question": "  What is LoRA?  ", "top_k": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["cited_indices"] == [1]
    assert body["sources"][0]["ref"] == 1
    assert body["sources"][0]["page"] == 1
    assert pipeline.calls == [("What is LoRA?", 3)]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "ab"},
        {"question": "     "},
        {"question": "x" * 1001},
        {"question": "What is LoRA?", "top_k": 0},
        {},
    ],
)
def test_ask_rejects_invalid_input(payload: dict) -> None:
    pipeline = FakePipeline()

    response = make_client(pipeline, FakeStore()).post("/ask", json=payload)

    assert response.status_code == 422
    assert pipeline.calls == []


def test_ask_with_empty_index_returns_503() -> None:
    response = make_client(FakePipeline(), FakeStore(chunks=0)).post(
        "/ask", json={"question": "What is LoRA?"}
    )

    assert response.status_code == 503
    assert "rag ingest" in response.json()["detail"]


def test_ask_without_api_key_returns_503() -> None:
    response = make_client(None, FakeStore()).post("/ask", json={"question": "What is LoRA?"})

    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_blocked_response_returns_502() -> None:
    pipeline = FakePipeline(error=RuntimeError("Gemini returned an empty response."))

    response = make_client(pipeline, FakeStore()).post("/ask", json={"question": "What is LoRA?"})

    assert response.status_code == 502


@pytest.mark.parametrize(
    ("pipeline", "chunks", "status"),
    [(FakePipeline(), 2, "ok"), (FakePipeline(), 0, "empty_index"), (None, 2, "missing_api_key")],
)
def test_health_status(pipeline: FakePipeline | None, chunks: int, status: str) -> None:
    body = make_client(pipeline, FakeStore(chunks)).get("/health").json()

    assert body == {"status": status, "chunks_indexed": chunks, "model": "fake-model"}


def test_documents_lists_papers() -> None:
    body = make_client(FakePipeline(), FakeStore()).get("/documents").json()

    assert body == [{"doc_id": "2106.09685", "title": "LoRA", "chunks": 2}]
