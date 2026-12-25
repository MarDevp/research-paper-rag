"""UI tests with a faked API (no server, no network)."""

from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")


class FakeResponse:
    def __init__(self, data: object) -> None:
        self.data = data

    def raise_for_status(self) -> None:
        pass

    def json(self) -> object:
        return self.data


def fake_request(method: str, url: str, **kwargs: object) -> FakeResponse:
    if url.endswith("/documents"):
        return FakeResponse([{"doc_id": "d", "title": "LoRA", "chunks": 1}])
    source = {"ref": 1, "title": "LoRA", "page": 2, "score": 0.8, "text": "chunk text"}
    return FakeResponse(
        {
            "answer": "LoRA is a method [1].",
            "sources": [source],
            "cited_indices": [1],
            "model": "fake",
            "latency_ms": 1000.0,
        }
    )


def test_question_shows_answer_and_sources(monkeypatch) -> None:
    monkeypatch.setattr(requests, "request", fake_request)
    app = AppTest.from_file(APP, default_timeout=30).run()

    app.chat_input[0].set_value("What is LoRA?").run()

    assert not app.exception
    assert any(m.value == "LoRA is a method [1]." for m in app.markdown)
    assert app.expander[0].label == "Sources (1 cited of 1)"


def test_api_down_shows_readable_message(monkeypatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise requests.ConnectionError

    monkeypatch.setattr(requests, "request", refuse)
    app = AppTest.from_file(APP, default_timeout=30).run()

    app.chat_input[0].set_value("What is LoRA?").run()

    assert not app.exception
    assert "Cannot reach the API" in app.error[0].value
