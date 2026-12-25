"""Chat UI for the Research Paper RAG Assistant. Talks to the API only, never imports ``rag``."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_SECONDS = 120  # the API may wait and retry on Gemini rate limits


class ApiError(Exception):
    """An API failure with a message that can be shown to the user."""


def call_api(method: str, path: str, payload: dict | None = None):
    try:
        response = requests.request(
            method, f"{API_URL}{path}", json=payload, timeout=TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return response.json()
    except requests.ConnectionError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL}. Is uvicorn running?") from exc
    except requests.Timeout as exc:
        raise ApiError("The API took too long to answer. Try again.") from exc
    except requests.HTTPError as exc:
        try:
            detail = exc.response.json()["detail"]
        except (ValueError, KeyError):
            detail = f"HTTP {exc.response.status_code}"
        raise ApiError(f"The API returned an error: {detail}") from exc


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            return
        st.markdown(message["content"])
        sources = message.get("sources")
        if not sources:
            return
        cited = message["cited_indices"]
        with st.expander(f"Sources ({len(cited)} cited of {len(sources)})"):
            for source in sources:
                mark = " · cited" if source["ref"] in cited else ""
                st.markdown(f"**[{source['ref']}] {source['title']}**")
                st.caption(f"Page {source['page']} · score {source['score']:.3f}{mark}")
                st.text(source["text"])
        st.caption(f"{message['model']} · {message['latency_ms'] / 1000:.1f} s")


def sidebar() -> int:
    with st.sidebar:
        top_k = st.slider("Chunks to retrieve (top-k)", 1, 20, 8)
        if st.button("Clear chat"):
            st.session_state.messages = []
        st.subheader("Indexed papers")
        try:
            for doc in call_api("GET", "/documents"):
                st.markdown(f"- {doc['title']} ({doc['chunks']} chunks)")
        except ApiError as exc:
            st.warning(str(exc))
    return top_k


def main() -> None:
    st.set_page_config(page_title="Research Paper RAG Assistant")
    st.title("Research Paper RAG Assistant")
    st.caption("Answers cite the papers. Each question is answered on its own.")
    st.session_state.setdefault("messages", [])
    top_k = sidebar()

    for message in st.session_state.messages:
        show_message(message)

    question = st.chat_input("Ask about the papers", max_chars=1000)
    if not question:
        return
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    show_message(user_message)

    try:
        with st.spinner("Searching the papers..."):
            data = call_api("POST", "/ask", {"question": question, "top_k": top_k})
        reply = {"role": "assistant", "content": data.pop("answer"), **data}
    except ApiError as exc:
        reply = {"role": "assistant", "content": str(exc), "error": True}
    st.session_state.messages.append(reply)
    show_message(reply)


main()
