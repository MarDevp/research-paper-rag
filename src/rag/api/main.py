"""FastAPI service: GET /health, GET /documents and POST /ask."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field, StringConstraints

from rag.config import get_settings
from rag.embeddings import GeminiEmbedder, make_client
from rag.generator import Generator
from rag.pipeline import RAGPipeline
from rag.retriever import Retriever
from rag.schemas import Answer
from rag.vectorstore import VectorStore

logger = logging.getLogger(__name__)

# Free tier: 100 embedding requests per minute. Stay a little under it.
FREE_TIER_TEXTS_PER_MINUTE = 90

# The Streamlit UI's default addresses.
ALLOWED_ORIGINS = ["http://localhost:8501", "http://127.0.0.1:8501"]


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)
    ]
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    ref: int  # the [n] used in the answer
    doc_id: str
    title: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    cited_indices: list[int]
    latency_ms: float
    model: str
    prompt_version: str


class Health(BaseModel):
    status: str  # "ok", "empty_index" or "missing_api_key"
    chunks_indexed: int
    model: str


class Document(BaseModel):
    doc_id: str
    title: str
    chunks: int


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the store and the pipeline once. A missing key does not stop the server."""
    settings = get_settings()
    store = VectorStore(settings.chroma_dir, settings.collection_name)
    pipeline = None
    if settings.gemini_api_key:
        client = make_client(settings.gemini_api_key)
        embedder = GeminiEmbedder(
            client,
            settings.embedding_model,
            settings.embedding_dim,
            max_texts_per_minute=FREE_TIER_TEXTS_PER_MINUTE,
        )
        pipeline = RAGPipeline(
            Retriever(embedder, store, settings.top_k),
            Generator(settings.generation_model, client),
        )
    app.state.store = store
    app.state.pipeline = pipeline
    yield


app = FastAPI(title="Research Paper RAG Assistant", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def get_store(request: Request) -> VectorStore:
    return request.app.state.store


def get_pipeline(request: Request) -> RAGPipeline | None:
    """The pipeline, or None when the API key is missing."""
    return request.app.state.pipeline


def get_model_name() -> str:
    return get_settings().generation_model


StoreDep = Annotated[VectorStore, Depends(get_store)]
PipelineDep = Annotated[RAGPipeline | None, Depends(get_pipeline)]


@app.get("/health")
def health(
    store: StoreDep,
    pipeline: PipelineDep,
    model: Annotated[str, Depends(get_model_name)],
) -> Health:
    count = store.count()
    if pipeline is None:
        status = "missing_api_key"
    elif count == 0:
        status = "empty_index"
    else:
        status = "ok"
    return Health(status=status, chunks_indexed=count, model=model)


@app.get("/documents")
def documents(store: StoreDep) -> list[Document]:
    return [Document(**doc) for doc in store.list_documents()]


@app.post("/ask")
def ask(body: AskRequest, store: StoreDep, pipeline: PipelineDep) -> AskResponse:
    if pipeline is None:
        raise HTTPException(503, "GEMINI_API_KEY is not set. Add it to .env and restart.")
    if store.count() == 0:
        raise HTTPException(503, "The index is empty. Run 'rag ingest', then try again.")
    try:
        answer: Answer = pipeline.ask(body.question, body.top_k)
    except genai_errors.APIError as exc:
        logger.warning("Gemini API error: %s", exc)
        status = 429 if exc.code == 429 else 502
        raise HTTPException(status, f"The Gemini API returned an error (code {exc.code}).") from exc
    except RuntimeError as exc:  # empty or blocked response
        logger.warning("Generation failed: %s", exc)
        raise HTTPException(502, str(exc)) from exc
    return AskResponse(
        answer=answer.answer,
        sources=[
            Source(
                ref=ref,
                doc_id=item.chunk.doc_id,
                title=item.chunk.title,
                page=item.chunk.page,
                score=item.score,
                text=item.chunk.text,
            )
            for ref, item in enumerate(answer.sources, start=1)
        ],
        cited_indices=answer.cited_indices,
        latency_ms=answer.latency_ms,
        model=answer.model,
        prompt_version=answer.prompt_version,
    )
