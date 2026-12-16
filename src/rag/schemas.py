"""Data models shared across the project (see PROJECT_GUIDE.md, section 3.2)."""

from pydantic import BaseModel, Field


class Page(BaseModel):
    """Cleaned text of one PDF page. `page` is 1-based."""

    doc_id: str
    title: str
    page: int = Field(ge=1)
    text: str


class Chunk(BaseModel):
    """A piece of a page, the unit we embed and retrieve."""

    chunk_id: str  # f"{doc_id}_p{page}_c{chunk_index}"
    doc_id: str
    title: str
    page: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str


class RetrievedChunk(BaseModel):
    """A chunk returned by the retriever. `score` is cosine similarity (higher is better)."""

    chunk: Chunk
    score: float


class Answer(BaseModel):
    """Final output of the RAG pipeline."""

    question: str
    answer: str
    sources: list[RetrievedChunk]
    cited_indices: list[int] = Field(default_factory=list)
    model: str
    latency_ms: float
    prompt_version: str
