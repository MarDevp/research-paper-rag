# Architecture

## Indexing (`rag ingest`)

```mermaid
flowchart LR
    A[data/papers.csv + data/raw] --> B[loader.py]
    B -->|Page| C[chunking.py]
    C -->|Chunk| D[embeddings.py]
    D -->|vectors| E[(vectorstore.py<br/>ChromaDB)]
    D <--> F[(embedding cache)]
```

## Answering

```mermaid
sequenceDiagram
    participant U as Streamlit UI
    participant A as FastAPI
    participant R as Retriever
    participant G as Generator
    U->>A: POST /ask
    A->>R: question, top_k
    R->>R: embed query, search ChromaDB
    R-->>A: ranked chunks
    A->>G: question, chunks
    G-->>A: answer, cited indices
    A-->>U: answer and sources
```

## Components

| Module | Responsibility |
|---|---|
| `loader.py` | PDF to cleaned pages, references removed |
| `chunking.py` | Pages to overlapping chunks that keep their page number |
| `embeddings.py` | Gemini embeddings: batching, retries, throttle, cache |
| `vectorstore.py` | ChromaDB wrapper with cosine similarity and idempotent upsert |
| `ingest.py` | Load, chunk, embed, store |
| `retriever.py` | Question to top-k chunks |
| `prompts.py` | Versioned generation and judge prompts |
| `generator.py` | Gemini call, citation parsing, refusal detection |
| `pipeline.py` | Retriever plus generator |
| `api/main.py` | `/health`, `/documents`, `/ask` |
| `cli.py` | `rag` commands |
| `evaluation/` | Dataset, retrieval metrics, judge, runner, experiment table |
| `app/streamlit_app.py` | Chat UI; talks to the API over HTTP only |

Data models (`schemas.py`): `Page`, `Chunk`, `RetrievedChunk`, `Answer`. A chunk id is
`{doc_id}_p{page}_c{chunk_index}`.

## Runtime and storage

Docker Compose runs two containers from one image: `api` (port 8000) and `ui` (port 8501, calls
`http://api:8000`). Both ports are bound to `127.0.0.1`. The `api` container mounts `./data`, which
holds the PDFs (`raw/`), the vector store (`chroma/`) and the SQLite caches (`cache/`). The API key
is read from `.env` at runtime.
