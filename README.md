# Research Paper RAG Assistant
[![CI](https://github.com/MarDevp/research-paper-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/MarDevp/research-paper-rag/actions/workflows/ci.yml)

A chatbot that answers questions over a collection of research papers (arXiv PDFs), with **cited sources**
(paper title and page). It uses the Gemini API, ChromaDB and a deliberately small amount of framework code,
so every step of Retrieval-Augmented Generation (RAG) is visible and testable.

> Status: working end-to-end pipeline (`v0.1.0`). Evaluation, API, UI and Docker come next.

## Features

- PDF loading with PyMuPDF (text cleaning, hyphen re-joining, references stripped)
- Page-level chunking with exact page numbers for citations
- Gemini embeddings with batching, retries, client-side throttling and a SQLite disk cache
- Persistent ChromaDB vector store (cosine similarity), idempotent ingestion
- Grounded answers with `[n]` citations and an exact refusal phrase when the papers do not cover the question
- Debug command to inspect retrieval without calling the LLM

## Architecture

```mermaid
flowchart LR
    A[arXiv PDFs] --> B[Loader<br/>PyMuPDF]
    B --> C[Chunker<br/>page-level metadata]
    C --> D[Gemini Embeddings<br/>+ disk cache]
    D --> E[(ChromaDB)]
    Q[User question] --> F[Embed query]
    F --> G[Retriever top-k]
    E --> G
    G --> H[Prompt builder<br/>numbered context]
    H --> I[Gemini generation]
    I --> J[Answer + citations]
```

## Quickstart (Windows, PowerShell)

Requirements: Python 3.11, Git, and a free Gemini API key from
[Google AI Studio](https://aistudio.google.com).

```powershell
git clone https://github.com/MarDevp/research-paper-rag.git
cd research-paper-rag
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

Create your `.env` from the template and paste your key into it (never commit this file):

```powershell
Copy-Item .env.example .env
notepad .env
```

Download the papers listed in `data/papers.csv`, then ingest them. The first ingestion takes several
minutes because of the free-tier rate limit (embeddings are cached, so later runs are instant):

```powershell
python scripts/download_papers.py
rag ingest
```

Ask a question:

```powershell
rag ask "How does LoRA reduce the number of trainable parameters?"
```

The output has the answer with `[n]` citations and a table of the retrieved sources (title, page, score,
and which ones were cited). If the papers do not contain the answer, the assistant replies with
`I don't know based on the provided papers.`

Inspect retrieval only (no LLM):

```powershell
rag retrieve "What is masked language modeling in BERT?" --k 5
```

## Development

```powershell
ruff check .
ruff format --check .
pytest
```

Tests run without a Gemini key or network access (fake clients).

## Project structure

```text
src/rag/
  config.py        settings from environment variables
  schemas.py       Pydantic models (Page, Chunk, RetrievedChunk, Answer)
  loader.py        PDF -> cleaned pages
  chunking.py      pages -> overlapping chunks
  embeddings.py    Gemini embedder (batching, retries, throttle, SQLite cache)
  vectorstore.py   ChromaDB wrapper
  ingest.py        load -> chunk -> embed -> store
  retriever.py     question -> top-k chunks
  prompts.py       prompt text and context formatting
  generator.py     Gemini call, citation parsing, refusal detection
  pipeline.py      retriever + generator
  cli.py           rag ingest | retrieve | ask
scripts/           download, stats and manual check scripts
tests/             pytest suite
docs/              experiments and notes
data/papers.csv    list of papers (PDFs and databases are not committed)
```

## Known limitations (so far)

- Chunking is per page: a sentence split by a page break starts the next page's first chunk without its beginning.
- Formulas and tables are extracted as plain text and can be noisy.
- Document text is inserted into the prompt, so prompt injection through documents is possible; the prompt tells the model to treat context as data, which reduces but does not remove the risk.
- Free-tier rate limits slow down the first ingestion.

## License

MIT
