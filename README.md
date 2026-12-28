# Research Paper RAG Assistant

[![CI](https://github.com/MarDevp/research-paper-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/MarDevp/research-paper-rag/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Ask questions about a collection of research papers and get answers that cite the paper and page.
The assistant says "I don't know" when the papers do not cover a question, and its quality is
measured: on 51 hand-reviewed questions it reaches Hit@5 0.930, faithfulness 4.975/5 and
abstention accuracy 1.000.

![Demo: asking a question and opening the cited sources](docs/img/demo.gif)

## Features

- Answers with `[n]` citations that point to a paper title and page
- An exact refusal phrase when the context is insufficient
- Measured retrieval and answer quality (Hit@k, MRR, LLM-as-judge, abstention)
- FastAPI backend and Streamlit chat UI, packaged with Docker Compose
- Gemini calls with batching, retries, throttling and SQLite caches
- Idempotent ingestion into a persistent ChromaDB store
- Tests that need no API key or network, run in GitHub Actions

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
    J --> K[FastAPI]
    K --> L[Streamlit UI]
    M[Eval dataset] --> N[Eval runner<br/>retrieval metrics + LLM judge]
    G --> N
    I --> N
```

More detail: [docs/architecture.md](docs/architecture.md).

## Quickstart

You need Git and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).
Commands are for Windows PowerShell. Never commit `.env`.

```powershell
git clone https://github.com/MarDevp/research-paper-rag.git
cd research-paper-rag
Copy-Item .env.example .env
notepad .env   # paste your key, save and close
```

### With Docker

Requires Docker Desktop. The three commands build the image, fetch and index the papers, and start
the app. The first ingestion takes several minutes because of free-tier rate limits.

```powershell
docker compose build
docker compose run --rm api sh -c "python scripts/download_papers.py && rag ingest"
docker compose up -d
```

Open the UI at http://localhost:8501. The API docs are at http://localhost:8000/docs.
Stop with `docker compose down`; the index stays in `./data`.

### Without Docker

Requires Python 3.11.

```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -c constraints.txt -e ".[dev]"
python scripts/download_papers.py; rag ingest
uvicorn rag.api.main:app
```

Then, in a second terminal in the project folder:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Usage

```powershell
rag ask "How does LoRA reduce the number of trainable parameters?"
rag retrieve "What is masked language modeling in BERT?" --k 5   # retrieval only
rag eval-retrieval                                               # Hit@k and MRR
rag eval                                                         # full evaluation
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status (`ok`, `empty_index`, `missing_api_key`) and chunk count |
| `GET /documents` | Indexed papers |
| `POST /ask` | `{"question": "...", "top_k": 8}` returns the answer and sources |

## Evaluation results

Run `eval_20261223_172139`: 51 questions (43 answerable, 8 unanswerable), chunk size 800,
overlap 120, `TOP_K=8`, `gemini-3.5-flash-lite` for generation and judging.

| Metric | Value |
|---|---|
| Hit@1 / Hit@5 | 0.791 / 0.930 |
| MRR@10 | 0.856 |
| Faithfulness (1-5, 40 answers) | 4.975 |
| Correctness (1-5, 40 answers) | 4.950 |
| Citation validity | 1.000 |
| Abstention accuracy | 1.000 |
| Over-refusal rate | 0.048 |

Two changes were measured before being adopted:

| Change | Metric | Before | After |
|---|---|---|---|
| Chunking 1000/150 to 800/120 | MRR@10 | 0.786 | 0.856 |
| Chunking 1000/150 to 800/120 | Hit@1 | 0.698 | 0.791 |
| `TOP_K` 5 to 8 | Over-refusal rate | 0.071 | 0.048 |

The `TOP_K` gain is a single question in a single run, so treat it as weak evidence.
Details: [experiments](docs/experiments.md) and [evaluation](docs/evaluation.md).

## Project structure

```text
src/rag/            loading, chunking, embeddings, retrieval, generation, CLI
src/rag/api/        FastAPI service
src/rag/evaluation/ dataset, metrics, judge, evaluation runner
app/                Streamlit UI
scripts/            paper download and manual checks
tests/              pytest suite
eval/               dataset and run reports
docs/               architecture, decisions, experiments, evaluation
data/papers.csv     paper list (PDFs, caches and database are not committed)
```

## Development

```powershell
ruff check .
ruff format --check .
pytest
```

## Design decisions

Each choice and the alternative considered are in [docs/decisions.md](docs/decisions.md).

## Limitations

- **Synthetic dataset bias:** most questions were drafted by an LLM from the chunks, then reviewed,
  so retrieval scores are probably optimistic.
- **Judge bias:** the judge is the same model as the generator.
- **Small sample:** one question is worth about 0.023 in Hit@k.
- **Page-level chunking:** text never carries across a page break; tables and formulas are noisy.
- **Prompt injection:** document text enters the prompt. The prompt treats it as data, which reduces
  but does not remove the risk.
- **Free tier:** rate limits slow ingestion and evaluation.
- **Known failures:** one question is blocked by Gemini (`PROHIBITED_CONTENT`) and two are wrongly
  refused.
- **No conversation memory:** chat history is display only.
- **No authentication:** run it locally; do not expose the API publicly.

## Future work

Hybrid BM25 and dense search, re-ranking, table and figure support, cross-page chunking.

## License

[MIT](LICENSE)
