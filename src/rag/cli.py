"""Command-line interface: ingest, retrieve, ask, eval-retrieval and eval (``rag <command>``)."""

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from google.genai import errors as genai_errors
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from rag.config import Settings, experiment_collection_name, get_settings
from rag.embeddings import GeminiEmbedder, make_client
from rag.evaluation.dataset import load_dataset
from rag.evaluation.judge import Judge
from rag.evaluation.retrieval_metrics import aggregate, evaluate_retrieval, save_report
from rag.evaluation.run_eval import (
    METRIC_LABELS,
    AnswerCache,
    Throttle,
    evaluate,
    save_run,
)
from rag.generator import Generator, is_refusal
from rag.ingest import ingest
from rag.pipeline import RAGPipeline
from rag.prompts import JUDGE_PROMPT_VERSION, PROMPT_VERSION
from rag.retriever import Retriever
from rag.vectorstore import VectorStore

app = typer.Typer(
    help="Research Paper RAG Assistant.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

RAW_DIR = Path("data/raw")
PAPERS_CSV = Path("data/papers.csv")
DATASET_PATH = Path("eval/dataset.jsonl")
RESULTS_DIR = Path("eval/results")

# Free tier: 100 embedding requests per minute. Stay a little under it.
FREE_TIER_TEXTS_PER_MINUTE = 90

# Characters of chunk text shown by `rag retrieve`.
PREVIEW_CHARS = 200

# Default generation requests per minute for `rag eval`. Lower it if you keep getting 429.
EVAL_REQUESTS_PER_MINUTE = 10


@app.callback()
def main() -> None:
    """Research Paper RAG Assistant."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")


def _require_api_key(settings: Settings) -> str:
    """Return the Gemini key or print a clear message and exit."""
    try:
        return settings.require_api_key()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


def _open_store(settings: Settings, collection: str | None = None) -> VectorStore:
    """Open the vector store, or exit with a hint if nothing was ingested yet."""
    name = collection or settings.collection_name
    store = VectorStore(settings.chroma_dir, name)
    if store.count() == 0:
        console.print(
            f"[red]Collection '{name}' is empty.[/red] "
            "Run [bold]rag ingest[/bold] first (or check the collection name)."
        )
        raise typer.Exit(code=1)
    return store


def _make_embedder(settings: Settings, client: object) -> GeminiEmbedder:
    """Build the embedder with the free-tier throttle."""
    return GeminiEmbedder(
        client,
        settings.embedding_model,
        settings.embedding_dim,
        max_texts_per_minute=FREE_TIER_TEXTS_PER_MINUTE,
    )


def _print_api_error(exc: genai_errors.APIError) -> None:
    console.print(
        f"[red]The Gemini API returned an error (code {exc.code}).[/red]\n"
        "Wait a minute and try again."
    )


@app.command("ingest")
def ingest_command(
    reset: Annotated[
        bool,
        typer.Option("--reset", help="Drop the collection before ingesting."),
    ] = False,
    chunk_size: Annotated[
        int | None,
        typer.Option("--chunk-size", min=100, help="Characters per chunk (default: CHUNK_SIZE)."),
    ] = None,
    chunk_overlap: Annotated[
        int | None,
        typer.Option(
            "--chunk-overlap", min=0, help="Overlap in characters (default: CHUNK_OVERLAP)."
        ),
    ] = None,
    collection: Annotated[
        str | None,
        typer.Option(
            "--collection",
            help="Collection name. Default: COLLECTION_NAME, or papers_cs<size>_ov<overlap> "
            "when a chunking option is given.",
        ),
    ] = None,
) -> None:
    """Load the PDFs, chunk them, embed them and store them in ChromaDB."""
    settings = get_settings()
    api_key = _require_api_key(settings)

    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    if overlap >= size:
        console.print(
            f"[red]Chunk overlap ({overlap}) must be smaller than chunk size ({size}).[/red]"
        )
        raise typer.Exit(code=1)
    if collection is not None:
        name = collection
    elif chunk_size is None and chunk_overlap is None:
        name = settings.collection_name
    else:
        name = experiment_collection_name(size, overlap)

    embedder = _make_embedder(settings, make_client(api_key))
    store = VectorStore(settings.chroma_dir, name)

    try:
        summary = ingest(
            raw_dir=RAW_DIR,
            papers_csv=PAPERS_CSV,
            store=store,
            embedder=embedder,
            chunk_size=size,
            chunk_overlap=overlap,
            strip_references=settings.strip_references,
            reset=reset,
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except genai_errors.APIError as exc:
        console.print(
            f"[red]The Gemini API returned an error (code {exc.code}).[/red]\n"
            "Progress is saved in the cache: wait a minute, then run the same "
            "[bold]rag ingest[/bold] command again to continue where it stopped."
        )
        raise typer.Exit(code=1) from exc

    table = Table(title="Ingestion summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Collection", name)
    table.add_row("Chunk size / overlap", f"{size} / {overlap}")
    table.add_row("Documents", str(summary.docs))
    table.add_row("Pages", str(summary.pages))
    table.add_row("Chunks", str(summary.chunks))
    table.add_row("Stored in Chroma", str(summary.stored))
    table.add_row("Embedding API calls", str(summary.api_calls))
    table.add_row("Time (s)", f"{summary.seconds:.1f}")
    console.print(table)


@app.command("retrieve")
def retrieve_command(
    question: Annotated[str, typer.Argument(help="The question to search for.")],
    k: Annotated[
        int | None,
        typer.Option("--k", "-k", min=1, help="Number of chunks to return (default: TOP_K)."),
    ] = None,
) -> None:
    """Debug: show the top-k chunks retrieved for a question (no LLM involved)."""
    settings = get_settings()
    api_key = _require_api_key(settings)
    store = _open_store(settings)

    embedder = _make_embedder(settings, make_client(api_key))
    retriever = Retriever(embedder, store, settings.top_k)
    try:
        results = retriever.retrieve(question, k)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except genai_errors.APIError as exc:
        _print_api_error(exc)
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Top {len(results)} chunks", show_lines=True)
    table.add_column("#", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Title")
    table.add_column("Page", justify="right")
    table.add_column("Preview")
    for rank, item in enumerate(results, start=1):
        text = " ".join(item.chunk.text.split())
        preview = text[:PREVIEW_CHARS] + ("..." if len(text) > PREVIEW_CHARS else "")
        table.add_row(
            str(rank),
            f"{item.score:.3f}",
            escape(item.chunk.title),
            str(item.chunk.page),
            escape(preview),
        )
    console.print(table)


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    k: Annotated[
        int | None,
        typer.Option("--k", "-k", min=1, help="Number of chunks to retrieve (default: TOP_K)."),
    ] = None,
) -> None:
    """Answer a question from the papers, with citations and a sources table."""
    settings = get_settings()
    api_key = _require_api_key(settings)
    store = _open_store(settings)

    client = make_client(api_key)
    retriever = Retriever(_make_embedder(settings, client), store, settings.top_k)
    generator = Generator(settings.generation_model, client)
    pipeline = RAGPipeline(retriever, generator)

    try:
        answer = pipeline.ask(question, k)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except genai_errors.APIError as exc:
        _print_api_error(exc)
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print()
    console.print(escape(answer.answer), highlight=False)
    console.print()
    if is_refusal(answer.answer):
        console.print("[yellow]No answer: the papers do not cover this question.[/yellow]")
    elif not answer.cited_indices:
        console.print("[yellow]Warning: the answer contains no valid citation.[/yellow]")

    table = Table(title="Sources", show_lines=True)
    table.add_column("Ref", justify="right")
    table.add_column("Cited")
    table.add_column("Title")
    table.add_column("Page", justify="right")
    table.add_column("Score", justify="right")
    for number, item in enumerate(answer.sources, start=1):
        table.add_row(
            escape(f"[{number}]"),
            "yes" if number in answer.cited_indices else "",
            escape(item.chunk.title),
            str(item.chunk.page),
            f"{item.score:.3f}",
        )
    console.print(table)
    console.print(
        f"[dim]model={answer.model}  prompt={answer.prompt_version}  "
        f"latency={answer.latency_ms / 1000:.1f} s[/dim]"
    )


@app.command("eval-retrieval")
def eval_retrieval_command(
    collection: Annotated[
        str | None,
        typer.Option(
            "--collection", help="Chroma collection to evaluate (default: COLLECTION_NAME)."
        ),
    ] = None,
    k: Annotated[
        int,
        typer.Option("--k", "-k", min=5, help="Chunks retrieved per question (at least 5)."),
    ] = 10,
) -> None:
    """Measure retrieval quality (Hit@1/3/5 and MRR) on the answerable evaluation questions."""
    settings = get_settings()
    api_key = _require_api_key(settings)
    name = collection or settings.collection_name
    store = _open_store(settings, name)

    try:
        items = load_dataset(DATASET_PATH)
    except (OSError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc

    retriever = Retriever(_make_embedder(settings, make_client(api_key)), store, settings.top_k)
    now = datetime.now()
    try:
        with console.status("Retrieving chunks for every answerable question..."):
            results = evaluate_retrieval(items, retriever.retrieve, k)
        metrics = aggregate(results)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except genai_errors.APIError as exc:
        _print_api_error(exc)
        raise typer.Exit(code=1) from exc

    report = {
        "run_at": now.isoformat(timespec="seconds"),
        "collection": name,
        "chunks_in_collection": store.count(),
        "k": k,
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
        "dataset": DATASET_PATH.as_posix(),
        "metrics": metrics.model_dump(),
        "questions": [r.model_dump(mode="json") for r in results],
    }
    path = save_report(RESULTS_DIR, name, now.strftime("%Y%m%d_%H%M%S"), report)

    table = Table(title=f"Retrieval: collection '{name}', k={k}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Questions", str(metrics.n_questions))
    table.add_row("Hit@1", f"{metrics.hit_at_1:.3f}")
    table.add_row("Hit@3", f"{metrics.hit_at_3:.3f}")
    table.add_row("Hit@5", f"{metrics.hit_at_5:.3f}")
    table.add_row(f"MRR@{k}", f"{metrics.mrr:.3f}")
    console.print(table)

    misses = [r.id for r in results if r.first_hit_rank is None]
    console.print(f"Misses within top {k} ({len(misses)}): {', '.join(misses) or 'none'}")
    console.print(f"[dim]Report saved to {path.as_posix()}[/dim]")


@app.command("eval")
def eval_command(
    collection: Annotated[
        str | None,
        typer.Option(
            "--collection", help="Chroma collection to evaluate (default: COLLECTION_NAME)."
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", "-n", min=1, help="Evaluate only the first N questions."),
    ] = None,
    rpm: Annotated[
        int,
        typer.Option("--rpm", min=1, help="Maximum generation and judge requests per minute."),
    ] = EVAL_REQUESTS_PER_MINUTE,
) -> None:
    """Evaluate the whole system (retrieval and answers) and write a report."""
    settings = get_settings()
    api_key = _require_api_key(settings)
    name = collection or settings.collection_name
    store = _open_store(settings, name)

    try:
        items = load_dataset(DATASET_PATH)[:limit]
    except (OSError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc

    client = make_client(api_key)
    throttle = Throttle(client, rpm)
    retriever = Retriever(_make_embedder(settings, client), store, settings.top_k)
    generator = Generator(settings.generation_model, throttle)
    judge = Judge(settings.judge_model, throttle)

    try:
        with console.status("Evaluating...") as status:
            results = evaluate(
                items,
                retriever.retrieve,
                generator,
                settings.generation_model,
                judge,
                AnswerCache(),
                settings.top_k,
                waited=lambda: throttle.slept,
                progress=lambda message: status.update(f"Evaluating {escape(message)}"),
            )
    except genai_errors.APIError as exc:
        console.print(
            f"[red]Evaluation stopped: {escape(str(exc))}[/red]\n"
            "Finished answers and verdicts are cached: run the same command again to resume."
        )
        raise typer.Exit(code=1) from exc

    # Chunking comes from the collection name when it follows contract 3.6.
    match = re.fullmatch(r"papers_cs(\d+)_ov(\d+)", name)
    size, overlap = match.groups() if match else (settings.chunk_size, settings.chunk_overlap)
    config = {
        "collection": name,
        "chunks_in_collection": store.count(),
        "chunk_size": int(size),
        "chunk_overlap": int(overlap),
        "top_k": settings.top_k,
        "retrieval_metrics_k": 10,
        "generation_model": settings.generation_model,
        "judge_model": settings.judge_model,
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
        "prompt_version": PROMPT_VERSION,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "dataset": DATASET_PATH.as_posix(),
        "limit": limit,
    }
    run_id = f"eval_{datetime.now():%Y%m%d_%H%M%S}" + (f"_limit{limit}" if limit else "")
    json_path, md_path, metrics = save_run(RESULTS_DIR, run_id, config, results)

    table = Table(title=f"Evaluation: {run_id}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for key, label in METRIC_LABELS.items():
        value = metrics[key]
        if value is None:
            table.add_row(label, "n/a")
        else:
            table.add_row(label, f"{value:.3f}" if isinstance(value, float) else str(value))
    console.print(table)
    console.print(f"API calls: {throttle.requests} generation and judge")
    console.print(f"[dim]Reports: {json_path.as_posix()} and {md_path.as_posix()}[/dim]")


if __name__ == "__main__":
    app()
