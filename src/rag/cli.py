"""Command-line interface: ``rag ingest``, ``rag retrieve`` and ``rag ask``."""

import logging
from pathlib import Path
from typing import Annotated

import typer
from google.genai import errors as genai_errors
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from rag.config import Settings, get_settings
from rag.embeddings import GeminiEmbedder, make_client
from rag.generator import Generator, is_refusal
from rag.ingest import ingest
from rag.pipeline import RAGPipeline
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

# Free tier: 100 embedding requests per minute. Stay a little under it.
FREE_TIER_TEXTS_PER_MINUTE = 90

# Characters of chunk text shown by `rag retrieve`.
PREVIEW_CHARS = 200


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


def _open_store(settings: Settings) -> VectorStore:
    """Open the vector store, or exit with a hint if nothing was ingested yet."""
    store = VectorStore(settings.chroma_dir, settings.collection_name)
    if store.count() == 0:
        console.print(
            f"[red]Collection '{settings.collection_name}' is empty.[/red] "
            "Run [bold]rag ingest[/bold] first."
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
) -> None:
    """Load the PDFs, chunk them, embed them and store them in ChromaDB."""
    settings = get_settings()
    api_key = _require_api_key(settings)

    embedder = _make_embedder(settings, make_client(api_key))
    store = VectorStore(settings.chroma_dir, settings.collection_name)

    try:
        summary = ingest(
            raw_dir=RAW_DIR,
            papers_csv=PAPERS_CSV,
            store=store,
            embedder=embedder,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            strip_references=settings.strip_references,
            reset=reset,
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except genai_errors.APIError as exc:
        console.print(
            f"[red]The Gemini API returned an error (code {exc.code}).[/red]\n"
            "Progress is saved in the cache: wait a minute, then run "
            "[bold]rag ingest[/bold] again to continue where it stopped."
        )
        raise typer.Exit(code=1) from exc

    table = Table(title="Ingestion summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Collection", settings.collection_name)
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


if __name__ == "__main__":
    app()
