"""Command-line interface: ``rag ingest``, ``rag retrieve``, and more in later steps."""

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
from rag.ingest import ingest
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
PREVIEW_CHARS = 400


@app.callback()
def main() -> None:
    """Research Paper RAG Assistant."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")


def _make_embedder(settings: Settings, api_key: str) -> GeminiEmbedder:
    """Build the embedder with the free-tier throttle."""
    return GeminiEmbedder(
        make_client(api_key),
        settings.embedding_model,
        settings.embedding_dim,
        max_texts_per_minute=FREE_TIER_TEXTS_PER_MINUTE,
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
    try:
        api_key = settings.require_api_key()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    embedder = _make_embedder(settings, api_key)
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
    try:
        api_key = settings.require_api_key()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    store = VectorStore(settings.chroma_dir, settings.collection_name)
    if store.count() == 0:
        console.print(
            f"[red]Collection '{settings.collection_name}' is empty.[/red] "
            "Run [bold]rag ingest[/bold] first."
        )
        raise typer.Exit(code=1)

    retriever = Retriever(_make_embedder(settings, api_key), store, settings.top_k)
    try:
        results = retriever.retrieve(question, k)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    except genai_errors.APIError as exc:
        console.print(
            f"[red]The Gemini API returned an error (code {exc.code}).[/red]\n"
            "Wait a minute and try again."
        )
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


if __name__ == "__main__":
    app()
