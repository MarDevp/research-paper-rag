"""Draft an evaluation dataset: Gemini writes one question per sampled chunk.

Run from the repo root:  python -m rag.evaluation.generate_dataset
The output is a DRAFT (reviewed=false). Review every line by hand before using it.
"""

import argparse
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from rag.chunking import chunk_pages
from rag.config import get_settings
from rag.embeddings import _is_retryable, _with_server_hint, make_client
from rag.evaluation.dataset import EvalItem
from rag.loader import load_corpus
from rag.schemas import Chunk

logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PAPERS_CSV = Path("data/papers.csv")
DEFAULT_OUTPUT = Path("eval/dataset.jsonl")
DEFAULT_SOURCES = Path("data/cache/dataset_sources.md")  # gitignored review aid

MIN_CHARS = 400  # skip very short chunks
MIN_ALPHA_RATIO = 0.65  # skip tables and number soup
PER_DOC = 4  # 10 papers x 4 = 40 drafts; review will remove some
TEMPERATURE = 0.3

SYSTEM_PROMPT = (
    "You write evaluation questions for a question-answering system over research papers. "
    "You receive one excerpt from a paper. Write ONE question that can be answered only from "
    "this excerpt, and its reference answer.\n"
    "Rules:\n"
    "- The question must be self-contained: someone who has not seen the excerpt must "
    "understand it. Name the specific method, model, dataset or concept it is about, so that "
    "only this paper can answer it.\n"
    "- Never write 'the text', 'the passage', 'the context', 'the excerpt' or 'the above'.\n"
    "- Prefer a concrete fact, number, definition or design choice. Avoid generic questions "
    "that any paper could answer.\n"
    "- Paraphrase: do not copy long phrases from the excerpt into the question.\n"
    "- The reference answer is 1 to 3 sentences and uses only information from the excerpt.\n"
    "- If the excerpt has no substantive, self-contained content (only a table, a list of "
    "names, boilerplate or a fragment), return empty strings for both fields."
)


class GeneratedQA(BaseModel):
    """JSON shape requested from Gemini."""

    question: str
    reference_answer: str


def is_eligible(chunk: Chunk) -> bool:
    """Long enough and mostly letters (skips tables, equations and number lists)."""
    text = chunk.text
    if len(text) < MIN_CHARS:
        return False
    return sum(ch.isalpha() for ch in text) / len(text) >= MIN_ALPHA_RATIO


def sample_chunks(chunks: list[Chunk], per_doc: int, seed: int) -> list[Chunk]:
    """Pick up to ``per_doc`` eligible chunks from every document (stratified, reproducible)."""
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        if is_eligible(chunk):
            by_doc[chunk.doc_id].append(chunk)
    rng = random.Random(seed)
    picked: list[Chunk] = []
    for doc_id in sorted(by_doc):
        pool = by_doc[doc_id]
        picked.extend(rng.sample(pool, min(per_doc, len(pool))))
    # Reading order (paper, page) makes the manual review easier.
    return sorted(picked, key=lambda c: (c.doc_id, c.page, c.chunk_index))


def build_user_prompt(chunk: Chunk) -> str:
    """The excerpt shown to Gemini."""
    return f"Paper: {chunk.title}\n\nExcerpt (page {chunk.page}):\n{chunk.text}"


def generate_qa(client: Any, model: str, chunk: Chunk, max_attempts: int = 6) -> GeneratedQA | None:
    """Ask Gemini (JSON mode) for one question. Returns None if the chunk was unusable."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=TEMPERATURE,
        response_mime_type="application/json",
        response_schema=GeneratedQA,
    )
    for attempt in Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=_with_server_hint(wait_exponential(multiplier=2, min=2, max=60)),
        retry=retry_if_exception(_is_retryable),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    ):
        with attempt:
            response = client.models.generate_content(
                model=model, contents=build_user_prompt(chunk), config=config
            )
    try:
        qa = GeneratedQA.model_validate_json(response.text or "")
    except ValidationError:
        return None
    if not qa.question.strip() or not qa.reference_answer.strip():
        return None
    return qa


def _source_block(item: EvalItem, chunk: Chunk) -> str:
    """Review aid: the question, the answer and the chunk it came from."""
    return (
        f"## {item.id} | {chunk.doc_id} | page {chunk.page} | {chunk.title}\n\n"
        f"**Q:** {item.question}\n\n"
        f"**A:** {item.reference_answer}\n\n"
        f"Source chunk:\n\n```text\n{chunk.text}\n```\n\n"
    )


def main() -> None:
    """Generate the draft dataset."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Draft the evaluation dataset with Gemini.")
    parser.add_argument("--per-doc", type=int, default=PER_DOC, help="Chunks sampled per paper.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (reproducible sample).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sources-out", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--pause", type=float, default=5.0, help="Seconds between API calls.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file (this ERASES any manual review!).",
    )
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        sys.exit(
            f"{args.output} already exists and may contain your manual review. "
            "Refusing to overwrite it (use --force if you really want to start over)."
        )

    settings = get_settings()
    try:
        api_key = settings.require_api_key()
    except RuntimeError as exc:
        sys.exit(str(exc))

    pages = load_corpus(RAW_DIR, PAPERS_CSV, strip_references=settings.strip_references)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    sample = sample_chunks(chunks, args.per_doc, args.seed)
    print(f"Sampled {len(sample)} chunks from {len({c.doc_id for c in sample})} documents.")

    client = make_client(api_key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.sources_out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    with (
        args.output.open("w", encoding="utf-8", newline="\n") as out,
        args.sources_out.open("w", encoding="utf-8", newline="\n") as sources_out,
    ):
        for number, chunk in enumerate(sample, start=1):
            label = f"[{number}/{len(sample)}] {chunk.doc_id} p.{chunk.page}"
            try:
                qa = generate_qa(client, settings.generation_model, chunk)
            except genai_errors.APIError as exc:
                print(f"{label}: API error {exc.code}, skipped")
                skipped += 1
                continue
            if qa is None:
                print(f"{label}: unusable chunk, skipped")
                skipped += 1
                continue
            try:
                item = EvalItem(
                    id=f"q{written + 1:03d}",
                    question=qa.question,
                    reference_answer=qa.reference_answer.strip(),
                    doc_id=chunk.doc_id,
                    pages=[chunk.page],
                    question_type="factual",
                    reviewed=False,
                )
            except ValidationError as exc:
                reason = exc.errors()[0]["msg"]
                print(f"{label}: rejected ({reason}), skipped")
                skipped += 1
                continue
            out.write(item.model_dump_json() + "\n")
            out.flush()
            sources_out.write(_source_block(item, chunk))
            sources_out.flush()
            written += 1
            print(f"{label}: {item.id} ok")
            if number < len(sample) and args.pause > 0:
                time.sleep(args.pause)

    print(f"\nDone: {written} drafts written to {args.output} ({skipped} skipped).")
    print(f"Review aid (question, answer and source chunk): {args.sources_out}")
    print("Next: review every line by hand, then set reviewed to true.")


if __name__ == "__main__":
    main()
