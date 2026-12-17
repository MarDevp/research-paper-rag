"""Manual check for the embedder (makes 1 real API call the first time).

Run from the repo root:
    python scripts\\smoke_embeddings.py
"""

import logging
import math
import os

from dotenv import load_dotenv

from rag.embeddings import GeminiEmbedder, make_client


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is missing from .env")
    model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    dim = int(os.getenv("EMBEDDING_DIM", "768"))

    sentences = [
        "cat sits on mat",
        "a kitten rests on a rug",
        "quarterly tax filing deadline",
        "attention is all you need",
        "retrieval augmented generation",
    ]

    embedder = GeminiEmbedder(make_client(api_key), model, dim)
    vectors = embedder.embed_documents(sentences)
    print(f"vector lengths: {sorted({len(v) for v in vectors})}")
    print(f"API calls (first run): {embedder.api_calls}")

    similar = cosine(vectors[0], vectors[1])
    different = cosine(vectors[0], vectors[2])
    print(f"cosine(cat, kitten)   = {similar:.3f}")
    print(f"cosine(cat, tax)      = {different:.3f}")
    print(f"similar > different:    {similar > different}")

    # A brand-new embedder reading the same cache file: should need 0 API calls.
    again = GeminiEmbedder(make_client(api_key), model, dim)
    again.embed_documents(sentences)
    print(f"API calls (second run): {again.api_calls}")


if __name__ == "__main__":
    main()
