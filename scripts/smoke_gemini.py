"""Smoke test: verifies the API key works for generation and embeddings."""

import sys

from google import genai
from google.genai import types

from rag.config import get_settings


def main() -> None:
    settings = get_settings()
    if not settings.gemini_api_key:
        sys.exit("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")

    client = genai.Client(api_key=settings.gemini_api_key)

    # 1) Generation
    response = client.models.generate_content(
        model=settings.generation_model,
        contents="In one sentence, what is retrieval-augmented generation?",
    )
    print(f"[generation] model={settings.generation_model}")
    print(response.text)

    # 2) Embeddings
    result = client.models.embed_content(
        model=settings.embedding_model,
        contents="hello world",
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=settings.embedding_dim,
        ),
    )
    vector = result.embeddings[0].values
    print(f"[embedding] model={settings.embedding_model}")
    print(f"embedding dim = {len(vector)}")


if __name__ == "__main__":
    main()
