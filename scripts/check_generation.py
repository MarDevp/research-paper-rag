"""Manual check for Step 3.2: a grounded answer with valid citations, and an exact refusal."""

import sys

from rag.config import get_settings
from rag.embeddings import GeminiEmbedder, make_client
from rag.generator import Generator
from rag.prompts import REFUSAL_PHRASE
from rag.retriever import Retriever
from rag.vectorstore import VectorStore

ANSWERABLE = "How does LoRA reduce the number of trainable parameters?"
UNRELATED = "What is the capital of Australia?"


def main() -> int:
    settings = get_settings()
    api_key = settings.require_api_key()
    client = make_client(api_key)
    embedder = GeminiEmbedder(
        client,
        settings.embedding_model,
        settings.embedding_dim,
        max_texts_per_minute=90,
    )
    store = VectorStore(settings.chroma_dir, settings.collection_name)
    retriever = Retriever(embedder, store, settings.top_k)
    generator = Generator(settings.generation_model, client)

    ok = True
    for question in (ANSWERABLE, UNRELATED):
        answer = generator.generate(question, retriever.retrieve(question))
        print("=" * 80)
        print(f"Q: {question}")
        print(f"A: {answer.answer}")
        print(f"cited_indices={answer.cited_indices}")
        for n in answer.cited_indices:
            chunk = answer.sources[n - 1].chunk
            print(f"  [{n}] {chunk.title}, p.{chunk.page}")
        print(
            f"model={answer.model} prompt_version={answer.prompt_version} "
            f"latency={answer.latency_ms:.0f} ms"
        )

        if question == ANSWERABLE:
            passed = bool(answer.cited_indices)
            label = "answerable question has a valid citation"
        else:
            passed = answer.answer == REFUSAL_PHRASE
            label = "unrelated question returns the exact refusal"
        verdict = "OK" if passed else "FAIL"
        print(f"CHECK {label}: {verdict}")
        ok = ok and passed

    print("=" * 80)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
