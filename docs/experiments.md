# Experiments

## Manual sanity check (Step 3.1)

Date: 2026-12-20

Config: chunk size 1000, overlap 150, top-k 5, collection `papers` (634 chunks, 10 papers, 114 pages),
embedding model `gemini-embedding-001` (768 dims, cosine similarity).
Verdict = is a relevant chunk in the top 3 (judged by eye)?

| # | Question | Expected paper | Rank of first relevant chunk | Verdict |
|---|---|---|---|---|
| 1 | Why does the Transformer use multi-head attention? | 1706.03762 | 1 (p.5) | Pass |
| 2 | What is masked language modeling in BERT? | 1810.04805 | 1 (p.1) | Pass |
| 3 | How does LoRA reduce the number of trainable parameters? | 2106.09685 | 1 (p.6) | Pass |
| 4 | What is the difference between RAG-Sequence and RAG-Token? | 2005.11401 | 2 (p.3) | Pass |
| 5 | What does RAGAS measure to evaluate faithfulness? | 2309.15217 | 1 (p.3) | Pass |

Result: 5/5 with a relevant chunk in the top 3 (required: at least 4/5).
Informal mean reciprocal rank of the first relevant chunk: (1 + 1 + 1 + 0.5 + 1) / 5 = 0.9.
Results were sorted by descending score and the number of rows always matched `--k`.

### Notes and observations

- **Q4 is the weakest case.** Rank 1 (score 0.748) is an off-topic chunk about the effect of retrieving
  more documents (p.8). The relevant chunks are at ranks 2 and 3, both on p.3, and the full
  RAG-Sequence vs RAG-Token contrast is split across those two chunks. A generator needs both.
- **Scores are not a reliable relevance signal on their own.** Top scores range only from about 0.71 to 0.81,
  and the off-topic Q4 rank 1 (0.748) scored higher than the correct top chunk of Q5 (0.729). Keep this in
  mind for abstention in Step 3.2: refusing questions based on a score threshold would be fragile, so the
  prompt-based refusal (`REFUSAL_PHRASE`) is the main mechanism.
- **Chunks at the top of a page can start mid-sentence** - **Chunks at the top of a page can start mid-sentence** (for example "output values. These are
  concatenated..." in Q1, "guarantees that we do not introduce..." in Q3, "word based only on its
  context..." in Q2). The 150-character overlap works between chunks of the same page, but the chunker
  never carries text from the end of one page into the start of the next (Decisions log, step 2.1). A sentence that is split by a page break therefore starts the next page's first chunk without its
  beginning. Possible fix later: cross-page chunking (already in the README's future work).
- **Page-number footers stay in the text** (Q3 rank 1 ends with a lone "6"), as recorded in the
  Decisions log for step 2.1. Harmless so far.
- **Formula chunks are noisy** (Q4 rank 2 starts with the raw `pRAG-Sequence(y|x) ≈ ...` extraction).
  Retrieval still found it, but the text is hard to read. Mention under limitations (tables and
  formulas are not parsed).
- Several results come from the same page (for example BERT p.4 appears at ranks 2, 4 and 5 in Q2).
  This is fine for these questions, but note it if diversity becomes a problem later.
- No query needed more than one API call, and repeated questions are served from the embedding cache.


## Baseline retrieval evaluation (Step 4.2)

- Date: 2026-12-22
- Collection: `papers`, chunk_size=1000, chunk_overlap=150, 634 chunks
- Embeddings: gemini-embedding-001, 768 dimensions (RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions)
- Dataset: `eval/dataset.jsonl`, 43 answerable questions (38 factual, 5 explanatory); the 8 unanswerable items are not used here
- Retrieved per question: k=10 (MRR is computed over these 10 results)
- A hit means the chunk has the right `doc_id` and one of the listed pages
- Two runs gave the same misses (retrieval is deterministic; the second run used the query cache)

| Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|
| 0.698 | 0.860 | 0.930 | 0.786 |

Hit@10 is also 0.930 (40/43): none of the 3 misses is recovered by retrieving more than 5 chunks.

Misses within the top 10 (3): q011 (DPR: number of negative passages sampled, p.7), q021 (chain-of-thought: pear example, p.4), q036 (RAGAS: which LLM is used for the experiments, p.3).

Notes: q011 was checked by hand. The ground truth (p.7) is correct: the sentence about sampling one positive and m̃-1 negative passages is in the reader-training part of DPR, while the question says "training process of Dense Passage Retrieval", so the retriever returned chunks from the retriever-training pages (3 to 6) instead. A genuine retrieval miss caused by ambiguous wording shared by two parts of the paper. q021 and q036 not diagnosed yet.

Caveat: questions generated from a chunk share vocabulary with it, so these numbers are probably optimistic.

## Chunking experiments (Step 4.3)

- Date: 2026-12-23
- Dataset: `eval/dataset.jsonl`, 43 answerable questions; retrieval k=10; embeddings gemini-embedding-001 (768 dimensions)
- Each configuration has its own collection (`papers_cs<size>_ov<overlap>`)

| Config (size/overlap) | Chunks | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| 500/75 | 1288 | 0.767 | 0.860 | 0.930 | 1.000 | 0.840 |
| 800/120 | 809 | 0.791 | 0.884 | 0.930 | 0.977 | 0.856 |
| 1000/150 | 634 | 0.698 | 0.860 | 0.930 | 0.930 | 0.786 |
| 1500/200 | 429 | 0.651 | 0.884 | 0.884 | 0.953 | 0.761 |

Interpretation:
- 800/120 has the best MRR@10 (0.856 vs 0.786 for the 1000/150 baseline), mainly because it ranks a correct page first for 34 of 43 questions instead of 30. A likely reason is that smaller chunks mix fewer topics in one embedding.
- Hit@5 is the same (0.930) for 500/75, 800/120 and 1000/150, so the gain is in ranking, not in how often a correct page reaches the top 5.
- 800/120 and 500/75 are effectively tied (MRR difference 0.016). 800/120 needs far fewer chunks (809 vs 1288).
- Trade-off: compared with the baseline, 800/120 needs about 28% more chunks to embed and store, and gives the LLM less context per chunk at k=5.
- With 43 questions, one question is worth 0.023 in Hit@k, so the small differences in Hit@3 are not conclusive.

Limitations: the questions were generated from 1000/150 chunks, which favors that configuration; ground truth is page-level, which favors large chunks; the dataset is small.

Decision: default chunk size 800, overlap 120 (best ranking, at a moderate increase in chunk count).
