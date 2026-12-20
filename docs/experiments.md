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
