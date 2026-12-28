# Design decisions

Every row records a choice, the alternative considered, and why. Update it whenever the design changes.

| Area | Decision | Alternative considered | Why |
|---|---|---|---|
| Corpus | 10 arXiv papers on LLMs/RAG; only `data/papers.csv` is committed, PDFs are downloaded by a script | Commit the PDFs | Reproducible with one command, keeps the repo small, avoids redistributing PDFs. A single theme makes evaluation questions easier to write. |
| Generation/judge model | Default `gemini-3.5-flash-lite`, configured only through `.env` | `gemini-2.5-flash` (the original default) | `gemini-2.5-flash` returned 404 for new users. Model names live in config, never in code, so a model change needs no code change. |
| PDF extraction | PyMuPDF text blocks in native PDF order | Sorting blocks by (y, x) | Sorting interleaves the two columns of many papers; native order follows the reading order of LaTeX PDFs. |
| Text normalization | Unicode NFKC, soft hyphens removed, whitespace collapsed | Keep raw text | Turns ligatures (fi, fl) and non-breaking spaces into plain characters so that search and embeddings see normal words. |
| Paragraph structure | Keep paragraph breaks as a blank line (`\n\n`); merge wrapped lines inside a paragraph | Flatten each page into one line | The chunker can split on paragraph boundaries, which keeps chunks coherent. |
| Hyphenation | Join `a-\nb` into `ab` when both letters are lowercase; keep the hyphen before a capital letter (`Self-\nAttention` becomes `Self-Attention`) | Keep every hyphen | Fixes most line-break hyphenation. Known limitation: real compounds split across lines (e.g. "state-of-\nthe-art") become "state-ofthe-art". |
| References | Cut the document at the "References"/"Bibliography" heading. A heading counts only if it is on page 3 or later AND at least 5 year occurrences (e.g. 2019) appear in the next ~3000 characters (or at the start of the next page). The heading page keeps the text before the heading; later pages are dropped. | (1) Drop whole pages from the heading onward. (2) First version: ignore headings in the first 30% of pages. | Bibliographies are noise for question answering. The 30% rule failed on papers with long appendices (Chain-of-Thought: 43 pages with the references around page 10, so the real heading was ignored and about 30 appendix pages were indexed). The year check avoids cutting at a stray "References" line, because real bibliographies contain many years and normal prose almost never does. The threshold of 5 is a heuristic. It counts occurrences, not distinct years, so it means roughly "at least 5 entries". |
| References: limitations | Appendices after the references are dropped. A document with fewer than 5 citations is not cut. | | Dropping appendices removes, for example, the example prompts in CoT, which are noise for question answering. A short reference list fails safe: extra text stays, no content is lost. |
| Empty pages | Skip them but keep the original page numbers | Renumber pages | Page numbers must match the PDF for citations. |
| Chunking | Recursive character splitter, per page, chunks under 50 characters dropped | Chunk across pages; token-based splitter | Every chunk has an exact page to cite. A sentence split by a page break is the cost. |
| Chunk size / overlap | 800 / 120 | 500/75, 1000/150, 1500/200 | Best MRR@10 (0.856); see [experiments](experiments.md). |
| Framework | Only the LangChain text splitter | A full RAG framework | Each step stays visible and testable. |
| Embeddings | `gemini-embedding-001`, 768 dimensions, separate query and document task types | One task type for both | Questions and passages are embedded for their different roles. |
| Rate limits | Batching, throttle at 90 texts per minute, up to 6 attempts honouring the server's retry hint | Plain exponential backoff | Short backoff gave up before the free-tier window reset. |
| Caching | SQLite caches for embeddings, answers and judge verdicts | No cache | Re-runs are free and interrupted runs resume. |
| Vector store | Persistent ChromaDB, cosine, upsert by chunk id | A managed vector database | No server to run at this scale; re-ingestion is idempotent. |
| Abstention | Prompt asks for an exact refusal phrase | Similarity score threshold | Scores of relevant and off-topic chunks overlap. |
| Citations | `[n]` labels, 1-based, matching the numbered context blocks | Free-text references | Can be parsed and validated. |
| Top-k | 8 | 5 | Over-refusal fell from 0.071 to 0.048 with abstention at 1.000 (single run). |
| Evaluation dataset | LLM-drafted questions reviewed by hand, plus hand-written explanatory and unanswerable ones | Fully hand-written | Faster to build; the bias is listed as a limitation. |
| Ground truth | `(doc_id, pages)` | Chunk ids | Stays valid when chunking changes. |
| Judge | Gemini as judge with cached verdicts; malformed replies are retried, then recorded as errors | A default score on failure | An invented score would distort the averages. |
| API | A missing key or empty index gives a clear status instead of a crash; Gemini errors map to 429 or 502 | Fail at startup | The UI can show a useful message. |
| UI | Streamlit calls the API over HTTP | Import the pipeline directly | One place holds the logic and the key. |
| CI | Ruff and pytest with fake clients | Call Gemini in CI | No secrets or quota needed. |
| Dependency versions | Pin them in `constraints.txt` | Unpinned install | Reproducible builds, same ChromaDB version as local. |
| Base image and install | `python:3.11-slim`, non-editable install, dependency layer first, non-root user | Full Python image, root user | Smaller base, faster rebuilds after code edits, fewer privileges. |
| Services | One image for API and UI | One image per service | Simpler to build and maintain; the UI image carries more than it needs. |
| State and secrets | Bind-mount `./data`; pass `.env` to the API at runtime | Bake data or key into the image | Data persists and the key stays out of the image. |
| Network | Ports bound to `127.0.0.1` | Expose on all interfaces | The API has no authentication and uses the Gemini quota. |
| Image size | 1.7 GB on disk, 394 MB compressed | Multi-stage or separate UI image (not tried) | Acceptable for a local demo. |
