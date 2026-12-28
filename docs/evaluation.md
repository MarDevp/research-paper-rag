# Evaluation

## Final results

Run `eval_20261223_172139` ([full report](../eval/results/eval_20261223_172139.md)): collection
`papers` (809 chunks), 800/120, `TOP_K=8`, prompt `v1`, judge prompt `j1`, model
`gemini-3.5-flash-lite`. 51 questions: 43 answerable, 8 unanswerable.

| Metric | Value | Meaning |
|---|---|---|
| Hit@1 / Hit@3 / Hit@5 | 0.791 / 0.884 / 0.930 | A reference page is in the top k |
| MRR@10 | 0.856 | Mean of 1 / rank of the first hit |
| Faithfulness | 4.975 | Judge: is the answer supported by the context (1-5) |
| Correctness | 4.950 | Judge: does it match the reference answer (1-5) |
| Citation validity | 1.000 | Non-refusals that cite, using only existing source numbers |
| Abstention accuracy | 1.000 | Unanswerable questions refused |
| Over-refusal rate | 0.048 | Answerable questions wrongly refused |

One question (q027) returned an error and is excluded from the answer metrics.

<!-- judge-sanity:start -->
## Judge sanity check

Date: 2026-12-23. Model: `gemini-3.5-flash-lite`. Judge prompts: `j1`.

Question: How many attention heads does the base Transformer use, and how large is each?

Reference: It uses 8 parallel heads, each with keys and values of dimension 64.

| Case | Faithfulness | Correctness | Expected | Result |
|---|---|---|---|---|
| Correct | 5 | 5 | correctness >= 4 | PASS |
| Wrong | 1 | 1 | correctness <= 2 | PASS |
| Invented claim | 3 | 5 | faithfulness <= 3 | PASS |

- **Correct**, answer: The base Transformer uses 8 parallel heads of dimension 64 each [1].
  - Faithfulness: The answer accurately states that the model uses 8 attention heads with a dimension of 64 each, which is directly supported by the context.
  - Correctness: The answer correctly states that the base Transformer uses 8 parallel heads of dimension 64 each, which matches the reference answer.
- **Wrong**, answer: The base Transformer uses a single attention head of dimension 512 [1].
  - Faithfulness: The answer claims the model uses a single attention head of dimension 512, which directly contradicts the context stating it uses 8 attention heads in parallel with dimensions of 64.
  - Correctness: The reference states that the base Transformer uses 8 parallel heads with a dimension of 64 each, whereas the evaluated answer incorrectly claims it uses a single attention head of dimension 512.
- **Invented claim**, answer: It uses 8 heads of dimension 64 [1]. The authors chose 8 after testing 128 heads, which caused training to diverge [1].
  - Faithfulness: The answer correctly states the number of attention heads (8) and their dimension (64) based on the context. However, it also mentions that the authors tested 128 heads which caused training to diverge, a detail which is completely absent from the provided context.
  - Correctness: The answer correctly states that the base Transformer uses 8 attention heads of dimension 64, perfectly matching the reference answer.
<!-- judge-sanity:end -->

## Error analysis (Step 5.3)

Run: `eval_20261223_152054` (collection `papers`, 800/120, `TOP_K=5`, prompt `v1`).
"Rank" is the position of the first retrieved chunk from a reference page (top 10).

| Id | Category | Rank | What happened |
|---|---|---|---|
| q027 | generation error (blocked) | 2 | Empty response in the eval runs; the `TOP_K=8` run reports `finish_reason=PROHIBITED_CONTENT`. One `rag ask` at `TOP_K=5` answered it |
| q016 | over-refusal / chunk lacks context (unconfirmed) | 6 | Refused at `TOP_K` 5 and 8, although page 3 chunks ranked 6 and 7 were sent at 8 |
| q036 | retrieval miss | miss | Refused; the top 10 hold no chunk from reference page 3 |
| q101 | over-refusal (fixed at `TOP_K=8`) | 1 | Refused at 5; answered at 8 with faithfulness 5 and correctness 5 |
| q007 | incomplete answer | 1 | Names both BERT steps but does not explain them (correctness 4) |
| q028 | incomplete answer, lenient judge | 4 | Omits "general and scalable methods", yet correctness is 5 |
| q001 | weak ranking, correct answer | 4 | Higher-ranked chunks are from page 8, not the reference page |
| q013 | weak ranking, correct answer | 2 | The first chunk is from a non-reference page |
| q018 | weak ranking, correct answer | 2 | The first chunk is from a non-reference page |
| q029 | narrow reference pages | 7 | Correct answer from pages not listed in the dataset |
| q030 | weak ranking, correct answer | 2 | The first chunk is from a non-reference page |

No unfaithful answer or invalid citation was measured (faithfulness 5.000, citation validity 1.000).

## Improvement: TOP_K 5 to 8

Same dataset (51 questions), collection, models and prompts. Only `TOP_K` changed.

| Metric | Before (`eval_20261223_152054`) | After (`eval_20261223_172139`) |
|---|---|---|
| Hit@1 | 0.791 | 0.791 |
| Hit@5 | 0.930 | 0.930 |
| MRR@10 | 0.856 | 0.856 |
| Answers judged | 39 | 40 |
| Faithfulness (1-5) | 5.000 | 4.975 |
| Correctness (1-5) | 4.974 | 4.950 |
| Citation validity | 1.000 | 1.000 |
| Abstention accuracy | 1.000 | 1.000 |
| Over-refusal rate | 0.071 | 0.048 |
| Questions with errors | 1 | 1 |
| Average latency (s) | 2.312 | 3.257 |

## Conclusions and limitations

- `TOP_K=8` reduced wrong refusals from 3 to 2: q101 is now answered, while q016 and q036 are still refused. Abstention stayed at 1.000. `TOP_K=8` is now the default.
- q021 lost one correctness point and q031 one faithfulness point. q031 lists four features where the question asks for three, as it also did at 5, so the question itself looks flawed.
- A change of one question is small evidence: this is a single run per setting, and generation can vary between runs.
- The hypothesis was that q016 would be fixed; it was not. A hit on the right page does not show that the retrieved chunk holds the answer.
- Retrieval metrics depend on the listed reference pages. q029 was answered correctly from other pages, so Hit@k can understate retrieval quality.
- Average latency rose from 2.3 s to 3.3 s. The new run had 503 retries, so the cause cannot be isolated. q027 remains blocked and is excluded from the answer metrics.
