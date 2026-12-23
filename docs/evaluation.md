# Evaluation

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
