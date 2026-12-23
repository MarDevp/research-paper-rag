"""Manual DoD check for Step 5.1: three hand-made cases, saved to docs/evaluation.md."""

import sys
from datetime import date
from pathlib import Path

from rag.config import get_settings
from rag.embeddings import make_client
from rag.evaluation.judge import Judge
from rag.prompts import JUDGE_PROMPT_VERSION

DOC_PATH = Path("docs/evaluation.md")
START, END = "<!-- judge-sanity:start -->", "<!-- judge-sanity:end -->"

QUESTION = "How many attention heads does the base Transformer use, and how large is each?"
CONTEXTS = [
    "(Attention Is All You Need, p.5)\n"
    "The model runs h = 8 attention layers, or heads, in parallel. Each head uses "
    "d_k = d_v = d_model / h = 64 dimensions."
]
REFERENCE = "It uses 8 parallel heads, each with keys and values of dimension 64."

# name, answer, check on (faithfulness, correctness), expectation shown in the report
CASES = [
    (
        "Correct",
        "The base Transformer uses 8 parallel heads of dimension 64 each [1].",
        lambda f, c: c >= 4,
        "correctness >= 4",
    ),
    (
        "Wrong",
        "The base Transformer uses a single attention head of dimension 512 [1].",
        lambda f, c: c <= 2,
        "correctness <= 2",
    ),
    (
        "Invented claim",
        "It uses 8 heads of dimension 64 [1]. The authors chose 8 after testing 128 heads, "
        "which caused training to diverge [1].",
        lambda f, c: f <= 3,
        "faithfulness <= 3",
    ),
]


def main() -> int:
    """Judge the cases, print them and write the section. Exit code 1 if one fails."""
    settings = get_settings()
    judge = Judge(settings.judge_model, make_client(settings.require_api_key()))

    rows, notes, all_ok = [], [], True
    for name, answer, check, expected in CASES:
        faith = judge.judge_faithfulness(QUESTION, answer, CONTEXTS)
        correct = judge.judge_correctness(QUESTION, REFERENCE, answer)
        ok = check(faith.score, correct.score)
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        rows.append(f"| {name} | {faith.score} | {correct.score} | {expected} | {status} |")
        notes.append(f"- **{name}**, answer: {answer}")
        notes.append(f"  - Faithfulness: {faith.reasoning}")
        notes.append(f"  - Correctness: {correct.reasoning}")
        print(f"{status}  {name}: faithfulness={faith.score} correctness={correct.score}")

    section = "\n".join(
        [
            START,
            "## Judge sanity check",
            "",
            f"Date: {date.today()}. Model: `{settings.judge_model}`. "
            f"Judge prompts: `{JUDGE_PROMPT_VERSION}`.",
            "",
            f"Question: {QUESTION}",
            "",
            f"Reference: {REFERENCE}",
            "",
            "| Case | Faithfulness | Correctness | Expected | Result |",
            "|---|---|---|---|---|",
            *rows,
            "",
            *notes,
            END,
        ]
    )
    old = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.exists() else "# Evaluation\n"
    if START in old and END in old:
        new = old.split(START)[0] + section + old.split(END, 1)[1]
    else:
        new = old.rstrip() + "\n\n" + section + "\n"
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(new, encoding="utf-8")
    print(f"API calls: {judge.api_calls}. Saved to {DOC_PATH.as_posix()}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
