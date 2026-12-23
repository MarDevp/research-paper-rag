"""End-to-end evaluation: run the pipeline on the dataset, score it, write JSON and Markdown."""

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from rag.evaluation.dataset import EvalItem
from rag.evaluation.judge import (
    Judge,
    JudgeError,
    JudgeResult,
    abstention_accuracy,
    citation_validity_rate,
    context_blocks,
    has_valid_citations,
    over_refusal_rate,
)
from rag.evaluation.retrieval_metrics import QuestionResult, aggregate, evaluate_retrieval
from rag.generator import DEFAULT_TEMPERATURE, Generator, is_refusal
from rag.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.schemas import Answer, RetrievedChunk

DEFAULT_CACHE_PATH = Path("data/cache/answers.sqlite")
RETRIEVAL_K = 10  # same k as `rag eval-retrieval`, so MRR@10 is comparable
N_WORST = 5


class Throttle:
    """Wrap a Gemini client so that generation calls stay under a requests-per-minute limit.

    Cache hits make no call, so they are never slowed down. Embedding calls pass through:
    the embedder has its own throttle.
    """

    def __init__(
        self,
        client: Any,
        requests_per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be >= 1")
        self._models = client.models
        self._interval = 60.0 / requests_per_minute
        self._clock = clock
        self._sleeper = sleeper
        self._next = 0.0
        self.slept = 0.0  # total seconds waited, removed from measured latency
        self.requests = 0  # generation and judge requests actually sent

    @property
    def models(self) -> "Throttle":
        return self

    def generate_content(self, **kwargs: Any) -> Any:
        wait = self._next - self._clock()
        if wait > 0:
            self._sleeper(wait)
            self.slept += wait
        self._next = self._clock() + self._interval
        self.requests += 1
        return self._models.generate_content(**kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._models, name)


class AnswerCache:
    """Answers on disk, keyed by model, temperature and the exact prompt."""

    def __init__(self, path: Path = DEFAULT_CACHE_PATH) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, answer TEXT NOT NULL)"
            )

    @staticmethod
    def key(model: str, question: str, sources: list[RetrievedChunk]) -> str:
        """A change of prompt, model or retrieved context gives a new key."""
        prompt = build_user_prompt(question, sources)
        raw = json.dumps([model, DEFAULT_TEMPERATURE, SYSTEM_PROMPT, prompt])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Answer | None:
        with closing(sqlite3.connect(self._path)) as conn:
            row = conn.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        return None if row is None else Answer.model_validate_json(row[0])

    def put(self, key: str, answer: Answer) -> None:
        with closing(sqlite3.connect(self._path)) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO answers (key, answer) VALUES (?, ?)",
                (key, answer.model_dump_json()),
            )


class ItemResult(BaseModel):
    """Everything known about one question after the run."""

    item: EvalItem
    answer: Answer | None = None  # None if generation failed
    retrieval: QuestionResult | None = None  # None for unanswerable questions
    faithfulness: JudgeResult | None = None
    correctness: JudgeResult | None = None
    errors: list[str] = []


def evaluate(
    items: list[EvalItem],
    retrieve: Callable[[str, int], list[RetrievedChunk]],
    generator: Generator,
    model: str,
    judge: Judge,
    cache: AnswerCache,
    top_k: int,
    waited: Callable[[], float] = lambda: 0.0,
    progress: Callable[[str], None] = lambda _message: None,
) -> list[ItemResult]:
    """Answer and score every item. API errors propagate: re-running resumes from the caches."""
    k = max(RETRIEVAL_K, top_k)
    results: list[ItemResult] = []
    for number, item in enumerate(items, start=1):
        progress(f"[{number}/{len(items)}] {item.id}")
        result = ItemResult(item=item)
        results.append(result)

        started, waited_before = time.perf_counter(), waited()
        retrieved = retrieve(item.question, k)
        retrieval_s = time.perf_counter() - started
        if item.question_type != "unanswerable":
            result.retrieval = evaluate_retrieval([item], lambda _q, _k, found=retrieved: found, k)[
                0
            ]

        sources = retrieved[:top_k]
        key = cache.key(model, item.question, sources)
        answer = cache.get(key)
        if answer is None:
            try:
                answer = generator.generate(item.question, sources)
            except RuntimeError as exc:  # empty or blocked response
                result.errors.append(f"generation: {exc}")
                continue
            throttled_ms = (waited() - waited_before) * 1000
            latency = retrieval_s * 1000 + answer.latency_ms - throttled_ms
            answer = answer.model_copy(update={"latency_ms": max(0.0, latency)})
            cache.put(key, answer)
        result.answer = answer.model_copy(update={"sources": sources})

        # Refusals are measured by abstention and over-refusal, not by the judge.
        if item.question_type == "unanswerable" or is_refusal(answer.answer):
            continue
        try:
            result.faithfulness = judge.judge_faithfulness(
                item.question, answer.answer, context_blocks(sources)
            )
        except JudgeError as exc:
            result.errors.append(f"faithfulness: {exc}")
        try:
            result.correctness = judge.judge_correctness(
                item.question, item.reference_answer, answer.answer
            )
        except JudgeError as exc:
            result.errors.append(f"correctness: {exc}")
    return results


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(results: list[ItemResult]) -> dict[str, float | int | None]:
    """Aggregate metrics. A metric with nothing to average is None."""
    answered = [r for r in results if r.answer is not None]
    unanswerable = [r.answer for r in answered if r.item.question_type == "unanswerable"]
    answerable = [r.answer for r in answered if r.item.question_type != "unanswerable"]
    retrieval = [r.retrieval for r in results if r.retrieval is not None]
    faith = [r.faithfulness.score for r in results if r.faithfulness]
    correct = [r.correctness.score for r in results if r.correctness]
    scores = aggregate(retrieval).model_dump(exclude={"n_questions"}) if retrieval else {}
    return {
        "n_questions": len(results),
        "n_answerable": sum(r.item.question_type != "unanswerable" for r in results),
        "n_unanswerable": sum(r.item.question_type == "unanswerable" for r in results),
        "n_errors": sum(bool(r.errors) for r in results),
        "hit_at_1": scores.get("hit_at_1"),
        "hit_at_3": scores.get("hit_at_3"),
        "hit_at_5": scores.get("hit_at_5"),
        "mrr": scores.get("mrr"),
        "n_faithfulness": len(faith),
        "faithfulness": _mean(faith),
        "n_correctness": len(correct),
        "correctness": _mean(correct),
        "citation_validity": citation_validity_rate([r.answer for r in answered]),
        "abstention_accuracy": abstention_accuracy(unanswerable),
        "over_refusal_rate": over_refusal_rate(answerable),
        "avg_latency_s": _mean([r.answer.latency_ms / 1000 for r in answered]),
    }


def _problem(result: ItemResult) -> tuple[float, bool, bool] | None:
    """Sort key (lower is worse), or None when there is nothing to rank."""
    answer = result.answer
    if answer is None:
        return None
    refused = is_refusal(answer.answer)
    if result.item.question_type == "unanswerable":
        return None if refused else (0.0, False, False)
    hit = bool(result.retrieval and result.retrieval.first_hit_rank)
    if refused:
        return (0.0, False, hit)
    scores = [v.score for v in (result.faithfulness, result.correctness) if v]
    if not scores:
        return None
    return (sum(scores) / len(scores), has_valid_citations(answer), hit)


def worst_results(results: list[ItemResult], n: int = N_WORST) -> list[ItemResult]:
    """Wrong refusals and wrong answers first, then lowest judge scores."""
    ranked = [(key, r) for r in results if (key := _problem(r)) is not None]
    ranked.sort(key=lambda pair: pair[0])
    return [r for _, r in ranked[:n]]


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


METRIC_LABELS = {
    "n_questions": "Questions",
    "n_answerable": "Answerable",
    "n_unanswerable": "Unanswerable",
    "n_errors": "Questions with errors",
    "hit_at_1": "Hit@1",
    "hit_at_3": "Hit@3",
    "hit_at_5": "Hit@5",
    "mrr": "MRR@10",
    "n_faithfulness": "Answers judged (faithfulness)",
    "faithfulness": "Mean faithfulness (1-5)",
    "n_correctness": "Answers judged (correctness)",
    "correctness": "Mean correctness (1-5)",
    "citation_validity": "Citation validity",
    "abstention_accuracy": "Abstention accuracy",
    "over_refusal_rate": "Over-refusal rate",
    "avg_latency_s": "Average latency (s)",
}


def to_markdown(run_id: str, config: dict, metrics: dict, worst: list[ItemResult]) -> str:
    """Human-readable summary of a run."""
    lines = [f"# Evaluation run {run_id}", "", "## Config", "", "| Setting | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in config.items()]
    lines += ["", "## Metrics", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {label} | {_fmt(metrics[key])} |" for key, label in METRIC_LABELS.items()]
    lines += [
        "",
        "Latency is measured when an answer is first generated, without client-side throttle",
        "waits. It includes API retries, and cached query embeddings make it optimistic.",
        "",
        f"## {N_WORST} worst questions",
        "",
    ]
    for r in worst:
        faith = r.faithfulness.score if r.faithfulness else "n/a"
        correct = r.correctness.score if r.correctness else "n/a"
        rank = "n/a"
        if r.retrieval:
            rank = r.retrieval.first_hit_rank or "miss"
        lines += [
            f"### {r.item.id} ({r.item.question_type})",
            "",
            f"- Question: {_one_line(r.item.question)}",
            f"- Reference: {_one_line(r.item.reference_answer) or '(should refuse)'}",
            f"- Answer: {_one_line(r.answer.answer)}",
            f"- Faithfulness: {faith}, correctness: {correct}, first hit rank: {rank}",
        ]
        for label, verdict in (("faithfulness", r.faithfulness), ("correctness", r.correctness)):
            if verdict:
                lines.append(f"- Judge on {label}: {_one_line(verdict.reasoning)}")
        lines.append("")
    if metrics["n_errors"]:
        lines.append(f"**Warning:** {metrics['n_errors']} question(s) had errors, see the JSON.")
    return "\n".join(lines).rstrip() + "\n"


def save_run(
    directory: Path, run_id: str, config: dict, results: list[ItemResult]
) -> tuple[Path, Path, dict]:
    """Write ``<run_id>.json`` and ``<run_id>.md``. Returns both paths and the metrics."""
    directory.mkdir(parents=True, exist_ok=True)
    metrics = summarize(results)
    worst = worst_results(results)
    # Chunk texts are left out of the JSON: the reports are committed.
    questions = [r.model_dump(mode="json", exclude={"answer": {"sources": True}}) for r in results]
    report = {
        "run_id": run_id,
        "config": config,
        "metrics": metrics,
        "worst": [r.item.id for r in worst],
        "questions": questions,
    }
    json_path = directory / f"{run_id}.json"
    md_path = directory / f"{run_id}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(to_markdown(run_id, config, metrics, worst), encoding="utf-8")
    return json_path, md_path, metrics
