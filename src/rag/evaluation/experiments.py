"""Summarize chunking experiments: one table row per collection, from saved reports."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

_NAME_RE = re.compile(r"^papers_cs(\d+)_ov(\d+)$")


@dataclass(frozen=True)
class ExperimentRow:
    """Results of one chunking configuration."""

    collection: str
    chunk_size: int
    chunk_overlap: int
    chunks: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    hit_at_10: float
    mrr: float


def parse_collection_name(name: str) -> tuple[int, int] | None:
    """Return (chunk_size, chunk_overlap) for ``papers_cs<size>_ov<overlap>``, else None."""
    match = _NAME_RE.match(name)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def load_rows(results_dir: Path, k: int = 10) -> list[ExperimentRow]:
    """Latest retrieval report (with the given k) of every experiment collection."""
    latest: dict[str, tuple[tuple[int, int], dict]] = {}
    for path in sorted(Path(results_dir).glob("retrieval_*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        name = report.get("collection", "")
        config = parse_collection_name(name)
        if config is None or report.get("k") != k:
            continue
        if name not in latest or report["run_at"] > latest[name][1]["run_at"]:
            latest[name] = (config, report)

    rows = []
    for name, (config, report) in latest.items():
        questions = report["questions"]
        hits_10 = sum(
            q["first_hit_rank"] is not None and q["first_hit_rank"] <= 10 for q in questions
        )
        metrics = report["metrics"]
        rows.append(
            ExperimentRow(
                collection=name,
                chunk_size=config[0],
                chunk_overlap=config[1],
                chunks=report["chunks_in_collection"],
                hit_at_1=metrics["hit_at_1"],
                hit_at_3=metrics["hit_at_3"],
                hit_at_5=metrics["hit_at_5"],
                hit_at_10=hits_10 / len(questions),
                mrr=metrics["mrr"],
            )
        )
    return sorted(rows, key=lambda r: (r.chunk_size, r.chunk_overlap))


def to_markdown(rows: list[ExperimentRow]) -> str:
    """Markdown table, ready to paste into docs/experiments.md."""
    lines = [
        "| Config (size/overlap) | Chunks | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.chunk_size}/{r.chunk_overlap} | {r.chunks} | {r.hit_at_1:.3f} | "
            f"{r.hit_at_3:.3f} | {r.hit_at_5:.3f} | {r.hit_at_10:.3f} | {r.mrr:.3f} |"
        )
    return "\n".join(lines)
