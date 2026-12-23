"""Tests for the experiment collection names and the experiment summary table."""

import json
from pathlib import Path

from rag.config import experiment_collection_name
from rag.evaluation.experiments import load_rows, parse_collection_name, to_markdown


def _report(collection: str, run_at: str, mrr: float, k: int = 10) -> dict:
    return {
        "run_at": run_at,
        "collection": collection,
        "k": k,
        "chunks_in_collection": 1300,
        "metrics": {
            "n_questions": 2,
            "hit_at_1": 0.5,
            "hit_at_3": 0.5,
            "hit_at_5": 0.5,
            "mrr": mrr,
        },
        "questions": [{"first_hit_rank": 1}, {"first_hit_rank": None}],
    }


def _write(directory: Path, filename: str, report: dict) -> None:
    (directory / filename).write_text(json.dumps(report), encoding="utf-8")


def test_collection_name_follows_contract_and_round_trips() -> None:
    name = experiment_collection_name(1000, 150)
    assert name == "papers_cs1000_ov150"
    assert parse_collection_name(name) == (1000, 150)


def test_parse_collection_name_rejects_other_names() -> None:
    assert parse_collection_name("papers") is None
    assert parse_collection_name("papers_cs500_ov75_extra") is None


def test_load_rows_keeps_latest_report_per_experiment_collection(tmp_path: Path) -> None:
    _write(tmp_path, "retrieval_a.json", _report("papers_cs1000_ov150", "2026-12-22T10:00:00", 0.5))
    _write(tmp_path, "retrieval_b.json", _report("papers_cs1000_ov150", "2026-12-22T11:00:00", 0.7))
    _write(tmp_path, "retrieval_c.json", _report("papers_cs500_ov75", "2026-12-22T09:00:00", 0.6))
    _write(tmp_path, "retrieval_d.json", _report("papers", "2026-12-22T12:00:00", 0.9))
    _write(
        tmp_path, "retrieval_e.json", _report("papers_cs800_ov120", "2026-12-22T12:00:00", 0.9, k=5)
    )

    rows = load_rows(tmp_path, k=10)

    assert [(r.chunk_size, r.chunk_overlap) for r in rows] == [(500, 75), (1000, 150)]
    assert rows[1].mrr == 0.7  # the later of the two reports wins
    assert rows[0].hit_at_10 == 0.5  # one hit and one miss out of two questions
    assert rows[0].chunks == 1300


def test_to_markdown_has_header_and_one_line_per_row(tmp_path: Path) -> None:
    _write(tmp_path, "retrieval_c.json", _report("papers_cs500_ov75", "2026-12-22T09:00:00", 0.6))
    table = to_markdown(load_rows(tmp_path))
    lines = table.splitlines()
    assert lines[0].startswith("| Config (size/overlap) |")
    assert lines[2] == "| 500/75 | 1300 | 0.500 | 0.500 | 0.500 | 0.500 | 0.600 |"
