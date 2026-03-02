from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_bench.reports.clustering import FailureCluster
from memory_bench.reports.html_schema import HtmlPayload, build_html_payload
from memory_bench.reports.io import load_html_payload, write_html_payload


def _sample_clusters() -> list[FailureCluster]:
    return [
        FailureCluster(
            cluster_id="cluster-abc",
            signature=["violation:constraint", "missed:unknown"],
            size=2,
            sample_ids=["constraint_memory_001", "constraint_memory_002"],
            category_mix={"constraint_memory": 2},
            top_patterns=["violation:constraint", "missed:unknown"],
        )
    ]


def test_build_html_payload_schema_and_content() -> None:
    payload = build_html_payload(
        run_label="demo_run",
        summary={"memory_recall_rate": 0.5, "avg_latency_ms": 10.0},
        by_category={"constraint_memory": {"memory_recall_rate": 0.2}},
        warnings=["drift detected"],
        explainability={"fact_match_rate": 0.8},
        clusters=_sample_clusters(),
        analysis_path="outputs/runs/demo.analysis.jsonl",
        markdown_path="outputs/reports/demo.md",
        csv_path="outputs/reports/demo.csv",
    )

    assert payload.schema_version == 1
    assert payload.run_label == "demo_run"
    assert payload.summary["memory_recall_rate"] == 0.5
    assert payload.by_category["constraint_memory"]["memory_recall_rate"] == 0.2
    assert payload.clusters[0]["cluster_id"] == "cluster-abc"


def test_write_and_load_html_payload_roundtrip(tmp_path: Path) -> None:
    payload = build_html_payload(
        run_label="demo_run",
        summary={"memory_recall_rate": 0.5},
        by_category={"constraint_memory": {"memory_recall_rate": 0.2}},
        warnings=[],
        explainability={"fact_match_rate": 0.8},
        clusters=_sample_clusters(),
    )
    path = tmp_path / "reports" / "demo_run.html.json"
    output = write_html_payload(path, payload)

    loaded = load_html_payload(output)
    assert loaded.schema_version == 1
    assert loaded.run_label == "demo_run"
    assert loaded.clusters[0]["cluster_id"] == "cluster-abc"


def test_load_html_payload_rejects_invalid_schema(tmp_path: Path) -> None:
    path = tmp_path / "broken.html.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "run_label": "demo_run",
                "summary": {},
                "by_category": {},
                "warnings": [],
                "explainability": {},
                "clusters": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="schema_version"):
        load_html_payload(path)


def test_html_payload_from_dict_rejects_missing_run_label() -> None:
    with pytest.raises(ValueError, match="run_label"):
        HtmlPayload.from_dict(
            {
                "schema_version": 1,
                "run_label": "",
                "summary": {},
                "by_category": {},
                "warnings": [],
                "explainability": {},
                "clusters": [],
            }
        )
