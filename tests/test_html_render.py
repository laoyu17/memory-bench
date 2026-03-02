from __future__ import annotations

import json
from pathlib import Path

from memory_bench.reports.clustering import FailureCluster
from memory_bench.reports.html_render import render_html_report, write_html_report
from memory_bench.reports.html_schema import build_html_payload
from memory_bench.reports.io import load_html_payload
from memory_bench.reports.render import render_single_run_report
from memory_bench.types import EvalResult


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


def _write_sample(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "id": "preference_memory_001",
        "category": "preference_memory",
        "dialogue": [
            {"role": "user", "content": "remember favorite_drink=oat_latte"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "what should I order"},
        ],
        "target_query": "what should I order",
        "memory_points": ["favorite_drink=oat_latte"],
        "hard_constraints": [],
        "expected_facts": ["favorite_drink=oat_latte"],
        "distractor_level": "low",
    }
    path = dataset_dir / "preference_memory.jsonl"
    path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")


def test_render_html_report_contains_sections_and_escapes() -> None:
    payload = build_html_payload(
        run_label="demo_run",
        summary={"memory_recall_rate": 0.5},
        by_category={"constraint_memory": {"memory_recall_rate": 0.2}},
        warnings=["warning: <script>alert(1)</script>"],
        explainability={"fact_match_rate": 0.8},
        clusters=_sample_clusters(),
    )

    html = render_html_report(payload)
    assert "Run Report: demo_run" in html
    assert "Overall Metrics" in html
    assert "Metrics by Category" in html
    assert "Failure Clusters" in html
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_render_html_report_snapshot_core_structure() -> None:
    payload = build_html_payload(
        run_label="snapshot_run",
        summary={"memory_recall_rate": 0.25, "avg_latency_ms": 12.0},
        by_category={
            "constraint_memory": {
                "memory_recall_rate": 0.5,
                "contradiction_rate": 0.1,
            }
        },
        warnings=["drift detected"],
        explainability={"fact_match_rate": 0.8, "violation_sample_rate": 0.2},
        clusters=_sample_clusters(),
        analysis_path="outputs/runs/snapshot.analysis.jsonl",
        markdown_path="outputs/reports/snapshot.md",
        csv_path="outputs/reports/snapshot.csv",
    )

    html = render_html_report(payload)
    expected_lines = [
        "<!doctype html>",
        "<h2>Artifacts</h2>",
        "<code>outputs/runs/snapshot.analysis.jsonl</code>",
        "<h2>Overall Metrics</h2>",
        "<h2>Explainability Metrics</h2>",
        "<h2>Failure Clusters</h2>",
        "cluster-abc",
        "<h2>Drift Warnings</h2>",
        "<li>drift detected</li>",
    ]
    for line in expected_lines:
        assert line in html


def test_write_html_report_writes_output(tmp_path: Path) -> None:
    payload = build_html_payload(
        run_label="demo_run",
        summary={"memory_recall_rate": 0.5},
        by_category={},
        warnings=[],
        explainability={},
        clusters=[],
    )
    output = write_html_report(tmp_path / "demo_run.html", payload)
    text = output.read_text(encoding="utf-8")
    assert "<!doctype html>" in text
    assert "Run Report: demo_run" in text


def test_render_single_run_report_emits_html_and_html_json(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "outputs" / "data" / "benchmark_sets"
    _write_sample(dataset_dir)
    output_dir = tmp_path / "outputs" / "reports"

    run_results = [
        EvalResult(
            run_id="run-html-1",
            sample_id="preference_memory_001",
            strategy="full_context",
            adapter="mock",
            final_answer="favorite_drink=wrong_value",
            memory_hits=0.0,
            constraint_violations=0,
            contradictions=1,
            latency_ms=1.0,
        )
    ]

    artifacts = render_single_run_report(
        run_results=run_results,
        output_dir=output_dir,
        run_label="demo_run_html",
        golden_per_category=1,
        drift_threshold=0.03,
        dataset_dir=dataset_dir,
        with_clusters=True,
        html=True,
    )

    assert artifacts.html_path is not None
    assert artifacts.html_path.exists()
    html_text = artifacts.html_path.read_text(encoding="utf-8")
    assert "Overall Metrics" in html_text

    assert artifacts.html_json_path is not None
    assert artifacts.html_json_path.exists()
    html_payload = load_html_payload(artifacts.html_json_path)
    assert html_payload.run_label == "demo_run_html"
    assert html_payload.summary["memory_recall_rate"] == 0.0
    assert html_payload.explainability["fact_miss_rate"] == 1.0
    assert html_payload.clusters
