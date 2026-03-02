from __future__ import annotations

import json
from pathlib import Path

from memory_bench.reports.clustering import build_failure_clusters, write_clusters_json
from memory_bench.types import EvalResult


def _run_results() -> list[EvalResult]:
    return [
        EvalResult(
            run_id="run-1",
            sample_id="constraint_memory_001",
            strategy="full_context",
            adapter="mock",
            final_answer="bad",
            memory_hits=0.0,
            constraint_violations=1,
            contradictions=0,
            latency_ms=1.0,
        ),
        EvalResult(
            run_id="run-1",
            sample_id="constraint_memory_002",
            strategy="full_context",
            adapter="mock",
            final_answer="bad",
            memory_hits=0.0,
            constraint_violations=1,
            contradictions=0,
            latency_ms=1.0,
        ),
    ]


def _analysis_rows() -> list[dict[str, object]]:
    return [
        {
            "sample_id": "constraint_memory_001",
            "missed_facts": ["destination=kyoto"],
            "violations": ["format=json_only"],
            "contradictions": [],
        },
        {
            "sample_id": "constraint_memory_002",
            "missed_facts": ["destination=osaka"],
            "violations": ["format=json_only"],
            "contradictions": [],
        },
    ]


def _run_results_with_empty_lists_and_nonzero_counts() -> list[EvalResult]:
    return [
        EvalResult(
            run_id="run-2",
            sample_id="constraint_memory_003",
            strategy="full_context",
            adapter="mock",
            final_answer="bad",
            memory_hits=0.0,
            constraint_violations=2,
            contradictions=1,
            latency_ms=1.0,
        )
    ]


def _analysis_rows_with_empty_lists() -> list[dict[str, object]]:
    return [
        {
            "sample_id": "constraint_memory_003",
            "missed_facts": [],
            "violations": [],
            "contradictions": [],
        }
    ]


def test_failure_clustering_is_deterministic() -> None:
    first = build_failure_clusters(
        run_results=_run_results(),
        analysis_rows=_analysis_rows(),
    )
    second = build_failure_clusters(
        run_results=_run_results(),
        analysis_rows=_analysis_rows(),
    )

    assert len(first) == 1
    assert first[0].cluster_id == second[0].cluster_id
    assert first[0].size == 2
    assert "violation:format=json_only" in first[0].signature


def test_failure_clustering_fallback_for_empty_lists_with_nonzero_counts() -> None:
    clusters = build_failure_clusters(
        run_results=_run_results_with_empty_lists_and_nonzero_counts(),
        analysis_rows=_analysis_rows_with_empty_lists(),
    )

    assert len(clusters) == 1
    assert "missed:unknown" in clusters[0].signature
    assert "violation:constraint" in clusters[0].signature
    assert "contradiction:unknown" in clusters[0].signature


def test_write_clusters_json_payload(tmp_path: Path) -> None:
    clusters = build_failure_clusters(
        run_results=_run_results(),
        analysis_rows=_analysis_rows(),
    )
    output = write_clusters_json(
        tmp_path / "clusters.json",
        run_label="demo_run",
        clusters=clusters,
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["run_label"] == "demo_run"
    assert payload["clusters"][0]["size"] == 2
