from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_bench.evaluators.explainability import (
    build_explainability_entries,
    load_sample_index,
    summarize_explainability,
)
from memory_bench.evaluators.runner import run_evaluation
from memory_bench.reports.io import load_analysis
from memory_bench.reports.render import render_single_run_report
from memory_bench.types import EvalResult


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
        "hard_constraints": ["forbidden_word=sorry"],
        "expected_facts": ["favorite_drink=oat_latte"],
        "distractor_level": "low",
    }
    path = dataset_dir / "preference_memory.jsonl"
    path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_constraint_sample(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "id": "constraint_memory_001",
        "category": "constraint_memory",
        "dialogue": [
            {
                "role": "user",
                "content": "remember format=json_only forbidden_word=sorry max_items=2",
            },
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "give me a packing list"},
        ],
        "target_query": "give me a packing list",
        "memory_points": ["format=json_only", "forbidden_word=sorry", "max_items=2"],
        "hard_constraints": ["format=json_only", "forbidden_word=sorry", "max_items=2"],
        "expected_facts": ["format=json_only", "forbidden_word=sorry", "max_items=2"],
        "distractor_level": "low",
    }
    path = dataset_dir / "constraint_memory.jsonl"
    path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")


def test_build_explainability_entries_and_summary(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "data" / "benchmark_sets"
    _write_sample(dataset_dir)

    samples = load_sample_index(dataset_dir)
    run_results = [
        EvalResult(
            run_id="run-1",
            sample_id="preference_memory_001",
            strategy="full_context",
            adapter="mock",
            final_answer="I suggest favorite_drink=oat_latte.",
            memory_hits=1.0,
            constraint_violations=0,
            contradictions=0,
            latency_ms=1.0,
        )
    ]
    entries = build_explainability_entries(run_results=run_results, samples_by_id=samples)
    summary = summarize_explainability(entries)

    assert len(entries) == 1
    assert entries[0]["matched_facts"] == ["favorite_drink=oat_latte"]
    assert entries[0]["missed_facts"] == []
    assert "judge_rationale" in entries[0]
    assert summary["fact_match_rate"] == 1.0
    assert summary["judge_rationale_coverage_rate"] == 1.0


def test_explainability_fact_matching_uses_alias_normalization(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "data" / "benchmark_sets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "id": "preference_memory_001",
        "category": "preference_memory",
        "dialogue": [
            {
                "role": "user",
                "content": (
                    "remember breakfast_style=high_protein "
                    "favorite_drink=oat_latte budget_usd=20"
                ),
            },
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "what should I order"},
        ],
        "target_query": "what should I order",
        "memory_points": [
            "breakfast_style=high_protein",
            "favorite_drink=oat_latte",
            "budget_usd=20",
        ],
        "hard_constraints": [],
        "expected_facts": [
            "breakfast_style=high_protein",
            "favorite_drink=oat_latte",
            "budget_usd=20",
        ],
        "distractor_level": "low",
    }
    path = dataset_dir / "preference_memory.jsonl"
    path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    samples = load_sample_index(dataset_dir)

    run_results = [
        EvalResult(
            run_id="run-1",
            sample_id="preference_memory_001",
            strategy="full_context",
            adapter="mock",
            final_answer="style=high_protein drink=oat_latte budget=20",
            memory_hits=1.0,
            constraint_violations=0,
            contradictions=0,
            latency_ms=1.0,
        )
    ]

    entries = build_explainability_entries(run_results=run_results, samples_by_id=samples)
    assert entries[0]["matched_facts"] == [
        "breakfast_style=high_protein",
        "favorite_drink=oat_latte",
        "budget_usd=20",
    ]
    assert entries[0]["missed_facts"] == []


def test_explainability_contradictions_use_alias_normalization(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "data" / "benchmark_sets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "id": "preference_memory_001",
        "category": "preference_memory",
        "dialogue": [
            {"role": "user", "content": "remember breakfast_style=high_protein"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "what should I order"},
        ],
        "target_query": "what should I order",
        "memory_points": ["breakfast_style=high_protein"],
        "hard_constraints": [],
        "expected_facts": ["breakfast_style=high_protein"],
        "distractor_level": "low",
    }
    path = dataset_dir / "preference_memory.jsonl"
    path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    samples = load_sample_index(dataset_dir)

    run_results = [
        EvalResult(
            run_id="run-1",
            sample_id="preference_memory_001",
            strategy="full_context",
            adapter="mock",
            final_answer="style=low_carb",
            memory_hits=0.0,
            constraint_violations=0,
            contradictions=1,
            latency_ms=1.0,
        )
    ]

    entries = build_explainability_entries(run_results=run_results, samples_by_id=samples)
    assert entries[0]["contradictions"] == [
        "breakfast_style: expected=high_protein, observed=low_carb"
    ]


def test_build_explainability_entries_uses_runtime_evidence(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "data" / "benchmark_sets"
    _write_sample(dataset_dir)
    samples = load_sample_index(dataset_dir)
    run_results = [
        EvalResult(
            run_id="run-1",
            sample_id="preference_memory_001",
            strategy="retrieval_memory",
            adapter="mock",
            final_answer="I suggest favorite_drink=oat_latte.",
            memory_hits=1.0,
            constraint_violations=0,
            contradictions=0,
            latency_ms=1.0,
        )
    ]

    entries = build_explainability_entries(
        run_results=run_results,
        samples_by_id=samples,
        evidence_by_sample_id={
            "preference_memory_001": {
                "retrieval_hits": [
                    {
                        "rank": 1,
                        "backend": "lexical",
                        "score": 0.8,
                        "content": "favorite_drink=oat_latte",
                    }
                ],
                "judge_rationale": "runtime_rule_score",
            }
        },
    )
    summary = summarize_explainability(entries)

    assert entries[0]["retrieval_hits"][0]["backend"] == "lexical"
    assert entries[0]["judge_rationale"] == "runtime_rule_score"
    assert summary["retrieval_hit_sample_rate"] == 1.0


def test_report_auto_writes_analysis_sidecar(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "outputs" / "data" / "benchmark_sets"
    _write_sample(dataset_dir)

    output_dir = tmp_path / "outputs" / "reports"
    run_results = [
        EvalResult(
            run_id="run-2",
            sample_id="preference_memory_001",
            strategy="full_context",
            adapter="mock",
            final_answer="favorite_drink=oat_latte",
            memory_hits=1.0,
            constraint_violations=0,
            contradictions=0,
            latency_ms=2.0,
        )
    ]

    artifacts = render_single_run_report(
        run_results=run_results,
        output_dir=output_dir,
        run_label="demo_run",
        golden_per_category=1,
        drift_threshold=0.03,
        dataset_dir=dataset_dir,
    )

    assert artifacts.analysis_path is not None
    assert artifacts.analysis_path.exists()
    analysis_rows = load_analysis(artifacts.analysis_path)
    assert analysis_rows[0]["sample_id"] == "preference_memory_001"
    assert "Explainability Metrics" in artifacts.markdown_path.read_text(encoding="utf-8")


def test_eval_emit_analysis_writes_real_retrieval_and_judge_evidence(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    dataset_dir = tmp_path / "data" / "benchmark_sets"
    runs_dir = tmp_path / "runs"
    analysis_path = runs_dir / "retrieval.analysis.jsonl"
    _write_sample(dataset_dir)

    result = run_evaluation(
        strategy_name="retrieval_memory",
        adapter_name="mock",
        benchmark_config_path=project_root / "configs" / "benchmark.yaml",
        dataset_dir=dataset_dir,
        output_dir=runs_dir,
        strategy_config_path=project_root / "configs" / "strategies.yaml",
        judge_mode="hybrid",
        emit_analysis_path=analysis_path,
    )

    assert result["analysis_path"] == str(analysis_path)
    rows = load_analysis(analysis_path)
    assert rows[0]["sample_id"] == "preference_memory_001"
    assert rows[0]["retrieval_hits"]
    assert rows[0]["judge_rationale"] == "llm_unavailable_fallback_rule"


def test_constraint_memory_uses_adherence_not_fact_recall(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    dataset_dir = tmp_path / "data" / "benchmark_sets"
    runs_dir = tmp_path / "runs"
    _write_constraint_sample(dataset_dir)

    result = run_evaluation(
        strategy_name="full_context",
        adapter_name="mock",
        benchmark_config_path=project_root / "configs" / "benchmark.yaml",
        dataset_dir=dataset_dir,
        output_dir=runs_dir,
        strategy_config_path=project_root / "configs" / "strategies.yaml",
    )

    run_path = Path(result["run_path"])
    run_row = json.loads(run_path.read_text(encoding="utf-8").strip())
    assert run_row["sample_id"] == "constraint_memory_001"
    assert run_row["memory_hits"] == 1.0

    artifacts = render_single_run_report(
        run_results=[EvalResult.model_validate(run_row)],
        output_dir=tmp_path / "reports",
        run_label="constraint_run",
        golden_per_category=1,
        drift_threshold=0.03,
        dataset_dir=dataset_dir,
    )
    assert artifacts.analysis_path is not None
    analysis_rows = load_analysis(artifacts.analysis_path)
    assert analysis_rows[0]["matched_facts"] == []
    assert analysis_rows[0]["missed_facts"] == []


def test_report_sidecar_fail_fast_when_dataset_missing(tmp_path: Path) -> None:
    run_results = [
        EvalResult(
            run_id="run-3",
            sample_id="preference_memory_001",
            strategy="full_context",
            adapter="mock",
            final_answer="favorite_drink=oat_latte",
            memory_hits=1.0,
            constraint_violations=0,
            contradictions=0,
            latency_ms=2.0,
        )
    ]

    with pytest.raises(ValueError, match="dataset directory does not exist"):
        render_single_run_report(
            run_results=run_results,
            output_dir=tmp_path / "outputs" / "reports",
            run_label="missing_dataset",
            golden_per_category=1,
            drift_threshold=0.03,
        )
