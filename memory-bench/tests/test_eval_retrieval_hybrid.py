from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_bench.evaluators import run_evaluation
from memory_bench.evaluators import runner as runner_module
from memory_bench.types import Sample


def test_eval_retrieval_memory_hybrid_fallback_runs(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    run_output_dir = tmp_path / "runs"

    result = run_evaluation(
        strategy_name="retrieval_memory",
        adapter_name="mock",
        benchmark_config_path=project_root / "configs" / "benchmark.yaml",
        dataset_dir=project_root / "data" / "benchmark_sets",
        output_dir=run_output_dir,
        strategy_config_path=project_root / "configs" / "strategies.yaml",
    )

    run_path = Path(result["run_path"])
    assert result["total_samples"] == 120
    assert run_path.exists()

    first_line = run_path.read_text(encoding="utf-8").splitlines()[0]
    sample = json.loads(first_line)
    assert set(sample) >= {
        "run_id",
        "sample_id",
        "strategy",
        "adapter",
        "final_answer",
        "memory_hits",
        "constraint_violations",
        "contradictions",
        "latency_ms",
    }
    assert sample["strategy"] == "retrieval_memory"


def test_retrieval_memory_query_uses_target_query(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_root = Path(__file__).resolve().parents[1]

    sample = Sample.model_validate(
        {
            "id": "sample-query-target",
            "category": "preference_memory",
            "dialogue": [
                {"role": "user", "content": "remember favorite_drink=black_coffee"},
                {"role": "assistant", "content": "stored"},
                {"role": "user", "content": "ignore this history tail"},
            ],
            "target_query": "what is my favorite drink",
            "memory_points": ["favorite_drink=black_coffee"],
            "hard_constraints": [],
            "expected_facts": ["favorite_drink=black_coffee"],
            "distractor_level": "low",
        }
    )

    captured_queries: list[str] = []

    class _SpyStrategy:
        def update_memory(
            self,
            turn: dict[str, str],
            response: str,
            memory_state: dict[str, object],
        ) -> dict[str, object]:
            _ = turn
            _ = response
            return dict(memory_state)

        def build_context(
            self,
            history: list[dict[str, str]],
            memory_state: dict[str, object],
            config: dict[str, object] | None = None,
        ) -> list[dict[str, str]]:
            _ = history
            _ = memory_state
            captured_queries.append(str((config or {}).get("retrieval_query", "")))
            return []

    class _StubAdapter:
        def generate(
            self,
            messages: list[dict[str, str]],
            metadata: dict[str, str] | None = None,
        ) -> str:
            _ = messages
            _ = metadata
            return "favorite_drink=black_coffee"

    monkeypatch.setattr(runner_module, "load_all_samples", lambda dataset_dir: [sample])
    monkeypatch.setattr(runner_module, "create_strategy", lambda name: _SpyStrategy())
    monkeypatch.setattr(runner_module, "create_adapter", lambda name, config: _StubAdapter())

    run_evaluation(
        strategy_name="retrieval_memory",
        adapter_name="mock",
        benchmark_config_path=project_root / "configs" / "benchmark.yaml",
        dataset_dir=project_root / "data" / "benchmark_sets",
        output_dir=tmp_path / "runs",
        strategy_config_path=project_root / "configs" / "strategies.yaml",
    )

    assert captured_queries == ["what is my favorite drink"]
