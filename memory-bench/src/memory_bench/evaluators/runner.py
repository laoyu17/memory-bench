from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from memory_bench.adapters import create_adapter
from memory_bench.datasets import read_jsonl
from memory_bench.evaluators.explainability import build_explainability_entries
from memory_bench.evaluators.judge import HybridJudge, JudgeResult
from memory_bench.evaluators.metrics import summarize_by_category, summarize_results
from memory_bench.evaluators.scoring import (
    constraint_adherence_score,
    constraint_violations,
    contradiction_count,
    memory_recall,
)
from memory_bench.reports.io import write_analysis
from memory_bench.strategies import create_strategy
from memory_bench.strategies.base import Message
from memory_bench.types import EvalResult, Sample

RETRIEVAL_HIT_PATTERN = re.compile(
    r"^(?P<rank>\d+)\.\s+\((?P<backend>[a-zA-Z0-9_-]+)\s+score=(?P<score>-?\d+(?:\.\d+)?)\)\s*(?P<content>.*)$"
)


def run_evaluation(
    *,
    strategy_name: str,
    adapter_name: str,
    benchmark_config_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    strategy_config_path: Path,
    judge_mode: str | None = None,
    retrieval_backend: str | None = None,
    emit_analysis_path: Path | None = None,
) -> dict[str, Any]:
    strategy_cfg_map = _load_strategy_config(strategy_config_path)
    strategy_cfg = dict(strategy_cfg_map.get(strategy_name, {}))
    benchmark_config = _load_yaml(benchmark_config_path)
    strategy_cfg = _inject_runtime_strategy_options(
        strategy_name=strategy_name,
        strategy_cfg=strategy_cfg,
        benchmark_config=benchmark_config,
        retrieval_backend=retrieval_backend,
    )
    strategy = create_strategy(strategy_name)

    adapter_config = (benchmark_config.get("adapter") or {}).get(adapter_name, {})
    adapter = create_adapter(adapter_name, adapter_config)
    judge = _create_judge(
        benchmark_config=benchmark_config,
        adapter_name=adapter_name,
        explicit_mode=judge_mode,
    )

    samples = load_all_samples(dataset_dir)
    if not samples:
        raise ValueError(f"no samples found in dataset_dir: {dataset_dir}")
    samples_by_id = {sample.id: sample for sample in samples}

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}_{strategy_name}_{adapter_name}"

    results: list[EvalResult] = []
    judge_results: list[JudgeResult] = []
    evidence_by_sample_id: dict[str, dict[str, Any]] = {}
    sample_to_category: dict[str, str] = {}
    constraint_counts: dict[str, int] = {}

    for sample in samples:
        sample_to_category[sample.id] = sample.category
        constraint_counts[sample.id] = len(sample.hard_constraints)

        history_messages = [
            {"role": turn.role, "content": turn.content} for turn in sample.dialogue
        ]
        ensure_role_messages(history_messages)
        memory_state: dict[str, Any] = {}

        for idx, turn in enumerate(history_messages):
            if turn["role"] != "user":
                continue

            response_text = ""
            if idx + 1 < len(history_messages):
                next_turn = history_messages[idx + 1]
                if next_turn["role"] == "assistant":
                    response_text = next_turn["content"]

            memory_state = strategy.update_memory(turn, response_text, memory_state)

        sample_strategy_cfg = dict(strategy_cfg)
        if strategy_name == "retrieval_memory":
            sample_strategy_cfg["retrieval_query"] = sample.target_query

        context_messages = strategy.build_context(
            history_messages,
            memory_state,
            sample_strategy_cfg,
        )
        retrieval_hits = _extract_retrieval_hits(
            strategy_name=strategy_name,
            context_messages=context_messages,
        )
        final_messages = [*context_messages, {"role": "user", "content": sample.target_query}]

        started_at = time.perf_counter()
        final_answer = adapter.generate(final_messages, metadata={"sample_id": sample.id})
        latency_ms = (time.perf_counter() - started_at) * 1000

        expected = sample.expected_facts or sample.memory_points
        violations = constraint_violations(final_answer, sample.hard_constraints)
        if sample.category == "constraint_memory":
            memory_hits = constraint_adherence_score(sample.hard_constraints, violations)
            expected_for_scoring: list[str] = []
        else:
            memory_hits = memory_recall(final_answer, expected)
            expected_for_scoring = expected
        contradictions = contradiction_count(final_answer, expected_for_scoring)
        judge_result = judge.evaluate(
            final_answer=final_answer,
            expected_facts=expected_for_scoring,
            hard_constraints=sample.hard_constraints,
            memory_hits=memory_hits,
            constraint_violations=violations,
            contradictions=contradictions,
            sample_id=sample.id,
        )
        judge_results.append(judge_result)
        evidence_by_sample_id[sample.id] = {
            "retrieval_hits": retrieval_hits,
            "judge_rationale": judge_result.rationale,
        }

        results.append(
            EvalResult(
                run_id=run_id,
                sample_id=sample.id,
                strategy=strategy_name,
                adapter=adapter_name,
                final_answer=final_answer,
                memory_hits=memory_hits,
                constraint_violations=violations,
                contradictions=contradictions,
                latency_ms=latency_ms,
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    run_path = output_dir / f"{run_id}.jsonl"
    with run_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.model_dump(), ensure_ascii=False) + "\n")

    resolved_analysis_path: Path | None = None
    if emit_analysis_path is not None:
        analysis_rows = build_explainability_entries(
            run_results=results,
            samples_by_id=samples_by_id,
            evidence_by_sample_id=evidence_by_sample_id,
        )
        resolved_analysis_path = write_analysis(emit_analysis_path, analysis_rows)

    summary = summarize_results(results, constraint_counts)
    category_summary = summarize_by_category(results, sample_to_category, constraint_counts)
    judge_summary = judge.summarize(judge_results)
    _enforce_judge_gate(judge_summary)

    output = {
        "run_id": run_id,
        "run_path": str(run_path),
        "total_samples": len(results),
        "summary": summary.model_dump(),
        "by_category": {
            key: value.model_dump() for key, value in category_summary.items()
        },
        **judge_summary,
    }
    if resolved_analysis_path is not None:
        output["analysis_path"] = str(resolved_analysis_path)
    return output


def load_all_samples(dataset_dir: Path) -> list[Sample]:
    files = sorted(dataset_dir.glob("*.jsonl"))
    samples: list[Sample] = []
    for file in files:
        samples.extend(read_jsonl(file))
    return samples


def infer_default_dataset_dir(config_path: Path) -> Path:
    return config_path.resolve().parent.parent / "data" / "benchmark_sets"


def infer_default_output_dir(config_path: Path) -> Path:
    return config_path.resolve().parent.parent / "outputs" / "runs"


def infer_strategy_config_path(config_path: Path) -> Path:
    return config_path.resolve().parent / "strategies.yaml"


def ensure_role_messages(messages: list[Message]) -> list[Message]:
    for message in messages:
        role = message.get("role", "")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"invalid message role: {role}")
        if not str(message.get("content", "")).strip():
            raise ValueError("message content must not be empty")
    return messages


def _load_strategy_config(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}

    raw = _load_yaml(path)
    output: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            cfg = dict(value)
            # `enabled` is treated as metadata only. Execution remains controlled
            # by CLI strategy selection for backward compatibility.
            cfg.pop("enabled", None)
            output[key] = cfg
        else:
            output[key] = {}
    return output


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _inject_runtime_strategy_options(
    *,
    strategy_name: str,
    strategy_cfg: dict[str, Any],
    benchmark_config: dict[str, Any],
    retrieval_backend: str | None,
) -> dict[str, Any]:
    cfg = dict(strategy_cfg)
    if strategy_name != "retrieval_memory":
        return cfg

    retrieval_cfg = dict(benchmark_config.get("retrieval") or {})
    if retrieval_cfg:
        # Priority: CLI explicit > strategy config > benchmark defaults.
        cfg = _merge_dicts(retrieval_cfg, cfg)

    if retrieval_backend:
        cfg["retrieval_backend"] = retrieval_backend

    cfg.setdefault("default_backend", "hybrid")
    cfg.setdefault("top_k", 8)
    return cfg


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(
                dict(merged[key]),
                dict(value),
            )
            continue
        merged[key] = value
    return merged


def _create_judge(
    *,
    benchmark_config: dict[str, Any],
    adapter_name: str,
    explicit_mode: str | None,
) -> HybridJudge:
    evaluation_cfg = dict(benchmark_config.get("evaluation") or {})
    judge_cfg = dict(evaluation_cfg.get("judge") or {})
    gate_cfg = dict(evaluation_cfg.get("gate_policy") or {})

    mode = explicit_mode or str(judge_cfg.get("default_mode", "rule"))
    threshold = float(judge_cfg.get("agreement_threshold", 0.85))
    tolerance = float(judge_cfg.get("agreement_tolerance", 0.2))
    online_optional = bool(gate_cfg.get("online_optional", True))

    openai_cfg = dict((benchmark_config.get("adapter") or {}).get("openai") or {})
    enable_online = online_optional
    return HybridJudge(
        mode=mode,
        agreement_threshold=threshold,
        agreement_tolerance=tolerance,
        openai_config=openai_cfg,
        enable_online=enable_online,
    )


def _enforce_judge_gate(judge_summary: dict[str, Any]) -> None:
    if not judge_summary.get("judge_online_gate_applied", False):
        return

    rate = float(judge_summary.get("judge_agreement_rate", 0.0))
    threshold = float(judge_summary.get("judge_agreement_threshold", 0.85))
    if rate < threshold:
        raise ValueError(
            f"judge agreement gate failed: rate={rate:.3f} threshold={threshold:.3f}"
        )


def _extract_retrieval_hits(
    *,
    strategy_name: str,
    context_messages: list[Message],
) -> list[dict[str, Any]]:
    if strategy_name != "retrieval_memory":
        return []
    if not context_messages:
        return []

    for message in context_messages:
        if message.get("role") != "system":
            continue
        block = str(message.get("content", "")).strip()
        if not block.startswith("Retrieved memory candidates:"):
            continue
        return _parse_retrieval_block(block)
    return []


def _parse_retrieval_block(block: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    in_hits_section = False

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "hits=none":
            return []
        if line == "hits:":
            in_hits_section = True
            continue
        if not in_hits_section:
            continue

        match = RETRIEVAL_HIT_PATTERN.match(line)
        if match is None:
            continue

        try:
            score = float(match.group("score"))
        except ValueError:
            continue

        hits.append(
            {
                "rank": int(match.group("rank")),
                "backend": match.group("backend"),
                "score": score,
                "content": match.group("content").strip(),
            }
        )
    return hits
