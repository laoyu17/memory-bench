from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memory_bench.datasets import read_jsonl
from memory_bench.evaluators.scoring import constraint_violations
from memory_bench.strategies.parsing import extract_kv_pairs
from memory_bench.types import EvalResult, Sample


@dataclass(slots=True)
class ExplainabilityEntry:
    run_id: str
    sample_id: str
    matched_facts: list[str]
    missed_facts: list[str]
    violations: list[str]
    contradictions: list[str]
    retrieval_hits: list[dict[str, Any]]
    judge_rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "sample_id": self.sample_id,
            "matched_facts": self.matched_facts,
            "missed_facts": self.missed_facts,
            "violations": self.violations,
            "contradictions": self.contradictions,
            "retrieval_hits": self.retrieval_hits,
            "judge_rationale": self.judge_rationale,
        }


def load_sample_index(
    dataset_dir: Path,
    *,
    require_non_empty: bool = False,
) -> dict[str, Sample]:
    samples: dict[str, Sample] = {}
    if not dataset_dir.exists():
        if require_non_empty:
            raise ValueError(f"dataset directory does not exist: {dataset_dir}")
        return samples

    for path in sorted(dataset_dir.glob("*.jsonl")):
        for sample in read_jsonl(path):
            samples[sample.id] = sample
    if require_non_empty and not samples:
        raise ValueError(f"dataset index is empty: {dataset_dir}")
    return samples


def build_explainability_entries(
    *,
    run_results: list[EvalResult],
    samples_by_id: dict[str, Sample],
    evidence_by_sample_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for result in run_results:
        sample = samples_by_id.get(result.sample_id)
        expected = _resolve_expected_facts(sample)
        evidence = dict((evidence_by_sample_id or {}).get(result.sample_id) or {})
        matched, missed = _split_matched_facts(result.final_answer, expected)
        violations = _collect_violated_constraints(
            result.final_answer,
            sample,
            result.constraint_violations,
        )
        contradictions = _collect_contradictions(result.final_answer, expected)
        entry = ExplainabilityEntry(
            run_id=result.run_id,
            sample_id=result.sample_id,
            matched_facts=matched,
            missed_facts=missed,
            violations=violations,
            contradictions=contradictions,
            retrieval_hits=_normalize_retrieval_hits(evidence.get("retrieval_hits")),
            judge_rationale=(
                _normalize_judge_rationale(evidence.get("judge_rationale"))
                or "unavailable_no_runtime_judge"
            ),
        )
        entries.append(entry.to_dict())
    return entries


def summarize_explainability(entries: list[dict[str, Any]]) -> dict[str, float]:
    if not entries:
        return {
            "fact_match_rate": 0.0,
            "fact_miss_rate": 0.0,
            "violation_sample_rate": 0.0,
            "contradiction_sample_rate": 0.0,
            "retrieval_hit_sample_rate": 0.0,
            "judge_rationale_coverage_rate": 0.0,
        }

    matched = sum(len(list(entry.get("matched_facts") or [])) for entry in entries)
    missed = sum(len(list(entry.get("missed_facts") or [])) for entry in entries)
    facts_total = matched + missed
    fact_match_rate = (matched / facts_total) if facts_total else 1.0

    violation_samples = sum(1 for entry in entries if entry.get("violations"))
    contradiction_samples = sum(1 for entry in entries if entry.get("contradictions"))
    retrieval_samples = sum(1 for entry in entries if entry.get("retrieval_hits"))
    rationale_samples = sum(1 for entry in entries if str(entry.get("judge_rationale", "")).strip())
    total = len(entries)

    return {
        "fact_match_rate": fact_match_rate,
        "fact_miss_rate": 1.0 - fact_match_rate,
        "violation_sample_rate": violation_samples / total,
        "contradiction_sample_rate": contradiction_samples / total,
        "retrieval_hit_sample_rate": retrieval_samples / total,
        "judge_rationale_coverage_rate": rationale_samples / total,
    }


def _resolve_expected_facts(sample: Sample | None) -> list[str]:
    if sample is None:
        return []
    if sample.category == "constraint_memory":
        return []
    return sample.expected_facts or sample.memory_points


def _split_matched_facts(answer: str, expected_facts: list[str]) -> tuple[list[str], list[str]]:
    answer_lower = answer.lower()
    matched: list[str] = []
    missed: list[str] = []
    for fact in expected_facts:
        fact_text = fact.strip()
        if not fact_text:
            continue
        if fact_text.lower() in answer_lower:
            matched.append(fact_text)
        else:
            missed.append(fact_text)
    return matched, missed


def _collect_violated_constraints(
    answer: str,
    sample: Sample | None,
    total_violations: int,
) -> list[str]:
    if sample is None or not sample.hard_constraints:
        return []
    if total_violations <= 0:
        return []

    violations: list[str] = []
    for constraint in sample.hard_constraints:
        if constraint_violations(answer, [constraint]) > 0:
            violations.append(constraint)
    if not violations:
        return sample.hard_constraints[:total_violations]
    return violations


def _collect_contradictions(answer: str, expected_facts: list[str]) -> list[str]:
    expected: dict[str, str] = {}
    for fact in expected_facts:
        if "=" not in fact:
            continue
        key, value = fact.split("=", 1)
        expected[key.strip().lower()] = value.strip().lower()

    observed = {key.lower(): value.lower() for key, value in extract_kv_pairs(answer)}
    contradictions: list[str] = []
    for key, expected_value in expected.items():
        observed_value = observed.get(key)
        if observed_value is None or observed_value == expected_value:
            continue
        contradictions.append(f"{key}: expected={expected_value}, observed={observed_value}")
    return contradictions


def _normalize_retrieval_hits(raw_hits: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_hits, list):
        return []

    normalized: list[dict[str, Any]] = []
    for item in raw_hits:
        if not isinstance(item, dict):
            continue

        hit: dict[str, Any] = {}
        rank = item.get("rank")
        if isinstance(rank, int) and rank > 0:
            hit["rank"] = rank

        backend = str(item.get("backend", "")).strip()
        if backend:
            hit["backend"] = backend

        score_raw = item.get("score")
        if isinstance(score_raw, (int, float)):
            hit["score"] = float(score_raw)
        elif isinstance(score_raw, str):
            try:
                hit["score"] = float(score_raw.strip())
            except ValueError:
                pass

        content = str(item.get("content", "")).strip()
        if content:
            hit["content"] = content

        if hit:
            normalized.append(hit)
    return normalized


def _normalize_judge_rationale(raw_rationale: Any) -> str:
    return str(raw_rationale or "").strip()
