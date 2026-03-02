from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from memory_bench.reports.golden import infer_category_from_sample_id
from memory_bench.types import EvalResult


@dataclass(slots=True)
class FailureCluster:
    cluster_id: str
    signature: list[str]
    size: int
    sample_ids: list[str]
    category_mix: dict[str, int]
    top_patterns: list[str]


def build_failure_clusters(
    *,
    run_results: list[EvalResult],
    analysis_rows: list[dict[str, Any]],
) -> list[FailureCluster]:
    analysis_by_sample = {
        str(row.get("sample_id", "")): row for row in analysis_rows if isinstance(row, dict)
    }
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)

    for result in run_results:
        row = analysis_by_sample.get(result.sample_id, {})
        patterns = _collect_patterns(result=result, analysis=row)
        if not patterns:
            continue
        signature = tuple(sorted(set(patterns)))
        grouped[signature].append(
            {
                "sample_id": result.sample_id,
                "category": infer_category_from_sample_id(result.sample_id),
                "patterns": patterns,
            }
        )

    clusters: list[FailureCluster] = []
    for signature, items in grouped.items():
        sample_ids = sorted(str(item["sample_id"]) for item in items)
        category_counter = Counter(str(item["category"]) for item in items)
        pattern_counter = Counter(
            pattern
            for item in items
            for pattern in item.get("patterns", [])
            if isinstance(pattern, str) and pattern
        )

        cluster_id = _build_cluster_id(signature)
        clusters.append(
            FailureCluster(
                cluster_id=cluster_id,
                signature=list(signature),
                size=len(items),
                sample_ids=sample_ids,
                category_mix={key: category_counter[key] for key in sorted(category_counter)},
                top_patterns=[
                    pattern
                    for pattern, _ in sorted(
                        pattern_counter.items(),
                        key=lambda pair: (-pair[1], pair[0]),
                    )[:5]
                ],
            )
        )

    clusters.sort(key=lambda item: (-item.size, item.cluster_id))
    return clusters


def write_clusters_json(path: Path, *, run_label: str, clusters: list[FailureCluster]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "run_label": run_label,
        "clusters": [asdict(cluster) for cluster in clusters],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _collect_patterns(*, result: EvalResult, analysis: dict[str, Any]) -> list[str]:
    patterns: list[str] = []

    missed_facts_raw = analysis.get("missed_facts")
    missed_facts = missed_facts_raw if isinstance(missed_facts_raw, list) else []
    if isinstance(missed_facts_raw, list):
        for fact in missed_facts:
            token = _fact_key(str(fact))
            if token:
                patterns.append(f"missed:{token}")
    if result.memory_hits < 1.0 and not missed_facts:
        patterns.append("missed:unknown")

    violations_raw = analysis.get("violations")
    violations = violations_raw if isinstance(violations_raw, list) else []
    violation_count_before = len(patterns)
    if isinstance(violations_raw, list):
        for violation in violations:
            token = str(violation).strip()
            if token:
                patterns.append(f"violation:{token}")
    if result.constraint_violations > 0 and len(patterns) == violation_count_before:
        patterns.append("violation:constraint")

    contradictions_raw = analysis.get("contradictions")
    contradictions = contradictions_raw if isinstance(contradictions_raw, list) else []
    contradiction_count_before = len(patterns)
    if isinstance(contradictions_raw, list):
        for contradiction in contradictions:
            token = _fact_key(str(contradiction))
            if token:
                patterns.append(f"contradiction:{token}")
    if result.contradictions > 0 and len(patterns) == contradiction_count_before:
        patterns.append("contradiction:unknown")

    return patterns


def _fact_key(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    if ":" in text:
        text = text.split(":", 1)[0]
    if "=" in text:
        text = text.split("=", 1)[0]
    return text.strip().lower()


def _build_cluster_id(signature: tuple[str, ...]) -> str:
    if not signature:
        return "cluster-empty"
    digest = hashlib.sha1("|".join(signature).encode("utf-8")).hexdigest()
    return f"cluster-{digest[:10]}"
