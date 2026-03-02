from __future__ import annotations

import json
import re
from typing import Iterable

from memory_bench.strategies.parsing import extract_kv_pairs, normalize_fact_pair


def memory_recall(answer: str, expected_facts: Iterable[str]) -> float:
    facts = [fact.strip() for fact in expected_facts if fact.strip()]
    if not facts:
        return 1.0

    matched, _ = split_fact_matches(answer, facts)
    return len(matched) / len(facts)


def split_fact_matches(
    answer: str,
    expected_facts: Iterable[str],
) -> tuple[list[str], list[str]]:
    facts = [fact.strip() for fact in expected_facts if fact.strip()]
    if not facts:
        return [], []

    observed = _collect_observed_pairs(answer)
    answer_lower = answer.lower()
    matched: list[str] = []
    missed: list[str] = []

    for fact in facts:
        if _fact_hit(fact, observed=observed, answer_lower=answer_lower):
            matched.append(fact)
        else:
            missed.append(fact)

    return matched, missed


def constraint_violations(answer: str, hard_constraints: Iterable[str]) -> int:
    constraints = [constraint.strip() for constraint in hard_constraints if constraint.strip()]
    if not constraints:
        return 0

    violations = 0
    parsed_json: dict[str, object] | list[object] | None = None
    json_checked = False

    for constraint in constraints:
        if constraint == "format=json_only":
            json_checked = True
            try:
                parsed_json = json.loads(answer)
            except json.JSONDecodeError:
                violations += 1
        elif constraint.startswith("forbidden_word="):
            word = constraint.split("=", 1)[1].strip().lower()
            if word and re.search(rf"\b{re.escape(word)}\b", answer.lower()):
                violations += 1
        elif constraint.startswith("max_items="):
            value = constraint.split("=", 1)[1].strip()
            try:
                max_items = int(value)
            except ValueError:
                continue

            if json_checked and parsed_json is not None:
                if isinstance(parsed_json, list) and len(parsed_json) > max_items:
                    violations += 1
                if isinstance(parsed_json, dict) and len(parsed_json) > max_items:
                    violations += 1
            else:
                line_items = [line for line in answer.splitlines() if line.strip()]
                if len(line_items) > max_items:
                    violations += 1

    return violations


def constraint_adherence_score(
    hard_constraints: Iterable[str],
    violations: int,
) -> float:
    constraints = [constraint.strip() for constraint in hard_constraints if constraint.strip()]
    total = len(constraints)
    if total == 0:
        return 1.0
    clamped_violations = min(max(violations, 0), total)
    return (total - clamped_violations) / total


def contradiction_count(answer: str, expected_facts: Iterable[str]) -> int:
    expected: dict[str, str] = {}
    for fact in expected_facts:
        normalized = normalize_fact_pair(fact)
        if normalized is None:
            continue
        key, value = normalized
        expected[key.lower()] = value.lower()

    observed = _collect_observed_pairs(answer)

    contradictions = 0
    for key, value in expected.items():
        observed_value = observed.get(key)
        if observed_value is None:
            continue
        if observed_value != value:
            contradictions += 1
    return contradictions


def _collect_observed_pairs(answer: str) -> dict[str, str]:
    observed: dict[str, str] = {}
    for key, value in extract_kv_pairs(answer):
        observed[key.lower()] = value.lower()
    return observed


def _fact_hit(
    fact: str,
    *,
    observed: dict[str, str],
    answer_lower: str,
) -> bool:
    normalized = normalize_fact_pair(fact)
    if normalized is None:
        return fact.lower() in answer_lower

    key, value = normalized
    observed_value = observed.get(key.lower())
    if observed_value == value.lower():
        return True

    return f"{key}={value}".lower() in answer_lower
