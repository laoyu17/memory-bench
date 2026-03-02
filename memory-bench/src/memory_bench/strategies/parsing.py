from __future__ import annotations

import re
from collections.abc import Iterable

KV_PATTERN = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)=([^,.;\s]+)")

FACT_KEY_ALIASES = {
    "style": "breakfast_style",
    "drink": "favorite_drink",
    "budget": "budget_usd",
    "name": "traveler_name",
    "date": "travel_date",
    "channel": "preferred_channel",
}

PREFERENCE_KEYS = {"favorite_drink", "breakfast_style", "budget_usd"}
CONSTRAINT_KEYS = {"format", "forbidden_word", "max_items"}
ENTITY_KEYS = {
    "traveler_name",
    "destination",
    "travel_date",
    "project",
    "preferred_channel",
    "deadline",
}
GOAL_KEYS = {"task_goal", "goal", "target"}


def normalize_fact_key(key: str) -> str:
    normalized = key.strip().lower()
    return FACT_KEY_ALIASES.get(normalized, normalized)


def normalize_fact_pair(fact: str) -> tuple[str, str] | None:
    text = fact.strip()
    if "=" not in text:
        return None
    key, value = text.split("=", 1)
    normalized_key = normalize_fact_key(key)
    normalized_value = value.strip()
    if not normalized_key or not normalized_value:
        return None
    return normalized_key, normalized_value


def extract_kv_pairs(*texts: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for text in texts:
        for key, value in KV_PATTERN.findall(text):
            pairs.append((normalize_fact_key(key), value))
    return pairs


def uniq(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output
