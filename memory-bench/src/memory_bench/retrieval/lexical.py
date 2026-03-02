from __future__ import annotations

import re
from dataclasses import dataclass

from memory_bench.retrieval.base import MemoryRecord, RetrievalHit

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(slots=True)
class _IndexedRecord:
    record: MemoryRecord
    tokens: set[str]


class LexicalRetrievalBackend:
    name = "lexical"

    def __init__(self) -> None:
        self._records: list[_IndexedRecord] = []

    def index(self, records: list[MemoryRecord]) -> None:
        indexed: list[_IndexedRecord] = []
        for record in records:
            tokens = _tokenize(record.content)
            indexed.append(_IndexedRecord(record=record, tokens=tokens))
        self._records = indexed

    def query(self, text: str, *, top_k: int) -> list[RetrievalHit]:
        if top_k <= 0 or not self._records:
            return []

        query_tokens = _tokenize(text)
        ranked = [
            _ScoredRecord(
                record=item.record,
                score=_score_overlap(query_tokens, item.tokens),
            )
            for item in self._records
        ]

        positive = [item for item in ranked if item.score > 0]
        if positive:
            ranked = positive

        ranked.sort(
            key=lambda item: (
                -item.score,
                -item.record.source_turn,
                item.record.record_id,
            )
        )
        return [
            RetrievalHit(
                record_id=item.record.record_id,
                backend="lexical",
                score=item.score,
                content=item.record.content,
            )
            for item in ranked[:top_k]
        ]


@dataclass(slots=True)
class _ScoredRecord:
    record: MemoryRecord
    score: float


def _tokenize(text: str) -> set[str]:
    normalized = text.strip().lower().replace("_", " ")
    if not normalized:
        return set()
    return set(TOKEN_PATTERN.findall(normalized))


def _score_overlap(query_tokens: set[str], record_tokens: set[str]) -> float:
    if not query_tokens or not record_tokens:
        return 0.0
    overlap = len(query_tokens & record_tokens)
    if overlap == 0:
        return 0.0
    return overlap / len(query_tokens | record_tokens)

