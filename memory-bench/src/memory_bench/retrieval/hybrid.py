from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from memory_bench.retrieval.base import MemoryRecord, RetrievalHit
from memory_bench.retrieval.lexical import LexicalRetrievalBackend
from memory_bench.retrieval.vector import VectorRetrievalBackend


@dataclass(slots=True)
class _FusedScore:
    content: str
    lexical_score: float = 0.0
    vector_score: float = 0.0
    source_turn: int = 0

    @property
    def backend(self) -> str:
        return "vector" if self.vector_score > self.lexical_score else "lexical"


class HybridRetrievalBackend:
    name = "hybrid"

    def __init__(
        self,
        *,
        lexical_weight: float = 0.5,
        vector_weight: float = 0.5,
        vector_backend: VectorRetrievalBackend,
    ) -> None:
        self._lexical = LexicalRetrievalBackend()
        self._vector = vector_backend
        self._lexical_weight = max(0.0, lexical_weight)
        self._vector_weight = max(0.0, vector_weight)
        self._source_turns: dict[str, int] = {}

    @classmethod
    def from_config(
        cls,
        config: dict[str, object] | None = None,
        *,
        warn_fn: Callable[[str], None] | None = None,
    ) -> "HybridRetrievalBackend":
        cfg = dict(config or {})
        fusion_cfg = dict(cfg.get("fusion") or {})
        vector_cfg = dict(cfg.get("vector") or {})

        return cls(
            lexical_weight=float(fusion_cfg.get("lexical_weight", 0.5)),
            vector_weight=float(fusion_cfg.get("vector_weight", 0.5)),
            vector_backend=VectorRetrievalBackend.from_config(vector_cfg, warn_fn=warn_fn),
        )

    def index(self, records: list[MemoryRecord]) -> None:
        self._source_turns = {record.record_id: record.source_turn for record in records}
        self._lexical.index(records)
        self._vector.index(records)

    def query(self, text: str, *, top_k: int) -> list[RetrievalHit]:
        if top_k <= 0:
            return []

        candidate_count = max(top_k * 2, top_k)
        lexical_hits = self._lexical.query(text, top_k=candidate_count)
        vector_hits = self._vector.query(text, top_k=candidate_count)

        combined: dict[str, _FusedScore] = {}
        for hit in lexical_hits:
            score = combined.setdefault(hit.record_id, _FusedScore(content=hit.content))
            score.lexical_score = max(score.lexical_score, hit.score)
            score.source_turn = max(score.source_turn, self._source_turns.get(hit.record_id, 0))

        for hit in vector_hits:
            score = combined.setdefault(hit.record_id, _FusedScore(content=hit.content))
            score.vector_score = max(score.vector_score, hit.score)
            score.source_turn = max(score.source_turn, self._source_turns.get(hit.record_id, 0))

        ranked = sorted(
            combined.items(),
            key=lambda item: (
                -_fuse(
                    item[1].lexical_score,
                    item[1].vector_score,
                    lexical_weight=self._lexical_weight,
                    vector_weight=self._vector_weight,
                ),
                -item[1].source_turn,
                item[0],
            ),
        )

        output: list[RetrievalHit] = []
        for record_id, score in ranked[:top_k]:
            output.append(
                RetrievalHit(
                    record_id=record_id,
                    backend=score.backend,
                    score=_fuse(
                        score.lexical_score,
                        score.vector_score,
                        lexical_weight=self._lexical_weight,
                        vector_weight=self._vector_weight,
                    ),
                    content=score.content,
                )
            )
        return output


def _fuse(
    lexical_score: float,
    vector_score: float,
    *,
    lexical_weight: float,
    vector_weight: float,
) -> float:
    total_weight = lexical_weight + vector_weight
    if total_weight <= 0:
        return 0.0
    return (lexical_weight * lexical_score + vector_weight * vector_score) / total_weight
