from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Protocol

from memory_bench.retrieval.base import MemoryRecord, RetrievalHit
from memory_bench.retrieval.lexical import LexicalRetrievalBackend


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


@dataclass(slots=True)
class _IndexedVector:
    record: MemoryRecord
    vector: list[float]


class VectorRetrievalBackend:
    name = "vector"

    def __init__(
        self,
        *,
        provider: EmbeddingProvider | None,
        fail_open_to_lexical: bool = True,
        warn_fn: Callable[[str], None] | None = None,
    ) -> None:
        self._provider = provider
        self._fail_open_to_lexical = fail_open_to_lexical
        self._warn = warn_fn or (
            lambda message: warnings.warn(message, RuntimeWarning, stacklevel=2)
        )
        self._fallback = LexicalRetrievalBackend()
        self._indexed: list[_IndexedVector] = []
        self._fallback_mode = False

    @classmethod
    def from_config(
        cls,
        config: dict[str, object] | None = None,
        *,
        warn_fn: Callable[[str], None] | None = None,
    ) -> "VectorRetrievalBackend":
        cfg = dict(config or {})
        provider_name = str(cfg.get("provider", "openai")).lower()
        fail_open = bool(cfg.get("fail_open_to_lexical", True))

        provider: EmbeddingProvider | None = None
        warn = warn_fn or (lambda message: warnings.warn(message, RuntimeWarning, stacklevel=2))
        if provider_name == "openai":
            try:
                from memory_bench.adapters.openai import OpenAIEmbeddingClient

                provider = OpenAIEmbeddingClient.from_config(cfg)
            except Exception as exc:  # noqa: BLE001
                provider = None
                warn(f"vector backend fallback to lexical: {exc}")
        else:
            warn(f"vector backend fallback to lexical: unsupported provider={provider_name}")

        if provider is None and not fail_open:
            raise ValueError("vector provider unavailable and fail_open_to_lexical=false")

        return cls(provider=provider, fail_open_to_lexical=fail_open, warn_fn=warn)

    def index(self, records: list[MemoryRecord]) -> None:
        self._indexed = []
        self._fallback_mode = False
        if not records:
            self._fallback.index([])
            return

        if self._provider is None:
            self._enable_fallback(records)
            return

        contents = [record.content for record in records]
        try:
            vectors = self._provider.embed_texts(contents)
            if len(vectors) != len(records):
                raise RuntimeError("embedding size mismatch")
            self._indexed = [
                _IndexedVector(record=record, vector=_normalize(vector))
                for record, vector in zip(records, vectors, strict=True)
            ]
        except Exception as exc:  # noqa: BLE001
            if not self._fail_open_to_lexical:
                raise RuntimeError(f"vector backend indexing failed: {exc}") from exc
            self._warn(f"vector backend fallback to lexical: {exc}")
            self._enable_fallback(records)

    def query(self, text: str, *, top_k: int) -> list[RetrievalHit]:
        if top_k <= 0:
            return []
        if self._fallback_mode:
            return self._fallback.query(text, top_k=top_k)
        if not self._indexed or self._provider is None:
            return []

        try:
            query_vector = self._provider.embed_texts([text])[0]
        except Exception as exc:  # noqa: BLE001
            if not self._fail_open_to_lexical:
                raise RuntimeError(f"vector backend query failed: {exc}") from exc
            self._warn(f"vector backend fallback to lexical: {exc}")
            self._enable_fallback([item.record for item in self._indexed])
            return self._fallback.query(text, top_k=top_k)

        normalized_query = _normalize(query_vector)
        scored = [
            (
                _cosine(normalized_query, item.vector),
                item.record,
            )
            for item in self._indexed
        ]
        scored.sort(key=lambda item: (-item[0], -item[1].source_turn, item[1].record_id))
        return [
            RetrievalHit(
                record_id=record.record_id,
                backend="vector",
                score=score,
                content=record.content,
            )
            for score, record in scored[:top_k]
        ]

    def _enable_fallback(self, records: list[MemoryRecord]) -> None:
        self._fallback_mode = True
        self._fallback.index(records)


def _normalize(vector: list[float]) -> list[float]:
    if not vector:
        return [0.0]
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


def _cosine(left: list[float], right: list[float]) -> float:
    width = min(len(left), len(right))
    if width == 0:
        return 0.0
    score = sum(left[i] * right[i] for i in range(width))
    return max(score, 0.0)
