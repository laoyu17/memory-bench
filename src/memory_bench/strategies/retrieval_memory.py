from __future__ import annotations

from dataclasses import asdict
from typing import Any

from memory_bench.retrieval.base import MemoryRecord, RetrievalBackend, RetrievalHit
from memory_bench.retrieval.hybrid import HybridRetrievalBackend
from memory_bench.retrieval.lexical import LexicalRetrievalBackend
from memory_bench.retrieval.vector import VectorRetrievalBackend
from memory_bench.strategies.base import (
    MemoryState,
    MemoryStrategy,
    Message,
    StrategyConfig,
    copy_state,
)
from memory_bench.strategies.parsing import extract_kv_pairs


class RetrievalMemoryStrategy(MemoryStrategy):
    name = "retrieval_memory"

    def build_context(
        self,
        history: list[Message],
        memory_state: MemoryState,
        config: StrategyConfig | None = None,
    ) -> list[Message]:
        cfg = dict(config or {})
        top_k = max(0, int(cfg.get("top_k", 8)))
        recent_turns = max(0, int(cfg.get("recent_turns", 4)))

        backend_name = str(cfg.get("retrieval_backend", cfg.get("default_backend", "lexical")))
        backend = _resolve_backend(backend_name, cfg)
        records = _load_records(copy_state(memory_state))
        backend.index(records)

        query_text = _resolve_query_text(history=history, config=cfg)
        hits = backend.query(query_text, top_k=top_k)
        retrieval_block = _render_retrieval_block(backend_name=backend_name, hits=hits)

        messages: list[Message] = [{"role": "system", "content": retrieval_block}]
        if recent_turns > 0:
            messages.extend([dict(message) for message in history[-recent_turns:]])
        return messages

    def update_memory(
        self,
        turn: Message,
        response: str,
        memory_state: MemoryState,
    ) -> MemoryState:
        state = copy_state(memory_state)
        records = _load_records(state)
        turn_index = int(state.get("turn_index", 0))

        records.extend(_build_records(turn, response, turn_index))
        state["records"] = [asdict(item) for item in _dedupe_records(records)]
        state["turn_index"] = turn_index + 1
        return state


def _resolve_backend(backend_name: str, config: dict[str, Any]) -> RetrievalBackend:
    if backend_name == "lexical":
        return LexicalRetrievalBackend()
    if backend_name == "vector":
        return VectorRetrievalBackend.from_config(dict(config.get("vector") or {}))
    if backend_name == "hybrid":
        return HybridRetrievalBackend.from_config(config)
    return LexicalRetrievalBackend()


def _derive_query_text(history: list[Message]) -> str:
    for message in reversed(history):
        if message.get("role") == "user":
            return str(message.get("content", ""))
    if history:
        return str(history[-1].get("content", ""))
    return ""


def _resolve_query_text(*, history: list[Message], config: dict[str, Any]) -> str:
    retrieval_query = str(config.get("retrieval_query", "")).strip()
    if retrieval_query:
        return retrieval_query
    return _derive_query_text(history)


def _render_retrieval_block(*, backend_name: str, hits: list[RetrievalHit]) -> str:
    lines: list[str] = [
        "Retrieved memory candidates:",
        f"requested_backend={backend_name}",
    ]
    if not hits:
        lines.append("hits=none")
        return "\n".join(lines)

    lines.append("hits:")
    for index, hit in enumerate(hits, start=1):
        lines.append(f"{index}. ({hit.backend} score={hit.score:.3f}) {hit.content}")
    return "\n".join(lines)


def _load_records(state: MemoryState) -> list[MemoryRecord]:
    raw_records = state.get("records") or []
    loaded: list[MemoryRecord] = []
    for item in raw_records:
        if isinstance(item, MemoryRecord):
            loaded.append(item)
            continue
        if not isinstance(item, dict):
            continue

        loaded.append(
            MemoryRecord(
                record_id=str(item.get("record_id", "")),
                key=str(item.get("key", "")),
                value=str(item.get("value", "")),
                source_turn=int(item.get("source_turn", 0)),
                role=_normalize_role(item.get("role")),
            )
        )
    return loaded


def _normalize_role(value: Any) -> str:
    role = str(value or "user")
    if role in {"user", "assistant"}:
        return role
    return "user"


def _build_records(turn: Message, response: str, turn_index: int) -> list[MemoryRecord]:
    built: list[MemoryRecord] = []
    user_text = str(turn.get("content", "")).strip()
    if user_text:
        built.append(
            MemoryRecord(
                record_id=f"user-{turn_index}-utterance",
                key="utterance",
                value=user_text,
                source_turn=turn_index,
                role="user",
            )
        )

    assistant_text = response.strip()
    if assistant_text:
        built.append(
            MemoryRecord(
                record_id=f"assistant-{turn_index}-utterance",
                key="utterance",
                value=assistant_text,
                source_turn=turn_index,
                role="assistant",
            )
        )

    kv_pairs = extract_kv_pairs(user_text, assistant_text)
    for index, (key, value) in enumerate(kv_pairs):
        built.append(
            MemoryRecord(
                record_id=f"fact-{turn_index}-{index}",
                key=key,
                value=value,
                source_turn=turn_index,
                role="user",
            )
        )
    return built


def _dedupe_records(records: list[MemoryRecord]) -> list[MemoryRecord]:
    seen: set[tuple[int, str, str, str]] = set()
    output: list[MemoryRecord] = []
    for record in records:
        signature = (record.source_turn, record.role, record.key, record.value)
        if signature in seen:
            continue
        seen.add(signature)
        output.append(record)
    return output
