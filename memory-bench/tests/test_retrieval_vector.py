from __future__ import annotations

import json
import os
from typing import Any

import pytest

from memory_bench.adapters.openai import OpenAIEmbeddingClient
from memory_bench.retrieval.base import MemoryRecord
from memory_bench.retrieval.hybrid import HybridRetrievalBackend, _fuse
from memory_bench.retrieval.vector import VectorRetrievalBackend


class _StubEmbeddingProvider:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._mapping.get(text, [0.0, 0.0]) for text in texts]


def _records() -> list[MemoryRecord]:
    return [
        MemoryRecord(
            record_id="r1",
            key="favorite_drink",
            value="coffee",
            source_turn=1,
            role="user",
        ),
        MemoryRecord(
            record_id="r2",
            key="destination",
            value="kyoto",
            source_turn=2,
            role="assistant",
        ),
    ]


def test_vector_backend_ranks_by_similarity() -> None:
    provider = _StubEmbeddingProvider(
        {
            "favorite_drink=coffee": [1.0, 0.0],
            "destination=kyoto": [0.0, 1.0],
            "coffee please": [1.0, 0.0],
        }
    )
    backend = VectorRetrievalBackend(provider=provider)
    backend.index(_records())

    hits = backend.query("coffee please", top_k=2)

    assert [hit.record_id for hit in hits] == ["r1", "r2"]
    assert all(hit.backend == "vector" for hit in hits)
    assert hits[0].score >= hits[1].score


def test_vector_backend_fallback_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    warnings: list[str] = []

    backend = VectorRetrievalBackend.from_config(
        {
            "provider": "openai",
            "api_key_env": "OPENAI_API_KEY",
            "embedding_model": "text-embedding-3-small",
            "fail_open_to_lexical": True,
        },
        warn_fn=warnings.append,
    )
    backend.index(_records())
    hits = backend.query("kyoto travel", top_k=1)

    assert hits
    assert hits[0].record_id == "r2"
    assert any("fallback to lexical" in message for message in warnings)


def test_vector_backend_fail_closed_without_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        VectorRetrievalBackend.from_config(
            {
                "provider": "openai",
                "api_key_env": "OPENAI_API_KEY",
                "fail_open_to_lexical": False,
            }
        )


def test_hybrid_backend_fuses_scores() -> None:
    provider = _StubEmbeddingProvider(
        {
            "favorite_drink=coffee": [0.1, 0.9],
            "destination=kyoto": [1.0, 0.0],
            "where should i go": [1.0, 0.0],
        }
    )
    hybrid = HybridRetrievalBackend(
        lexical_weight=0.2,
        vector_weight=0.8,
        vector_backend=VectorRetrievalBackend(provider=provider),
    )
    hybrid.index(_records())

    hits = hybrid.query("where should i go", top_k=2)

    assert hits[0].record_id == "r2"
    assert hits[0].score >= hits[1].score
    assert _fuse(0.0, 0.0, lexical_weight=0.0, vector_weight=0.0) == 0.0


def test_openai_embedding_client_parses_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_EMBED_KEY", "test-key")

    class _FakeResponse:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def __enter__(self) -> "_FakeResponse":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
            return None

        def read(self) -> bytes:
            return json.dumps(self._payload).encode("utf-8")

    def _fake_urlopen(req, timeout):  # type: ignore[no-untyped-def]
        _ = req
        _ = timeout
        return _FakeResponse(
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    client = OpenAIEmbeddingClient.from_config(
        {
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_EMBED_KEY",
            "embedding_model": "text-embedding-3-small",
        }
    )
    vectors = client.embed_texts(["a", "b"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.skipif(os.getenv("OPENAI_SMOKE") != "1", reason="set OPENAI_SMOKE=1 to enable")
def test_openai_embedding_smoke_real_call() -> None:
    client = OpenAIEmbeddingClient.from_config(
        {
            "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            "api_key_env": os.getenv("OPENAI_API_KEY_ENV", "OPENAI_API_KEY"),
            "embedding_model": os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            "timeout": 60,
        }
    )
    vectors = client.embed_texts(["memory bench embedding smoke"])
    assert len(vectors) == 1
    assert len(vectors[0]) > 0
