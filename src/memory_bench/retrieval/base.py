from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(slots=True)
class MemoryRecord:
    record_id: str
    key: str
    value: str
    source_turn: int
    role: Literal["user", "assistant"]

    @property
    def content(self) -> str:
        if self.key:
            return f"{self.key}={self.value}"
        return self.value


@dataclass(slots=True)
class RetrievalHit:
    record_id: str
    backend: Literal["lexical", "vector"]
    score: float
    content: str


class RetrievalBackend(Protocol):
    name: str

    def index(self, records: list[MemoryRecord]) -> None:
        ...

    def query(self, text: str, *, top_k: int) -> list[RetrievalHit]:
        ...

