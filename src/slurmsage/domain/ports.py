"""Ports: interfaces the core depends on. Adapters implement them."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

Vector = list[float]


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors.

    Documents and queries are separate methods because many embedding models
    encode them differently (e.g. task prefixes), and mixing them hurts retrieval.
    """

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...
