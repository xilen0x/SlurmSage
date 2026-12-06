"""Ports: interfaces the core depends on. Adapters implement them."""

from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol, runtime_checkable

from slurmsage.domain.models import ChatMessage, ChatReply, Chunk, ScoredChunk, ToolSpec

Vector = list[float]


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors.

    Documents and queries are separate methods because many embedding models
    encode them differently (e.g. task prefixes), and mixing them hurts retrieval.
    """

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


@runtime_checkable
class LLM(Protocol):
    """Generates text from a system instruction and a user message."""

    def complete(self, system: str, user: str) -> str: ...


@runtime_checkable
class StreamingLLM(LLM, Protocol):
    """An LLM that can also hand over its reply piece by piece as it writes it.

    On a CPU a full answer can take minutes; streaming lets a user start reading
    after seconds.
    """

    def stream(self, system: str, user: str) -> Iterator[str]: ...


@runtime_checkable
class ToolCallingLLM(Protocol):
    """An LLM that can ask to run tools before giving its final answer.

    Each call is one model turn over the whole conversation so far: the reply
    either requests tool calls or carries the final text.
    """

    def chat(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ChatReply: ...


@runtime_checkable
class ChunkStore(Protocol):
    """Persists chunks with their vectors and finds the nearest ones to a query."""

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None: ...

    def delete(self, chunk_ids: Iterable[str]) -> None: ...

    def content_hashes(self) -> dict[str, str]:
        """Map of stored chunk_id -> content_hash, used for incremental indexing."""
        ...

    def search(self, query_vector: Vector, k: int) -> list[ScoredChunk]:
        """Dense (semantic) search by vector similarity."""
        ...

    def keyword_search(self, query: str, k: int) -> list[ScoredChunk]:
        """Lexical search (e.g. BM25) over the chunk text."""
        ...


@runtime_checkable
class Reranker(Protocol):
    """Scores how well each text answers a query (higher is more relevant).

    A cross-encoder reads the query and a text together, so it judges relevance
    more precisely than comparing two independent embeddings, but it is too slow
    to run over the whole index: it only reorders a short candidate list.
    """

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...
