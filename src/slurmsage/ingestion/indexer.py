"""Incremental indexing: embed only what changed since the last run.

Embedding is the slow, costly step (minutes on CPU), so the store remembers a
content hash per chunk and this use case syncs the store to the given corpus:
new and changed chunks are embedded, unchanged ones are skipped, and chunks
no longer present are deleted. Pass the *whole* corpus on every run.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from slurmsage.domain.models import Chunk
from slurmsage.domain.ports import ChunkStore, Embedder


@dataclass(frozen=True, slots=True)
class IndexStats:
    added: int
    updated: int
    unchanged: int
    removed: int


def index_chunks(chunks: Sequence[Chunk], embedder: Embedder, store: ChunkStore) -> IndexStats:
    stored = store.content_hashes()
    pending = [c for c in chunks if stored.get(c.chunk_id) != c.content_hash]
    current_ids = {c.chunk_id for c in chunks}
    removed = [chunk_id for chunk_id in stored if chunk_id not in current_ids]

    if pending:
        vectors = embedder.embed_documents([c.embedding_text for c in pending])
        store.upsert(pending, vectors)
    store.delete(removed)

    added = sum(1 for c in pending if c.chunk_id not in stored)
    return IndexStats(
        added=added,
        updated=len(pending) - added,
        unchanged=len(chunks) - len(pending),
        removed=len(removed),
    )
