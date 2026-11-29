from collections.abc import Sequence
from pathlib import Path

from slurmsage.adapters.sqlite_store import SqliteVecStore
from slurmsage.domain.models import Chunk
from slurmsage.domain.ports import Vector
from slurmsage.ingestion.indexer import IndexStats, index_chunks


class CountingEmbedder:
    """Deterministic fake that records which texts were embedded."""

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.embedded.extend(texts)
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text: str) -> Vector:
        return [float(len(text)), 1.0]


def _chunk(n: int, text: str = "") -> Chunk:
    return Chunk(f"id{n}", f"https://x/{n}", "doc", f"S{n}", text or f"text {n}")


def _store(tmp_path: Path) -> SqliteVecStore:
    return SqliteVecStore(tmp_path / "index.sqlite3", embedding_model="fake")


def test_first_run_embeds_and_stores_every_chunk(tmp_path: Path) -> None:
    embedder, store = CountingEmbedder(), _store(tmp_path)
    chunks = [_chunk(1), _chunk(2)]

    stats = index_chunks(chunks, embedder, store)

    assert stats == IndexStats(added=2, updated=0, unchanged=0, removed=0)
    assert embedder.embedded == [c.embedding_text for c in chunks]
    assert set(store.content_hashes()) == {"id1", "id2"}


def test_unchanged_chunks_are_not_embedded_again(tmp_path: Path) -> None:
    store = _store(tmp_path)
    index_chunks([_chunk(1), _chunk(2)], CountingEmbedder(), store)
    embedder = CountingEmbedder()

    stats = index_chunks([_chunk(1), _chunk(2)], embedder, store)

    assert stats == IndexStats(added=0, updated=0, unchanged=2, removed=0)
    assert embedder.embedded == []


def test_only_changed_chunks_are_re_embedded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    index_chunks([_chunk(1), _chunk(2)], CountingEmbedder(), store)
    embedder = CountingEmbedder()
    changed = _chunk(2, "text 2, now updated")

    stats = index_chunks([_chunk(1), changed], embedder, store)

    assert stats == IndexStats(added=0, updated=1, unchanged=1, removed=0)
    assert embedder.embedded == [changed.embedding_text]
    assert store.content_hashes()["id2"] == changed.content_hash


def test_chunks_no_longer_in_the_corpus_are_removed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    index_chunks([_chunk(1), _chunk(2)], CountingEmbedder(), store)

    stats = index_chunks([_chunk(1)], CountingEmbedder(), store)

    assert stats == IndexStats(added=0, updated=0, unchanged=1, removed=1)
    assert list(store.content_hashes()) == ["id1"]
