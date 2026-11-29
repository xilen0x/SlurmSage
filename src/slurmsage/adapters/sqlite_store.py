"""`ChunkStore` adapter: a single SQLite file with the sqlite-vec extension.

Layout:
- `chunks`: chunk fields and content hash (one row per chunk).
- `vec_chunks`: vec0 virtual table with the embeddings (cosine distance),
  keyed by the `chunks` rowid. Created on the first upsert, once the vector
  dimension is known.
- `chunks_fts`: FTS5 full-text index (BM25) over title, section and text,
  keyed by the same rowid. Indexes created before it existed are backfilled.
- `meta`: which embedding model and dimension built this index.
"""

import re
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path

import sqlite_vec

from slurmsage.domain.models import Chunk, ScoredChunk
from slurmsage.domain.ports import Vector

# Standard English stopwords, removed from keyword queries only. In technical docs
# conversational words ("how", "I", "my") are *rare*, so BM25 would weigh them
# heavily and favour chunks phrased as questions (FAQ) over the actual answer.
_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only
    or other our ours ourselves out over own same she should so some such than that the
    their theirs them themselves then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you
    your yours yourself yourselves
    """.split()
)


class IncompatibleIndexError(RuntimeError):
    """The index was built with a different embedding model or dimension."""


class SqliteVecStore:
    def __init__(self, path: Path, *, embedding_model: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.enable_load_extension(True)
        sqlite_vec.load(self._db)
        self._db.enable_load_extension(False)
        self._create_schema()
        self._check_model(embedding_model)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return
        with self._db:
            self._ensure_vector_table(len(vectors[0]))
            for chunk, vector in zip(chunks, vectors, strict=True):
                self._check_dimension(len(vector))
                self._delete_one(chunk.chunk_id)
                cursor = self._db.execute(
                    "INSERT INTO chunks (chunk_id, source_url, doc_title, section, text,"
                    " content_hash) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        chunk.chunk_id,
                        chunk.source_url,
                        chunk.doc_title,
                        chunk.section,
                        chunk.text,
                        chunk.content_hash,
                    ),
                )
                self._db.execute(
                    "INSERT INTO vec_chunks (chunk_rowid, embedding) VALUES (?, ?)",
                    (cursor.lastrowid, sqlite_vec.serialize_float32(vector)),
                )
                self._db.execute(
                    "INSERT INTO chunks_fts (rowid, doc_title, section, text) VALUES (?, ?, ?, ?)",
                    (cursor.lastrowid, chunk.doc_title, chunk.section, chunk.text),
                )

    def delete(self, chunk_ids: Iterable[str]) -> None:
        with self._db:
            for chunk_id in chunk_ids:
                self._delete_one(chunk_id)

    def content_hashes(self) -> dict[str, str]:
        rows = self._db.execute("SELECT chunk_id, content_hash FROM chunks ORDER BY rowid")
        return dict(rows.fetchall())

    def search(self, query_vector: Vector, k: int) -> list[ScoredChunk]:
        if self._dimension() is None:
            return []
        rows = self._db.execute(
            """
            WITH knn AS (
                SELECT chunk_rowid, distance FROM vec_chunks
                WHERE embedding MATCH ? AND k = ?
            )
            SELECT c.chunk_id, c.source_url, c.doc_title, c.section, c.text, knn.distance
            FROM knn JOIN chunks c ON c.rowid = knn.chunk_rowid
            ORDER BY knn.distance
            """,
            (sqlite_vec.serialize_float32(query_vector), k),
        ).fetchall()
        # Cosine distance is 1 - cosine similarity; expose similarity (higher = closer).
        return [ScoredChunk(Chunk(*row[:5]), score=1.0 - row[5]) for row in rows]

    def keyword_search(self, query: str, k: int) -> list[ScoredChunk]:
        """BM25 full-text search. Any word may match (OR); rarer words weigh more."""
        tokens = re.findall(r"\w+", query.lower())
        words = dict.fromkeys(t for t in tokens if t not in _STOPWORDS)
        if not words:
            return []
        # Quote every word so user input is never parsed as FTS5 syntax (NOT, *, :, ...).
        fts_query = " OR ".join(f'"{w}"' for w in words)
        rows = self._db.execute(
            """
            SELECT c.chunk_id, c.source_url, c.doc_title, c.section, c.text,
                   bm25(chunks_fts) AS rank
            FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, k),
        ).fetchall()
        # SQLite's bm25() is lower-is-better (negative); flip it so higher = better.
        return [ScoredChunk(Chunk(*row[:5]), score=-row[5]) for row in rows]

    def close(self) -> None:
        self._db.close()

    def _create_schema(self) -> None:
        with self._db:
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS chunks (
                    rowid INTEGER PRIMARY KEY,
                    chunk_id TEXT NOT NULL UNIQUE,
                    source_url TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    text TEXT NOT NULL,
                    content_hash TEXT NOT NULL
                )"""
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self._db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
                "doc_title, section, text, tokenize='porter unicode61')"
            )
            self._backfill_fts()

    def _backfill_fts(self) -> None:
        """Fill the full-text index for indexes built before it existed."""
        (indexed,) = self._db.execute("SELECT count(*) FROM chunks_fts").fetchone()
        if indexed == 0:
            self._db.execute(
                "INSERT INTO chunks_fts (rowid, doc_title, section, text)"
                " SELECT rowid, doc_title, section, text FROM chunks"
            )

    def _check_model(self, embedding_model: str) -> None:
        stored = self._meta("embedding_model")
        if stored is None:
            with self._db:
                self._set_meta("embedding_model", embedding_model)
        elif stored != embedding_model:
            raise IncompatibleIndexError(
                f"index was built with embedding model {stored!r}, not {embedding_model!r}; "
                "vectors from different models are not comparable. Rebuild the index."
            )

    def _ensure_vector_table(self, dimension: int) -> None:
        if self._dimension() is not None:
            return
        self._db.execute(
            "CREATE VIRTUAL TABLE vec_chunks USING vec0("
            f"chunk_rowid INTEGER PRIMARY KEY, embedding float[{int(dimension)}]"
            " distance_metric=cosine)"
        )
        self._set_meta("dimension", str(dimension))

    def _check_dimension(self, dimension: int) -> None:
        expected = self._dimension()
        if dimension != expected:
            raise IncompatibleIndexError(
                f"vector dimension {dimension} does not match index dimension {expected}"
            )

    def _delete_one(self, chunk_id: str) -> None:
        row = self._db.execute("SELECT rowid FROM chunks WHERE chunk_id = ?", (chunk_id,))
        found = row.fetchone()
        if found is None:
            return
        if self._dimension() is not None:
            self._db.execute("DELETE FROM vec_chunks WHERE chunk_rowid = ?", found)
        self._db.execute("DELETE FROM chunks_fts WHERE rowid = ?", found)
        self._db.execute("DELETE FROM chunks WHERE rowid = ?", found)

    def _dimension(self) -> int | None:
        value = self._meta("dimension")
        return int(value) if value is not None else None

    def _meta(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
