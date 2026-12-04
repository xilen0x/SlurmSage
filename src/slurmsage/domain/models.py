"""Core entities. Pure data: no I/O, no third-party dependencies."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """A source document normalized to Markdown-like plain text.

    `source_url` is kept so every answer can cite where its information came from.
    """

    source_url: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable piece of a `Document`.

    `source_url` points to the exact section anchor, so answers can cite it.
    """

    chunk_id: str
    source_url: str
    doc_title: str
    section: str
    text: str

    @property
    def location(self) -> str:
        """Human-readable position, e.g. "sbatch > --mem"."""
        return " > ".join(p for p in (self.doc_title, self.section) if p)

    @property
    def embedding_text(self) -> str:
        """Text to embed: the chunk prefixed with where it comes from.

        Without the prefix, a chunk like "Default is 1." carries no hint of which
        command or option it describes, and retrieval cannot match it.
        """
        return f"{self.location}\n\n{self.text}"

    @property
    def content_hash(self) -> str:
        """Fingerprint of what gets embedded: if it is unchanged, so is the vector."""
        return hashlib.sha256(self.embedding_text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A retrieved chunk with its similarity to the query (higher is closer)."""

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Answer:
    """A generated answer and the evidence behind it.

    `cited` are the sources the answer actually references; `retrieved` is
    everything that was given to the model. `invalid_citations` lists citation
    numbers that matched no source, a sign the model invented a reference.
    """

    text: str
    found: bool
    cited: tuple[Chunk, ...]
    retrieved: tuple[Chunk, ...]
    invalid_citations: tuple[int, ...] = ()

    @property
    def grounded(self) -> bool:
        """An answer is grounded only if it cites at least one real source.

        An uncited answer may come from the model's own memory rather than the
        documentation: it can sound right and still be wrong for this cluster.
        """
        return self.found and bool(self.cited)
