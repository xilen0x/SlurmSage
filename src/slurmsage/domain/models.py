"""Core entities. Pure data: no I/O, no third-party dependencies."""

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
    def embedding_text(self) -> str:
        """Text to embed: the chunk prefixed with where it comes from.

        Without the prefix, a chunk like "Default is 1." carries no hint of which
        command or option it describes, and retrieval cannot match it.
        """
        location = " > ".join(p for p in (self.doc_title, self.section) if p)
        return f"{location}\n\n{self.text}"
