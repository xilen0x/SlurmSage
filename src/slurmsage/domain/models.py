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
