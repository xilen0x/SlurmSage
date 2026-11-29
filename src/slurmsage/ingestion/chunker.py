"""Split `Document`s into `Chunk`s: first by section, then by size.

Relies on the `Document.text` contract produced by the loader: paragraphs are
separated by one blank line, and headings look like `## TITLE {#anchor}`.
"""

import re
from dataclasses import dataclass, field

from slurmsage.domain.models import Chunk, Document

DEFAULT_MAX_CHARS = 1500
_HEADING = re.compile(r"^(#{2,3}) (.+?)(?: \{#([^}]+)\})?$")


@dataclass
class _Section:
    label: str = ""
    anchor: str | None = None
    paragraphs: list[str] = field(default_factory=list)


def chunk_document(doc: Document, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s, section in enumerate(_sections(doc.text)):
        url = f"{doc.source_url}#{section.anchor}" if section.anchor else doc.source_url
        for i, group in enumerate(_pack(section.paragraphs, max_chars)):
            chunks.append(
                Chunk(
                    # Section ordinal, not the URL: sections without an anchor share a URL.
                    chunk_id=f"{doc.source_url}::s{s}::c{i}",
                    source_url=url,
                    doc_title=doc.title,
                    section=section.label,
                    text="\n\n".join(group),
                )
            )
    return chunks


def _sections(text: str) -> list[_Section]:
    sections = [_Section()]
    parent = ""
    for raw in re.split(r"\n{2,}", text):
        para = raw.strip("\n")
        if not para:
            continue
        match = _HEADING.match(para)
        if not match:
            sections[-1].paragraphs.append(para)
            continue
        level, title, anchor = match.groups()
        if level == "##":
            parent = title
            label = title
        else:
            label = f"{parent} > {title}" if parent else title
        sections.append(_Section(label=label, anchor=anchor))
    return [s for s in sections if s.paragraphs]


def _pack(paragraphs: list[str], max_chars: int) -> list[list[str]]:
    """Group paragraphs into chunks of at most `max_chars`.

    Each new chunk repeats the last paragraph of the previous one (overlap), so
    an idea that spans the boundary is not lost. A single paragraph larger than
    `max_chars` (e.g. a long script example) is kept whole rather than cut.
    """
    groups: list[list[str]] = []
    current: list[str] = []
    has_new = False  # does `current` hold anything beyond the carried-over overlap?

    for para in paragraphs:
        if current and has_new and _size(current) + 2 + len(para) > max_chars:
            groups.append(current)
            current = [current[-1]]
            has_new = False
        if current and not has_new and _size(current) + 2 + len(para) > max_chars:
            current = []  # the overlap paragraph does not fit with the next one
        current.append(para)
        has_new = True

    if has_new:
        groups.append(current)
    return groups


def _size(paragraphs: list[str]) -> int:
    return sum(len(p) for p in paragraphs) + 2 * (len(paragraphs) - 1)
