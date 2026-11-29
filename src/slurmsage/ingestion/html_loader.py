"""Convert SLURM documentation HTML pages into clean `Document`s."""

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from slurmsage.domain.models import Document

_TITLE_PREFIX = "Slurm Workload Manager - "
_BLOCK_TAGS = ["p", "li", "dt", "dd", "dl", "ul", "ol", "table", "tr", "div", "br"]
_BREAK = "\n\n"
_PRE_TOKEN = "\x00PRE{}\x00"


def parse_slurm_html(html: str, source_url: str) -> Document:
    """Extract the main content of a SLURM doc page.

    Headings become `## TITLE {#anchor}` so later chunking can split by section
    and citations can link to the exact anchor. `<pre>` blocks keep their layout.
    """
    # lxml auto-closes the unclosed <p> tags SLURM pages use; html.parser nests them.
    soup = BeautifulSoup(html, "lxml")
    section = soup.find("div", class_="section")
    if not isinstance(section, Tag):
        raise ValueError(f"no content section found in {source_url}")

    for noise in section.find_all(["script", "style"]):
        noise.decompose()

    # SLURM pages mix bare text with block tags, so we walk all text and mark
    # block boundaries instead of selecting specific tags (which loses bare text).
    preformatted: list[str] = []
    for pre in section.find_all("pre"):
        # Drop blank lines inside <pre>: in Document.text a blank line always means
        # "paragraph break", which is what the chunker splits on.
        lines = [line.rstrip() for line in pre.get_text().split("\n")]
        preformatted.append("\n".join(line for line in lines if line))
        pre.replace_with(_BREAK + _PRE_TOKEN.format(len(preformatted) - 1) + _BREAK)
    for heading in section.find_all(["h2", "h3"]):
        heading.replace_with(_BREAK + _heading(heading) + _BREAK)
    for block in section.find_all(_BLOCK_TAGS):
        block.insert_before(NavigableString(_BREAK))
        block.insert_after(NavigableString(_BREAK))

    paragraphs = []
    for raw in re.split(r"\n\s*\n", section.get_text()):
        para = " ".join(raw.split())
        if para:
            paragraphs.append(_restore_pre(para, preformatted))
    return Document(source_url=source_url, title=_title(soup), text=_BREAK.join(paragraphs))


def _title(soup: BeautifulSoup) -> str:
    raw = soup.title.get_text(strip=True) if soup.title else ""
    return raw.removeprefix(_TITLE_PREFIX)


def _heading(el: Tag) -> str:
    marker = "##" if el.name == "h2" else "###"
    # Pages put the anchor either on the heading itself or on an inner <a id=...>.
    inner = el.find("a", id=True)
    anchor = el.get("id") or (inner["id"] if isinstance(inner, Tag) else None)
    suffix = f" {{#{anchor}}}" if anchor else ""
    return f"{marker} {el.get_text(' ', strip=True)}{suffix}"


def _restore_pre(para: str, preformatted: list[str]) -> str:
    match = re.fullmatch(r"\x00PRE(\d+)\x00", para)
    return preformatted[int(match.group(1))] if match else para
