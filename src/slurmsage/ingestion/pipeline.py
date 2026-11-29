"""Ingestion use case: turn source URLs into `Document`s.

It depends only on a `fetch` callable (the port), not on HTTP or the filesystem,
so any adapter (network, local folder, test fake) can provide the HTML.
"""

from collections.abc import Callable, Iterable

from slurmsage.domain.models import Document
from slurmsage.ingestion.html_loader import parse_slurm_html

Fetch = Callable[[str], str]


def load_documents(urls: Iterable[str], fetch: Fetch) -> list[Document]:
    return [parse_slurm_html(fetch(url), url) for url in urls]
