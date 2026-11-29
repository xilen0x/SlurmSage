"""Command-line entry point and composition root.

This is the only module that picks concrete adapters (HTTP, Ollama, SQLite) and
wires them into the use cases; everything else depends on ports only.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from slurmsage.adapters.http_fetcher import CachedHttpFetcher
from slurmsage.adapters.ollama_embedder import DEFAULT_MODEL, OllamaEmbedder, OllamaUnavailableError
from slurmsage.adapters.sqlite_store import IncompatibleIndexError, SqliteVecStore
from slurmsage.domain.ports import ChunkStore, Embedder
from slurmsage.ingestion.chunker import chunk_document
from slurmsage.ingestion.indexer import index_chunks
from slurmsage.ingestion.pipeline import Fetch, load_documents
from slurmsage.ingestion.sources import SLURM_DOC_URLS

_PREVIEW_CHARS = 300


@dataclass(frozen=True)
class Services:
    fetch: Fetch
    embedder: Embedder
    store: ChunkStore


def default_services(data_dir: Path) -> Services:
    return Services(
        fetch=CachedHttpFetcher(data_dir / "raw").fetch,
        embedder=OllamaEmbedder(model=DEFAULT_MODEL),
        store=SqliteVecStore(data_dir / "index.sqlite3", embedding_model=DEFAULT_MODEL),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    services_factory: Callable[[Path], Services] = default_services,
    sources: Sequence[str] = SLURM_DOC_URLS,
) -> int:
    args = _parser().parse_args(argv)
    try:
        services = services_factory(args.data_dir)
        if args.command == "ingest":
            return _ingest(services, sources)
        return _search(services, args.query, args.k)
    except (OllamaUnavailableError, IncompatibleIndexError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slurmsage", description="RAG assistant for HPC users, grounded in SLURM docs."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="where downloaded pages and the index are stored (default: data)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "ingest",
        help="download, chunk and index the docs (only new or changed chunks are embedded)",
    )
    search = commands.add_parser("search", help="show the chunks retrieved for a query")
    search.add_argument("query", help="question to search for")
    search.add_argument("-k", type=int, default=5, help="number of results (default: 5)")
    return parser


def _ingest(services: Services, sources: Sequence[str]) -> int:
    docs = load_documents(sources, services.fetch)
    chunks = [chunk for doc in docs for chunk in chunk_document(doc)]
    print(f"Loaded {len(docs)} documents, {len(chunks)} chunks. Indexing...", flush=True)
    stats = index_chunks(chunks, services.embedder, services.store)
    print(
        f"Done: added={stats.added} updated={stats.updated} "
        f"unchanged={stats.unchanged} removed={stats.removed}"
    )
    return 0


def _search(services: Services, query: str, k: int) -> int:
    if not services.store.content_hashes():
        print("error: the index is empty. Run first: slurmsage ingest", file=sys.stderr)
        return 1
    results = services.store.search(services.embedder.embed_query(query), k=k)
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        location = " > ".join(p for p in (chunk.doc_title, chunk.section) if p)
        preview = " ".join(chunk.text.split())[:_PREVIEW_CHARS]
        print(f"{rank}. [{result.score:.3f}] {location}\n   {chunk.source_url}\n   {preview}\n")
    return 0
