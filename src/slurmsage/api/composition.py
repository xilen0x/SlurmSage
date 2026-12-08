"""Composition root: the only place that picks concrete adapters.

The CLI and the HTTP server both build their services here; everything else
depends on ports only.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from slurmsage.adapters.fastembed_reranker import FastembedReranker, RerankerUnavailableError
from slurmsage.adapters.http_fetcher import CachedHttpFetcher
from slurmsage.adapters.ollama_embedder import DEFAULT_BASE_URL, DEFAULT_MODEL, OllamaEmbedder
from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.adapters.ollama_llm import OllamaChat
from slurmsage.adapters.sqlite_store import IncompatibleIndexError, SqliteVecStore
from slurmsage.domain.ports import ChunkStore, Embedder, Reranker, StreamingLLM, ToolCallingLLM
from slurmsage.ingestion.pipeline import Fetch


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    llm_model: str
    ollama_url: str = DEFAULT_BASE_URL


def ollama_url(environ: Mapping[str, str]) -> str:
    """The Ollama server to use, from `OLLAMA_HOST` like the Ollama CLI does.

    It may omit the scheme (`host.docker.internal:11434`), which is how a
    container reaches the Ollama running on its host.
    """
    host = environ.get("OLLAMA_HOST", "").strip().rstrip("/")
    if not host:
        return DEFAULT_BASE_URL
    return host if "://" in host else f"http://{host}"


class AssistantLLM(StreamingLLM, ToolCallingLLM, Protocol):
    """The chat model answers questions (streamed) and drives the agent (tools)."""


@dataclass(frozen=True)
class Services:
    fetch: Fetch
    embedder: Embedder
    store: ChunkStore
    llm: AssistantLLM
    reranker: Reranker


def default_services(settings: Settings) -> Services:
    return Services(
        fetch=CachedHttpFetcher(settings.data_dir / "raw").fetch,
        embedder=OllamaEmbedder(model=DEFAULT_MODEL, base_url=settings.ollama_url),
        store=SqliteVecStore(settings.data_dir / "index.sqlite3", embedding_model=DEFAULT_MODEL),
        llm=OllamaChat(model=settings.llm_model, base_url=settings.ollama_url),
        reranker=FastembedReranker(cache_dir=settings.data_dir / "models"),
    )


# Failures of the local services that a user can fix (start Ollama, re-ingest,
# go online once to download the reranker). Entry points report them as plain
# messages instead of tracebacks.
SERVICE_ERRORS: tuple[type[Exception], ...] = (
    OllamaUnavailableError,
    IncompatibleIndexError,
    RerankerUnavailableError,
)
