"""Composition root: the only place that picks concrete adapters.

The CLI and the HTTP server both build their services here; everything else
depends on ports only.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from slurmsage.adapters.fastembed_reranker import FastembedReranker, RerankerUnavailableError
from slurmsage.adapters.http_fetcher import CachedHttpFetcher
from slurmsage.adapters.ollama_embedder import DEFAULT_MODEL, OllamaEmbedder
from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.adapters.ollama_llm import OllamaChat
from slurmsage.adapters.sqlite_store import IncompatibleIndexError, SqliteVecStore
from slurmsage.domain.ports import ChunkStore, Embedder, Reranker, StreamingLLM, ToolCallingLLM
from slurmsage.ingestion.pipeline import Fetch


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    llm_model: str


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
        embedder=OllamaEmbedder(model=DEFAULT_MODEL),
        store=SqliteVecStore(settings.data_dir / "index.sqlite3", embedding_model=DEFAULT_MODEL),
        llm=OllamaChat(model=settings.llm_model),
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
