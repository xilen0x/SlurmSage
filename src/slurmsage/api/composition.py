"""Composition root: the only place that picks concrete adapters.

The CLI and the HTTP server both build their services here; everything else
depends on ports only.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from slurmsage.adapters.fastembed_reranker import FastembedReranker, RerankerUnavailableError
from slurmsage.adapters.http_fetcher import CachedHttpFetcher
from slurmsage.adapters.llm_errors import (
    MissingOpenAIKeyError,
    OpenAIResponseError,
    OpenAIUnavailableError,
)
from slurmsage.adapters.ollama_embedder import DEFAULT_BASE_URL, DEFAULT_MODEL, OllamaEmbedder
from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.adapters.ollama_llm import OllamaChat
from slurmsage.adapters.openai_compatible_llm import DEFAULT_BASE_URL as OPENAI_DEFAULT_BASE_URL
from slurmsage.adapters.openai_compatible_llm import OpenAIChat
from slurmsage.adapters.sqlite_store import IncompatibleIndexError, SqliteVecStore
from slurmsage.domain.ports import ChunkStore, Embedder, Reranker, StreamingLLM, ToolCallingLLM
from slurmsage.ingestion.pipeline import Fetch


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    llm_model: str
    ollama_url: str = DEFAULT_BASE_URL
    llm_provider: str = "ollama"
    openai_base_url: str = OPENAI_DEFAULT_BASE_URL
    # repr=False so the key is never printed in a Settings dump or traceback.
    openai_api_key: str | None = field(default=None, repr=False)


def ollama_url(environ: Mapping[str, str]) -> str:
    """The Ollama server to use, from `OLLAMA_HOST` like the Ollama CLI does.

    It may omit the scheme (`host.docker.internal:11434`), which is how a
    container reaches the Ollama running on its host.
    """
    host = environ.get("OLLAMA_HOST", "").strip().rstrip("/")
    if not host:
        return DEFAULT_BASE_URL
    return host if "://" in host else f"http://{host}"


def openai_config(environ: Mapping[str, str]) -> tuple[str, str | None]:
    """The OpenAI-compatible base URL and API key from the environment.

    `OPENAI_BASE_URL` defaults to OpenAI's own endpoint; `OPENAI_API_KEY` is
    optional here and only required when `--llm-provider openai` is used.
    """
    base_url = environ.get("OPENAI_BASE_URL", "").strip().rstrip("/") or OPENAI_DEFAULT_BASE_URL
    key = environ.get("OPENAI_API_KEY", "").strip() or None
    return base_url, key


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
    # Built first so a missing key fails before any other service is constructed.
    llm = _chat_llm(settings)
    return Services(
        fetch=CachedHttpFetcher(settings.data_dir / "raw").fetch,
        embedder=OllamaEmbedder(model=DEFAULT_MODEL, base_url=settings.ollama_url),
        store=SqliteVecStore(settings.data_dir / "index.sqlite3", embedding_model=DEFAULT_MODEL),
        llm=llm,
        reranker=FastembedReranker(cache_dir=settings.data_dir / "models"),
    )


def _chat_llm(settings: Settings) -> AssistantLLM:
    """The chat model: Ollama by default, or any OpenAI-compatible API.

    Embeddings always stay on Ollama (the index depends on `nomic-embed-text`).
    """
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise MissingOpenAIKeyError
        return OpenAIChat(
            model=settings.llm_model,
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
        )
    return OllamaChat(model=settings.llm_model, base_url=settings.ollama_url)


# Failures of the local services that a user can fix (start Ollama, re-ingest,
# go online once to download the reranker). Entry points report them as plain
# messages instead of tracebacks.
SERVICE_ERRORS: tuple[type[Exception], ...] = (
    OllamaUnavailableError,
    IncompatibleIndexError,
    RerankerUnavailableError,
    MissingOpenAIKeyError,
    OpenAIUnavailableError,
    OpenAIResponseError,
)
