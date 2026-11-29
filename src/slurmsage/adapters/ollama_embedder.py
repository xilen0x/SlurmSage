"""`Embedder` adapter backed by a local Ollama server (`POST /api/embed`)."""

from collections.abc import Sequence

import httpx

from slurmsage.domain.ports import Vector

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "nomic-embed-text"


class OllamaUnavailableError(RuntimeError):
    """Ollama is not reachable."""


class OllamaEmbedder:
    """Embed text with an Ollama embedding model.

    Defaults target `nomic-embed-text`, which expects `search_document:` /
    `search_query:` task prefixes. For other models, pass empty prefixes.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx.Client | None = None,
        batch_size: int = 32,
        document_prefix: str = "search_document: ",
        query_prefix: str = "search_query: ",
    ) -> None:
        self._model = model
        self._client = client or httpx.Client(base_url=base_url, timeout=120.0)
        self._batch_size = batch_size
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed([self._document_prefix + t for t in batch]))
        return vectors

    def embed_query(self, text: str) -> Vector:
        return self._embed([self._query_prefix + text])[0]

    def _embed(self, inputs: list[str]) -> list[Vector]:
        # truncate=False: Ollama otherwise silently cuts inputs longer than the
        # model context, and the cut text would never be retrievable.
        payload = {"model": self._model, "input": inputs, "truncate": False}
        try:
            response = self._client.post("/api/embed", json=payload)
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(
                "Cannot reach Ollama. Install it (https://ollama.com), make sure the "
                f"service is running, and run: ollama pull {self._model}"
            ) from exc
        response.raise_for_status()

        embeddings = response.json()["embeddings"]
        if len(embeddings) != len(inputs):
            raise ValueError(f"expected {len(inputs)} embeddings, got {len(embeddings)}")
        return embeddings
