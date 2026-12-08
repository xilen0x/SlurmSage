import json

import httpx
import pytest

from slurmsage.adapters.ollama_embedder import OllamaEmbedder, OllamaUnavailableError
from slurmsage.domain.ports import Embedder


def _embedder(handler, **kwargs) -> OllamaEmbedder:
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    return OllamaEmbedder(client=client, **kwargs)


def _fake_vectors(request: httpx.Request) -> httpx.Response:
    """Return one deterministic vector per input: [len(text)]."""
    inputs = json.loads(request.content)["input"]
    return httpx.Response(200, json={"embeddings": [[float(len(t))] for t in inputs]})


def test_is_an_embedder() -> None:
    assert isinstance(_embedder(_fake_vectors), Embedder)


def test_embed_documents_posts_prefixed_inputs_without_silent_truncation() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        requests.append(json.loads(request.content))
        return _fake_vectors(request)

    vectors = _embedder(handler).embed_documents(["abc", "de"])

    assert requests == [
        {
            "model": "nomic-embed-text",
            "input": ["search_document: abc", "search_document: de"],
            "truncate": False,
        }
    ]
    assert vectors == [[20.0], [19.0]]


def test_embed_query_uses_the_query_prefix() -> None:
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        return _fake_vectors(request)

    vector = _embedder(handler).embed_query("how to use sbatch")

    assert sent == [["search_query: how to use sbatch"]]
    assert vector == [float(len("search_query: how to use sbatch"))]


def test_documents_are_sent_in_batches_and_keep_order() -> None:
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        batch_sizes.append(len(json.loads(request.content)["input"]))
        return _fake_vectors(request)

    embedder = _embedder(handler, batch_size=2, document_prefix="")
    vectors = embedder.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    assert batch_sizes == [2, 2, 1]
    assert vectors == [[1.0], [2.0], [3.0], [4.0], [5.0]]


def test_empty_input_makes_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert _embedder(handler).embed_documents([]) == []


def test_mismatched_embedding_count_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[1.0]]})

    with pytest.raises(ValueError, match="expected 2 embeddings, got 1"):
        _embedder(handler).embed_documents(["a", "b"])


def test_server_error_propagates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "input length exceeds context length"})

    with pytest.raises(httpx.HTTPStatusError):
        _embedder(handler).embed_documents(["too long"])


def test_unreachable_server_explains_how_to_fix_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(OllamaUnavailableError, match="ollama pull nomic-embed-text"):
        _embedder(handler).embed_query("hi")


def test_server_that_drops_packets_is_reported_as_unavailable() -> None:
    # A firewalled or wrong OLLAMA_HOST times out instead of refusing.
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    with pytest.raises(OllamaUnavailableError, match="ollama pull nomic-embed-text"):
        _embedder(handler).embed_query("hi")
