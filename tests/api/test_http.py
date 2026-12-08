import json
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from slurmsage.adapters.fastembed_reranker import RerankerUnavailableError
from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.adapters.sqlite_store import SqliteVecStore
from slurmsage.api.cli import Services, Settings, main
from slurmsage.domain.models import ChatMessage, ChatReply, ToolCall, ToolSpec
from slurmsage.domain.ports import LLM, Reranker, Vector

URLS = ["https://slurm.schedmd.com/job_array.html", "https://slurm.schedmd.com/sbatch.html"]
PAGES = {
    URLS[0]: (
        "<html><head><title>Slurm Workload Manager - Job Array Support</title></head><body>"
        '<div class="section"><h2 id="overview">Overview</h2>'
        "<p>Job arrays submit many similar jobs.</p></div></body></html>"
    ),
    URLS[1]: (
        "<html><head><title>Slurm Workload Manager - sbatch</title></head><body>"
        '<div class="section"><h2 id="opts">OPTIONS</h2>'
        "<p>--mem sets the memory per node.</p></div></body></html>"
    ),
}


class KeywordEmbedder:
    KEYWORDS = ("array", "mem")

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return [float(k in text.lower()) + 0.01 for k in self.KEYWORDS]


class DownEmbedder(KeywordEmbedder):
    def embed_query(self, text: str) -> Vector:
        raise OllamaUnavailableError("Cannot reach Ollama. Run: ollama pull nomic-embed-text")


class FakeLLM:
    def __init__(self, reply: str = "Use job arrays [1].") -> None:
        self.reply = reply
        self.threads: set[str] = set()

    def complete(self, system: str, user: str) -> str:
        self.threads.add(threading.current_thread().name)
        return self.reply

    def stream(self, system: str, user: str) -> Iterator[str]:
        self.threads.add(threading.current_thread().name)
        words = self.reply.split(" ")
        yield from (w if i == len(words) - 1 else w + " " for i, w in enumerate(words))


class FailingStreamLLM(FakeLLM):
    def stream(self, system: str, user: str) -> Iterator[str]:
        yield "Use "
        raise OllamaUnavailableError("Cannot reach Ollama. Run: ollama pull qwen2.5-coder:7b")


class KeepOrderReranker:
    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls += 1
        return [-float(i) for i in range(len(texts))]


class DownReranker(KeepOrderReranker):
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        raise RerankerUnavailableError("Cannot load the reranker model fake: offline")


class Server:
    """Captures what `slurmsage serve` would hand to uvicorn."""

    def __init__(self) -> None:
        self.app: FastAPI | None = None
        self.host = ""
        self.port = 0

    def __call__(self, app: FastAPI, host: str, port: int) -> None:
        self.app, self.host, self.port = app, host, port


def _factory(
    tmp_path: Path,
    *,
    embedder: KeywordEmbedder | None = None,
    llm: LLM | None = None,
    reranker: Reranker | None = None,
):
    def factory(settings: Settings) -> Services:
        # The real store is thread-bound: building it here proves that the server
        # creates and uses the services on the same thread.
        return Services(
            fetch=PAGES.__getitem__,
            embedder=embedder or KeywordEmbedder(),
            store=SqliteVecStore(settings.data_dir / "index.sqlite3", embedding_model="fake"),
            llm=llm or FakeLLM(),
            reranker=reranker or KeepOrderReranker(),
        )

    return factory


def _serve(tmp_path: Path, *argv: str, ingest: bool = True, **fakes) -> tuple[TestClient, Server]:
    factory = _factory(tmp_path, **fakes)
    data = ["--data-dir", str(tmp_path)]
    if ingest:
        assert main([*data, "ingest"], services_factory=factory, sources=URLS) == 0
    server = Server()
    assert main([*data, "serve", *argv], services_factory=factory, run_server=server) == 0
    assert server.app is not None
    return TestClient(server.app), server


def test_serve_defaults_to_localhost_8000(tmp_path) -> None:
    _, server = _serve(tmp_path)

    assert (server.host, server.port) == ("127.0.0.1", 8000)


def test_serve_host_and_port_can_be_overridden(tmp_path) -> None:
    _, server = _serve(tmp_path, "--host", "0.0.0.0", "--port", "9000")

    assert (server.host, server.port) == ("0.0.0.0", 9000)


def test_health_reports_a_ready_index(tmp_path) -> None:
    client, _ = _serve(tmp_path)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"ready": True, "chunks": 2}


def test_health_reports_an_empty_index_as_unavailable(tmp_path) -> None:
    client, _ = _serve(tmp_path, ingest=False)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"ready": False, "chunks": 0}


def test_search_returns_ranked_chunks_with_citations(tmp_path) -> None:
    client, _ = _serve(tmp_path)

    response = client.get("/search", params={"q": "how to use job arrays", "k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid+rerank"
    [hit] = body["results"]
    assert hit["rank"] == 1
    assert hit["location"] == "Job Array Support > Overview"
    assert hit["url"] == "https://slurm.schedmd.com/job_array.html#overview"
    assert "Job arrays submit many similar jobs." in hit["text"]
    assert isinstance(hit["score"], float)


def test_search_mode_and_rerank_can_be_chosen(tmp_path) -> None:
    reranker = KeepOrderReranker()
    client, _ = _serve(tmp_path, reranker=reranker)

    response = client.get("/search", params={"q": "arrays", "mode": "keyword", "rerank": False})

    assert response.json()["mode"] == "keyword"
    assert reranker.calls == 0


def test_search_rejects_invalid_parameters(tmp_path) -> None:
    client, _ = _serve(tmp_path)

    assert client.get("/search").status_code == 422
    assert client.get("/search", params={"q": "x", "mode": "fuzzy"}).status_code == 422
    assert client.get("/search", params={"q": "x", "k": 0}).status_code == 422


def test_ask_returns_the_answer_and_only_the_cited_sources(tmp_path) -> None:
    client, _ = _serve(tmp_path)

    response = client.post("/ask", json={"question": "how do I submit many similar jobs?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Use job arrays [1]."
    assert body["found"] is True
    assert body["grounded"] is True
    assert body["invalid_citations"] == []
    assert body["mode"] == "hybrid+rerank"
    assert body["sources"] == [
        {
            "number": 1,
            "location": "Job Array Support > Overview",
            "url": "https://slurm.schedmd.com/job_array.html#overview",
        }
    ]


def test_ask_reports_ungrounded_and_invented_citations(tmp_path) -> None:
    client, _ = _serve(tmp_path, llm=FakeLLM("Use arrays [7]."))

    body = client.post("/ask", json={"question": "arrays?"}).json()

    assert body["found"] is True
    assert body["grounded"] is False
    assert body["sources"] == []
    assert body["invalid_citations"] == [7]


def test_ask_rejects_an_empty_question(tmp_path) -> None:
    client, _ = _serve(tmp_path)

    assert client.post("/ask", json={"question": ""}).status_code == 422


@pytest.mark.parametrize("path", ["/search?q=arrays", "/ask"])
def test_empty_index_tells_how_to_build_it(tmp_path, path) -> None:
    client, _ = _serve(tmp_path, ingest=False)

    response = client.request("POST" if path == "/ask" else "GET", path, json={"question": "x"})

    assert response.status_code == 503
    assert response.json() == {"detail": "the index is empty. Run first: slurmsage ingest"}


def test_ollama_down_is_a_clear_503(tmp_path) -> None:
    _serve(tmp_path)  # build the index with a working embedder
    down, _ = _serve(tmp_path, ingest=False, embedder=DownEmbedder())

    response = down.get("/search", params={"q": "arrays", "mode": "dense"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Cannot reach Ollama. Run: ollama pull nomic-embed-text"}


def test_reranker_that_cannot_load_is_a_clear_503(tmp_path) -> None:
    client, _ = _serve(tmp_path, reranker=DownReranker())

    response = client.post("/ask", json={"question": "arrays?"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Cannot load the reranker model fake: offline"}


def test_pipeline_runs_on_one_dedicated_thread(tmp_path) -> None:
    llm = FakeLLM()
    client, _ = _serve(tmp_path, llm=llm)

    for _ in range(3):
        assert client.post("/ask", json={"question": "arrays?"}).status_code == 200

    assert len(llm.threads) == 1
    assert llm.threads != {threading.main_thread().name}


def _events(body: str) -> list[tuple[str, dict]]:
    """Parse a Server-Sent Events body into (event, data) pairs."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_ask_stream_sends_tokens_then_the_full_answer(tmp_path) -> None:
    llm = FakeLLM()
    client, _ = _serve(tmp_path, llm=llm)

    response = client.post("/ask/stream", json={"question": "how do I submit many similar jobs?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *tokens, (kind, final) = _events(response.text)
    assert [k for k, _ in tokens] == ["token", "token", "token", "token"]
    assert "".join(d["text"] for _, d in tokens) == "Use job arrays [1]."
    assert kind == "answer"
    assert (
        final == client.post("/ask", json={"question": "how do I submit many similar jobs?"}).json()
    )
    assert len(llm.threads) == 1
    assert llm.threads != {threading.main_thread().name}


def test_ask_stream_on_empty_index_is_a_plain_503(tmp_path) -> None:
    client, _ = _serve(tmp_path, ingest=False)

    response = client.post("/ask/stream", json={"question": "x"})

    assert response.status_code == 503
    assert response.json() == {"detail": "the index is empty. Run first: slurmsage ingest"}


def test_ask_stream_retrieval_failure_is_a_plain_503(tmp_path) -> None:
    _serve(tmp_path)
    client, _ = _serve(tmp_path, ingest=False, embedder=DownEmbedder())

    response = client.post("/ask/stream", json={"question": "arrays?", "mode": "dense"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Cannot reach Ollama. Run: ollama pull nomic-embed-text"}


def test_ask_stream_failure_mid_answer_ends_with_an_error_event(tmp_path) -> None:
    client, _ = _serve(tmp_path, llm=FailingStreamLLM())

    response = client.post("/ask/stream", json={"question": "arrays?"})

    assert response.status_code == 200
    assert _events(response.text) == [
        ("token", {"text": "Use "}),
        ("error", {"detail": "Cannot reach Ollama. Run: ollama pull qwen2.5-coder:7b"}),
    ]


def test_root_serves_the_web_ui(tmp_path) -> None:
    client, _ = _serve(tmp_path)

    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>SlurmSage</title>" in response.text
    assert "/ask/stream" in response.text


def test_root_offers_a_mode_selector(tmp_path) -> None:  # S6
    client, _ = _serve(tmp_path)

    text = client.get("/").text

    # Two accessible mode buttons with an aria-pressed state.
    assert 'role="group"' in text
    assert "aria-pressed" in text
    assert ">Ask<" in text
    assert "Check my job or script" in text


def test_root_has_the_agent_form_that_posts_to_agent(tmp_path) -> None:  # S6, S2
    client, _ = _serve(tmp_path)

    text = client.get("/").text

    # A request input and a large textarea for the pasted output or job script.
    assert 'placeholder="Why is my job pending?"' in text
    assert "Pasted squeue/scontrol output or job script" in text
    # It calls POST /agent and renders the tool steps collapsibly.
    assert 'fetch("/agent"' in text
    assert "How it got there" in text
    # S2: a working indicator with elapsed time and a CPU note.
    assert "Working" in text
    assert "minute" in text


# --- agent ---


class ToolLLM(FakeLLM):
    """Calls explain_job on its first turn, then answers with its output."""

    def chat(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ChatReply:
        self.threads.add(threading.current_thread().name)
        if messages[-1].role != "tool":
            text = "JobId=9 JobState=PENDING Reason=Priority"
            return ChatReply("", tool_calls=(ToolCall("explain_job", {"text": text}),))
        return ChatReply(f"Answer based on: {messages[-1].content.splitlines()[0]}")


def test_agent_returns_the_answer_and_each_tool_step(tmp_path) -> None:
    llm = ToolLLM()
    client, _ = _serve(tmp_path, ingest=False, llm=llm)

    response = client.post("/agent", json={"request": "why is job 9 pending?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("Answer based on: Job 9: PENDING (PD)")
    assert "Reason Priority: One or more higher priority jobs exist" in body["answer"]
    assert body["steps"] == [
        {
            "tool": "explain_job",
            "arguments": {"text": "JobId=9 JobState=PENDING Reason=Priority"},
            "output": body["steps"][0]["output"],
        }
    ]
    assert body["steps"][0]["output"].startswith("Job 9: PENDING (PD)")
    assert body["sources"] == [
        "https://slurm.schedmd.com/squeue.html#SECTION_JOB-STATE-CODES",
        "https://slurm.schedmd.com/squeue.html#SECTION_JOB-REASON-CODES",
    ]
    assert len(llm.threads) == 1
    assert llm.threads != {threading.main_thread().name}


def test_agent_rejects_an_empty_request(tmp_path) -> None:
    client, _ = _serve(tmp_path, ingest=False)

    assert client.post("/agent", json={"request": ""}).status_code == 422


def test_agent_reports_ollama_down_as_503(tmp_path) -> None:
    class DownLLM(FakeLLM):
        def chat(self, messages, tools):
            raise OllamaUnavailableError("Cannot reach Ollama.")

    client, _ = _serve(tmp_path, ingest=False, llm=DownLLM())

    response = client.post("/agent", json={"request": "hi"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Cannot reach Ollama."}


def test_hidden_elements_stay_hidden_whatever_their_display(tmp_path) -> None:  # S6
    # `form { display: flex }` used to override [hidden], so the Ask form
    # stayed visible in agent mode. A global rule keeps `hidden` authoritative.
    client, _ = _serve(tmp_path)

    assert "[hidden] { display: none !important; }" in client.get("/").text


def test_agent_sources_span_the_whole_source_row(tmp_path) -> None:  # S6
    # Source rows are a grid with a narrow [n] column; agent sources have no
    # number, so their link must span both columns or it is squeezed to ~32px.
    client, _ = _serve(tmp_path)

    assert "#agent-sources a { grid-column: 1 / -1;" in client.get("/").text
