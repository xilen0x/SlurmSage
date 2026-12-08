"""Per-query traces: one JSON log line with stage latencies, tokens and outcome."""

import json
import logging
from collections.abc import Sequence

import httpx
import pytest

from slurmsage.adapters.ollama_llm import OllamaChat
from slurmsage.agent.loop import Tool, run_agent
from slurmsage.domain.models import ChatReply, Chunk, ScoredChunk, ToolCall, ToolSpec
from slurmsage.generation.answerer import NOT_FOUND, answer_question, stream_answer
from slurmsage.observability import TRACE_LOGGER, record_stage, traced
from slurmsage.retrieval.hybrid import Retriever

ARRAY = Chunk(
    "a", "https://slurm.schedmd.com/job_array.html#overview", "Job Array", "Overview",
    "Job arrays submit many similar jobs with --array.",
)


class FakeLLM:
    def __init__(self, reply: str = "Use --array [1] and [7].") -> None:
        self.reply = reply

    def complete(self, system: str, user: str) -> str:
        return self.reply

    def stream(self, system: str, user: str):
        yield from self.reply.split(" ")


class BrokenLLM:
    def complete(self, system: str, user: str) -> str:
        raise RuntimeError("model crashed")


def _retrieve(*chunks: Chunk):
    def retrieve(question: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(c, 0.7) for c in chunks][:k]

    return retrieve


def _traces(caplog: pytest.LogCaptureFixture) -> list[dict]:
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == TRACE_LOGGER]


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=TRACE_LOGGER)


def _assert_durations(stages: dict, names: set[str]) -> None:
    assert set(stages) == names
    assert all(isinstance(v, float) and v >= 0 for v in stages.values())


# --- ask ---


def test_answer_logs_one_trace_with_stages_and_outcome(caplog) -> None:
    answer_question("How do arrays work?", _retrieve(ARRAY), FakeLLM(), k=3)

    [trace] = _traces(caplog)
    assert trace["event"] == "query"
    assert trace["operation"] == "ask"
    assert trace["question"] == "How do arrays work?"
    assert trace["k"] == 3
    _assert_durations(trace["stages_ms"], {"retrieval", "generation"})
    assert trace["total_ms"] >= sum(trace["stages_ms"].values())
    assert trace["found"] is True
    assert trace["retrieved"] == 1
    assert trace["cited"] == 1
    assert trace["invalid_citations"] == 1
    assert trace["error"] is None


def test_answer_with_nothing_retrieved_traces_no_generation(caplog) -> None:
    answer = answer_question("Anything?", _retrieve(), FakeLLM(), k=5)

    assert answer.text == NOT_FOUND
    [trace] = _traces(caplog)
    _assert_durations(trace["stages_ms"], {"retrieval"})
    assert trace["found"] is False
    assert trace["retrieved"] == 0


def test_failed_answer_is_traced_with_its_error_and_still_raises(caplog) -> None:
    with pytest.raises(RuntimeError, match="model crashed"):
        answer_question("How?", _retrieve(ARRAY), BrokenLLM())

    [trace] = _traces(caplog)
    assert trace["error"] == "RuntimeError"
    assert trace["found"] is None
    assert set(trace["stages_ms"]) == {"retrieval", "generation"}


def test_stream_logs_its_trace_once_the_answer_is_complete(caplog) -> None:
    events = stream_answer("How do arrays work?", _retrieve(ARRAY), FakeLLM(), k=2)

    next(events)
    assert _traces(caplog) == []
    rest = list(events)

    assert rest[-1].found is True
    [trace] = _traces(caplog)
    assert trace["operation"] == "ask_stream"
    _assert_durations(trace["stages_ms"], {"retrieval", "generation"})
    assert trace["cited"] == 1


def test_stream_closed_after_its_answer_is_not_traced_as_cancelled(caplog) -> None:
    events = stream_answer("How do arrays work?", _retrieve(ARRAY), FakeLLM())

    # Like the HTTP server: stop pulling once the final Answer arrives.
    for event in events:
        if not isinstance(event, str):
            break
    events.close()

    [trace] = _traces(caplog)
    assert trace["error"] is None
    assert trace["found"] is True


def test_stream_closed_before_its_answer_is_traced_as_cancelled(caplog) -> None:
    events = stream_answer("How do arrays work?", _retrieve(ARRAY), FakeLLM())

    next(events)
    events.close()

    [trace] = _traces(caplog)
    assert trace["error"] == "cancelled"
    assert trace["found"] is None


def test_untraced_stages_are_ignored(caplog) -> None:
    with record_stage("retrieval"):
        pass

    assert _traces(caplog) == []


# --- retrieval ---


class FakeStore:
    def keyword_search(self, query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(ARRAY, 1.0)][:k]


class FakeReranker:
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [1.0 for _ in texts]


def test_retriever_times_first_stage_and_rerank_separately(caplog) -> None:
    retriever = Retriever(None, FakeStore(), mode="keyword", reranker=FakeReranker())

    with traced("ask", question="q", k=1):
        retriever.retrieve("q", 1)

    [trace] = _traces(caplog)
    _assert_durations(trace["stages_ms"], {"retrieval", "rerank"})


# --- agent ---


class ToolLLM:
    def __init__(self) -> None:
        self.turn = 0

    def chat(self, messages, tools) -> ChatReply:
        self.turn += 1
        if self.turn == 1:
            return ChatReply("", (ToolCall("echo", {"text": "hi"}),))
        return ChatReply("done")


def test_agent_logs_a_trace_with_its_steps(caplog) -> None:
    echo = Tool(ToolSpec("echo", "Echo text", {"type": "object"}), lambda args: args["text"])

    result = run_agent("Say hi", ToolLLM(), [echo])

    assert result.text == "done"
    [trace] = _traces(caplog)
    assert trace["operation"] == "agent"
    assert trace["question"] == "Say hi"
    assert trace["steps"] == ["echo"]
    _assert_durations(trace["stages_ms"], {"generation", "tools"})
    assert trace["error"] is None


# --- Ollama token counts ---

_STATS = {"prompt_eval_count": 120, "eval_count": 30}


def _chat(body: dict | bytes) -> OllamaChat:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, bytes):
            return httpx.Response(200, content=body)
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    return OllamaChat(client=client)


def test_complete_records_ollama_token_counts(caplog) -> None:
    llm = _chat({"message": {"role": "assistant", "content": "ok"}, **_STATS})

    with traced("ask", question="q"):
        assert llm.complete("s", "u") == "ok"

    [trace] = _traces(caplog)
    assert trace["prompt_tokens"] == 120
    assert trace["completion_tokens"] == 30


def test_stream_records_the_token_counts_of_its_final_line(caplog) -> None:
    lines = [
        {"message": {"role": "assistant", "content": "o"}, "done": False},
        {"message": {"role": "assistant", "content": "k"}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, **_STATS},
    ]
    llm = _chat(("\n".join(json.dumps(line) for line in lines) + "\n").encode())

    with traced("ask_stream", question="q"):
        assert "".join(llm.stream("s", "u")) == "ok"

    [trace] = _traces(caplog)
    assert (trace["prompt_tokens"], trace["completion_tokens"]) == (120, 30)


def test_chat_turns_add_up_their_token_counts(caplog) -> None:
    llm = _chat({"message": {"role": "assistant", "content": "ok"}, **_STATS})

    with traced("agent", question="q"):
        llm.chat([], [])
        llm.chat([], [])

    [trace] = _traces(caplog)
    assert (trace["prompt_tokens"], trace["completion_tokens"]) == (240, 60)


def test_missing_token_counts_stay_null(caplog) -> None:
    llm = _chat({"message": {"role": "assistant", "content": "ok"}})

    with traced("ask", question="q"):
        llm.complete("s", "u")

    [trace] = _traces(caplog)
    assert trace["prompt_tokens"] is None
    assert trace["completion_tokens"] is None
