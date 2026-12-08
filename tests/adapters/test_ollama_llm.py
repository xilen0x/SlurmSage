import json

import httpx
import pytest

from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.adapters.ollama_llm import OllamaChat
from slurmsage.domain.models import ChatMessage, ChatReply, ToolCall, ToolSpec
from slurmsage.domain.ports import LLM, StreamingLLM, ToolCallingLLM


def _chat(handler, **kwargs) -> OllamaChat:
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    return OllamaChat(client=client, **kwargs)


def _reply(content: str):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    return handler


def test_is_an_llm() -> None:
    assert isinstance(_chat(_reply("hi")), LLM)


def test_posts_a_non_streaming_chat_with_explicit_context_size() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        sent.append(json.loads(request.content))
        return _reply("Use --mem [1].")(request)

    text = _chat(handler, model="m", num_ctx=8192, temperature=0.1).complete("sys", "usr")

    assert text == "Use --mem [1]."
    assert sent == [
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "usr"},
            ],
            "stream": False,
            "options": {"num_ctx": 8192, "temperature": 0.1},
        }
    ]


def test_reply_whitespace_is_trimmed() -> None:
    assert _chat(_reply("\n  answer [1]  \n")).complete("s", "u") == "answer [1]"


def test_server_error_propagates() -> None:
    chat = _chat(lambda r: httpx.Response(404, json={"error": "model not found"}))

    with pytest.raises(httpx.HTTPStatusError):
        chat.complete("s", "u")


def test_unreachable_server_explains_how_to_fix_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailableError, match="ollama pull qwen2.5-coder:7b"):
        _chat(handler).complete("s", "u")


def _ndjson(*pieces: str):
    lines = [{"message": {"role": "assistant", "content": p}, "done": False} for p in pieces]
    lines.append({"message": {"role": "assistant", "content": ""}, "done": True})
    body = "\n".join(json.dumps(line) for line in lines) + "\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body.encode())

    return handler


def test_is_a_streaming_llm() -> None:
    assert isinstance(_chat(_reply("hi")), StreamingLLM)


def test_stream_yields_the_pieces_as_the_model_writes_them() -> None:
    sent: list[dict] = []
    reply = _ndjson("Use ", "--mem ", "[1].")

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return reply(request)

    pieces = list(_chat(handler, model="m", num_ctx=8192).stream("sys", "usr"))

    assert pieces == ["Use ", "--mem ", "[1]."]
    assert sent[0]["stream"] is True
    assert sent[0]["options"]["num_ctx"] == 8192


def test_stream_reports_ollama_down_clearly() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailableError):
        list(_chat(handler, model="m").stream("sys", "usr"))


# --- tool calling ---

CHECK = ToolSpec(
    name="check_job_script",
    description="Check an sbatch script.",
    parameters={"type": "object", "properties": {"script": {"type": "string"}}},
)


def test_is_a_tool_calling_llm() -> None:
    assert isinstance(_chat(_reply("hi")), ToolCallingLLM)


def test_chat_sends_history_and_tools_and_returns_tool_calls() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        call = {"function": {"name": "check_job_script", "arguments": {"script": "#SBATCH -N 1"}}}
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "", "tool_calls": [call]}}
        )

    history = [
        ChatMessage("system", "sys"),
        ChatMessage("user", "check this"),
        ChatMessage("assistant", "", tool_calls=(ToolCall("explain_job", {"text": "x"}),)),
        ChatMessage("tool", "No job found.", tool_name="explain_job"),
    ]
    reply = _chat(handler, model="m", num_ctx=4096, temperature=0.0).chat(history, [CHECK])

    assert reply == ChatReply(
        content="", tool_calls=(ToolCall("check_job_script", {"script": "#SBATCH -N 1"}),)
    )
    assert sent == [
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "check this"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "explain_job", "arguments": {"text": "x"}}}
                    ],
                },
                {"role": "tool", "content": "No job found.", "tool_name": "explain_job"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "check_job_script",
                        "description": "Check an sbatch script.",
                        "parameters": CHECK.parameters,
                    },
                }
            ],
            "stream": False,
            "options": {"num_ctx": 4096, "temperature": 0.0},
        }
    ]


def test_chat_returns_plain_content_when_no_tool_is_called() -> None:
    reply = _chat(_reply("  Final answer.  ")).chat([ChatMessage("user", "hi")], [CHECK])

    assert reply == ChatReply(content="Final answer.", tool_calls=())


def test_chat_accepts_arguments_encoded_as_a_json_string() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        call = {"function": {"name": "explain_job", "arguments": '{"text": "JobId=1"}'}}
        return httpx.Response(200, json={"message": {"content": "", "tool_calls": [call]}})

    reply = _chat(handler).chat([ChatMessage("user", "hi")], [CHECK])

    assert reply.tool_calls == (ToolCall("explain_job", {"text": "JobId=1"}),)


def test_chat_reports_ollama_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailableError):
        _chat(handler).chat([ChatMessage("user", "hi")], [CHECK])


def test_chat_turns_unparseable_arguments_into_no_arguments() -> None:
    # The agent then reports the missing argument instead of crashing.
    def handler(request: httpx.Request) -> httpx.Response:
        call = {"function": {"name": "explain_job", "arguments": '{"text": '}}
        return httpx.Response(200, json={"message": {"content": "", "tool_calls": [call]}})

    reply = _chat(handler).chat([ChatMessage("user", "hi")], [CHECK])

    assert reply.tool_calls == (ToolCall("explain_job", {}),)


@pytest.mark.parametrize(
    "call",
    [
        lambda llm: llm.complete("s", "u"),
        lambda llm: list(llm.stream("s", "u")),
        lambda llm: llm.chat([ChatMessage("user", "hi")], []),
    ],
    ids=["complete", "stream", "chat"],
)
def test_unreachable_ollama_that_drops_packets_is_reported_as_unavailable(call) -> None:
    # A firewalled or wrong OLLAMA_HOST times out instead of refusing.
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    with pytest.raises(OllamaUnavailableError, match="ollama pull qwen2.5-coder:7b"):
        call(_chat(handler))
