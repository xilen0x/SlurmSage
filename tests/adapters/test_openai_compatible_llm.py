import json

import httpx
import pytest

from slurmsage.adapters.llm_errors import OpenAIResponseError, OpenAIUnavailableError
from slurmsage.adapters.openai_compatible_llm import OpenAIChat
from slurmsage.domain.models import ChatMessage, ChatReply, ToolCall, ToolSpec
from slurmsage.domain.ports import LLM, StreamingLLM, ToolCallingLLM
from slurmsage.observability import traced

# A recognizable fake key: it must never show up in payloads it is not meant to,
# in exceptions, stderr, traces or repr.
FAKE_KEY = "sk-fake-DO-NOT-LOG-0123456789"

BASE_URL = "https://api.test/v1"


def _chat(handler, *, api_key: str = "sk-test", base_url: str = BASE_URL, **kwargs) -> OpenAIChat:
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url=base_url)
    return OpenAIChat(client=client, api_key=api_key, base_url=base_url, **kwargs)


def _reply(content: str, usage: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        body: dict = {"choices": [{"message": {"role": "assistant", "content": content}}]}
        if usage is not None:
            body["usage"] = usage
        return httpx.Response(200, json=body)

    return handler


# --- protocol conformance (S3) ---


def test_is_an_llm() -> None:
    assert isinstance(_chat(_reply("hi")), LLM)


def test_is_a_streaming_llm() -> None:
    assert isinstance(_chat(_reply("hi")), StreamingLLM)


def test_is_a_tool_calling_llm() -> None:
    assert isinstance(_chat(_reply("hi")), ToolCallingLLM)


# --- complete (S3) ---


def test_complete_posts_a_chat_completion_and_trims_the_reply() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        sent.append(json.loads(request.content))
        return _reply("\n  Use --mem [1].  \n")(request)

    text = _chat(handler, model="m").complete("sys", "usr")

    assert text == "Use --mem [1]."
    assert sent == [
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "usr"},
            ],
            "temperature": 0.1,
            "stream": False,
        }
    ]


# --- token usage (S4) ---


def test_complete_records_token_usage_in_the_active_trace() -> None:
    handler = _reply("hi", usage={"prompt_tokens": 5, "completion_tokens": 2})

    with traced("ask", question="q") as trace:
        _chat(handler).complete("s", "u")

    assert (trace.prompt_tokens, trace.completion_tokens) == (5, 2)


# --- stream (S3, S4) ---


def _sse(*pieces: str, usage: dict | None = None):
    events = [
        "data: " + json.dumps({"choices": [{"delta": {"content": p}}]}) for p in pieces
    ]
    if usage is not None:
        events.append("data: " + json.dumps({"choices": [], "usage": usage}))
    events.append("data: [DONE]")
    body = "\n\n".join(events) + "\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body.encode())

    return handler


def test_stream_yields_the_pieces_from_sse_delta_events() -> None:
    sent: list[dict] = []
    reply = _sse("Use ", "--mem ", "[1].")

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return reply(request)

    pieces = list(_chat(handler, model="m").stream("sys", "usr"))

    assert pieces == ["Use ", "--mem ", "[1]."]
    assert sent[0]["stream"] is True
    assert sent[0]["stream_options"] == {"include_usage": True}


def test_stream_records_usage_from_the_final_chunk() -> None:
    handler = _sse("Hi", " there", usage={"prompt_tokens": 11, "completion_tokens": 3})

    with traced("ask", question="q") as trace:
        pieces = list(_chat(handler).stream("s", "u"))

    assert pieces == ["Hi", " there"]
    assert (trace.prompt_tokens, trace.completion_tokens) == (11, 3)


def test_stream_reports_the_server_as_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OpenAIUnavailableError, match=BASE_URL):
        list(_chat(handler).stream("s", "u"))


# --- tool calling (S3) ---

CHECK = ToolSpec(
    name="check_job_script",
    description="Check an sbatch script.",
    parameters={"type": "object", "properties": {"script": {"type": "string"}}},
)


def test_chat_sends_tools_and_returns_tool_calls() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        call = {
            "id": "call_server",
            "type": "function",
            "function": {
                "name": "check_job_script",
                "arguments": '{"script": "#SBATCH -N 1"}',
            },
        }
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    reply = _chat(handler, model="m").chat([ChatMessage("user", "check this")], [CHECK])

    assert reply == ChatReply(
        content="", tool_calls=(ToolCall("check_job_script", {"script": "#SBATCH -N 1"}),)
    )
    body = sent[0]
    assert body["model"] == "m"
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "check_job_script",
                "description": "Check an sbatch script.",
                "parameters": CHECK.parameters,
            },
        }
    ]


def test_chat_round_trips_the_tool_call_id_between_assistant_and_tool_messages() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})

    history = [
        ChatMessage("system", "sys"),
        ChatMessage("user", "check this"),
        ChatMessage("assistant", "", tool_calls=(ToolCall("explain_job", {"text": "x"}),)),
        ChatMessage("tool", "No job found.", tool_name="explain_job"),
    ]
    _chat(handler, model="m").chat(history, [CHECK])

    messages = sent[0]["messages"]
    assistant = messages[2]
    tool_message = messages[3]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"][0]["function"]["name"] == "explain_job"
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"text": "x"}'
    assert tool_message["role"] == "tool"
    # The tool result points back at the assistant's tool call via the same id.
    assert tool_message["tool_call_id"] == assistant["tool_calls"][0]["id"]


def test_chat_omits_the_tools_key_when_none_are_offered() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "  Final.  "}}]})

    reply = _chat(handler).chat([ChatMessage("user", "hi")], [])

    assert reply == ChatReply(content="Final.", tool_calls=())
    assert "tools" not in sent[0]


def test_chat_turns_unparseable_arguments_into_no_arguments() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        call = {
            "id": "c1",
            "type": "function",
            "function": {"name": "explain_job", "arguments": '{"text": '},
        }
        message = {"content": "", "tool_calls": [call]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    reply = _chat(handler).chat([ChatMessage("user", "hi")], [CHECK])

    assert reply.tool_calls == (ToolCall("explain_job", {}),)


def test_chat_reports_the_server_as_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    with pytest.raises(OpenAIUnavailableError):
        _chat(handler).chat([ChatMessage("user", "hi")], [CHECK])


# --- security (S6) ---


def test_key_is_sent_only_as_a_bearer_header() -> None:
    seen: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return _reply("hi")(request)

    chat = _chat(handler, api_key=FAKE_KEY)
    chat.complete("s", "u")

    assert seen["auth"] == f"Bearer {FAKE_KEY}"


def test_key_never_appears_in_the_adapter_repr() -> None:
    chat = _chat(_reply("hi"), api_key=FAKE_KEY)

    assert FAKE_KEY not in repr(chat)


def test_auth_failure_does_not_echo_the_key(capsys) -> None:
    chat = _chat(lambda r: httpx.Response(401, json={"error": "invalid key"}), api_key=FAKE_KEY)

    with pytest.raises(OpenAIResponseError) as exc:
        chat.complete("s", "u")

    message = str(exc.value)
    assert FAKE_KEY not in message
    assert "401" in message


# --- error paths (S7) ---


def test_unreachable_server_mentions_the_base_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OpenAIUnavailableError, match=BASE_URL):
        _chat(handler).complete("s", "u")


@pytest.mark.parametrize("status", [401, 403])
def test_authentication_errors_name_the_status_and_the_key_variable(status) -> None:
    chat = _chat(lambda r: httpx.Response(status, json={"error": "nope"}), api_key=FAKE_KEY)

    with pytest.raises(OpenAIResponseError) as exc:
        chat.complete("s", "u")

    message = str(exc.value)
    assert str(status) in message
    assert "OPENAI_API_KEY" in message
    assert FAKE_KEY not in message


def test_rate_limit_is_reported_as_such() -> None:
    chat = _chat(lambda r: httpx.Response(429, json={"error": "slow down"}))

    with pytest.raises(OpenAIResponseError) as exc:
        chat.complete("s", "u")

    message = str(exc.value)
    assert "429" in message
    assert "rate" in message.lower()


def test_other_http_errors_include_the_status_code() -> None:
    chat = _chat(lambda r: httpx.Response(500, json={"error": "boom"}))

    with pytest.raises(OpenAIResponseError, match="500"):
        chat.complete("s", "u")


# --- malformed responses (S7): plain service errors, never tracebacks ---


@pytest.mark.parametrize(
    ("response", "call"),
    [
        (httpx.Response(200, text="<html>no json</html>"), lambda c: c.complete("s", "u")),
        (httpx.Response(200, json={"error": {"message": "x"}}), lambda c: c.complete("s", "u")),
        (httpx.Response(200, json={}), lambda c: c.chat([ChatMessage("user", "hi")], [])),
        (
            httpx.Response(200, content=b"data: not-json\n\ndata: [DONE]\n\n"),
            lambda c: list(c.stream("s", "u")),
        ),
    ],
    ids=["non-json-body", "missing-choices", "chat-missing-choices", "non-json-sse-line"],
)
def test_malformed_responses_are_reported_as_service_errors(response, call) -> None:
    from slurmsage.api.composition import SERVICE_ERRORS

    chat = _chat(lambda request: response)

    with pytest.raises(SERVICE_ERRORS, match="malformed response"):
        call(chat)


def test_odd_usage_fields_are_ignored_not_fatal() -> None:  # S4, S7
    body = {"choices": [{"message": {"content": "ok"}}], "usage": "n/a"}

    assert _chat(lambda request: httpx.Response(200, json=body)).complete("s", "u") == "ok"
