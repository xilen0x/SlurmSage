import json

import httpx
import pytest

from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.adapters.ollama_llm import OllamaChat
from slurmsage.domain.ports import LLM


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
