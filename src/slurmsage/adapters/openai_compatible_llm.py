"""Chat adapter for any OpenAI-compatible API (`POST {base_url}/chat/completions`).

One adapter serves OpenAI, OpenRouter, Groq, Together or Ollama's own `/v1`:
only the base URL and the model change. Embeddings stay on Ollama.

The API key is sent only as the `Authorization: Bearer` header and is never
stored on the adapter, so it cannot appear in `repr`, exceptions or traces.
"""

import json
from collections.abc import Iterator, Sequence

import httpx

from slurmsage.adapters.llm_errors import (
    UNREACHABLE,
    OpenAIResponseError,
    OpenAIUnavailableError,
    timeouts,
)
from slurmsage.domain.models import ChatMessage, ChatReply, ToolCall, ToolSpec
from slurmsage.observability import record_tokens

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_CHAT_MODEL = "gpt-4o-mini"


class OpenAIChat:
    """Single-turn completion, streaming and native tool calling over the OpenAI API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_CHAT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx.Client | None = None,
        temperature: float = 0.1,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._temperature = temperature
        # Hosted generation can still take a while; keep a short connect timeout.
        self._client = client or httpx.Client(base_url=base_url, timeout=timeouts(600.0))
        # The key lives only on the client's headers, never on this object.
        self._client.headers["Authorization"] = f"Bearer {api_key}"

    def complete(self, system: str, user: str) -> str:
        body = self._post(self._turn_payload(system, user, stream=False))
        _record_usage(body)
        return (_first_message(body).get("content") or "").strip()

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the reply from the SSE `data:` lines, ending at `data: [DONE]`.

        The final chunk (empty `choices`) carries the usage, requested through
        `stream_options.include_usage`.
        """
        payload = self._turn_payload(system, user, stream=True)
        try:
            with self._client.stream("POST", "/chat/completions", json=payload) as response:
                self._check_status(response)
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        raise OpenAIResponseError.malformed() from None
                    if not isinstance(chunk, dict):
                        raise OpenAIResponseError.malformed()
                    if chunk.get("usage"):
                        _record_usage(chunk)
                    for choice in chunk.get("choices") or ():
                        if piece := (choice.get("delta") or {}).get("content"):
                            yield piece
        except UNREACHABLE as exc:
            raise OpenAIUnavailableError.for_base_url(self._base_url) from exc

    def chat(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ChatReply:
        """One model turn with tools available (OpenAI native tool calling)."""
        payload: dict = {
            "model": self._model,
            "messages": _to_openai_messages(messages),
            "temperature": self._temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        body = self._post(payload)
        _record_usage(body)
        message = _first_message(body)
        return ChatReply(
            content=(message.get("content") or "").strip(),
            tool_calls=tuple(_from_openai(c) for c in message.get("tool_calls") or ()),
        )

    def _turn_payload(self, system: str, user: str, *, stream: bool) -> dict:
        payload: dict = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self._temperature,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _post(self, payload: dict) -> dict:
        try:
            response = self._client.post("/chat/completions", json=payload)
        except UNREACHABLE as exc:
            raise OpenAIUnavailableError.for_base_url(self._base_url) from exc
        self._check_status(response)
        try:
            body = response.json()
        except ValueError:
            raise OpenAIResponseError.malformed() from None
        if not isinstance(body, dict):
            raise OpenAIResponseError.malformed()
        return body

    def _check_status(self, response: httpx.Response) -> None:
        if not response.is_success:
            raise OpenAIResponseError.from_status(response.status_code)


def _to_openai_messages(messages: Sequence[ChatMessage]) -> list[dict]:
    """Translate the conversation, giving each tool call an id the tool result
    then points back at through `tool_call_id`.

    The domain model does not carry ids (Ollama does not need them), so they are
    synthesized here and matched to the following tool messages by name and order.
    """
    out: list[dict] = []
    pending: list[tuple[str, str]] = []  # (tool name, id) not yet answered
    counter = 0
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            calls = []
            pending = []
            for call in message.tool_calls:
                counter += 1
                call_id = f"call_{counter}"
                pending.append((call.name, call_id))
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        },
                    }
                )
            out.append(
                {"role": "assistant", "content": message.content or None, "tool_calls": calls}
            )
        elif message.role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": _take_call_id(pending, message.tool_name),
                    "content": message.content,
                }
            )
        else:
            out.append({"role": message.role, "content": message.content})
    return out


def _take_call_id(pending: list[tuple[str, str]], name: str | None) -> str:
    """Consume the id of the matching pending tool call (by name, else in order)."""
    for index, (call_name, call_id) in enumerate(pending):
        if call_name == name:
            pending.pop(index)
            return call_id
    if pending:
        return pending.pop(0)[1]
    return "call_unknown"


def _from_openai(call: dict) -> ToolCall:
    function = call["function"]
    arguments = function.get("arguments") or "{}"
    # OpenAI sends the arguments as a JSON string.
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    return ToolCall(name=function["name"], arguments=arguments or {})


def _record_usage(body: dict) -> None:
    """Report the server's token counts (`usage.prompt_tokens/completion_tokens`)."""
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return  # absent or not an object: token counts stay null in the trace
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    record_tokens(
        prompt if isinstance(prompt, int) else None,
        completion if isinstance(completion, int) else None,
    )


def _first_message(body: dict) -> dict:
    """The first choice's message, or a plain error when the body is not a
    chat completion (e.g. `{"error": ...}` sent with a success status)."""
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise OpenAIResponseError.malformed()
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise OpenAIResponseError.malformed()
    return message
