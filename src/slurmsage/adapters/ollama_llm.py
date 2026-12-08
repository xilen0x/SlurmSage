"""`StreamingLLM` adapter backed by a local Ollama server (`POST /api/chat`)."""

import json
from collections.abc import Iterator, Sequence

import httpx

from slurmsage.adapters.ollama_embedder import DEFAULT_BASE_URL
from slurmsage.adapters.ollama_errors import UNREACHABLE, OllamaUnavailableError, timeouts
from slurmsage.domain.models import ChatMessage, ChatReply, ToolCall, ToolSpec
from slurmsage.observability import record_tokens

# 7B over 3B: on evals/answers.jsonl it cites sources in 50% of answers vs 14%
# (see README). The 3B model often answers from memory, uncited.
DEFAULT_CHAT_MODEL = "qwen2.5-coder:7b"
DEFAULT_NUM_CTX = 8192


class OllamaChat:
    """Single-turn chat completion with an Ollama model.

    `num_ctx` is always sent explicitly: when a prompt exceeds the model's
    context, Ollama silently discards tokens from the middle of it, which would
    drop retrieved sources without any error.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_CHAT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx.Client | None = None,
        num_ctx: int = DEFAULT_NUM_CTX,
        temperature: float = 0.1,
    ) -> None:
        self._model = model
        # Generation on CPU can take minutes for long answers.
        self._client = client or httpx.Client(base_url=base_url, timeout=timeouts(600.0))
        self._options = {"num_ctx": num_ctx, "temperature": temperature}

    def complete(self, system: str, user: str) -> str:
        try:
            response = self._client.post("/api/chat", json=self._payload(system, user, False))
        except UNREACHABLE as exc:
            raise OllamaUnavailableError.for_model(self._model) from exc
        response.raise_for_status()
        body = response.json()
        _record_usage(body)
        return body["message"]["content"].strip()

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the reply as Ollama writes it (one JSON object per line).

        Closing the iterator early closes the HTTP response, which makes Ollama
        stop generating.
        """
        payload = self._payload(system, user, True)
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    message = json.loads(line)
                    if piece := message.get("message", {}).get("content"):
                        yield piece
                    if message.get("done"):
                        _record_usage(message)
                        return
        except UNREACHABLE as exc:
            raise OllamaUnavailableError.for_model(self._model) from exc

    def chat(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ChatReply:
        """One model turn with tools available (Ollama native tool calling)."""
        payload = {
            "model": self._model,
            "messages": [_to_ollama(m) for m in messages],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ],
            "stream": False,
            "options": self._options,
        }
        try:
            response = self._client.post("/api/chat", json=payload)
        except UNREACHABLE as exc:
            raise OllamaUnavailableError.for_model(self._model) from exc
        response.raise_for_status()
        body = response.json()
        _record_usage(body)
        message = body["message"]
        return ChatReply(
            content=(message.get("content") or "").strip(),
            tool_calls=tuple(_from_ollama(c) for c in message.get("tool_calls") or ()),
        )

    def _payload(self, system: str, user: str, stream: bool) -> dict:
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": stream,
            "options": self._options,
        }


def _to_ollama(message: ChatMessage) -> dict:
    out: dict = {"role": message.role, "content": message.content}
    if message.tool_calls:
        out["tool_calls"] = [
            {"function": {"name": c.name, "arguments": c.arguments}} for c in message.tool_calls
        ]
    if message.tool_name:
        out["tool_name"] = message.tool_name
    return out


def _from_ollama(call: dict) -> ToolCall:
    function = call["function"]
    arguments = function.get("arguments") or {}
    # Ollama sends an object; some models put a JSON string there instead.
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    return ToolCall(name=function["name"], arguments=arguments)


def _record_usage(body: dict) -> None:
    """Report Ollama's token counts (on the reply, or the final streamed line)."""
    record_tokens(body.get("prompt_eval_count"), body.get("eval_count"))
