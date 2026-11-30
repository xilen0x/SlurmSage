"""`LLM` adapter backed by a local Ollama server (`POST /api/chat`)."""

import httpx

from slurmsage.adapters.ollama_embedder import DEFAULT_BASE_URL
from slurmsage.adapters.ollama_errors import OllamaUnavailableError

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
        self._client = client or httpx.Client(base_url=base_url, timeout=600.0)
        self._options = {"num_ctx": num_ctx, "temperature": temperature}

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": self._options,
        }
        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError.for_model(self._model) from exc
        response.raise_for_status()
        return response.json()["message"]["content"].strip()
