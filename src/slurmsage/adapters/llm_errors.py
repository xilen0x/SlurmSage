"""Errors and connection settings for the OpenAI-compatible chat adapter.

Mirrors `ollama_errors`: a short connect timeout so a wrong or firewalled
`OPENAI_BASE_URL` fails fast, and plain-message exceptions that the entry
points report through `SERVICE_ERRORS` without a traceback. None of these
messages ever carry the API key.
"""

import httpx

# A refused connection fails at once, but a wrong or firewalled base URL
# silently drops packets: without a short connect timeout the long read
# timeout below would make the user wait minutes.
CONNECT_TIMEOUT_S = 5.0

# Both mean "the server is not there", reported the same way.
UNREACHABLE = (httpx.ConnectError, httpx.ConnectTimeout)


def timeouts(read_s: float) -> httpx.Timeout:
    """A long read timeout (generation is slow) with a short connect one."""
    return httpx.Timeout(read_s, connect=CONNECT_TIMEOUT_S)


class MissingOpenAIKeyError(RuntimeError):
    """`--llm-provider openai` was selected but `OPENAI_API_KEY` is unset."""

    def __init__(self) -> None:
        super().__init__(
            "OPENAI_API_KEY is not set. Export it in your environment, e.g. "
            "export OPENAI_API_KEY=<your-key> (for OpenRouter, create one at "
            "https://openrouter.ai/keys)."
        )


class OpenAIUnavailableError(RuntimeError):
    """The OpenAI-compatible server could not be reached."""

    @classmethod
    def for_base_url(cls, base_url: str) -> "OpenAIUnavailableError":
        return cls(
            f"Cannot reach the OpenAI-compatible server at {base_url}. Check that "
            "OPENAI_BASE_URL is correct and the server is reachable."
        )


class OpenAIResponseError(RuntimeError):
    """The server answered with an HTTP error. The key is never echoed."""

    @classmethod
    def malformed(cls) -> "OpenAIResponseError":
        """A success status with a body that is not a chat completion (an HTML
        error page, `{"error": ...}`, a cut stream). The body is not echoed."""
        return cls(
            "The OpenAI-compatible server sent a malformed response (not a chat "
            "completion). It may be overloaded: try again, or try another model."
        )

    @classmethod
    def from_status(cls, status: int) -> "OpenAIResponseError":
        if status in (401, 403):
            return cls(
                f"Authentication failed (HTTP {status}). Check that OPENAI_API_KEY is "
                "valid for this server and model."
            )
        if status == 429:
            return cls(
                "Rate limited (HTTP 429) by the OpenAI-compatible server. Free models "
                "are rate limited; wait a moment and retry."
            )
        return cls(f"The OpenAI-compatible server returned HTTP {status}.")
