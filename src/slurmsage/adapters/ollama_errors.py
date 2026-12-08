"""Errors and connection settings shared by the Ollama adapters."""

import httpx

# A refused connection fails at once, but a firewalled or wrong OLLAMA_HOST
# (e.g. from a container) silently drops packets: without a short connect
# timeout the long read timeouts below would make the user wait minutes.
CONNECT_TIMEOUT_S = 5.0

# Both mean "Ollama is not there", reported the same way.
UNREACHABLE = (httpx.ConnectError, httpx.ConnectTimeout)


def timeouts(read_s: float) -> httpx.Timeout:
    """A long read timeout (CPU generation is slow) with a short connect one."""
    return httpx.Timeout(read_s, connect=CONNECT_TIMEOUT_S)


class OllamaUnavailableError(RuntimeError):
    """Ollama is not reachable."""

    @classmethod
    def for_model(cls, model: str) -> "OllamaUnavailableError":
        return cls(
            "Cannot reach Ollama. Install it (https://ollama.com), make sure the "
            f"service is running, and run: ollama pull {model}"
        )
