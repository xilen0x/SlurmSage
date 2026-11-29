"""Errors shared by the Ollama adapters."""


class OllamaUnavailableError(RuntimeError):
    """Ollama is not reachable."""

    @classmethod
    def for_model(cls, model: str) -> "OllamaUnavailableError":
        return cls(
            "Cannot reach Ollama. Install it (https://ollama.com), make sure the "
            f"service is running, and run: ollama pull {model}"
        )
