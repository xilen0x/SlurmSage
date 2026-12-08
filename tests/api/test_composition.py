from pathlib import Path

import httpx
import pytest

from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.api.composition import Settings, default_services, ollama_url


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, "http://localhost:11434"),
        ({"OLLAMA_HOST": ""}, "http://localhost:11434"),
        ({"OLLAMA_HOST": "host.docker.internal:11434"}, "http://host.docker.internal:11434"),
        ({"OLLAMA_HOST": "http://ollama:11434/"}, "http://ollama:11434"),
        ({"OLLAMA_HOST": "https://gpu.example.org"}, "https://gpu.example.org"),
    ],
)
def test_ollama_url_follows_the_ollama_host_convention(environ, expected) -> None:
    assert ollama_url(environ) == expected


def test_settings_default_to_the_local_ollama() -> None:
    assert Settings(data_dir=Path("data"), llm_model="m").ollama_url == "http://localhost:11434"


def test_services_talk_to_the_configured_ollama(tmp_path, monkeypatch) -> None:
    seen: list[str] = []

    def refuse(self, request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.url.scheme}://{request.url.host}:{request.url.port}")
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    services = default_services(
        Settings(data_dir=tmp_path, llm_model="m", ollama_url="http://ollama.test:1234")
    )

    with pytest.raises(OllamaUnavailableError):
        services.llm.complete("s", "u")
    with pytest.raises(OllamaUnavailableError):
        services.embedder.embed_query("q")

    assert seen == ["http://ollama.test:1234", "http://ollama.test:1234"]
