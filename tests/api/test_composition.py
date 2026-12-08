from pathlib import Path

import httpx
import pytest

from slurmsage.adapters.llm_errors import MissingOpenAIKeyError
from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.adapters.ollama_llm import OllamaChat
from slurmsage.adapters.openai_compatible_llm import OpenAIChat
from slurmsage.api.composition import (
    Settings,
    default_services,
    ollama_url,
    openai_config,
)

FAKE_KEY = "sk-fake-DO-NOT-LOG-0123456789"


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


# --- swappable chat provider (S5, S6) ---


def test_settings_default_to_the_ollama_provider() -> None:
    settings = Settings(data_dir=Path("data"), llm_model="m")

    assert settings.llm_provider == "ollama"
    assert settings.openai_base_url == "https://api.openai.com/v1"
    assert settings.openai_api_key is None


def test_default_services_uses_ollama_without_the_option(tmp_path) -> None:
    services = default_services(Settings(data_dir=tmp_path, llm_model="m"))

    assert isinstance(services.llm, OllamaChat)


def test_openai_provider_builds_an_openai_chat(tmp_path) -> None:
    services = default_services(
        Settings(
            data_dir=tmp_path,
            llm_model="gpt-4o-mini",
            llm_provider="openai",
            openai_base_url="https://openrouter.ai/api/v1",
            openai_api_key=FAKE_KEY,
        )
    )

    assert isinstance(services.llm, OpenAIChat)


def test_openai_provider_without_a_key_is_rejected(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="m", llm_provider="openai")

    with pytest.raises(MissingOpenAIKeyError, match="OPENAI_API_KEY is not set"):
        default_services(settings)


def test_settings_repr_hides_the_api_key() -> None:
    settings = Settings(
        data_dir=Path("data"), llm_model="m", llm_provider="openai", openai_api_key=FAKE_KEY
    )

    assert FAKE_KEY not in repr(settings)


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, ("https://api.openai.com/v1", None)),
        ({"OPENAI_API_KEY": "sk-x"}, ("https://api.openai.com/v1", "sk-x")),
        (
            {"OPENAI_BASE_URL": "https://openrouter.ai/api/v1/", "OPENAI_API_KEY": "sk-x"},
            ("https://openrouter.ai/api/v1", "sk-x"),
        ),
        ({"OPENAI_API_KEY": ""}, ("https://api.openai.com/v1", None)),
    ],
)
def test_openai_config_reads_base_url_and_key_from_the_environment(environ, expected) -> None:
    assert openai_config(environ) == expected
