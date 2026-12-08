# SlurmSage: CLI, HTTP API and web UI. Ollama is NOT in this image: it runs on
# the host (models are large and use the host CPU/GPU) and is reached through
# OLLAMA_HOST. Plain Dockerfile syntax, so it also builds without BuildKit.

# --- build: resolve the locked dependencies into a virtualenv ---
FROM python:3.12-slim AS build

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app
# Dependencies first: this layer is reused while only the source changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# --- runtime: the virtualenv and the eval cases, no build tools ---
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 slurmsage
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY evals ./evals
# data/ holds the index, the downloaded docs and the reranker model cache.
RUN mkdir data && chown slurmsage:slurmsage data

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OLLAMA_HOST=host.docker.internal:11434

USER slurmsage
VOLUME ["/app/data"]
EXPOSE 8000

ENTRYPOINT ["slurmsage"]
CMD ["--trace", "serve", "--host", "0.0.0.0", "--port", "8000"]
