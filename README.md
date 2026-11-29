# SlurmSage

RAG and agentic assistant for HPC users. SlurmSage answers questions about SLURM,
job submission, and cluster usage, grounded in public documentation and citing its sources.

> Status: early development.

## Architecture

Two independent flows:

- **Ingestion (offline):** load docs → clean → chunk → embed → store in a vector index.
- **Query (online):** question → retrieve chunks → build prompt → LLM → answer with citations.

```
src/slurmsage/
├── domain/       # Core entities (Document, Chunk, Answer); no external dependencies
├── ingestion/    # Loaders, chunking, indexing
├── retrieval/    # Search over the vector index
├── generation/   # Prompting and LLM calls
├── adapters/     # Swappable vector stores and LLM providers
└── api/          # CLI / HTTP entry points
evals/            # Reference questions to measure answer quality
```

## Usage

```bash
uv run slurmsage ingest                          # download, chunk and index the docs
uv run slurmsage search "how to use job arrays"  # inspect what retrieval returns
```

`ingest` is incremental: only new or changed chunks are embedded, so re-running it
is fast. The first run embeds ~950 chunks and takes several minutes on CPU.

## Development

Requires [uv](https://docs.astral.sh/uv/) and, to run ingestion and queries,
[Ollama](https://ollama.com) with the embedding model (~270 MB):

```bash
ollama pull nomic-embed-text
```

Tests do not need Ollama: they use in-memory fakes.

```bash
uv sync
cp .env.example .env
uv run pytest
uv run ruff check .
```

## Data sources

Raw documentation is not stored in this repository. The ingestion pipeline downloads it
from its original public sources; each source keeps its own license.

## License

[Apache-2.0](LICENSE)
