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
uv run slurmsage ask "How do I cancel a job?"    # answer with cited sources
uv run slurmsage search "how to use job arrays"  # inspect what retrieval returns
uv run slurmsage eval -k 5                       # measure retrieval quality
```

## Evaluation

`evals/retrieval.jsonl` holds reference questions, phrased the way users ask them,
with criteria describing which chunks are relevant. `slurmsage eval` reports:

- **hit@k**: share of questions with at least one relevant chunk in the top k.
- **MRR**: mean of 1/rank of the first relevant chunk (0 if missing).

Select the strategy with `--mode` on `search` and `eval`:

| `--mode` | Retrieval | hit@1 | hit@5 | MRR@5 |
|---|---|---|---|---|
| `dense` (default) | Embeddings (`nomic-embed-text`), cosine similarity | **0.53** | 0.67 | **0.58** |
| `keyword` | BM25 (SQLite FTS5, Porter stemming, query stopwords removed) | 0.27 | 0.40 | 0.31 |
| `hybrid` | Dense + BM25 fused with Reciprocal Rank Fusion (k=60) | 0.27 | **0.73** | 0.42 |

Findings so far (15 cases, so one case moves hit@k by ~7 points):

- **Hybrid did not beat dense.** It finds one more answer in the top 5 but ranks
  answers lower. Plain RRF weighs a weak BM25 ranking as much as the stronger dense
  one, so dense stays the default.
- **Conversational words mislead BM25.** In technical docs, words like "how", "I"
  and "my" are rare, so BM25 weighted them heavily and favoured FAQ entries phrased
  as questions. Removing query stopwords raised BM25 hit@5 from 0.33 to 0.40.
- **Next:** a larger eval set before tuning further (weighted fusion, reranking),
  to avoid fitting the noise of 15 cases.

`ingest` is incremental: only new or changed chunks are embedded, so re-running it
is fast. The first run embeds ~950 chunks and takes several minutes on CPU.

`ask` answers only from the retrieved documentation and cites it as `[1]`, `[2]`.
When the sources do not contain the answer it says so instead of guessing, and it
warns on stderr when an answer cites no sources (it may come from the model's own
memory) or cites sources that do not exist. On CPU an answer takes 30-100 s.

## Development

Requires [uv](https://docs.astral.sh/uv/) and, to run ingestion and queries,
[Ollama](https://ollama.com) with the embedding model (~270 MB) and the chat model
used by `ask` (~1.9 GB):

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:3b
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
