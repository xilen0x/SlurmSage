# SlurmSage

[![CI](https://github.com/xilen0x/SlurmSage/actions/workflows/ci.yml/badge.svg)](https://github.com/xilen0x/SlurmSage/actions/workflows/ci.yml)

RAG and agentic assistant for HPC users. SlurmSage answers questions about SLURM,
job submission, and cluster usage, grounded in public documentation and citing its sources.

New to HPC or SLURM? Start with the [SLURM primer](docs/slurm-primer.md).
New to SlurmSage? Follow the [step-by-step tutorial (PDF)](docs/tutorial.pdf), with screenshots,
for setting it up (with or without Docker) and using the web page and the terminal.

> Status: the RAG assistant works end to end (CLI, HTTP API and web UI). An offline agent explains pasted job output and checks job scripts from the CLI and the API; see [Agent](#agent).

### Results at a glance

Measured with the default setup (hybrid retrieval + cross-encoder reranking,
`qwen2.5-coder:7b`, 4-core CPU, no GPU); details in [Evaluation](#evaluation).

| Metric | Value |
|---|---|
| Retrieval hit@5 (40 reference questions) | **0.75** (dense baseline: 0.68) |
| Retrieval MRR@5 | **0.60** (dense baseline: 0.54) |
| Answers that pass every check (19 cases) | **0.74** |
| Answerable questions answered with a real citation | **0.86** |
| Out-of-scope questions correctly refused | **1.00** |
| Agent: expected tool called (12 cases, 2 runs) | **0.83** (pass: 0.67) |
| Average time per answer on CPU | ~2 min (most of it is generation, see [Demo](#demo)) |

## Architecture

Two independent flows:

- **Ingestion (offline):** load docs → clean → chunk → embed → store in a vector index.
- **Query (online):** question → retrieve chunks → build prompt → LLM → answer with citations.

The agent reuses the query flow as one of its tools (see [Agent](#agent)).

```mermaid
flowchart LR
    subgraph ingestion["Ingestion (offline)"]
        docs["SLURM docs<br/>(public HTML)"] --> chunk["Clean and chunk<br/>one chunk per man-page entry"]
        chunk --> embed["Embed<br/>nomic-embed-text"]
    end
    embed --> index[("SQLite index<br/>sqlite-vec + FTS5")]

    subgraph query["Query (online)"]
        user(["CLI / web UI / HTTP API"]) --> retrieve["Hybrid retrieval<br/>dense + BM25, RRF"]
        retrieve --> rerank["Rerank top 20<br/>cross-encoder"]
        rerank --> prompt["Grounded prompt<br/>numbered sources"]
        prompt --> llm["LLM<br/>qwen2.5-coder:7b"]
        llm --> check["Check citations"]
        check --> user
        agent["Offline agent<br/>explain_job, check_job_script"] -- search_docs --> retrieve
        user --> agent
    end
    index --> retrieve
    ollama{{"Ollama (local)"}} -.- embed
    ollama -.- llm
    ollama -.- agent
```

```
src/slurmsage/
├── domain/       # Core entities (Document, Chunk, Answer); no external dependencies
├── ingestion/    # Loaders, chunking, indexing
├── retrieval/    # Search over the vector index
├── generation/   # Prompting and LLM calls
├── agent/        # Agent loop and its text-only tools (job states, script checks)
├── adapters/     # Swappable vector stores and LLM providers
└── api/          # CLI, HTTP API (FastAPI) and the static web UI
evals/            # Reference questions to measure answer quality
```

## Usage

```bash
uv run slurmsage ingest                          # download, chunk and index the docs
uv run slurmsage ask "How do I cancel a job?"    # answer with cited sources
uv run slurmsage search "how to use job arrays"  # inspect what retrieval returns
uv run slurmsage eval -k 5                       # measure retrieval quality
uv run slurmsage eval-answers                    # measure answer quality (slow)
uv run slurmsage eval-agent                      # measure the agent's tool choice and answers (slow)
uv run slurmsage ask "..." --mode dense --no-rerank  # faster, less accurate retrieval
uv run slurmsage serve                           # web UI and HTTP API on http://127.0.0.1:8000
squeue -u $USER > jobs.txt && uv run slurmsage agent "Why is my job pending?" --input jobs.txt
uv run slurmsage agent "Is this script correct?" --input job.sh   # check a job script
```

### Chat model: local Ollama or a hosted API

By default the chat model runs locally on Ollama. To use a hosted,
OpenAI-compatible API instead (OpenAI, OpenRouter, Groq, Together, or Ollama's
own `/v1`), add the global option `--llm-provider openai` (before the command)
and set two environment variables:

```bash
export OPENAI_BASE_URL=https://openrouter.ai/api/v1      # OpenRouter; omit for OpenAI
export OPENAI_API_KEY=<your-key>                         # https://openrouter.ai/keys
uv run slurmsage --llm-provider openai --llm-model "nvidia/nemotron-3.5-lightning:free" \
  ask "How do I cancel a job?"
```

- `OPENAI_BASE_URL` defaults to `https://api.openai.com/v1`; point it at any
  compatible server. The key is sent only as a bearer token and never printed.
- `--llm-model` selects the hosted model (e.g. a `:free` OpenRouter model, or
  OpenAI's `gpt-4o-mini`).
- Cost: OpenRouter's `:free` models cost nothing (but are rate limited);
  OpenAI's `gpt-4o-mini` costs a few cents per run.
- Only the chat model becomes swappable. **Embeddings still run on Ollama**
  (`nomic-embed-text`), so `slurmsage ingest` and retrieval always need a local
  Ollama. Without `--llm-provider openai` the behaviour is exactly as before.

### Demo

A real run on a 4-core CPU with the default settings:

```console
$ uv run slurmsage --trace ask "How do I cancel a job?"
To cancel a job, invoke `scancel` without the `--signal` option. This will send a SIGCONT to all steps to eventually wake them up, followed by a SIGTERM, wait for the KillWait duration defined in the `slurm.conf` file, and finally send a SIGKILL if they have not terminated. This gives time for the running job/step(s) to clean up. [1]

Sources:
[1] scancel > NOTES
    https://slurm.schedmd.com/scancel.html#SECTION_NOTES
{"event": "query", "operation": "ask", "question": "How do I cancel a job?", "found": true, "retrieved": 5, "cited": 1, "invalid_citations": 0, "k": 5, "total_ms": 108001.8, "stages_ms": {"retrieval": 1080.5, "rerank": 3761.9, "generation": 103159.2}, "prompt_tokens": 928, "completion_tokens": 87, "error": null}
```

The last line is the [trace](#observability) on stderr: generation took 103 of
the 108 seconds.

### Web UI and HTTP API

`slurmsage serve [--host HOST] [--port PORT]` starts a local server. Open
<http://127.0.0.1:8000> to ask questions in the browser: the answer streams in as
the model writes it, each `[n]` links to its source, and a warning appears when an
answer cites no sources or cites ones that do not exist.

**Check my job or script** switches the page to the [agent](#agent): paste
`squeue` / `scontrol show job` output or a job script, ask what is wrong, and
the answer comes with its sources and a collapsible *How it got there* list of
the tool calls (tool, arguments, output). The agent does not stream, so a
*Working…* line counts the seconds meanwhile (1–2 minutes on a CPU).

![SlurmSage web UI answering "How can I submit many similar jobs at once?" with a cited source](docs/images/web-ui.png)

*A real answer from `qwen2.5-coder:7b` with hybrid retrieval and reranking; each `[n]` links to the cited section of the SLURM documentation.*

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{"ready": true, "chunks": N}`; 503 while the index is empty |
| `GET /search?q=...&k=5&mode=hybrid&rerank=true` | ranked chunks with location and URL |
| `POST /ask` | `{"question": "...", "k": 5, "mode": "hybrid", "rerank": true}` → answer, `found`, `grounded`, cited `sources`, `invalid_citations` |
| `POST /ask/stream` | same request; Server-Sent Events: `token` events, then one `answer` event with the `/ask` body (or an `error` event) |
| `POST /agent` | `{"request": "..."}` with any pasted output or script inside → `answer`, the `sources` the tools cited, and the tool `steps` (`tool`, `arguments`, `output`); not streamed |

Interactive docs are at `/docs`. Defaults match the CLI (hybrid retrieval with
reranking, k=5). When Ollama is down, the index is empty or the reranker cannot
load, endpoints answer 503 with the same message the CLI prints.

All retrieval and generation runs on a single worker thread: the SQLite index
connection is bound to the thread that opened it, and a CPU cannot usefully run
two 7B generations at once, so requests are answered one at a time.

On a CPU, expect the first word after about 2–3 minutes: the model must read
the ~16k characters of retrieved context first (prefill), and streaming only
hides the time spent writing.

### Agent

`slurmsage agent` is an *offline* agent: it never connects to a cluster or runs
SLURM commands. You paste what you see (`squeue` or `scontrol show job` output, or
a job script), either in the request or with `--input FILE` (`-` reads standard
input), and the model chooses among three tools through Ollama's native tool calling:

| Tool | What it does |
|---|---|
| `explain_job` | Reads `squeue` / `scontrol show job` output and explains each job's state and, when pending, its reason (e.g. `Priority`, `Resources`, `QOSMaxJobsPerUserLimit`), in SLURM's own words from the [squeue reason codes](https://slurm.schedmd.com/squeue.html#SECTION_JOB-REASON-CODES), with the source URL |
| `check_job_script` | Checks `#SBATCH` lines against the [sbatch man page](https://slurm.schedmd.com/sbatch.html): unknown options (with a suggestion), `--time`, `--mem` and `--gres` values in an undocumented format, and directives after the first command, which sbatch ignores (it then also returns the script with those lines moved up, the rest unchanged) |
| `search_docs` | The RAG retrieval above, returning three short excerpts with URLs |

The tools are plain Python, with no model inside: they give the same output for the
same text and are unit-tested. The model only decides which tool to call and writes the
answer from its output. To draft a script, the model writes it and then checks it
with `check_job_script`.

The loop allows at most three model turns; the last one offers no tools, so the
model has to answer. Tool outputs are kept short because, on a CPU, every
character fed back to the model costs reading time. `qwen2.5-coder:7b`
sometimes writes a tool call as JSON text instead of a real call; the loop
recognizes that and runs the tool anyway.

The source URLs are collected from the tool outputs, not from the model's
answer, so they are always shown (`Sources:` in the CLI, `sources` in the API)
even when the model leaves them out of its text.

Measured on a CPU with `qwen2.5-coder:7b`: explaining a pending job
(`QOSMaxJobsPerUserLimit`) and checking a script with four planted mistakes
(`--time=2h`, `--memory`, `--gres=gpu=2`, a directive after `module load`) each
took 1 to 2.5 minutes over two runs. The tool found all four mistakes every time. Agent prompts are much shorter than `ask` prompts, so they are faster.

## Observability

`--trace` (a global option, before the command) writes one JSON line per query
to stderr, for `ask`, `agent` and the server's `/ask`, `/ask/stream` and
`/agent`. Without it nothing extra is printed.

```bash
uv run slurmsage --trace ask "How do I cancel a job?" 2>>traces.jsonl
uv run slurmsage --trace serve 2>>traces.jsonl
```

| Field | Meaning |
|---|---|
| `operation` | `ask`, `ask_stream` or `agent` |
| `question`, `k` | the request |
| `total_ms` | wall time of the whole query |
| `stages_ms` | time per stage: `retrieval` (embedding + search), `rerank`, `generation` (model time), `tools` (agent) |
| `prompt_tokens`, `completion_tokens` | as reported by Ollama; summed over agent turns; `null` if not reported |
| `found`, `retrieved`, `cited`, `invalid_citations` | answer outcome (`ask`) |
| `steps` | tools the agent called, in order |
| `error` | `null`, the exception type, or `cancelled` when a stream is closed before its answer |

Stages never overlap: time spent reranking is not counted again under
retrieval, so the stages add up to at most `total_ms`. "Cost" here is latency and
tokens: the models run locally, so there is no per-call price. Lines are plain
JSON, so `jq` is enough to summarise them:

```bash
jq -s 'map(.stages_ms.generation // 0) | add / length' traces.jsonl   # mean generation ms
```

## Evaluation

### Retrieval

`evals/retrieval.jsonl` holds reference questions, phrased the way users ask them,
with criteria describing which chunks are relevant. `slurmsage eval` reports:

- **hit@k**: share of questions with at least one relevant chunk in the top k.
- **MRR**: mean of 1/rank of the first relevant chunk (0 if missing).

Select the strategy with `--mode` on `search`, `ask`, `eval` and `eval-answers`.
`--rerank` (on by default; `--no-rerank` turns it off) reorders the top 20
candidates of any mode with a local cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`
via fastembed, ONNX on CPU, ~80 MB downloaded to `data/models` on first use). Rows
without `--rerank` below were measured with `--no-rerank`:

| `--mode` | Retrieval | hit@1 | hit@5 | MRR@5 |
|---|---|---|---|---|
| `dense` | Embeddings (`nomic-embed-text`), cosine similarity | 0.42 | 0.68 | 0.54 |
| `keyword` | BM25 (SQLite FTS5, Porter stemming, query stopwords removed) | 0.28 | 0.45 | 0.35 |
| `hybrid` | Dense + BM25 fused with Reciprocal Rank Fusion (k=60) | 0.25 | 0.70 | 0.40 |
| `dense --rerank` | Dense top 20, reordered by the cross-encoder | 0.47 | **0.75** | 0.57 |
| `hybrid --rerank` (default) | Hybrid top 20, reordered by the cross-encoder | **0.50** | **0.75** | **0.60** |

A text criterion matches a chunk's section label as well as its text, since the
label is part of what is embedded, indexed and shown to the model.

Findings so far (40 cases, so one case moves hit@k by ~2.5 points):

- **The first 15 cases were optimistic.** Growing the set to 40 cases, which now
  cover every ingested page, dropped dense hit@5 from 0.67 to 0.53. The ranking of
  the three modes did not change.
- **One chunk per man-page entry was the biggest win so far.** Man pages put every
  option in one OPTIONS section. Split by size, a chunk started mid-option, mixed
  several options, and often held the wanted one near its end, which diluted its
  embedding. Each entry with its own anchor (`-n, --ntasks=<number>`, an
  environment variable, an example) is now its own chunk, labelled and cited by
  that anchor. Dense hit@5 rose from 0.53 to 0.68 and MRR from 0.43 to 0.54;
  BM25 hit@5 rose from 0.33 to 0.45. The old index scored the same under the new
  label-aware criteria, so the gain comes from the chunking alone.
- **Hybrid did not beat dense.** It finds one more answer in the top 5 but ranks
  answers lower. Plain RRF weighs a weak BM25 ranking as much as the stronger dense
  one. Followed by a reranker, hybrid wins instead (see below).
- **A cross-encoder reranker fixes near misses.** Embeddings compare a query and
  a chunk encoded separately, so a related chunk (the `SLURM_NPROCS` variable)
  can outrank the answer (`--ntasks`). A cross-encoder reads both together.
  Reordering the hybrid top 20 raised hit@1 from 0.42 (dense) to 0.50 and MRR
  from 0.54 to 0.60, for ~1.4 s per query on CPU. Hybrid gains most because the
  reranker no longer trusts RRF's order, only its wider candidate list. Of the
  rerankers fastembed ships, MiniLM-L-12 and `bge-reranker-base` scored within
  1-2 cases of MiniLM-L-6 at 2-6x the cost, and `jina-reranker-v1-tiny` made
  results worse. Candidates beyond 20 did not help.
- **Conversational words mislead BM25.** In technical docs, words like "how", "I"
  and "my" are rare, so BM25 weighted them heavily and favoured FAQ entries phrased
  as questions. Removing query stopwords raised BM25 hit@5 from 0.33 to 0.40.
- **Hybrid + rerank is the default.** It scores best on both evals. Use
  `--mode dense --no-rerank` to skip the reranker download and its ~1.4 s per
  query.

### Answers

`evals/answers.jsonl` holds 14 questions the docs answer, each with the key facts a
correct answer must mention (e.g. `--mem`, `scancel`), and 5 plausible questions the
docs do *not* answer (e.g. the name of a MareNostrum 5 partition), which the model
must refuse. Checks are deterministic, not LLM-as-judge. `slurmsage eval-answers`
reports:

- **grounded**: answerable questions whose answer cites a real source.
- **correct**: answerable questions whose answer mentions every key fact.
- **over-refusal**: answerable questions the model refused.
- **refusal**: out-of-scope questions the model correctly refused.
- **pass**: a case passes only if it is grounded, correct and cites no invented
  source (or, for out-of-scope questions, if the model refuses).

| `--llm-model` | pass | grounded | correct | over-refusal | refusal | avg latency* |
|---|---|---|---|---|---|---|
| `qwen2.5-coder:3b` | 0.37 | 0.14 | **0.79** | **0.14** | **1.00** | **61 s** |
| `qwen2.5-coder:7b` (default) | 0.58 | 0.50 | 0.71 | 0.21 | **1.00** | 151 s |
| `qwen2.5-coder:7b`, one chunk per option | 0.68 | 0.64 | 0.71 | 0.21 | **1.00** | 98 s |
| `qwen2.5-coder:7b`, one chunk per option, `--mode hybrid --rerank` | **0.74** | **0.86** | **0.79** | **0.00** | **1.00** | 123 s |

\* 4-core CPU, no GPU; k=5. All rows but the last used dense retrieval; the
first two also used the size-split OPTIONS chunks.

Findings:

- **7B is the default because it is far more grounded.** The 3B model often knows
  the right command from its training and answers uncited, which cannot be trusted
  for cluster-specific details.
- **Both refuse every out-of-scope question** instead of inventing an answer.
- **Better chunks helped answers too.** With one chunk per man-page option, pass
  rose from 0.58 to 0.68 and grounded from 0.50 to 0.64, and shorter chunks cut
  average latency from 151 s to 98 s. With 19 cases one case is ~5 points, so
  read this as a direction, not a precise gain.
- **Reranking ended over-refusals.** With `--mode hybrid --rerank` the model
  found the source for every answerable question: over-refusal fell from 0.21 to
  0.00 and grounded rose from 0.64 to 0.86. The remaining failures are answers
  that skip a key fact (`squeue`, `sacct`, `--time`) or cite nothing.
- **Most 7B over-refusals are retrieval misses**: for `more-memory` and
  `many-similar-jobs` the relevant chunk is not in the top 5 (see retrieval misses
  above), so refusing is the correct behaviour. Retrieval is now the bottleneck.

### Agent

`evals/agent.jsonl` holds 12 cases with pasted input: `squeue` and
`scontrol show job` output for four pending reasons, job scripts with one planted
mistake each, a correct script, and three documentation questions. Each case
names the tool the agent must call and the key facts its answer must mention;
the facts are taken from what the tools really report (a test checks it).
`slurmsage eval-agent` reports:

- **tool**: cases where the expected tool was called.
- **facts**: cases whose answer mentions every key fact.
- **echo**: answers that are only the tool output repeated back.
- **pass**: right tool and every key fact.

| `--llm-model` | pass | tool | facts | echo | avg latency* |
|---|---|---|---|---|---|
| `qwen2.5-coder:7b`, run 1 | 0.67 | 0.83 | 0.75 | 0.00 | 72 s |
| `qwen2.5-coder:7b`, run 2 | 0.67 | 0.83 | 0.75 | 0.00 | 64 s |

\* 4-core CPU, no GPU.

Findings:

- **Pasted output and scripts: right tool every time** (9 of 9 cases in both
  runs). This is what the web UI's agent mode is for.
- **Documentation questions are the weak spot.** For "more memory per node"
  and "many similar jobs" the model did not call `search_docs` in either run
  and answered from its own knowledge, without sources.
- **It fixes without explaining.** For a directive placed after the first
  command it returned the reordered script, correct, but never said that
  sbatch ignores such lines.
- **The model is not deterministic.** The totals were identical, but one case
  (`pending-qos-limit`) passed in one run and not the other.
- **No echoes.** The tool output was never returned as the answer.

`ingest` is incremental: only new or changed chunks are embedded, so re-running it
is fast. The first run embeds ~2,000 chunks and takes several minutes on CPU.

`ask` answers only from the retrieved documentation and cites it as `[1]`, `[2]`.
When the sources do not contain the answer it says so instead of guessing, and it
warns on stderr when an answer cites no sources (it may come from the model's own
memory) or cites sources that do not exist. On a 4-core CPU without GPU an answer
takes ~2.5 min with the default 7B model (~1 min with 3B).

## Docker

The image (~360 MB) holds the CLI, the HTTP API and the web UI. Ollama is not in
it: it runs on the host, where the models (~5 GB) and the CPU/GPU are, and the
container reaches it through `OLLAMA_HOST`. The index, the downloaded pages and
the reranker model live in a volume mounted at `/app/data`.

```bash
ollama pull nomic-embed-text && ollama pull qwen2.5-coder:7b
docker compose build
docker compose run --rm slurmsage ingest    # build the index once (several minutes)
docker compose up                           # web UI on http://localhost:8000
```

(`docker-compose` with a hyphen works the same with Compose v1.)

The container runs `--trace serve`, so `docker compose logs` shows one
[trace](#observability) line per query. Any other command runs the same way, e.g.
`docker compose run --rm slurmsage ask "How do I cancel a job?"`.

**Reaching Ollama on Linux.** Compose maps `host.docker.internal` to the host,
but Ollama listens only on `127.0.0.1` by default, which a container cannot
reach. Either make Ollama listen on all interfaces:

```bash
sudo systemctl edit ollama        # add: [Service] Environment="OLLAMA_HOST=0.0.0.0"
sudo systemctl restart ollama
```

or share the host network and keep Ollama as it is (also lets you reuse a local
`data/` with an index already built):

```bash
docker build -t slurmsage .
docker run --rm --network host -e OLLAMA_HOST=127.0.0.1:11434 \
  -v "$PWD/data:/app/data" slurmsage --trace serve --host 127.0.0.1
```

If Ollama cannot be reached, commands fail after about 5 seconds with
`error: Cannot reach Ollama...` instead of hanging.

**Firewall (UFW).** If Ollama listens on `0.0.0.0` and the container still
cannot reach it, the firewall is dropping the connection. Allow only the Docker
networks to reach Ollama's port, which also keeps it closed to the rest of your
network:

```bash
sudo ufw allow from 172.16.0.0/12 to any port 11434 proto tcp comment 'Docker -> Ollama'
```

## Development

Requires [uv](https://docs.astral.sh/uv/) and, to run ingestion and queries,
[Ollama](https://ollama.com) with the embedding model (~270 MB) and the chat model
used by `ask` (~4.7 GB):

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:7b
```

On a machine with little RAM or disk, use the smaller model with
`--llm-model qwen2.5-coder:3b` (~1.9 GB), at the cost of answers that cite their
sources far less often (see [Evaluation](#evaluation)).

Ollama is expected at `http://localhost:11434`; set `OLLAMA_HOST` (as for the
Ollama CLI, e.g. `OLLAMA_HOST=gpu-box:11434`) to use another server.

Tests do not need Ollama: they use in-memory fakes.

```bash
uv sync
cp .env.example .env
uv run pytest
uv run ruff check .
```

[GitHub Actions](.github/workflows/ci.yml) runs the same lint and tests on every
push to `main` and every pull request.

## Limitations

- **English only.** The embedding model (`nomic-embed-text`) and the reranker are
  English models, and so is the documentation. A question in another language
  retrieves unrelated chunks, and SlurmSage correctly answers that it could not
  find the information.
- **Slow on a CPU.** With `qwen2.5-coder:7b`, the first word of an answer takes
  about 2–3 minutes and the full answer about 4: most of it is the model reading
  the retrieved context. A GPU, or a smaller context budget, would cut this.
- **Generic SLURM only.** Questions about a specific cluster (partition names,
  quotas, installed software) are refused, because that information is not in the
  public SLURM documentation.
- **The agent cannot see your cluster.** It only knows what you paste, and
  `check_job_script` checks syntax, not whether a partition, account or GPU type
  exists on your cluster.
- **The model's wording is not checked.** The tools are exact, but the 7B model
  may get details wrong when it rewrites their output: in testing it moved the
  misplaced directives correctly but left an invalid `--time=2h` unfixed, even
  though the check reported it. In early manual tests it sometimes returned the
  check's output verbatim instead of an answer (never in the 24 answers of the two
  eval runs); the
  agent detects that and shows it under a note saying so. It may also answer a
  documentation question from memory, without sources (see
  [Evaluation](#agent-1)). The `steps` returned by `POST /agent` and the web
  UI's *How it got there* show the exact tool output.
- **One request at a time.** The server answers requests in order on a single
  worker thread; it is meant for local, single-user use.

## Roadmap

- [x] Ingestion: download, chunk and index the SLURM documentation
- [x] Retrieval: dense, keyword and hybrid search, with cross-encoder reranking
- [x] Generation: grounded answers with citations, and retrieval and answer evals
- [x] HTTP API, streaming and web UI
- [x] Offline agent: explain pasted job output, check and draft job scripts (CLI and API)
- [x] CI (lint and tests) and per-query traces (latency per stage, tokens)
- [x] Docker image (Ollama stays on the host)
- [x] Agent in the web UI, and an evaluation set for its tool choices
- [ ] Lower latency on CPU

## Data sources

Raw documentation is not stored in this repository. The ingestion pipeline downloads it
from its original public sources; each source keeps its own license.

## License

[Apache-2.0](LICENSE)
