"""Command-line entry point. Adapters are picked in `composition`."""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from slurmsage.adapters.fastembed_reranker import DEFAULT_RERANK_MODEL
from slurmsage.adapters.ollama_llm import DEFAULT_CHAT_MODEL
from slurmsage.agent.loop import run_agent
from slurmsage.agent.tools import default_tools
from slurmsage.api.composition import (
    SERVICE_ERRORS,
    Services,
    Settings,
    default_services,
    ollama_url,
    openai_config,
)
from slurmsage.evaluation.agent import AgentCaseResult, evaluate_agent, load_agent_cases
from slurmsage.evaluation.answers import AnswerCaseResult, evaluate_answers, load_answer_cases
from slurmsage.evaluation.retrieval import evaluate, load_cases
from slurmsage.generation.answerer import answer_question
from slurmsage.ingestion.chunker import chunk_document
from slurmsage.ingestion.indexer import index_chunks
from slurmsage.ingestion.pipeline import load_documents
from slurmsage.ingestion.sources import SLURM_DOC_URLS
from slurmsage.observability import configure_trace_output
from slurmsage.retrieval.hybrid import MODES, Retriever

if TYPE_CHECKING:
    from fastapi import FastAPI

__all__ = ["Services", "Settings", "default_services", "main"]

RunServer = Callable[["FastAPI", str, int], None]

_PREVIEW_CHARS = 300


def main(
    argv: Sequence[str] | None = None,
    *,
    services_factory: Callable[[Settings], Services] = default_services,
    sources: Sequence[str] = SLURM_DOC_URLS,
    run_server: RunServer | None = None,
) -> int:
    args = _parser().parse_args(argv)
    configure_trace_output(args.trace)
    openai_base_url, openai_api_key = openai_config(os.environ)
    settings = Settings(
        data_dir=args.data_dir,
        llm_model=args.llm_model,
        ollama_url=ollama_url(os.environ),
        llm_provider=args.llm_provider,
        openai_base_url=openai_base_url,
        openai_api_key=openai_api_key,
    )
    try:
        if args.command == "serve":
            return _serve(
                lambda: services_factory(settings), args.host, args.port, run_server or _uvicorn
            )
        services = services_factory(settings)
        if args.command == "ingest":
            return _ingest(services, sources)
        retriever = Retriever(
            services.embedder,
            services.store,
            mode=args.mode,
            reranker=services.reranker if args.rerank else None,
        )
        if args.command == "eval":
            return _eval(services, retriever, args.cases, args.k)
        if args.command == "eval-answers":
            return _eval_answers(services, retriever, settings, args.cases, args.k)
        if args.command == "eval-agent":
            return _eval_agent(services, retriever, settings, args.cases)
        if args.command == "ask":
            return _ask(services, retriever, args.question, args.k)
        if args.command == "agent":
            return _agent(services, retriever, args.request, args.input)
        return _search(services, retriever, args.query, args.k)
    except SERVICE_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slurmsage", description="RAG assistant for HPC users, grounded in SLURM docs."
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="write one JSON line per query to stderr: stage latencies (ms), "
        "token counts and outcome",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="where downloaded pages and the index are stored (default: data)",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_CHAT_MODEL,
        help=f"chat model used to answer (default: {DEFAULT_CHAT_MODEL}; "
        "with --llm-provider openai, pass the hosted model name, e.g. gpt-4o-mini)",
    )
    parser.add_argument(
        "--llm-provider",
        choices=("ollama", "openai"),
        default="ollama",
        help="chat backend: ollama (local, default) or openai (any OpenAI-compatible API; "
        "set OPENAI_BASE_URL and OPENAI_API_KEY). Embeddings always use Ollama.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "ingest",
        help="download, chunk and index the docs (only new or changed chunks are embedded)",
    )
    ask = commands.add_parser("ask", help="answer a question, citing the documentation")
    ask.add_argument("question", help="question about SLURM")
    ask.add_argument("-k", type=int, default=5, help="chunks given to the model (default: 5)")
    _add_mode_option(ask)
    search = commands.add_parser("search", help="show the chunks retrieved for a query")
    search.add_argument("query", help="question to search for")
    search.add_argument("-k", type=int, default=5, help="number of results (default: 5)")
    _add_mode_option(search)
    evaluation = commands.add_parser("eval", help="measure retrieval quality (hit@k, MRR)")
    evaluation.add_argument(
        "--cases",
        type=Path,
        default=Path("evals/retrieval.jsonl"),
        help="JSONL file with reference cases (default: evals/retrieval.jsonl)",
    )
    evaluation.add_argument("-k", type=int, default=5, help="top k to consider (default: 5)")
    _add_mode_option(evaluation)
    answers = commands.add_parser(
        "eval-answers", help="measure answer quality (grounding, key facts, refusals)"
    )
    answers.add_argument(
        "--cases",
        type=Path,
        default=Path("evals/answers.jsonl"),
        help="JSONL file with reference cases (default: evals/answers.jsonl)",
    )
    answers.add_argument("-k", type=int, default=5, help="chunks given to the model (default: 5)")
    _add_mode_option(answers)
    eval_agent = commands.add_parser(
        "eval-agent",
        help="measure the offline agent (tool choice, key facts, echoes, latency)",
    )
    eval_agent.add_argument(
        "--cases",
        type=Path,
        default=Path("evals/agent.jsonl"),
        help="JSONL file with reference cases (default: evals/agent.jsonl)",
    )
    _add_mode_option(eval_agent)
    agent = commands.add_parser(
        "agent",
        help="explain pasted squeue/scontrol output, check or draft job scripts (offline agent)",
    )
    agent.add_argument("request", help="what you want, e.g. 'why is my job pending?'")
    agent.add_argument(
        "--input",
        metavar="FILE",
        help="file whose text is added to the request, e.g. saved squeue output or a job "
        "script; - reads standard input",
    )
    _add_mode_option(agent)
    serve = commands.add_parser("serve", help="start the HTTP API and web UI")
    serve.add_argument("--host", default="127.0.0.1", help="address to bind (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="port to listen on (default: 8000)")
    return parser


def _add_mode_option(parser: argparse.ArgumentParser) -> None:
    # hybrid + rerank is the default because it scores best on both evals (see README).
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="hybrid",
        help="dense (embeddings), keyword (BM25) or hybrid (both, fused) (default: hybrid)",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reorder the top candidates with a local cross-encoder "
        f"({DEFAULT_RERANK_MODEL}, downloaded on first use) (default: on)",
    )


def _serve(build: Callable[[], Services], host: str, port: int, run_server: RunServer) -> int:
    # Imported here so the other commands do not pay for loading FastAPI.
    from slurmsage.api.http import PipelineWorker, create_app

    run_server(create_app(PipelineWorker(build)), host, port)
    return 0


def _uvicorn(app: "FastAPI", host: str, port: int) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


def _ingest(services: Services, sources: Sequence[str]) -> int:
    docs = load_documents(sources, services.fetch)
    chunks = [chunk for doc in docs for chunk in chunk_document(doc)]
    print(f"Loaded {len(docs)} documents, {len(chunks)} chunks. Indexing...", flush=True)
    stats = index_chunks(chunks, services.embedder, services.store)
    print(
        f"Done: added={stats.added} updated={stats.updated} "
        f"unchanged={stats.unchanged} removed={stats.removed}"
    )
    return 0


def _index_is_empty(services: Services) -> bool:
    if services.store.content_hashes():
        return False
    print("error: the index is empty. Run first: slurmsage ingest", file=sys.stderr)
    return True


def _eval(services: Services, retriever: Retriever, cases_path: Path, k: int) -> int:
    if _index_is_empty(services):
        return 1
    report = evaluate(load_cases(cases_path), retriever.retrieve, k)
    width = max(len(r.case.case_id) for r in report.results)
    for result in report.results:
        case_id = result.case.case_id.ljust(width)
        top = result.retrieved[0].chunk.source_url if result.retrieved else "-"
        if result.rank:
            print(f"PASS  {case_id}  rank={result.rank}")
        else:
            print(f"MISS  {case_id}  top1={top}")
    print(
        f"\nhit@{report.k}: {report.hit_rate:.2f}  MRR: {report.mrr:.2f}"
        f"  ({len(report.results)} cases)  mode={retriever.label}"
    )
    return 0


def _ask(services: Services, retriever: Retriever, question: str, k: int) -> int:
    if _index_is_empty(services):
        return 1
    answer = answer_question(question, retriever.retrieve, services.llm, k=k)
    print(answer.text)
    if answer.cited:
        print("\nSources:")
        numbered = {chunk.chunk_id: n for n, chunk in enumerate(answer.retrieved, start=1)}
        for chunk in answer.cited:
            print(f"[{numbered[chunk.chunk_id]}] {chunk.location}\n    {chunk.source_url}")
    if answer.found and not answer.grounded:
        print(
            "warning: the answer cites no sources; it may not be grounded in the documentation",
            file=sys.stderr,
        )
    if answer.invalid_citations:
        refs = " ".join(f"[{n}]" for n in answer.invalid_citations)
        print(f"warning: the answer cites sources that do not exist: {refs}", file=sys.stderr)
    return 0


def _agent(services: Services, retriever: Retriever, request: str, input_path: str | None) -> int:
    if input_path:
        try:
            pasted = sys.stdin.read() if input_path == "-" else Path(input_path).read_text()
        except OSError as exc:
            print(f"error: cannot read {input_path}: {exc.strerror}", file=sys.stderr)
            return 1
        request = f"{request}\n\n{pasted.strip()}"
    result = run_agent(request, services.llm, default_tools(retriever.retrieve))
    print(result.text)
    if result.sources:
        print("\nSources:")
        for url in result.sources:
            print(f"  {url}")
    if result.steps:
        print(f"\nTools used: {', '.join(step.name for step in result.steps)}")
    return 0


def _eval_answers(
    services: Services, retriever: Retriever, settings: Settings, cases_path: Path, k: int
) -> int:
    if _index_is_empty(services):
        return 1
    cases = load_answer_cases(cases_path)
    width = max(len(c.case_id) for c in cases)

    def show(result: AnswerCaseResult) -> None:
        status = "PASS" if result.passed else "FAIL"
        reason = f"  {result.failure}" if result.failure else ""
        print(
            f"{status}  {result.case.case_id.ljust(width)}{reason}  ({result.seconds:.0f}s)",
            flush=True,
        )

    report = evaluate_answers(
        cases,
        lambda q: answer_question(q, retriever.retrieve, services.llm, k=k),
        on_result=show,
    )
    print(
        f"\npass: {report.pass_rate:.2f}  grounded: {report.grounded_rate:.2f}"
        f"  correct: {report.correct_rate:.2f}  over-refusal: {report.over_refusal_rate:.2f}"
        f"  refusal: {report.refusal_rate:.2f}  avg: {report.mean_seconds:.0f}s"
        f"  ({len(report.results)} cases)  model={settings.llm_model} mode={retriever.label}"
    )
    return 0


def _eval_agent(
    services: Services, retriever: Retriever, settings: Settings, cases_path: Path
) -> int:
    if _index_is_empty(services):
        return 1
    cases = load_agent_cases(cases_path)
    width = max(len(c.case_id) for c in cases)
    tools = default_tools(retriever.retrieve)

    def show(result: AgentCaseResult) -> None:
        status = "PASS" if result.passed else "FAIL"
        reason = f"  {result.failure}" if result.failure else ""
        echo = "  echo" if result.echo else ""
        print(
            f"{status}  {result.case.case_id.ljust(width)}{reason}{echo}  ({result.seconds:.0f}s)",
            flush=True,
        )

    report = evaluate_agent(
        cases,
        lambda request: run_agent(request, services.llm, tools),
        on_result=show,
    )
    print(
        f"\npass: {report.pass_rate:.2f}  tool: {report.tool_rate:.2f}"
        f"  facts: {report.facts_rate:.2f}  echo: {report.echo_rate:.2f}"
        f"  avg: {report.mean_seconds:.0f}s"
        f"  ({len(report.results)} cases)  model={settings.llm_model} mode={retriever.label}"
    )
    return 0


def _search(services: Services, retriever: Retriever, query: str, k: int) -> int:
    if _index_is_empty(services):
        return 1
    results = retriever.retrieve(query, k)
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        location = chunk.location
        preview = " ".join(chunk.text.split())[:_PREVIEW_CHARS]
        print(f"{rank}. [{result.score:.3f}] {location}\n   {chunk.source_url}\n   {preview}\n")
    return 0
