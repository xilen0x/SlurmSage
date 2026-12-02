"""Command-line entry point and composition root.

This is the only module that picks concrete adapters (HTTP, Ollama, SQLite) and
wires them into the use cases; everything else depends on ports only.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from slurmsage.adapters.fastembed_reranker import (
    DEFAULT_RERANK_MODEL,
    FastembedReranker,
    RerankerUnavailableError,
)
from slurmsage.adapters.http_fetcher import CachedHttpFetcher
from slurmsage.adapters.ollama_embedder import DEFAULT_MODEL, OllamaEmbedder
from slurmsage.adapters.ollama_errors import OllamaUnavailableError
from slurmsage.adapters.ollama_llm import DEFAULT_CHAT_MODEL, OllamaChat
from slurmsage.adapters.sqlite_store import IncompatibleIndexError, SqliteVecStore
from slurmsage.domain.models import Chunk
from slurmsage.domain.ports import LLM, ChunkStore, Embedder, Reranker
from slurmsage.evaluation.answers import AnswerCaseResult, evaluate_answers, load_answer_cases
from slurmsage.evaluation.retrieval import evaluate, load_cases
from slurmsage.generation.answerer import answer_question
from slurmsage.ingestion.chunker import chunk_document
from slurmsage.ingestion.indexer import index_chunks
from slurmsage.ingestion.pipeline import Fetch, load_documents
from slurmsage.ingestion.sources import SLURM_DOC_URLS
from slurmsage.retrieval.hybrid import MODES, Retriever

_PREVIEW_CHARS = 300


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    llm_model: str


@dataclass(frozen=True)
class Services:
    fetch: Fetch
    embedder: Embedder
    store: ChunkStore
    llm: LLM
    reranker: Reranker


def default_services(settings: Settings) -> Services:
    return Services(
        fetch=CachedHttpFetcher(settings.data_dir / "raw").fetch,
        embedder=OllamaEmbedder(model=DEFAULT_MODEL),
        store=SqliteVecStore(settings.data_dir / "index.sqlite3", embedding_model=DEFAULT_MODEL),
        llm=OllamaChat(model=settings.llm_model),
        reranker=FastembedReranker(cache_dir=settings.data_dir / "models"),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    services_factory: Callable[[Settings], Services] = default_services,
    sources: Sequence[str] = SLURM_DOC_URLS,
) -> int:
    args = _parser().parse_args(argv)
    settings = Settings(data_dir=args.data_dir, llm_model=args.llm_model)
    try:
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
        if args.command == "ask":
            return _ask(services, retriever, args.question, args.k)
        return _search(services, retriever, args.query, args.k)
    except (OllamaUnavailableError, IncompatibleIndexError, RerankerUnavailableError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slurmsage", description="RAG assistant for HPC users, grounded in SLURM docs."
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
        help=f"Ollama chat model used to answer (default: {DEFAULT_CHAT_MODEL})",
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
            print(f"[{numbered[chunk.chunk_id]}] {_location(chunk)}\n    {chunk.source_url}")
    if answer.found and not answer.grounded:
        print(
            "warning: the answer cites no sources; it may not be grounded in the documentation",
            file=sys.stderr,
        )
    if answer.invalid_citations:
        refs = " ".join(f"[{n}]" for n in answer.invalid_citations)
        print(f"warning: the answer cites sources that do not exist: {refs}", file=sys.stderr)
    return 0


def _location(chunk: Chunk) -> str:
    return " > ".join(p for p in (chunk.doc_title, chunk.section) if p)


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


def _search(services: Services, retriever: Retriever, query: str, k: int) -> int:
    if _index_is_empty(services):
        return 1
    results = retriever.retrieve(query, k)
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        location = " > ".join(p for p in (chunk.doc_title, chunk.section) if p)
        preview = " ".join(chunk.text.split())[:_PREVIEW_CHARS]
        print(f"{rank}. [{result.score:.3f}] {location}\n   {chunk.source_url}\n   {preview}\n")
    return 0
