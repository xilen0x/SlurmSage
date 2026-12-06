"""HTTP API (FastAPI) over the same use cases the CLI runs."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Annotated, Literal, TypeVar

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from slurmsage.agent.loop import run_agent
from slurmsage.agent.tools import default_tools
from slurmsage.api.composition import SERVICE_ERRORS, Services
from slurmsage.domain.models import Answer
from slurmsage.generation.answerer import answer_question, stream_answer
from slurmsage.retrieval.hybrid import MODES, Retriever

T = TypeVar("T")
Mode = Literal[MODES]  # type: ignore[valid-type]

EMPTY_INDEX = "the index is empty. Run first: slurmsage ingest"


class IndexEmptyError(Exception):
    pass


class PipelineWorker:
    """Runs every pipeline call on one dedicated thread.

    The SQLite connection only works on the thread that opened it, so the
    services are built on the worker thread too. One thread also means one
    generation at a time: on a CPU, two concurrent 7B answers are each slower
    than running them back to back.
    """

    def __init__(self, build: Callable[[], Services]) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slurmsage-pipeline")
        try:
            # Build errors (e.g. an incompatible index) surface here, before serving.
            self._services = self._executor.submit(build).result()
        except BaseException:
            self._executor.shutdown(wait=False)
            raise

    async def run(self, work: Callable[[Services], T]) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, work, self._services)

    def submit(self, work: Callable[[Services], object]) -> None:
        """Queue work without waiting for it (e.g. cleanup after a disconnect)."""
        self._executor.submit(work, self._services)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class Health(BaseModel):
    ready: bool
    chunks: int


class SearchHit(BaseModel):
    rank: int
    score: float
    location: str
    url: str
    text: str


class SearchResponse(BaseModel):
    mode: str
    results: list[SearchHit]


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid"
    rerank: bool = True


class Source(BaseModel):
    number: int
    location: str
    url: str


class AskResponse(BaseModel):
    answer: str
    found: bool
    grounded: bool
    sources: list[Source]
    invalid_citations: list[int]
    mode: str


class AgentRequest(BaseModel):
    request: str = Field(min_length=1)


class AgentStep(BaseModel):
    tool: str
    arguments: dict
    output: str


class AgentResponse(BaseModel):
    answer: str
    sources: list[str]
    steps: list[AgentStep]


def create_app(worker: PipelineWorker) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        worker.close()

    app = FastAPI(
        title="SlurmSage",
        description="RAG assistant for HPC users, grounded in SLURM docs.",
        lifespan=lifespan,
    )

    @app.exception_handler(IndexEmptyError)
    async def _index_empty(_: Request, __: IndexEmptyError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": EMPTY_INDEX})

    for error in SERVICE_ERRORS:
        app.add_exception_handler(error, _service_unavailable)

    page = files("slurmsage.api").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def ui() -> str:
        return page

    @app.get("/health", response_model=Health)
    async def health() -> JSONResponse:
        chunks = await worker.run(lambda s: len(s.store.content_hashes()))
        body = Health(ready=chunks > 0, chunks=chunks)
        return JSONResponse(status_code=200 if body.ready else 503, content=body.model_dump())

    @app.get("/search")
    async def search(
        q: Annotated[str, Query(min_length=1)],
        k: Annotated[int, Query(ge=1, le=50)] = 5,
        mode: Mode = "hybrid",
        rerank: bool = True,
    ) -> SearchResponse:
        def work(services: Services) -> SearchResponse:
            retriever = _retriever(services, mode, rerank)
            hits = [
                SearchHit(
                    rank=rank,
                    score=r.score,
                    location=r.chunk.location,
                    url=r.chunk.source_url,
                    text=r.chunk.text,
                )
                for rank, r in enumerate(retriever.retrieve(q, k), start=1)
            ]
            return SearchResponse(mode=retriever.label, results=hits)

        return await worker.run(work)

    @app.post("/ask")
    async def ask(request: AskRequest) -> AskResponse:
        def work(services: Services) -> AskResponse:
            retriever = _retriever(services, request.mode, request.rerank)
            answer = answer_question(request.question, retriever.retrieve, services.llm, request.k)
            return _ask_response(answer, retriever.label)

        return await worker.run(work)

    @app.post(
        "/ask/stream",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def ask_stream(request: AskRequest) -> StreamingResponse:
        """Server-Sent Events: `token` events while the model writes, then one
        `answer` event with the same body as `POST /ask` (or an `error` event)."""

        def start(services: Services):
            retriever = _retriever(services, request.mode, request.rerank)
            events = stream_answer(request.question, retriever.retrieve, services.llm, request.k)
            # Retrieval runs on this first step: its failures still get a plain 503.
            return events, retriever.label, next(events)

        events, label, first = await worker.run(start)

        async def sse() -> AsyncIterator[str]:
            event = first
            try:
                while not isinstance(event, Answer):
                    yield _sse("token", {"text": event})
                    event = await worker.run(lambda _: next(events))
                yield _sse("answer", _ask_response(event, label).model_dump())
            except SERVICE_ERRORS as exc:
                yield _sse("error", {"detail": str(exc)})
            finally:
                # Runs on a client disconnect too: closing the stream stops Ollama.
                worker.submit(lambda _: events.close())

        return StreamingResponse(sse(), media_type="text/event-stream")

    @app.post("/agent")
    async def agent(request: AgentRequest) -> AgentResponse:
        """Offline agent: the model picks tools (explain_job, check_job_script,
        search_docs) over the pasted text, then answers. Not streamed."""

        def work(services: Services) -> AgentResponse:
            # Same retrieval as /ask. An empty index does not block the agent:
            # only search_docs needs it, and it then finds nothing.
            retriever = Retriever(
                services.embedder, services.store, mode="hybrid", reranker=services.reranker
            )
            result = run_agent(request.request, services.llm, default_tools(retriever.retrieve))
            steps = [
                AgentStep(tool=s.name, arguments=s.arguments, output=s.output) for s in result.steps
            ]
            return AgentResponse(answer=result.text, sources=list(result.sources), steps=steps)

        return await worker.run(work)

    return app


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _service_unavailable(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def _retriever(services: Services, mode: str, rerank: bool) -> Retriever:
    if not services.store.content_hashes():
        raise IndexEmptyError
    return Retriever(
        services.embedder,
        services.store,
        mode=mode,
        reranker=services.reranker if rerank else None,
    )


def _ask_response(answer: Answer, mode: str) -> AskResponse:
    numbered = {chunk.chunk_id: n for n, chunk in enumerate(answer.retrieved, start=1)}
    return AskResponse(
        answer=answer.text,
        found=answer.found,
        grounded=answer.grounded,
        sources=[
            Source(number=numbered[c.chunk_id], location=c.location, url=c.source_url)
            for c in answer.cited
        ],
        invalid_citations=list(answer.invalid_citations),
        mode=mode,
    )
