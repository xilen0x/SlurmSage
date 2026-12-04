"""HTTP API (FastAPI) over the same use cases the CLI runs."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Annotated, Literal, TypeVar

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from slurmsage.api.composition import SERVICE_ERRORS, Services
from slurmsage.domain.models import Answer
from slurmsage.generation.answerer import answer_question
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

    return app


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
