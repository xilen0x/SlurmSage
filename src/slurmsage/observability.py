"""Per-query traces: stage latencies, token counts and outcome as one JSON log line.

A use case opens a trace with `traced(...)`; code deeper in the call (the
retriever, the Ollama adapter) adds to it through `record_stage` and
`record_tokens` without new parameters, because the active trace lives in a
context variable. Outside a trace those helpers do nothing.

"Cost" here is latency and tokens: the models run locally on Ollama, so there
is no per-call price to report.

Traces go to the `slurmsage.trace` logger at INFO level; nothing is printed
unless a handler is configured (see `configure_trace_output`).
"""

import json
import logging
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TextIO

TRACE_LOGGER = "slurmsage.trace"

_logger = logging.getLogger(TRACE_LOGGER)
_active: ContextVar["QueryTrace | None"] = ContextVar("slurmsage_trace", default=None)


@dataclass
class QueryTrace:
    """What one query cost and how it ended; filled in while it runs."""

    operation: str
    question: str
    fields: dict[str, Any] = field(default_factory=dict)
    clock: Callable[[], float] = time.perf_counter
    stages_ms: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    _nested: list[float] = field(default_factory=list, repr=False)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a block; a stage entered twice (agent turns) adds up.

        Stages never overlap: time spent in a stage nested inside another one
        (rerank inside retrieval) counts only for the inner stage.
        """
        start = self.clock()
        self._nested.append(0.0)
        try:
            yield
        finally:
            elapsed = self.clock() - start
            inner = self._nested.pop()
            if self._nested:
                self._nested[-1] += elapsed
            own_ms = (elapsed - inner) * 1000
            self.stages_ms[name] = round(self.stages_ms.get(name, 0.0) + own_ms, 1)

    def add_tokens(self, prompt: int | None, completion: int | None) -> None:
        if prompt is not None:
            self.prompt_tokens = (self.prompt_tokens or 0) + prompt
        if completion is not None:
            self.completion_tokens = (self.completion_tokens or 0) + completion

    def set(self, **outcome: Any) -> None:
        """Record outcome fields (found, cited, steps...) for the log line."""
        self.fields.update(outcome)


@contextmanager
def traced(
    operation: str,
    *,
    question: str,
    outcome: dict[str, Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    **fields: Any,
) -> Iterator[QueryTrace]:
    """Trace the block as one query and log it when the block ends, also on error.

    `outcome` names the fields the caller sets on success (`None` on error), so
    every trace of an operation has the same keys.
    """
    trace = QueryTrace(operation, question, {**dict.fromkeys(outcome or {}), **fields}, clock)
    token = _active.set(trace)
    start = clock()
    error: str | None = None
    try:
        yield trace
    except BaseException as exc:
        # GeneratorExit means a stream was closed early, not that it failed.
        error = "cancelled" if isinstance(exc, GeneratorExit) else type(exc).__name__
        raise
    finally:
        try:
            _active.reset(token)
        except ValueError:  # finished in another context (a generator closed elsewhere)
            _active.set(None)
        _emit(trace, total_ms=round((clock() - start) * 1000, 1), error=error)


@contextmanager
def record_stage(name: str) -> Iterator[None]:
    """Time a block as `name` in the active trace; a no-op outside a trace."""
    trace = _active.get()
    if trace is None:
        yield
        return
    with trace.stage(name):
        yield


def record_tokens(prompt: int | None, completion: int | None) -> None:
    """Add token counts to the active trace; a no-op outside a trace."""
    if (trace := _active.get()) is not None:
        trace.add_tokens(prompt, completion)


class _StderrHandler(logging.Handler):
    """Write to whatever `sys.stderr` is at emit time, so a replaced stderr
    (tests, redirections) never receives writes meant for the old one."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stderr.write(self.format(record) + "\n")
            sys.stderr.flush()
        except Exception:
            self.handleError(record)


def configure_trace_output(enabled: bool, stream: TextIO | None = None) -> None:
    """Write each trace as one JSON line to `stream` (stderr by default), or stop."""
    if not enabled:
        _logger.handlers = []
        return
    handler = logging.StreamHandler(stream) if stream is not None else _StderrHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.handlers = [handler]
    _logger.setLevel(logging.INFO)


def _emit(trace: QueryTrace, *, total_ms: float, error: str | None) -> None:
    record = {
        "event": "query",
        "operation": trace.operation,
        "question": trace.question,
        **trace.fields,
        "total_ms": total_ms,
        "stages_ms": trace.stages_ms,
        "prompt_tokens": trace.prompt_tokens,
        "completion_tokens": trace.completion_tokens,
        "error": error,
    }
    _logger.info(json.dumps(record, ensure_ascii=False))
