"""Answer use case: retrieve, build a grounded prompt, generate, check citations."""

import re
from collections.abc import Callable, Iterator

from slurmsage.domain.models import Answer, ScoredChunk
from slurmsage.domain.ports import LLM, StreamingLLM
from slurmsage.generation.prompt import NOT_FOUND, Prompt, build_prompt
from slurmsage.observability import QueryTrace, record_stage, traced

__all__ = ["NOT_FOUND", "answer_question", "stream_answer"]

Retrieve = Callable[[str, int], list[ScoredChunk]]
_CITATION = re.compile(r"\[(\d+)\]")


_OUTCOME = {"found": None, "retrieved": None, "cited": None, "invalid_citations": None}


def answer_question(question: str, retrieve: Retrieve, llm: LLM, k: int = 5) -> Answer:
    with traced("ask", question=question, k=k, outcome=_OUTCOME) as trace:
        with record_stage("retrieval"):
            results = retrieve(question, k)
        if not results:
            # Nothing to ground an answer on: do not let the model improvise.
            return _traced(trace, _NOTHING_RETRIEVED)

        prompt = build_prompt(question, results)
        with record_stage("generation"):
            reply = llm.complete(prompt.system, prompt.user)
        return _traced(trace, _check(reply, prompt))


def stream_answer(
    question: str, retrieve: Retrieve, llm: StreamingLLM, k: int = 5
) -> Iterator[str | Answer]:
    """Like `answer_question`, but yield the reply's pieces as the model writes
    them, then the checked `Answer` last.

    Citations can only be checked once the whole reply exists, so the pieces
    are provisional: the final `Answer` is the authoritative result.
    """
    with traced("ask_stream", question=question, k=k, outcome=_OUTCOME) as trace:
        with record_stage("retrieval"):
            results = retrieve(question, k)
        if not results:
            answer = _traced(trace, _NOTHING_RETRIEVED)
        else:
            prompt = build_prompt(question, results)
            pieces: list[str] = []
            # Time only the model, not the consumer handling each yielded piece.
            stream = llm.stream(prompt.system, prompt.user)
            while True:
                with record_stage("generation"):
                    piece = next(stream, None)
                if piece is None:
                    break
                pieces.append(piece)
                yield piece
            answer = _traced(trace, _check("".join(pieces).strip(), prompt))
    # Yielded after the trace is logged: consumers may stop pulling (and close
    # this generator) as soon as they get the answer, which is not a cancel.
    yield answer


_NOTHING_RETRIEVED = Answer(text=NOT_FOUND, found=False, cited=(), retrieved=())


def _traced(trace: QueryTrace, answer: Answer) -> Answer:
    trace.set(
        found=answer.found,
        retrieved=len(answer.retrieved),
        cited=len(answer.cited),
        invalid_citations=len(answer.invalid_citations),
    )
    return answer


def _check(text: str, prompt: Prompt) -> Answer:
    """Turn the model's reply into an `Answer`, validating its citations."""
    if NOT_FOUND in text:
        return Answer(text=text, found=False, cited=(), retrieved=prompt.sources)

    numbers = sorted({int(n) for n in _CITATION.findall(text)})
    valid = [n for n in numbers if 1 <= n <= len(prompt.sources)]
    invalid = [n for n in numbers if n not in valid]
    return Answer(
        text=text,
        found=True,
        cited=tuple(prompt.sources[n - 1] for n in valid),
        retrieved=prompt.sources,
        invalid_citations=tuple(invalid),
    )
