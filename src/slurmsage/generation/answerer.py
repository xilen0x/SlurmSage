"""Answer use case: retrieve, build a grounded prompt, generate, check citations."""

import re
from collections.abc import Callable, Iterator

from slurmsage.domain.models import Answer, ScoredChunk
from slurmsage.domain.ports import LLM, StreamingLLM
from slurmsage.generation.prompt import NOT_FOUND, Prompt, build_prompt

__all__ = ["NOT_FOUND", "answer_question", "stream_answer"]

Retrieve = Callable[[str, int], list[ScoredChunk]]
_CITATION = re.compile(r"\[(\d+)\]")


def answer_question(question: str, retrieve: Retrieve, llm: LLM, k: int = 5) -> Answer:
    results = retrieve(question, k)
    if not results:
        # Nothing to ground an answer on: do not let the model improvise.
        return _NOTHING_RETRIEVED

    prompt = build_prompt(question, results)
    return _check(llm.complete(prompt.system, prompt.user), prompt)


def stream_answer(
    question: str, retrieve: Retrieve, llm: StreamingLLM, k: int = 5
) -> Iterator[str | Answer]:
    """Like `answer_question`, but yield the reply's pieces as the model writes
    them, then the checked `Answer` last.

    Citations can only be checked once the whole reply exists, so the pieces
    are provisional: the final `Answer` is the authoritative result.
    """
    results = retrieve(question, k)
    if not results:
        yield _NOTHING_RETRIEVED
        return

    prompt = build_prompt(question, results)
    pieces: list[str] = []
    for piece in llm.stream(prompt.system, prompt.user):
        pieces.append(piece)
        yield piece
    yield _check("".join(pieces).strip(), prompt)


_NOTHING_RETRIEVED = Answer(text=NOT_FOUND, found=False, cited=(), retrieved=())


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
