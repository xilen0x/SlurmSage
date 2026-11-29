"""Answer use case: retrieve, build a grounded prompt, generate, check citations."""

import re
from collections.abc import Callable

from slurmsage.domain.models import Answer, ScoredChunk
from slurmsage.domain.ports import LLM
from slurmsage.generation.prompt import NOT_FOUND, build_prompt

__all__ = ["NOT_FOUND", "answer_question"]

Retrieve = Callable[[str, int], list[ScoredChunk]]
_CITATION = re.compile(r"\[(\d+)\]")


def answer_question(question: str, retrieve: Retrieve, llm: LLM, k: int = 5) -> Answer:
    results = retrieve(question, k)
    if not results:
        # Nothing to ground an answer on: do not let the model improvise.
        return Answer(text=NOT_FOUND, found=False, cited=(), retrieved=())

    prompt = build_prompt(question, results)
    text = llm.complete(prompt.system, prompt.user)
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
