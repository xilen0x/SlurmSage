"""Prompt construction: retrieved chunks become numbered, citable sources."""

from collections.abc import Sequence
from dataclasses import dataclass

from slurmsage.domain.models import Chunk, ScoredChunk

NOT_FOUND = "I could not find this in the SLURM documentation I have indexed."

# ~4 characters per token: 16k chars is ~4k tokens, leaving room in an 8k context
# for the instructions, the question and the answer itself.
DEFAULT_MAX_CONTEXT_CHARS = 16_000

SYSTEM_PROMPT = f"""You are SlurmSage, an assistant for users of HPC clusters managed by SLURM.

Rules:
- Answer using ONLY the numbered sources in the user message. Do not use outside knowledge.
- Cite the sources that support each statement with their number in brackets, e.g. [1] or [2][3].
- If the sources do not contain the answer, reply exactly: {NOT_FOUND}
- Be concise. When useful, show the exact command or #SBATCH directive in a code block."""


@dataclass(frozen=True, slots=True)
class Prompt:
    system: str
    user: str
    sources: tuple[Chunk, ...]  # in citation order: sources[0] is [1]


def build_prompt(
    question: str,
    results: Sequence[ScoredChunk],
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> Prompt:
    """Number the sources in rank order, stopping before the context budget is
    exceeded. The top-ranked source is always kept, even if it is larger."""
    blocks: list[str] = []
    sources: list[Chunk] = []
    used = 0
    for result in results:
        block = _source_block(len(sources) + 1, result.chunk)
        if sources and used + len(block) > max_context_chars:
            break
        blocks.append(block)
        sources.append(result.chunk)
        used += len(block)

    user = (
        "Sources:\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {question}\n\n"
        # Repeated here on purpose: small models follow instructions near the end
        # of the prompt far more reliably than those in the system message.
        + "Answer using only the sources above and cite them like [1]. "
        + f"If they do not contain the answer, reply exactly: {NOT_FOUND}"
    )
    return Prompt(system=SYSTEM_PROMPT, user=user, sources=tuple(sources))


def _source_block(number: int, chunk: Chunk) -> str:
    location = " > ".join(p for p in (chunk.doc_title, chunk.section) if p)
    return f"[{number}] {location} ({chunk.source_url})\n{chunk.text}"
