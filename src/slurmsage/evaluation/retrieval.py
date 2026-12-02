"""Retrieval evaluation: does the right chunk appear in the top k, and how high?

Each case is a user-style question plus criteria describing which chunks are
relevant. Metrics:
- hit@k: share of questions with at least one relevant chunk in the top k.
- MRR (mean reciprocal rank): average of 1/rank of the first relevant chunk
  (0 when missing), so ranking it first scores higher than ranking it fifth.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from slurmsage.domain.models import Chunk, ScoredChunk

Retrieve = Callable[[str, int], list[ScoredChunk]]


@dataclass(frozen=True, slots=True)
class Criterion:
    """A chunk is relevant if its URL starts with `url_prefix` and its section
    label or text contains `text_contains` (each condition is skipped when empty).

    The section label counts because a man-page option is its own chunk, with
    the option name in the label; retrieval and the prompt both see the label."""

    url_prefix: str = ""
    text_contains: str = ""

    def __post_init__(self) -> None:
        if not (self.url_prefix or self.text_contains):
            raise ValueError("a criterion needs url_prefix or text_contains")

    def matches(self, chunk: Chunk) -> bool:
        return chunk.source_url.startswith(self.url_prefix) and (
            self.text_contains in chunk.section or self.text_contains in chunk.text
        )


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    question: str
    relevant: tuple[Criterion, ...]

    def is_relevant(self, chunk: Chunk) -> bool:
        return any(criterion.matches(chunk) for criterion in self.relevant)


@dataclass(frozen=True, slots=True)
class CaseResult:
    case: EvalCase
    rank: int | None  # 1-based rank of the first relevant chunk, None if not in top k
    retrieved: tuple[ScoredChunk, ...]


@dataclass(frozen=True, slots=True)
class Report:
    k: int
    results: tuple[CaseResult, ...]

    @property
    def hit_rate(self) -> float:
        return sum(r.rank is not None for r in self.results) / len(self.results)

    @property
    def mrr(self) -> float:
        return sum(1 / r.rank for r in self.results if r.rank) / len(self.results)


def evaluate(cases: Sequence[EvalCase], retrieve: Retrieve, k: int) -> Report:
    results = []
    for case in cases:
        retrieved = tuple(retrieve(case.question, k)[:k])
        rank = next(
            (i for i, r in enumerate(retrieved, start=1) if case.is_relevant(r.chunk)), None
        )
        results.append(CaseResult(case, rank, retrieved))
    return Report(k=k, results=tuple(results))


def load_cases(path: Path) -> list[EvalCase]:
    """Read cases from JSONL: one {"id", "question", "relevant": [...]} per line."""
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        case_id = raw["id"]
        if case_id in seen:
            raise ValueError(f"duplicate case id {case_id!r}")
        if not raw["relevant"]:
            raise ValueError(f"case {case_id!r} has no relevant criteria")
        seen.add(case_id)
        criteria = tuple(Criterion(**c) for c in raw["relevant"])
        cases.append(EvalCase(case_id, raw["question"], criteria))
    return cases
