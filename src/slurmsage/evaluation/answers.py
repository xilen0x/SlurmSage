"""Answer evaluation: is each answer grounded, correct, and does the model refuse
out-of-scope questions instead of inventing an answer?

Checks are deterministic (citations and required key facts), not LLM-as-judge:
cheap, reproducible, and good enough to compare models and prompts.

Case expectations:
- "answer": the docs answer it. Passes if the answer cites a real source, cites
  no invented source, and mentions every key fact in `must_mention` (each item
  may list alternatives separated by "|", matched case-insensitively).
- "refuse": the docs do not answer it. Passes only if the model refuses.
"""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from slurmsage.domain.models import Answer

Ask = Callable[[str], Answer]
_EXPECTATIONS = ("answer", "refuse")


@dataclass(frozen=True, slots=True)
class AnswerCase:
    case_id: str
    question: str
    expect: str
    must_mention: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnswerCaseResult:
    case: AnswerCase
    answer: Answer
    seconds: float

    @property
    def missing(self) -> tuple[str, ...]:
        text = self.answer.text.lower()
        return tuple(
            item
            for item in self.case.must_mention
            if not any(alt.lower() in text for alt in item.split("|"))
        )

    @property
    def failure(self) -> str | None:
        """Why the case failed, or None if it passed."""
        if self.case.expect == "refuse":
            return None if not self.answer.found else "answered an out-of-scope question"
        if not self.answer.found:
            return "over-refusal"
        if self.answer.invalid_citations:
            refs = "".join(f"[{n}]" for n in self.answer.invalid_citations)
            return f"invented citations: {refs}"
        if not self.answer.grounded:
            return "ungrounded"
        if self.missing:
            return "missing: " + ", ".join(self.missing)
        return None

    @property
    def passed(self) -> bool:
        return self.failure is None


@dataclass(frozen=True, slots=True)
class AnswerReport:
    results: tuple[AnswerCaseResult, ...]

    @property
    def pass_rate(self) -> float:
        return _share(self.results, lambda r: r.passed)

    @property
    def grounded_rate(self) -> float:
        """Answerable questions whose answer cites a real source."""
        return _share(self._answerable, lambda r: r.answer.grounded)

    @property
    def correct_rate(self) -> float:
        """Answerable questions whose answer mentions every key fact (cited or not)."""
        return _share(self._answerable, lambda r: r.answer.found and not r.missing)

    @property
    def over_refusal_rate(self) -> float:
        return _share(self._answerable, lambda r: not r.answer.found)

    @property
    def refusal_rate(self) -> float:
        """Out-of-scope questions the model correctly refused."""
        return _share(self._refusable, lambda r: r.passed)

    @property
    def mean_seconds(self) -> float:
        return sum(r.seconds for r in self.results) / len(self.results) if self.results else 0.0

    @property
    def _answerable(self) -> list[AnswerCaseResult]:
        return [r for r in self.results if r.case.expect == "answer"]

    @property
    def _refusable(self) -> list[AnswerCaseResult]:
        return [r for r in self.results if r.case.expect == "refuse"]


def evaluate_answers(
    cases: Sequence[AnswerCase],
    ask: Ask,
    *,
    clock: Callable[[], float] = time.perf_counter,
    on_result: Callable[[AnswerCaseResult], None] | None = None,
) -> AnswerReport:
    results = []
    for case in cases:
        start = clock()
        answer = ask(case.question)
        result = AnswerCaseResult(case, answer, seconds=clock() - start)
        if on_result:
            on_result(result)  # answers are slow: let callers show progress
        results.append(result)
    return AnswerReport(tuple(results))


def load_answer_cases(path: Path) -> list[AnswerCase]:
    """Read cases from JSONL: {"id", "question", "expect", "must_mention"?} per line."""
    cases: list[AnswerCase] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        case_id = raw["id"]
        if case_id in seen:
            raise ValueError(f"duplicate case id {case_id!r}")
        if raw["expect"] not in _EXPECTATIONS:
            raise ValueError(f"case {case_id!r}: expect must be 'answer' or 'refuse'")
        seen.add(case_id)
        cases.append(
            AnswerCase(case_id, raw["question"], raw["expect"], tuple(raw.get("must_mention", ())))
        )
    return cases


def _share(results: Sequence[AnswerCaseResult], predicate) -> float:
    return sum(1 for r in results if predicate(r)) / len(results) if results else 0.0
