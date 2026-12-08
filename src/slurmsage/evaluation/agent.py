"""Agent evaluation: does the offline agent pick the right tool, mention the
key facts, and answer instead of echoing the tool output?

Checks are deterministic (which tool ran and required key facts), not
LLM-as-judge, like `evals/answers.jsonl`:

- "tool choice": every tool the case names was called.
- "facts": the answer mentions every key fact in `must_mention` (each item may
  list alternatives separated by "|", matched case-insensitively).
- "echo": the answer is just a tool-output echo. Reuses the agent loop's own
  echo detection (`ECHO_NOTE`), the known weakness of the small local model.
- "pass": the right tool was called and every key fact is mentioned.
"""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from slurmsage.agent.loop import ECHO_NOTE, AgentResult

Run = Callable[[str], AgentResult]

# The default offline tools (see slurmsage.agent.tools.default_tools).
TOOL_NAMES = ("explain_job", "check_job_script", "search_docs")


@dataclass(frozen=True, slots=True)
class AgentCase:
    case_id: str
    request: str
    pasted: str | None
    expect_tools: tuple[str, ...]
    must_mention: tuple[str, ...]

    @property
    def full_request(self) -> str:
        """The request as `slurmsage agent --input` builds it: the pasted
        squeue output or job script appended below the request."""
        if not self.pasted:
            return self.request
        return f"{self.request}\n\n{self.pasted.strip()}"


@dataclass(frozen=True, slots=True)
class AgentCaseResult:
    case: AgentCase
    result: AgentResult
    seconds: float

    @property
    def tools_called(self) -> tuple[str, ...]:
        return tuple(step.name for step in self.result.steps)

    @property
    def missing_tools(self) -> tuple[str, ...]:
        called = set(self.tools_called)
        return tuple(tool for tool in self.case.expect_tools if tool not in called)

    @property
    def tool_ok(self) -> bool:
        return not self.missing_tools

    @property
    def missing_facts(self) -> tuple[str, ...]:
        text = self.result.text.lower()
        return tuple(
            item
            for item in self.case.must_mention
            if not any(alt.lower() in text for alt in item.split("|"))
        )

    @property
    def facts_ok(self) -> bool:
        return not self.missing_facts

    @property
    def echo(self) -> bool:
        """The answer is a tool-output echo the loop replaced with its note."""
        return self.result.text.startswith(ECHO_NOTE)

    @property
    def passed(self) -> bool:
        return self.tool_ok and self.facts_ok

    @property
    def failure(self) -> str | None:
        """Why the case failed, or None if it passed."""
        if self.missing_tools:
            return "did not call: " + ", ".join(self.missing_tools)
        if self.missing_facts:
            return "missing: " + ", ".join(self.missing_facts)
        return None


@dataclass(frozen=True, slots=True)
class AgentReport:
    results: tuple[AgentCaseResult, ...]

    @property
    def pass_rate(self) -> float:
        return _share(self.results, lambda r: r.passed)

    @property
    def tool_rate(self) -> float:
        return _share(self.results, lambda r: r.tool_ok)

    @property
    def facts_rate(self) -> float:
        return _share(self.results, lambda r: r.facts_ok)

    @property
    def echo_rate(self) -> float:
        return _share(self.results, lambda r: r.echo)

    @property
    def mean_seconds(self) -> float:
        return sum(r.seconds for r in self.results) / len(self.results) if self.results else 0.0


def evaluate_agent(
    cases: Sequence[AgentCase],
    run: Run,
    *,
    clock: Callable[[], float] = time.perf_counter,
    on_result: Callable[[AgentCaseResult], None] | None = None,
) -> AgentReport:
    results = []
    for case in cases:
        start = clock()
        result = run(case.full_request)
        case_result = AgentCaseResult(case, result, seconds=clock() - start)
        if on_result:
            on_result(case_result)  # the agent is slow: let callers show progress
        results.append(case_result)
    return AgentReport(tuple(results))


def load_agent_cases(path: Path) -> list[AgentCase]:
    """Read cases from JSONL, one per line:
    {"id", "request", "input"?, "expect_tools", "must_mention"?}."""
    cases: list[AgentCase] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        case_id = raw["id"]
        if case_id in seen:
            raise ValueError(f"duplicate case id {case_id!r}")
        expect_tools = tuple(raw.get("expect_tools", ()))
        if not expect_tools:
            raise ValueError(f"case {case_id!r}: expect_tools must not be empty")
        for tool in expect_tools:
            if tool not in TOOL_NAMES:
                raise ValueError(f"case {case_id!r}: unknown tool {tool!r}")
        seen.add(case_id)
        cases.append(
            AgentCase(
                case_id,
                raw["request"],
                raw.get("input"),
                expect_tools,
                tuple(raw.get("must_mention", ())),
            )
        )
    return cases


def _share(results: Sequence[AgentCaseResult], predicate) -> float:
    return sum(1 for r in results if predicate(r)) / len(results) if results else 0.0
