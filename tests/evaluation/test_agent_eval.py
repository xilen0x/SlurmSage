import json
from pathlib import Path

import pytest

from slurmsage.agent.job_script import check_job_script
from slurmsage.agent.job_status import explain_job
from slurmsage.agent.loop import ECHO_NOTE, AgentResult, ToolRun
from slurmsage.evaluation.agent import AgentCase, evaluate_agent, load_agent_cases


def _result(text: str, *steps: tuple[str, str]) -> AgentResult:
    return AgentResult(text=text, steps=tuple(ToolRun(name, {}, out) for name, out in steps))


PASS = AgentCase("pass", "why pending?", "JobId=9 JobState=PENDING Reason=Priority",
                 ("explain_job",), ("Priority",))  # fmt: skip
TOOL_FAIL = AgentCase("toolfail", "check this", "#SBATCH --time=2h",
                      ("check_job_script",), ("--time",))  # fmt: skip
FACT_FAIL = AgentCase("factfail", "how to gpu?", None, ("search_docs",), ("--gres",))
ECHO = AgentCase("echo", "why pending too?", "JobId=1 JobState=PENDING Reason=Resources",
                 ("explain_job",), ("Resources",))  # fmt: skip


def _report(cases, outputs):
    ticks = iter(range(100))
    return evaluate_agent(cases, outputs.__getitem__, clock=lambda: float(next(ticks)))


def test_pasted_input_is_appended_to_the_request_like_agent_input() -> None:
    assert PASS.full_request == "why pending?\n\nJobId=9 JobState=PENDING Reason=Priority"
    assert FACT_FAIL.full_request == "how to gpu?"


def test_case_passes_when_the_expected_tool_is_called_and_the_facts_are_mentioned() -> None:
    outputs = {PASS.full_request: _result("Waiting: Priority, others rank higher.",
                                          ("explain_job", "Reason Priority"))}  # fmt: skip
    [result] = _report([PASS], outputs).results

    assert result.tool_ok
    assert result.facts_ok
    assert not result.echo
    assert result.passed
    assert result.failure is None
    assert result.tools_called == ("explain_job",)


def test_case_fails_when_the_expected_tool_is_not_called() -> None:
    outputs = {TOOL_FAIL.full_request: _result("Docs say --time sets the limit.",
                                               ("search_docs", "docs"))}  # fmt: skip
    [result] = _report([TOOL_FAIL], outputs).results

    assert not result.tool_ok
    assert result.facts_ok
    assert not result.passed
    assert result.failure == "did not call: check_job_script"


def test_case_fails_when_a_key_fact_is_missing() -> None:
    outputs = {FACT_FAIL.full_request: _result("Use scontrol.", ("search_docs", "docs"))}
    [result] = _report([FACT_FAIL], outputs).results

    assert result.tool_ok
    assert not result.facts_ok
    assert result.failure == "missing: --gres"


def test_an_echoed_answer_is_flagged_using_the_loop_marker() -> None:
    outputs = {ECHO.full_request: _result(f"{ECHO_NOTE}\n\nReason Resources: become available",
                                          ("explain_job", "Reason Resources"))}  # fmt: skip
    [result] = _report([ECHO], outputs).results

    assert result.echo
    assert result.passed  # the echoed output still carries the tool and the facts


def test_report_shares_and_mean_seconds() -> None:
    outputs = {
        PASS.full_request: _result("Priority: higher jobs first.", ("explain_job", "x")),
        TOOL_FAIL.full_request: _result("Docs on --time.", ("search_docs", "x")),
        FACT_FAIL.full_request: _result("Use scontrol.", ("search_docs", "x")),
        ECHO.full_request: _result(f"{ECHO_NOTE}\n\nResources", ("explain_job", "x")),
    }
    report = _report([PASS, TOOL_FAIL, FACT_FAIL, ECHO], outputs)

    assert report.pass_rate == pytest.approx(2 / 4)
    assert report.tool_rate == pytest.approx(3 / 4)
    assert report.facts_rate == pytest.approx(3 / 4)
    assert report.echo_rate == pytest.approx(1 / 4)
    assert report.mean_seconds == pytest.approx(1.0)


def test_on_result_is_called_for_each_case() -> None:
    seen: list[str] = []
    outputs = {PASS.full_request: _result("Priority.", ("explain_job", "x"))}
    evaluate_agent([PASS], outputs.__getitem__, clock=lambda: 0.0,
                   on_result=lambda r: seen.append(r.case.case_id))  # fmt: skip

    assert seen == ["pass"]


def test_load_agent_cases_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "agent.jsonl"
    rows = [
        {"id": "p", "request": "why?", "input": "JobId=9 JobState=PENDING Reason=Priority",
         "expect_tools": ["explain_job"], "must_mention": ["Priority"]},
        {"id": "d", "request": "gpu?", "expect_tools": ["search_docs"], "must_mention": ["--gres"]},
    ]  # fmt: skip
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    assert load_agent_cases(path) == [
        AgentCase("p", "why?", "JobId=9 JobState=PENDING Reason=Priority",
                  ("explain_job",), ("Priority",)),  # fmt: skip
        AgentCase("d", "gpu?", None, ("search_docs",), ("--gres",)),
    ]


def test_load_agent_cases_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "agent.jsonl"
    row = json.dumps({"id": "x", "request": "q", "expect_tools": ["search_docs"]})
    path.write_text(row + "\n" + row + "\n")

    with pytest.raises(ValueError, match="duplicate case id 'x'"):
        load_agent_cases(path)


def test_load_agent_cases_rejects_unknown_tools(tmp_path: Path) -> None:
    path = tmp_path / "agent.jsonl"
    path.write_text(json.dumps({"id": "x", "request": "q", "expect_tools": ["rm_rf"]}) + "\n")

    with pytest.raises(ValueError, match="case 'x': unknown tool 'rm_rf'"):
        load_agent_cases(path)


def test_load_agent_cases_rejects_cases_without_an_expected_tool(tmp_path: Path) -> None:
    path = tmp_path / "agent.jsonl"
    path.write_text(json.dumps({"id": "x", "request": "q", "expect_tools": []}) + "\n")

    with pytest.raises(ValueError, match="case 'x': expect_tools must not be empty"):
        load_agent_cases(path)


# --- the shipped dataset ---

DATASET = Path(__file__).parents[2] / "evals" / "agent.jsonl"
_TOOL_RUNNERS = {"explain_job": explain_job, "check_job_script": check_job_script}


def test_shipped_agent_dataset_is_valid() -> None:
    cases = load_agent_cases(DATASET)

    assert len(cases) >= 12
    tools = {t for c in cases for t in c.expect_tools}
    assert tools == {"explain_job", "check_job_script", "search_docs"}
    assert all(c.must_mention for c in cases)


def test_shipped_case_facts_are_grounded_in_what_the_tools_detect() -> None:
    """Every fact a single-tool case asks for is in that tool's real output."""
    cases = load_agent_cases(DATASET)
    checked = 0
    for case in cases:
        if len(case.expect_tools) != 1 or case.expect_tools[0] not in _TOOL_RUNNERS:
            continue
        assert case.pasted, f"{case.case_id}: needs pasted input to run the tool"
        output = _TOOL_RUNNERS[case.expect_tools[0]](case.pasted).lower()
        for item in case.must_mention:
            assert any(alt.lower() in output for alt in item.split("|")), (
                f"{case.case_id}: {item!r} not grounded in the tool output"
            )
        checked += 1
    assert checked >= 8
