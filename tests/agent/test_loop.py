from collections.abc import Sequence

from slurmsage.agent.loop import SYSTEM_PROMPT, AgentResult, Tool, ToolRun, run_agent
from slurmsage.agent.tools import default_tools
from slurmsage.domain.models import ChatMessage, ChatReply, Chunk, ScoredChunk, ToolCall, ToolSpec


class ScriptedLLM:
    """Replies with the given turns in order and records what it was sent."""

    def __init__(self, *replies: ChatReply) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[list[ChatMessage], list[ToolSpec]]] = []

    def chat(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ChatReply:
        self.calls.append((list(messages), list(tools)))
        return self.replies.pop(0)


def _echo_tool(name: str = "echo") -> Tool:
    spec = ToolSpec(name, "Echo the text.", {"type": "object", "properties": {}})
    return Tool(spec, lambda args: f"echo: {args.get('text', '')}")


def _call(name: str, **arguments) -> ChatReply:
    return ChatReply(content="", tool_calls=(ToolCall(name, arguments),))


def test_answer_without_tools_ends_after_one_model_turn() -> None:
    llm = ScriptedLLM(ChatReply("Use scancel <jobid>."))

    result = run_agent("How do I cancel a job?", llm, [_echo_tool()])

    assert result == AgentResult(text="Use scancel <jobid>.", steps=())
    system, user = llm.calls[0][0]
    assert system.role == "system" and user == ChatMessage("user", "How do I cancel a job?")


def test_tool_output_is_fed_back_and_recorded() -> None:
    llm = ScriptedLLM(_call("echo", text="hi"), ChatReply("Done."))

    result = run_agent("q", llm, [_echo_tool()])

    assert result.text == "Done."
    assert result.steps == (ToolRun("echo", {"text": "hi"}, "echo: hi"),)
    second_turn = llm.calls[1][0]
    assert second_turn[-2].tool_calls == (ToolCall("echo", {"text": "hi"}),)
    assert second_turn[-1] == ChatMessage("tool", "echo: hi", tool_name="echo")


def test_last_allowed_turn_offers_no_tools_so_the_model_must_answer() -> None:
    llm = ScriptedLLM(_call("echo", text="1"), _call("echo", text="2"), ChatReply("Final."))

    result = run_agent("q", llm, [_echo_tool()], max_steps=3)

    assert result.text == "Final."
    assert [len(tools) for _, tools in llm.calls] == [1, 1, 0]
    assert len(result.steps) == 2


def test_unknown_tool_is_reported_to_the_model_not_raised() -> None:
    llm = ScriptedLLM(_call("rm_rf", path="/"), ChatReply("Sorry."))

    result = run_agent("q", llm, [_echo_tool()])

    assert result.steps[0].output == "error: unknown tool 'rm_rf'. Available: echo"


def test_failing_tool_is_reported_to_the_model_not_raised() -> None:
    def broken(args: dict) -> str:
        raise ValueError("missing argument 'text'")

    tool = Tool(ToolSpec("broken", "d", {}), broken)
    llm = ScriptedLLM(_call("broken"), ChatReply("Sorry."))

    result = run_agent("q", llm, [tool])

    assert result.steps[0].output == "error: missing argument 'text'"


# --- default tools ---

CHUNK = Chunk(
    "c", "https://slurm.schedmd.com/scancel.html#SECTION_DESCRIPTION", "scancel", "DESCRIPTION",
    "scancel is used to signal or cancel jobs.",
)  # fmt: skip


def _tools() -> dict[str, Tool]:
    def retrieve(query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(CHUNK, 0.9)]

    return {t.spec.name: t for t in default_tools(retrieve)}


def test_default_tools_are_the_three_offline_tools() -> None:
    assert set(_tools()) == {"explain_job", "check_job_script", "search_docs"}


def test_each_default_tool_declares_its_required_argument() -> None:
    required = {name: t.spec.parameters["required"] for name, t in _tools().items()}

    assert required == {
        "explain_job": ["text"],
        "check_job_script": ["script"],
        "search_docs": ["query"],
    }


def test_explain_job_tool_runs_the_parser() -> None:
    out = _tools()["explain_job"].run({"text": "JobId=9 JobState=PENDING Reason=Priority"})

    assert out.startswith("Job 9: PENDING (PD)")


def test_check_job_script_tool_runs_the_linter() -> None:
    out = _tools()["check_job_script"].run({"script": "#!/bin/bash\n#SBATCH --time=2h\n"})

    assert "invalid --time" in out


def test_search_docs_tool_returns_numbered_sources_with_urls() -> None:
    out = _tools()["search_docs"].run({"query": "cancel a job"})

    assert out.startswith("[1] scancel > DESCRIPTION — https://slurm.schedmd.com/scancel.html")
    assert "scancel is used to signal or cancel jobs." in out


def test_missing_argument_raises_a_clear_error() -> None:
    try:
        _tools()["explain_job"].run({})
    except ValueError as exc:
        assert str(exc) == "missing argument 'text'"
    else:
        raise AssertionError("expected ValueError")


# Seen live with qwen2.5-coder:7b: the tool call arrives as JSON text in the
# content instead of in tool_calls.
def test_tool_call_written_as_json_text_is_still_run() -> None:
    text_call = ChatReply('{"name": "echo", "arguments": {"text": "hi"}}')
    llm = ScriptedLLM(text_call, ChatReply("Done."))

    result = run_agent("q", llm, [_echo_tool()])

    assert result.steps == (ToolRun("echo", {"text": "hi"}, "echo: hi"),)
    assert result.text == "Done."


def test_tool_call_json_inside_a_code_fence_is_still_run() -> None:
    fenced = ChatReply('```json\n{"name": "echo", "arguments": {"text": "hi"}}\n```')
    llm = ScriptedLLM(fenced, ChatReply("Done."))

    assert run_agent("q", llm, [_echo_tool()]).steps[0].output == "echo: hi"


def test_json_answer_that_names_no_known_tool_is_kept_as_the_answer() -> None:
    llm = ScriptedLLM(ChatReply('{"name": "Alice"}'))

    assert run_agent("q", llm, [_echo_tool()]).text == '{"name": "Alice"}'


# --- sources and prompt ---


def test_sources_are_the_urls_in_tool_outputs_in_order_without_duplicates() -> None:
    def docs(args: dict) -> str:
        return (
            "[1] sbatch > --time — https://slurm.schedmd.com/sbatch.html#OPT_time\n...\n"
            "[2] sbatch > --mem — https://slurm.schedmd.com/sbatch.html#OPT_mem"
        )

    tool = Tool(ToolSpec("docs", "d", {}), docs)
    llm = ScriptedLLM(_call("docs"), _call("docs"), ChatReply("Done."))

    result = run_agent("q", llm, [tool])

    assert result.sources == (
        "https://slurm.schedmd.com/sbatch.html#OPT_time",
        "https://slurm.schedmd.com/sbatch.html#OPT_mem",
    )


def test_url_at_the_end_of_a_sentence_drops_the_period() -> None:
    tool = Tool(ToolSpec("t", "d", {}), lambda a: "see https://slurm.schedmd.com/x.html#A.")
    llm = ScriptedLLM(_call("t"), ChatReply("Done."))

    assert run_agent("q", llm, [tool]).sources == ("https://slurm.schedmd.com/x.html#A",)


def test_answer_without_tools_has_no_sources() -> None:
    assert run_agent("q", ScriptedLLM(ChatReply("Hi.")), [_echo_tool()]).sources == ()


def test_system_prompt_hides_tool_names_and_keeps_every_directive() -> None:
    assert "Never mention the tools" in SYSTEM_PROMPT
    assert "keep every #SBATCH directive" in SYSTEM_PROMPT
    assert "start from that script" in SYSTEM_PROMPT


# Seen live (2 of 3 runs): after a long tool output the model returns that
# output verbatim, wrapped in Qwen's <tool_response> tags, as its answer.
ECHO_NOTE = "The model did not write an answer. What the checks found:"


def test_answer_that_echoes_tool_output_in_tags_is_replaced_by_a_clear_note() -> None:
    llm = ScriptedLLM(
        _call("echo", text="hi"), ChatReply("<tool_response>\necho: hi\n</tool_response>")
    )

    result = run_agent("q", llm, [_echo_tool()])

    assert result.text == f"{ECHO_NOTE}\n\necho: hi"


def test_answer_identical_to_the_tool_output_is_replaced_too() -> None:
    llm = ScriptedLLM(_call("echo", text="hi"), ChatReply("echo: hi"))

    assert run_agent("q", llm, [_echo_tool()]).text == f"{ECHO_NOTE}\n\necho: hi"


def test_answer_that_quotes_part_of_a_tool_output_is_kept() -> None:
    llm = ScriptedLLM(_call("echo", text="hi"), ChatReply("The tool said: echo: hi. All good."))

    assert run_agent("q", llm, [_echo_tool()]).text == "The tool said: echo: hi. All good."
