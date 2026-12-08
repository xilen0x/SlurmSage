"""The agent loop: the model decides which tool to run, sees its output, and
answers.

The number of model turns is capped: on a CPU each turn takes minutes. On the
last allowed turn the model is offered no tools, so it has to answer with what
it has gathered.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from slurmsage.domain.models import ChatMessage, ChatReply, ToolCall, ToolSpec
from slurmsage.domain.ports import ToolCallingLLM
from slurmsage.observability import record_stage, traced

DEFAULT_MAX_STEPS = 3

SYSTEM_PROMPT = """\
You are SlurmSage, an assistant for users of HPC clusters that run SLURM.
You cannot run commands on any cluster: you only see what the user pastes.

Use the tools:
- explain_job: when the user pastes squeue or scontrol show job output, or asks why a job is \
pending.
- check_job_script: when the user pastes an sbatch script. When asked to write a script, write it, \
then check it with this tool before answering.
- search_docs: for questions about SLURM commands, options or concepts.

Base your answer on the tool outputs, keep it short, and include the source URLs they give. \
If the tools do not answer the question, say so instead of guessing.
Never mention the tools or their names to the user: they cannot run them.
When you fix a job script, keep every #SBATCH directive: move a misplaced one above \
the first command instead of deleting it. If the check returns the script with the \
directives moved, start from that script and only fix the values it reports."""


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    run: Callable[[dict], str]


@dataclass(frozen=True)
class ToolRun:
    """One tool call the agent made, kept so the user can see how it got there."""

    name: str
    arguments: dict
    output: str


_URL = re.compile(r"https?://[^\s)\]>\"']+")


@dataclass(frozen=True)
class AgentResult:
    text: str
    steps: tuple[ToolRun, ...]

    @property
    def sources(self) -> tuple[str, ...]:
        """URLs the tools cited, in order, without duplicates.

        Taken from the tool outputs, not from the answer: the model often
        leaves them out when it rewrites what the tools found.
        """
        urls = (u.rstrip(".,;:") for step in self.steps for u in _URL.findall(step.output))
        return tuple(dict.fromkeys(urls))


def run_agent(
    request: str,
    llm: ToolCallingLLM,
    tools: Sequence[Tool],
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> AgentResult:
    with traced("agent", question=request, outcome={"steps": None}) as trace:
        result = _run_agent(request, llm, tools, max_steps)
        trace.set(steps=[s.name for s in result.steps])
        return result


def _run_agent(
    request: str, llm: ToolCallingLLM, tools: Sequence[Tool], max_steps: int
) -> AgentResult:
    by_name = {t.spec.name: t for t in tools}
    specs = [t.spec for t in tools]
    messages = [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", request)]
    steps: list[ToolRun] = []

    for turn in range(1, max_steps + 1):
        offered = specs if turn < max_steps else []
        with record_stage("generation"):
            reply = llm.chat(messages, offered)
        reply = _with_text_tool_call(reply, {s.name for s in offered})
        if not reply.tool_calls:
            return AgentResult(text=_unless_echo(reply.content, steps), steps=tuple(steps))
        messages.append(ChatMessage("assistant", reply.content, tool_calls=reply.tool_calls))
        for call in reply.tool_calls:
            with record_stage("tools"):
                output = _run(by_name, call.name, call.arguments)
            steps.append(ToolRun(call.name, call.arguments, output))
            messages.append(ChatMessage("tool", output, tool_name=call.name))

    # Only reached if the model asks for tools even when offered none.
    return AgentResult(text=reply.content, steps=tuple(steps))


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _with_text_tool_call(reply: ChatReply, tool_names: set[str]) -> ChatReply:
    """Recover a tool call the model wrote as JSON text instead of a real call.

    Seen with qwen2.5-coder:7b through Ollama: `{"name": ..., "arguments": ...}`
    arrives in the content and `tool_calls` is empty. Only a JSON object naming
    an offered tool counts; anything else stays the answer.
    """
    if reply.tool_calls or not reply.content:
        return reply
    text = reply.content.strip()
    if fenced := _FENCE.match(text):
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return reply
    if not isinstance(data, dict) or data.get("name") not in tool_names:
        return reply
    arguments = data.get("arguments")
    call = ToolCall(data["name"], arguments if isinstance(arguments, dict) else {})
    return ChatReply(content="", tool_calls=(call,))


ECHO_NOTE = "The model did not write an answer. What the checks found:"
_TOOL_RESPONSE_TAGS = re.compile(r"</?tool_response>")


def _unless_echo(text: str, steps: list[ToolRun]) -> str:
    """Replace an "answer" that only repeats a tool output with a clear note.

    Seen with qwen2.5-coder:7b: after a long tool output it returns that output
    verbatim, wrapped in the <tool_response> tags of its chat template. The
    content is right (it comes from the tool) but it is not an answer.
    """
    bare = _TOOL_RESPONSE_TAGS.sub("", text).strip()
    if any(bare == step.output.strip() for step in steps):
        return f"{ECHO_NOTE}\n\n{bare}"
    return text


def _run(by_name: dict[str, Tool], name: str, arguments: dict) -> str:
    """Run a tool; failures go back to the model as text so it can recover."""
    tool = by_name.get(name)
    if tool is None:
        return f"error: unknown tool {name!r}. Available: {', '.join(by_name)}"
    try:
        return tool.run(arguments)
    except ValueError as exc:
        return f"error: {exc}"
