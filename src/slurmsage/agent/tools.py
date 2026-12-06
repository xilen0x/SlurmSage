"""The agent's tools: text in, compact text out.

Outputs are kept short on purpose: each one is fed back into the model's
prompt, and on a CPU every extra character costs prefill time.
"""

from collections.abc import Callable

from slurmsage.agent.job_script import check_job_script
from slurmsage.agent.job_status import explain_job
from slurmsage.agent.loop import Tool
from slurmsage.domain.models import ScoredChunk, ToolSpec

Retrieve = Callable[[str, int], list[ScoredChunk]]

SEARCH_K = 3
_SNIPPET_CHARS = 500


def default_tools(retrieve: Retrieve) -> list[Tool]:
    return [
        _text_tool(
            "explain_job",
            "Explain the state of SLURM jobs, and why a pending job is waiting, from pasted "
            "`squeue` or `scontrol show job` output.",
            "text",
            "The squeue or scontrol output, exactly as pasted by the user.",
            explain_job,
        ),
        _text_tool(
            "check_job_script",
            "Check an sbatch job script for unknown #SBATCH options, invalid --time, --mem or "
            "--gres values, and directives sbatch would ignore.",
            "script",
            "The whole job script, including its #SBATCH lines.",
            check_job_script,
        ),
        _text_tool(
            "search_docs",
            "Search the official SLURM documentation. Returns numbered excerpts with URLs.",
            "query",
            "What to look up, e.g. 'how to request a GPU'.",
            lambda query: _search(retrieve, query),
        ),
    ]


def _text_tool(
    name: str, description: str, arg: str, arg_description: str, run: Callable[[str], str]
) -> Tool:
    def call(arguments: dict) -> str:
        value = arguments.get(arg)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing argument {arg!r}")
        return run(value)

    parameters = {
        "type": "object",
        "properties": {arg: {"type": "string", "description": arg_description}},
        "required": [arg],
    }
    return Tool(ToolSpec(name, description, parameters), call)


def _search(retrieve: Retrieve, query: str) -> str:
    results = retrieve(query, SEARCH_K)
    if not results:
        return "No matching documentation found."
    return "\n\n".join(
        f"[{n}] {r.chunk.location} — {r.chunk.source_url}\n{r.chunk.text[:_SNIPPET_CHARS]}"
        for n, r in enumerate(results, start=1)
    )
