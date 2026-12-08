import io
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from slurmsage.adapters.fastembed_reranker import RerankerUnavailableError
from slurmsage.adapters.ollama_embedder import OllamaUnavailableError
from slurmsage.adapters.ollama_llm import DEFAULT_CHAT_MODEL
from slurmsage.adapters.sqlite_store import SqliteVecStore
from slurmsage.api.cli import Services, Settings, main
from slurmsage.domain.models import ChatMessage, ChatReply, ToolCall, ToolSpec
from slurmsage.domain.ports import Reranker, Vector

URLS = ["https://slurm.schedmd.com/job_array.html", "https://slurm.schedmd.com/sbatch.html"]
PAGES = {
    URLS[0]: (
        "<html><head><title>Slurm Workload Manager - Job Array Support</title></head><body>"
        '<div class="section"><h2 id="overview">Overview</h2>'
        "<p>Job arrays submit many similar jobs.</p></div></body></html>"
    ),
    URLS[1]: (
        "<html><head><title>Slurm Workload Manager - sbatch</title></head><body>"
        '<div class="section"><h2 id="opts">OPTIONS</h2>'
        "<p>--mem sets the memory per node.</p></div></body></html>"
    ),
}


class KeywordEmbedder:
    """Fake embedder: one dimension per keyword, so similarity is predictable."""

    KEYWORDS = ("array", "mem")

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._vector(text)

    def _vector(self, text: str) -> Vector:
        return [float(k in text.lower()) + 0.01 for k in self.KEYWORDS]


class DownEmbedder(KeywordEmbedder):
    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        raise OllamaUnavailableError("Cannot reach Ollama. Run: ollama pull nomic-embed-text")

    def embed_query(self, text: str) -> Vector:
        return self.embed_documents([text])[0]


@pytest.fixture
def embedder() -> KeywordEmbedder:
    return KeywordEmbedder()


class FakeLLM:
    def __init__(self, reply: str = "Use job arrays [1].") -> None:
        self.reply = reply

    def complete(self, system: str, user: str) -> str:
        return self.reply


class MemFirstReranker:
    """Fake reranker: ranks chunks that mention --mem first."""

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls += 1
        return [float("--mem" in t) for t in texts]


class KeepOrderReranker:
    """Fake reranker: keeps the first-stage order, so it only proves it was called."""

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls += 1
        return [-float(i) for i in range(len(texts))]


class DownReranker(MemFirstReranker):
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        raise RerankerUnavailableError("Cannot load the reranker model fake: offline")


def _run(
    argv: list[str],
    tmp_path: Path,
    embedder: KeywordEmbedder,
    llm: FakeLLM | None = None,
    seen: list[Settings] | None = None,
    reranker: Reranker | None = None,
) -> int:
    def factory(settings: Settings) -> Services:
        assert settings.data_dir == tmp_path
        if seen is not None:
            seen.append(settings)
        return Services(
            fetch=PAGES.__getitem__,
            embedder=embedder,
            store=SqliteVecStore(settings.data_dir / "index.sqlite3", embedding_model="fake"),
            llm=llm or FakeLLM(),
            reranker=reranker or KeepOrderReranker(),
        )

    return main(["--data-dir", str(tmp_path), *argv], services_factory=factory, sources=URLS)


def test_ingest_indexes_the_corpus_and_reports_stats(tmp_path, embedder, capsys) -> None:
    assert _run(["ingest"], tmp_path, embedder) == 0

    out = capsys.readouterr().out
    assert "2 documents, 2 chunks" in out
    assert "added=2 updated=0 unchanged=0 removed=0" in out


def test_second_ingest_embeds_nothing(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    assert _run(["ingest"], tmp_path, embedder) == 0

    assert "added=0 updated=0 unchanged=2 removed=0" in capsys.readouterr().out
    assert embedder.calls == 1


def test_search_prints_ranked_results_with_citations(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    assert _run(["search", "how to use job arrays", "-k", "1"], tmp_path, embedder) == 0

    out = capsys.readouterr().out
    assert "1. [" in out
    assert "Job Array Support > Overview" in out
    assert "https://slurm.schedmd.com/job_array.html#overview" in out
    assert "Job arrays submit many similar jobs." in out
    assert "sbatch" not in out


def test_search_on_empty_index_tells_how_to_build_it(tmp_path, embedder, capsys) -> None:
    assert _run(["search", "anything"], tmp_path, embedder) == 1

    assert "slurmsage ingest" in capsys.readouterr().err


def test_ollama_down_is_reported_without_a_traceback(tmp_path, capsys) -> None:
    assert _run(["ingest"], tmp_path, DownEmbedder()) == 1

    err = capsys.readouterr().err
    assert err.startswith("error: Cannot reach Ollama")
    assert "Traceback" not in err


def test_eval_prints_each_case_and_the_summary_metrics(tmp_path, embedder, capsys) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        '{"id": "arrays", "question": "many similar jobs with an array",'
        ' "relevant": [{"url_prefix": "https://slurm.schedmd.com/job_array.html"}]}\n'
        '{"id": "gpus", "question": "request a gpu",'
        ' "relevant": [{"text_contains": "--gpus"}]}\n'
    )
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    assert _run(["eval", "--cases", str(cases), "-k", "1"], tmp_path, embedder) == 0

    out = capsys.readouterr().out
    assert "PASS  arrays  rank=1" in out
    assert "MISS  gpus" in out
    assert "hit@1: 0.50  MRR: 0.50  (2 cases)" in out


def test_search_supports_keyword_mode(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    assert _run(["search", "memory per node", "--mode", "keyword"], tmp_path, embedder) == 0

    out = capsys.readouterr().out
    assert "sbatch > OPTIONS" in out
    assert "Job Array" not in out


def test_eval_reports_the_retrieval_mode(tmp_path, embedder, capsys) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        '{"id": "mem", "question": "memory per node", "relevant": [{"text_contains": "--mem"}]}\n'
    )
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    _run(["eval", "--cases", str(cases), "--mode", "dense", "--no-rerank"], tmp_path, embedder)
    dense_out = capsys.readouterr().out
    _run(["eval", "--cases", str(cases)], tmp_path, embedder)
    default_out = capsys.readouterr().out

    assert "mode=dense\n" in dense_out
    assert "mode=hybrid+rerank" in default_out


def test_rerank_flag_reorders_results_and_is_reported(tmp_path, embedder, capsys) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        '{"id": "arrays", "question": "job arrays",'
        ' "relevant": [{"url_prefix": "https://slurm.schedmd.com/job_array.html"}]}\n'
    )
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    mem_first = MemFirstReranker()

    search = ["search", "job arrays", "-k", "1", "--mode", "dense", "--rerank"]
    assert _run(search, tmp_path, embedder, reranker=mem_first) == 0
    search_out = capsys.readouterr().out
    evaluation = ["eval", "--cases", str(cases), "-k", "1", "--mode", "dense", "--rerank"]
    assert _run(evaluation, tmp_path, embedder, reranker=mem_first) == 0
    eval_out = capsys.readouterr().out

    assert "sbatch > OPTIONS" in search_out
    assert "Job Array" not in search_out
    assert "MISS  arrays" in eval_out
    assert "mode=dense+rerank" in eval_out


def test_reranking_is_on_by_default(tmp_path, embedder, capsys) -> None:
    reranker = MemFirstReranker()
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    _run(["search", "job arrays", "-k", "1"], tmp_path, embedder, reranker=reranker)

    assert "sbatch > OPTIONS" in capsys.readouterr().out
    assert reranker.calls == 1


def test_no_rerank_flag_skips_the_reranker(tmp_path, embedder, capsys) -> None:
    reranker = MemFirstReranker()
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    _run(["search", "job arrays", "-k", "1", "--no-rerank"], tmp_path, embedder, reranker=reranker)

    assert "Job Array Support > Overview" in capsys.readouterr().out
    assert reranker.calls == 0


def test_ask_answers_from_the_reranked_sources(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    code = _run(["ask", "job arrays", "-k", "1"], tmp_path, embedder, reranker=MemFirstReranker())

    assert code == 0

    out = capsys.readouterr().out
    assert "Sources:\n[1] sbatch > OPTIONS" in out
    assert "Job Array" not in out


def test_eval_answers_reports_reranked_mode(tmp_path, embedder, capsys) -> None:
    cases = tmp_path / "answers.jsonl"
    cases.write_text('{"id": "france", "question": "capital of France?", "expect": "refuse"}\n')
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    _run(["eval-answers", "--cases", str(cases)], tmp_path, embedder)

    assert "mode=hybrid+rerank" in capsys.readouterr().out


def test_reranker_that_cannot_load_is_reported_without_a_traceback(
    tmp_path, embedder, capsys
) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    code = _run(["search", "job arrays"], tmp_path, embedder, reranker=DownReranker())

    err = capsys.readouterr().err
    assert code == 1
    assert err.startswith("error: Cannot load the reranker model fake")
    assert "Traceback" not in err


def test_ask_prints_the_answer_and_only_the_cited_sources(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    assert _run(["ask", "how to submit many jobs with an array?"], tmp_path, embedder) == 0

    out = capsys.readouterr().out
    assert out.startswith("Use job arrays [1].")
    assert "Sources:\n[1] Job Array Support > Overview" in out
    assert "https://slurm.schedmd.com/job_array.html#overview" in out
    assert "sbatch" not in out


def test_ollama_host_env_selects_the_ollama_server(tmp_path, embedder, monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "host.docker.internal:11434")
    seen: list[Settings] = []

    _run(["ingest"], tmp_path, embedder, seen=seen)

    assert seen[0].ollama_url == "http://host.docker.internal:11434"


def test_ask_with_trace_writes_one_json_line_to_stderr(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    code = _run(["--trace", "ask", "job arrays", "-k", "1"], tmp_path, embedder)

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.startswith("Use job arrays [1].")
    [line] = captured.err.splitlines()
    trace = json.loads(line)
    assert trace["operation"] == "ask"
    assert trace["question"] == "job arrays"
    assert set(trace["stages_ms"]) == {"retrieval", "rerank", "generation"}


def test_ask_without_trace_writes_nothing_to_stderr(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    assert _run(["ask", "job arrays"], tmp_path, embedder) == 0

    assert capsys.readouterr().err == ""


def test_ask_warns_about_invented_citations(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    _run(["ask", "arrays?"], tmp_path, embedder, llm=FakeLLM("Arrays [1] and magic [9]."))

    assert "warning: the answer cites sources that do not exist: [9]" in capsys.readouterr().err


def test_ask_warns_when_the_answer_cites_no_sources(tmp_path, embedder, capsys) -> None:
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    _run(["ask", "memory?"], tmp_path, embedder, llm=FakeLLM("Use --mem=10G."))

    captured = capsys.readouterr()
    assert captured.out.startswith("Use --mem=10G.")
    assert "Sources:" not in captured.out
    assert "warning: the answer cites no sources" in captured.err


def test_ask_not_found_reply_has_no_warning(tmp_path, embedder, capsys) -> None:
    from slurmsage.generation.prompt import NOT_FOUND

    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    _run(["ask", "capital of France?"], tmp_path, embedder, llm=FakeLLM(NOT_FOUND))

    assert capsys.readouterr().err == ""


def test_llm_model_defaults_and_can_be_overridden(tmp_path, embedder, capsys) -> None:
    seen: list[Settings] = []
    _run(["ingest"], tmp_path, embedder, seen=seen)
    _run(["--llm-model", "qwen2.5-coder:7b", "ask", "arrays?"], tmp_path, embedder, seen=seen)

    assert [s.llm_model for s in seen] == [DEFAULT_CHAT_MODEL, "qwen2.5-coder:7b"]


def test_llm_provider_defaults_to_ollama_and_openai_reads_the_environment(
    tmp_path, embedder, monkeypatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-cli")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    seen: list[Settings] = []
    _run(["ingest"], tmp_path, embedder, seen=seen)
    _run(["--llm-provider", "openai", "ask", "arrays?"], tmp_path, embedder, seen=seen)

    assert seen[0].llm_provider == "ollama"
    assert seen[1].llm_provider == "openai"
    assert seen[1].openai_base_url == "https://openrouter.ai/api/v1"
    assert seen[1].openai_api_key == "sk-fake-cli"


def test_openai_provider_without_a_key_fails_cleanly(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    code = main(["--data-dir", str(tmp_path), "--llm-provider", "openai", "ask", "q"])

    err = capsys.readouterr().err
    assert code == 1
    assert err.startswith("error: OPENAI_API_KEY is not set")
    assert "Traceback" not in err


def test_eval_answers_reports_each_case_and_the_summary(tmp_path, embedder, capsys) -> None:
    cases = tmp_path / "answers.jsonl"
    cases.write_text(
        '{"id": "arrays", "question": "many jobs with an array?", "expect": "answer",'
        ' "must_mention": ["array"]}\n'
        '{"id": "france", "question": "capital of France?", "expect": "refuse"}\n'
    )
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    code = _run(["eval-answers", "--cases", str(cases)], tmp_path, embedder)

    out = capsys.readouterr().out
    assert code == 0
    assert "PASS  arrays" in out
    assert "FAIL  france  answered an out-of-scope question" in out
    assert "pass: 0.50" in out
    assert "grounded: 1.00" in out
    assert f"model={DEFAULT_CHAT_MODEL}" in out


def test_ask_on_empty_index_tells_how_to_build_it(tmp_path, embedder, capsys) -> None:
    assert _run(["ask", "anything"], tmp_path, embedder) == 1

    assert "slurmsage ingest" in capsys.readouterr().err


def test_missing_command_shows_usage(tmp_path, embedder, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        _run([], tmp_path, embedder)

    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


# --- agent ---


class ToolLLM(FakeLLM):
    """Calls one tool on its first turn, then answers with that tool's output."""

    def __init__(self, tool: str, arguments: dict) -> None:
        super().__init__()
        self.call = ToolCall(tool, arguments)
        self.seen: list[list[ChatMessage]] = []

    def chat(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ChatReply:
        self.seen.append(list(messages))
        if len(self.seen) == 1:
            return ChatReply("", tool_calls=(self.call,))
        return ChatReply(f"Answer based on: {messages[-1].content}")


def test_agent_runs_a_tool_and_prints_the_answer_and_tools_used(tmp_path, embedder, capsys) -> None:
    llm = ToolLLM("check_job_script", {"script": "#!/bin/bash\n#SBATCH --time=2h\n"})

    code = _run(["agent", "is my script ok?"], tmp_path, embedder, llm=llm)

    assert code == 0
    out = capsys.readouterr().out
    assert "Answer based on: Line 2: invalid --time '2h'" in out
    assert "Sources:\n  https://slurm.schedmd.com/sbatch.html#OPT_time\n" in out
    assert out.rstrip().endswith("Tools used: check_job_script")


def test_agent_appends_the_input_file_to_the_request(tmp_path, embedder, capsys) -> None:
    pasted = tmp_path / "squeue.txt"
    pasted.write_text("JobId=9 JobState=PENDING Reason=Priority\n")
    llm = ToolLLM("explain_job", {"text": "JobId=9 JobState=PENDING Reason=Priority"})

    _run(["agent", "why is it pending?", "--input", str(pasted)], tmp_path, embedder, llm=llm)

    user = llm.seen[0][1]
    assert user.content == "why is it pending?\n\nJobId=9 JobState=PENDING Reason=Priority"


def test_agent_reads_the_input_from_stdin_with_a_dash(
    tmp_path, embedder, capsys, monkeypatch
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("#SBATCH -N 1\n"))
    llm = ToolLLM("check_job_script", {"script": "#SBATCH -N 1"})

    _run(["agent", "check it", "--input", "-"], tmp_path, embedder, llm=llm)

    assert llm.seen[0][1].content == "check it\n\n#SBATCH -N 1"


def test_agent_without_tool_calls_prints_no_tools_line(tmp_path, embedder, capsys) -> None:
    class DirectLLM(FakeLLM):
        def chat(self, messages, tools) -> ChatReply:
            return ChatReply("Use scancel.")

    _run(["agent", "cancel a job?"], tmp_path, embedder, llm=DirectLLM())

    out = capsys.readouterr().out
    assert out == "Use scancel.\n"


# --- eval-agent ---


class AgentEvalLLM(FakeLLM):
    """Per request: pick a tool from the content, then answer with its output."""

    def chat(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ChatReply:
        tool_outputs = [m.content for m in messages if m.role == "tool"]
        if tool_outputs:
            return ChatReply(f"Answer: {tool_outputs[-1]}")
        return ChatReply("", tool_calls=(self._pick(messages[1].content),))

    def _pick(self, user: str) -> ToolCall:
        if "#SBATCH" in user:
            return ToolCall("check_job_script", {"script": user})
        if "JOBID" in user or "JobState" in user:
            return ToolCall("explain_job", {"text": user})
        return ToolCall("search_docs", {"query": user})


class EchoAgentLLM(AgentEvalLLM):
    """Returns the tool output verbatim, which the loop turns into an echo note."""

    def chat(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ChatReply:
        tool_outputs = [m.content for m in messages if m.role == "tool"]
        if tool_outputs:
            return ChatReply(tool_outputs[-1])
        return ChatReply("", tool_calls=(self._pick(messages[1].content),))


def _agent_cases(tmp_path: Path) -> Path:
    cases = tmp_path / "agent.jsonl"
    cases.write_text(
        '{"id": "pending", "request": "why pending?",'
        ' "input": "JOBID ST NODELIST(REASON)\\n1234 PD (Priority)",'
        ' "expect_tools": ["explain_job"], "must_mention": ["Priority"]}\n'
        '{"id": "docs-mem", "request": "how do I set memory per node?",'
        ' "expect_tools": ["search_docs"], "must_mention": ["--mem"]}\n'
        '{"id": "mismatch", "request": "why pending?",'
        ' "input": "JOBID ST NODELIST(REASON)\\n1234 PD (Priority)",'
        ' "expect_tools": ["check_job_script"], "must_mention": ["--time"]}\n'
    )
    return cases


def test_eval_agent_reports_each_case_and_the_summary(tmp_path, embedder, capsys) -> None:
    cases = _agent_cases(tmp_path)
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    code = _run(["eval-agent", "--cases", str(cases)], tmp_path, embedder, llm=AgentEvalLLM())

    out = capsys.readouterr().out
    assert code == 0
    assert "PASS  pending" in out
    assert "PASS  docs-mem" in out
    assert "FAIL  mismatch  did not call: check_job_script" in out
    assert "pass: 0.67" in out
    assert "tool: 0.67" in out
    assert "facts: 0.67" in out
    assert "echo: 0.00" in out
    assert f"model={DEFAULT_CHAT_MODEL} mode=hybrid+rerank" in out


def test_eval_agent_flags_echoed_answers(tmp_path, embedder, capsys) -> None:
    cases = tmp_path / "agent.jsonl"
    cases.write_text(
        '{"id": "pending", "request": "why pending?",'
        ' "input": "JOBID ST NODELIST(REASON)\\n1234 PD (Priority)",'
        ' "expect_tools": ["explain_job"], "must_mention": ["Priority"]}\n'
    )
    _run(["ingest"], tmp_path, embedder)
    capsys.readouterr()

    code = _run(["eval-agent", "--cases", str(cases)], tmp_path, embedder, llm=EchoAgentLLM())

    out = capsys.readouterr().out
    assert code == 0
    assert "PASS  pending  echo" in out
    assert "echo: 1.00" in out


def test_eval_agent_on_empty_index_tells_how_to_build_it(tmp_path, embedder, capsys) -> None:
    assert _run(["eval-agent"], tmp_path, embedder, llm=AgentEvalLLM()) == 1

    assert "slurmsage ingest" in capsys.readouterr().err


def test_help_lists_the_eval_agent_command_without_breaking_the_others(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    out = capsys.readouterr().out
    assert exc.value.code == 0
    for command in ("eval-agent", "eval-answers", "eval", "agent", "ask"):
        assert command in out
