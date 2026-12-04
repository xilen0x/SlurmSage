from slurmsage.domain.models import Answer, Chunk, ScoredChunk
from slurmsage.generation.answerer import NOT_FOUND, answer_question, stream_answer
from slurmsage.generation.prompt import SYSTEM_PROMPT, build_prompt

ARRAY = Chunk(
    "a", "https://slurm.schedmd.com/job_array.html#overview", "Job Array", "Overview",
    "Job arrays submit many similar jobs with --array.",
)
MEM = Chunk(
    "m", "https://slurm.schedmd.com/sbatch.html#SECTION_OPTIONS", "sbatch", "OPTIONS",
    "--mem=<size> sets the memory per node.",
)


def _results(*chunks: Chunk) -> list[ScoredChunk]:
    return [ScoredChunk(c, 0.7) for c in chunks]


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


def _retrieve(*chunks: Chunk):
    def retrieve(question: str, k: int) -> list[ScoredChunk]:
        return _results(*chunks)[:k]

    return retrieve


# --- prompt ---


def test_prompt_numbers_each_source_with_its_location_and_url() -> None:
    prompt = build_prompt("How do arrays work?", _results(ARRAY, MEM), max_context_chars=10_000)

    assert prompt.system == SYSTEM_PROMPT
    assert "[1] Job Array > Overview (https://slurm.schedmd.com/job_array.html#overview)" in (
        prompt.user
    )
    assert "Job arrays submit many similar jobs with --array." in prompt.user
    assert "[2] sbatch > OPTIONS" in prompt.user
    assert "Question: How do arrays work?" in prompt.user
    assert prompt.sources == (ARRAY, MEM)


def test_prompt_repeats_the_grounding_rule_after_the_question() -> None:
    prompt = build_prompt("How do arrays work?", _results(ARRAY), max_context_chars=10_000)

    after_question = prompt.user.split("Question: How do arrays work?", 1)[1]
    assert "only the sources above" in after_question
    assert "[1]" in after_question
    assert NOT_FOUND in after_question


def test_system_prompt_requires_grounding_citations_and_a_fixed_not_found_reply() -> None:
    assert "only" in SYSTEM_PROMPT.lower()
    assert "[1]" in SYSTEM_PROMPT
    assert NOT_FOUND in SYSTEM_PROMPT


def test_prompt_drops_lowest_ranked_sources_that_exceed_the_budget() -> None:
    prompt = build_prompt("q", _results(ARRAY, MEM), max_context_chars=150)

    assert prompt.sources == (ARRAY,)
    assert "--mem=<size>" not in prompt.user


def test_prompt_always_keeps_the_top_source_even_if_over_budget() -> None:
    prompt = build_prompt("q", _results(ARRAY, MEM), max_context_chars=10)

    assert prompt.sources == (ARRAY,)


# --- answerer ---


def test_answer_keeps_only_the_sources_it_cites() -> None:
    llm = FakeLLM("Use job arrays [1].")

    answer = answer_question("many similar jobs?", _retrieve(ARRAY, MEM), llm, k=5)

    assert answer.text == "Use job arrays [1]."
    assert answer.cited == (ARRAY,)
    assert answer.retrieved == (ARRAY, MEM)
    assert answer.invalid_citations == ()


def test_citations_are_deduplicated_and_ordered_by_number() -> None:
    llm = FakeLLM("Memory [2], arrays [1], again memory [2][1].")

    answer = answer_question("q", _retrieve(ARRAY, MEM), llm, k=5)

    assert answer.cited == (ARRAY, MEM)


def test_citations_to_sources_that_do_not_exist_are_reported() -> None:
    llm = FakeLLM("Arrays [1], and something invented [7].")

    answer = answer_question("q", _retrieve(ARRAY, MEM), llm, k=5)

    assert answer.cited == (ARRAY,)
    assert answer.invalid_citations == (7,)


def test_answer_without_citations_is_not_grounded() -> None:
    answer = answer_question("q", _retrieve(ARRAY), FakeLLM("Use --mem=10G."), k=5)

    assert answer.found is True
    assert answer.cited == ()
    assert answer.grounded is False


def test_answer_with_valid_citations_is_grounded() -> None:
    answer = answer_question("q", _retrieve(ARRAY), FakeLLM("Use arrays [1]."), k=5)

    assert answer.grounded is True


def test_no_retrieved_context_answers_not_found_without_calling_the_llm() -> None:
    llm = FakeLLM("should not be used")

    answer = answer_question("q", _retrieve(), llm, k=5)

    assert answer.text == NOT_FOUND
    assert answer.cited == ()
    assert llm.calls == []


def test_llm_not_found_reply_has_no_sources() -> None:
    answer = answer_question("q", _retrieve(ARRAY), FakeLLM(NOT_FOUND), k=5)

    assert answer.text == NOT_FOUND
    assert answer.cited == ()
    assert answer.found is False


def test_retrieves_k_chunks() -> None:
    llm = FakeLLM("x [1]")

    answer = answer_question("q", _retrieve(ARRAY, MEM), llm, k=1)

    assert answer.retrieved == (ARRAY,)


# --- streaming ---


class FakeStreamingLLM(FakeLLM):
    def stream(self, system: str, user: str):
        self.calls.append((system, user))
        words = self.reply.split(" ")
        yield from (w if i == len(words) - 1 else w + " " for i, w in enumerate(words))


def test_stream_yields_the_pieces_then_the_same_answer_as_answer_question() -> None:
    reply = "Use --array [1] and also [9]."
    retrieve = _retrieve(ARRAY, MEM)

    events = list(stream_answer("many jobs?", retrieve, FakeStreamingLLM(reply)))

    *pieces, final = events
    assert "".join(pieces) == reply
    assert final == answer_question("many jobs?", retrieve, FakeStreamingLLM(reply))
    assert final.cited == (ARRAY,)
    assert final.invalid_citations == (9,)


def test_stream_without_retrieved_context_yields_only_not_found() -> None:
    llm = FakeStreamingLLM("should not be called")

    events = list(stream_answer("anything?", _retrieve(), llm))

    assert events == [Answer(text=NOT_FOUND, found=False, cited=(), retrieved=())]
    assert llm.calls == []
