import json
from pathlib import Path

import pytest

from slurmsage.domain.models import Chunk, ScoredChunk
from slurmsage.evaluation.retrieval import Criterion, EvalCase, evaluate, load_cases

ARRAY = Chunk("a", "https://slurm.schedmd.com/job_array.html#overview", "Job Array", "", "arrays")
MEM = Chunk("m", "https://slurm.schedmd.com/sbatch.html#OPTIONS", "sbatch", "", "--mem=<size>")
OTHER = Chunk("o", "https://slurm.schedmd.com/heterogeneous_jobs.html", "Het", "", "het jobs")


def _retriever(ranking: dict[str, list[Chunk]]):
    def retrieve(question: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(c, 1.0) for c in ranking[question][:k]]

    return retrieve


def test_criterion_matches_by_url_prefix_and_or_text() -> None:
    assert Criterion(url_prefix="https://slurm.schedmd.com/job_array.html").matches(ARRAY)
    assert Criterion(text_contains="--mem=<size>").matches(MEM)
    assert not Criterion(url_prefix="https://slurm.schedmd.com/sbatch", text_contains="x").matches(
        MEM
    )


def test_text_criterion_also_matches_the_section_label() -> None:
    # One chunk per man-page option: the option name lives in the section label.
    option = Chunk(
        "n",
        "https://slurm.schedmd.com/sbatch.html#OPT_ntasks",
        "sbatch",
        "OPTIONS > -n, --ntasks=<number>",
        "Advises Slurm about the number of tasks.",
    )

    assert Criterion(text_contains="--ntasks=<number>").matches(option)
    assert Criterion(text_contains="number of tasks").matches(option)
    assert not Criterion(text_contains="--nodes").matches(option)


def test_criterion_needs_at_least_one_condition() -> None:
    with pytest.raises(ValueError, match="url_prefix or text_contains"):
        Criterion()


def test_report_computes_hit_rate_and_mrr() -> None:
    cases = [
        EvalCase("arrays", "many jobs?", (Criterion(url_prefix=ARRAY.source_url),)),
        EvalCase("mem", "more memory?", (Criterion(text_contains="--mem=<size>"),)),
        EvalCase("miss", "unknown?", (Criterion(text_contains="nowhere"),)),
    ]
    retrieve = _retriever(
        {
            "many jobs?": [ARRAY, OTHER],  # relevant at rank 1
            "more memory?": [OTHER, MEM],  # relevant at rank 2
            "unknown?": [OTHER, ARRAY],  # not found
        }
    )

    report = evaluate(cases, retrieve, k=2)

    assert [r.rank for r in report.results] == [1, 2, None]
    assert report.hit_rate == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx((1 + 0.5 + 0) / 3)


def test_relevant_chunk_beyond_k_counts_as_a_miss() -> None:
    case = EvalCase("mem", "more memory?", (Criterion(text_contains="--mem=<size>"),))

    report = evaluate([case], _retriever({"more memory?": [OTHER, MEM]}), k=1)

    assert report.results[0].rank is None
    assert report.hit_rate == 0.0


def test_any_of_several_criteria_makes_a_chunk_relevant() -> None:
    case = EvalCase(
        "mem",
        "more memory?",
        (Criterion(text_contains="--mem-per-cpu"), Criterion(text_contains="--mem=<size>")),
    )

    report = evaluate([case], _retriever({"more memory?": [MEM]}), k=1)

    assert report.results[0].rank == 1


def test_load_cases_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "mem",
                "question": "more memory?",
                "relevant": [{"text_contains": "--mem=<size>"}, {"url_prefix": "https://x"}],
            }
        )
        + "\n\n"
    )

    assert load_cases(path) == [
        EvalCase(
            "mem",
            "more memory?",
            (Criterion(text_contains="--mem=<size>"), Criterion(url_prefix="https://x")),
        )
    ]


def test_load_cases_rejects_duplicate_ids(tmp_path: Path) -> None:
    line = json.dumps({"id": "x", "question": "q", "relevant": [{"url_prefix": "u"}]})
    path = tmp_path / "cases.jsonl"
    path.write_text(f"{line}\n{line}\n")

    with pytest.raises(ValueError, match="duplicate case id 'x'"):
        load_cases(path)


def test_load_cases_rejects_case_without_relevant_criteria(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"id": "x", "question": "q", "relevant": []}) + "\n")

    with pytest.raises(ValueError, match="case 'x' has no relevant criteria"):
        load_cases(path)


def test_shipped_dataset_is_valid() -> None:
    cases = load_cases(Path(__file__).parents[2] / "evals" / "retrieval.jsonl")

    assert len(cases) >= 10
