import json
from pathlib import Path

import pytest

from slurmsage.domain.models import Answer, Chunk
from slurmsage.evaluation.answers import AnswerCase, evaluate_answers, load_answer_cases

SRC = Chunk("s", "https://slurm.schedmd.com/sbatch.html", "sbatch", "", "--mem=<size>")


def _grounded(text: str) -> Answer:
    return Answer(text=text, found=True, cited=(SRC,), retrieved=(SRC,))


def _uncited(text: str) -> Answer:
    return Answer(text=text, found=True, cited=(), retrieved=(SRC,))


def _refusal() -> Answer:
    return Answer(text="not found", found=False, cited=(), retrieved=(SRC,))


def _report(cases, answers: dict[str, Answer]):
    ticks = iter(range(100))
    return evaluate_answers(cases, answers.__getitem__, clock=lambda: float(next(ticks)))


MEM = AnswerCase("mem", "more memory?", "answer", ("--mem",))
GPU = AnswerCase("gpu", "a gpu?", "answer", ("--gpus|--gres",))
FRANCE = AnswerCase("france", "capital of France?", "refuse", ())


def test_grounded_answer_mentioning_the_key_facts_passes() -> None:
    [result] = _report([MEM], {"more memory?": _grounded("Use --mem=10G [1].")}).results

    assert result.passed
    assert result.failure is None


def test_alternatives_in_a_key_fact_are_separated_by_a_pipe() -> None:
    [result] = _report([GPU], {"a gpu?": _grounded("Use --GRES=gpu:1 [1].")}).results

    assert result.passed


@pytest.mark.parametrize(
    ("answer", "failure"),
    [
        (_uncited("Use --mem=10G."), "ungrounded"),
        (_grounded("Use more RAM [1]."), "missing: --mem"),
        (_refusal(), "over-refusal"),
        (
            Answer("Use --mem [1][4].", True, (SRC,), (SRC,), invalid_citations=(4,)),
            "invented citations: [4]",
        ),
    ],
)
def test_answer_case_failures_are_explained(answer: Answer, failure: str) -> None:
    [result] = _report([MEM], {"more memory?": answer}).results

    assert not result.passed
    assert result.failure == failure


def test_refuse_case_passes_only_when_the_model_refuses() -> None:
    report = _report([FRANCE], {"capital of France?": _refusal()})
    assert report.results[0].passed

    report = _report([FRANCE], {"capital of France?": _uncited("Paris.")})
    assert report.results[0].failure == "answered an out-of-scope question"


def test_report_metrics() -> None:
    cases = [MEM, GPU, FRANCE]
    answers = {
        "more memory?": _grounded("Use --mem [1]."),  # pass
        "a gpu?": _uncited("Use --gpus."),  # ungrounded but mentions the fact
        "capital of France?": _uncited("Paris."),  # should have refused
    }

    report = _report(cases, answers)

    assert report.pass_rate == pytest.approx(1 / 3)
    assert report.grounded_rate == pytest.approx(1 / 2)
    assert report.correct_rate == pytest.approx(2 / 2)
    assert report.over_refusal_rate == 0.0
    assert report.refusal_rate == 0.0
    assert report.mean_seconds == pytest.approx(1.0)


def test_load_answer_cases_reads_jsonl_and_validates(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    rows = [
        {"id": "mem", "question": "more memory?", "expect": "answer", "must_mention": ["--mem"]},
        {"id": "france", "question": "capital?", "expect": "refuse"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    assert load_answer_cases(path) == [
        AnswerCase("mem", "more memory?", "answer", ("--mem",)),
        AnswerCase("france", "capital?", "refuse", ()),
    ]


def test_load_answer_cases_rejects_unknown_expectations(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    path.write_text(json.dumps({"id": "x", "question": "q", "expect": "maybe"}) + "\n")

    with pytest.raises(ValueError, match="case 'x': expect must be 'answer' or 'refuse'"):
        load_answer_cases(path)


def test_shipped_answer_dataset_is_valid() -> None:
    cases = load_answer_cases(Path(__file__).parents[2] / "evals" / "answers.jsonl")

    assert sum(c.expect == "answer" for c in cases) >= 10
    assert sum(c.expect == "refuse" for c in cases) >= 4
    assert all(c.must_mention for c in cases if c.expect == "answer")
