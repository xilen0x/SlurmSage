from collections.abc import Sequence
from pathlib import Path

import pytest

from slurmsage.adapters.ollama_embedder import OllamaUnavailableError
from slurmsage.adapters.sqlite_store import SqliteVecStore
from slurmsage.api.cli import Services, main
from slurmsage.domain.ports import Vector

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


def _run(argv: list[str], tmp_path: Path, embedder: KeywordEmbedder) -> int:
    def factory(data_dir: Path) -> Services:
        assert data_dir == tmp_path
        return Services(
            fetch=PAGES.__getitem__,
            embedder=embedder,
            store=SqliteVecStore(data_dir / "index.sqlite3", embedding_model="fake"),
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

    _run(["eval", "--cases", str(cases), "--mode", "hybrid"], tmp_path, embedder)
    hybrid_out = capsys.readouterr().out
    _run(["eval", "--cases", str(cases)], tmp_path, embedder)
    default_out = capsys.readouterr().out

    assert "mode=hybrid" in hybrid_out
    assert "mode=dense" in default_out


def test_missing_command_shows_usage(tmp_path, embedder, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        _run([], tmp_path, embedder)

    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err
