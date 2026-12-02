from collections.abc import Iterable, Sequence
from pathlib import Path

from slurmsage.adapters.fastembed_reranker import DEFAULT_RERANK_MODEL, FastembedReranker
from slurmsage.domain.ports import Reranker


class FakeCrossEncoder:
    def rerank(self, query: str, documents: Sequence[str]) -> Iterable[float]:
        return (float(len(d)) for d in documents)


def test_loads_the_model_lazily_once_and_returns_one_score_per_text(tmp_path: Path) -> None:
    loads: list[tuple[str, Path]] = []

    def factory(model_name: str, cache_dir: Path) -> FakeCrossEncoder:
        loads.append((model_name, cache_dir))
        return FakeCrossEncoder()

    reranker = FastembedReranker(cache_dir=tmp_path, encoder_factory=factory)
    assert loads == []

    assert reranker.score("q", ["a", "bbb"]) == [1.0, 3.0]
    assert reranker.score("q", ["cc"]) == [2.0]
    assert loads == [(DEFAULT_RERANK_MODEL, tmp_path)]


def test_no_texts_need_no_model(tmp_path: Path) -> None:
    def factory(model_name: str, cache_dir: Path) -> FakeCrossEncoder:
        raise AssertionError("model should not load")

    assert FastembedReranker(cache_dir=tmp_path, encoder_factory=factory).score("q", []) == []


def test_implements_the_reranker_port(tmp_path: Path) -> None:
    assert isinstance(FastembedReranker(cache_dir=tmp_path), Reranker)
