import pytest

from slurmsage.domain.models import Chunk, ScoredChunk
from slurmsage.retrieval.hybrid import RRF_K, Retriever, rrf_fuse


def _scored(*ids: str) -> list[ScoredChunk]:
    return [ScoredChunk(Chunk(i, f"https://x/{i}", "doc", "", i), score=9.0) for i in ids]


def _ids(results: list[ScoredChunk]) -> list[str]:
    return [r.chunk.chunk_id for r in results]


def test_rrf_scores_are_the_sum_of_reciprocal_ranks() -> None:
    fused = rrf_fuse([_scored("a", "b"), _scored("b", "c")])

    scores = {r.chunk.chunk_id: r.score for r in fused}
    assert scores["b"] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert scores["a"] == pytest.approx(1 / (RRF_K + 1))
    assert scores["c"] == pytest.approx(1 / (RRF_K + 2))


def test_chunk_found_by_both_rankings_comes_first() -> None:
    fused = rrf_fuse([_scored("a", "b", "c"), _scored("d", "e", "b")])

    assert _ids(fused)[0] == "b"
    assert sorted(_ids(fused)) == ["a", "b", "c", "d", "e"]


def test_ties_keep_a_deterministic_order() -> None:
    assert _ids(rrf_fuse([_scored("a"), _scored("b")])) == ["a", "b"]


def test_empty_rankings_fuse_to_nothing() -> None:
    assert rrf_fuse([[], []]) == []


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


class FakeStore:
    def __init__(self) -> None:
        self.requested: list[tuple[str, int]] = []

    def search(self, query_vector, k):
        self.requested.append(("dense", k))
        return _scored("a", "b", "c")[:k]

    def keyword_search(self, query, k):
        self.requested.append(("keyword", k))
        return _scored("c", "d")[:k]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("dense", ["a", "b"]), ("keyword", ["c", "d"]), ("hybrid", ["c", "a"])],
)
def test_retriever_modes(mode: str, expected: list[str]) -> None:
    retriever = Retriever(FakeEmbedder(), FakeStore(), mode=mode)

    assert _ids(retriever.retrieve("q", k=2)) == expected


def test_hybrid_fetches_more_candidates_than_k_from_each_ranking() -> None:
    store = FakeStore()

    Retriever(FakeEmbedder(), store, mode="hybrid", candidates=20).retrieve("q", k=3)

    assert store.requested == [("dense", 20), ("keyword", 20)]


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown retrieval mode 'fuzzy'"):
        Retriever(FakeEmbedder(), FakeStore(), mode="fuzzy")


class ReverseAlphabetReranker:
    """Fake reranker: scores texts so that later letters rank first."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        return [float(ord(t[-1])) for t in texts]


def test_reranker_reorders_candidates_and_keeps_its_scores() -> None:
    retriever = Retriever(FakeEmbedder(), FakeStore(), reranker=ReverseAlphabetReranker())

    results = retriever.retrieve("q", k=2)

    assert _ids(results) == ["c", "b"]
    assert [r.score for r in results] == [float(ord("c")), float(ord("b"))]


def test_reranker_scores_more_candidates_than_k_using_their_embedding_text() -> None:
    store = FakeStore()
    reranker = ReverseAlphabetReranker()

    Retriever(FakeEmbedder(), store, reranker=reranker, candidates=20).retrieve("q", k=1)

    assert store.requested == [("dense", 20)]
    chunks = _scored("a", "b", "c")
    assert reranker.calls == [("q", [c.chunk.embedding_text for c in chunks])]


def test_reranker_applies_after_hybrid_fusion() -> None:
    store = FakeStore()

    results = Retriever(
        FakeEmbedder(), store, mode="hybrid", reranker=ReverseAlphabetReranker(), candidates=20
    ).retrieve("q", k=2)

    assert store.requested == [("dense", 20), ("keyword", 20)]
    assert _ids(results) == ["d", "c"]


def test_label_names_the_mode_and_whether_results_are_reranked() -> None:
    assert Retriever(FakeEmbedder(), FakeStore(), mode="hybrid").label == "hybrid"
    reranked = Retriever(FakeEmbedder(), FakeStore(), reranker=ReverseAlphabetReranker())
    assert reranked.label == "dense+rerank"


def test_label_reports_a_reranker_even_if_it_is_falsy() -> None:
    class EmptyLookingReranker(ReverseAlphabetReranker):
        def __len__(self) -> int:
            return 0

    retriever = Retriever(FakeEmbedder(), FakeStore(), reranker=EmptyLookingReranker())

    assert retriever.label == "dense+rerank"
    assert _ids(retriever.retrieve("q", k=1)) == ["c"]
