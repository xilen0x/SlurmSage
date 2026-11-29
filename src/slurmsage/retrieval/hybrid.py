"""Retrieval strategies: dense, keyword (BM25) and hybrid (fused with RRF).

Dense search understands paraphrases ("kill a job" ~ "cancel") but can be
fooled by phrasing; BM25 rewards exact, rare words ("memory", "dependency") but
knows no synonyms. Hybrid fuses both rankings with Reciprocal Rank Fusion:
each ranking contributes 1 / (RRF_K + rank) per chunk. It fuses *ranks*, not
scores, because cosine similarities and BM25 scores live on different scales.
"""

from collections.abc import Sequence

from slurmsage.domain.models import ScoredChunk
from slurmsage.domain.ports import ChunkStore, Embedder

RRF_K = 60  # standard constant from the original RRF paper (Cormack et al., 2009)
MODES = ("dense", "keyword", "hybrid")


def rrf_fuse(rankings: Sequence[Sequence[ScoredChunk]]) -> list[ScoredChunk]:
    scores: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result.chunk.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            chunks.setdefault(chunk_id, result)
    # sorted() is stable: ties keep first-seen order, so results are deterministic.
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    return [ScoredChunk(chunks[i].chunk, score=scores[i]) for i in ordered]


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: ChunkStore,
        *,
        mode: str = "dense",
        candidates: int = 20,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {MODES}")
        self._embedder = embedder
        self._store = store
        self._mode = mode
        self._candidates = candidates

    @property
    def mode(self) -> str:
        return self._mode

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        if self._mode == "dense":
            return self._store.search(self._embedder.embed_query(query), k=k)
        if self._mode == "keyword":
            return self._store.keyword_search(query, k=k)
        # Fuse deeper candidate lists than k: a chunk ranked 8th by both
        # searches can deserve the top spot once they are combined.
        n = max(k, self._candidates)
        dense = self._store.search(self._embedder.embed_query(query), k=n)
        keyword = self._store.keyword_search(query, k=n)
        return rrf_fuse([dense, keyword])[:k]
