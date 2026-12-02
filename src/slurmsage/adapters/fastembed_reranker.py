"""`Reranker` adapter backed by a local fastembed cross-encoder (ONNX, CPU)."""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Protocol

# Smallest model that scored best on evals/retrieval.jsonl (see README): ~80 MB.
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class CrossEncoder(Protocol):
    def rerank(self, query: str, documents: Sequence[str]) -> Iterable[float]: ...


EncoderFactory = Callable[[str, Path], CrossEncoder]


def _fastembed_encoder(model_name: str, cache_dir: Path) -> CrossEncoder:
    # Imported here so commands that never rerank do not pay for loading onnxruntime.
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir))


class FastembedReranker:
    """Score query/text pairs with a cross-encoder.

    The model is downloaded to `cache_dir` and loaded on the first call, so
    building this adapter is free when reranking is not requested.
    """

    def __init__(
        self,
        *,
        cache_dir: Path,
        model_name: str = DEFAULT_RERANK_MODEL,
        encoder_factory: EncoderFactory = _fastembed_encoder,
    ) -> None:
        self._cache_dir = cache_dir
        self._model_name = model_name
        self._factory = encoder_factory
        self._encoder: CrossEncoder | None = None

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        if self._encoder is None:
            self._encoder = self._factory(self._model_name, self._cache_dir)
        return [float(s) for s in self._encoder.rerank(query, list(texts))]
