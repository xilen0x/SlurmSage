"""`Reranker` adapter backed by a local fastembed cross-encoder (ONNX, CPU)."""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Protocol

# Smallest model that scored best on evals/retrieval.jsonl (see README): ~80 MB.
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class RerankerUnavailableError(RuntimeError):
    """The cross-encoder model could not be downloaded or loaded."""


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
            self._encoder = self._load()
        return [float(s) for s in self._encoder.rerank(query, list(texts))]

    def _load(self) -> CrossEncoder:
        try:
            return self._factory(self._model_name, self._cache_dir)
        except Exception as exc:
            # Download, import and ONNX failures all surface here; they are
            # environment problems, so report them like an unreachable Ollama.
            raise RerankerUnavailableError(
                f"Cannot load the reranker model {self._model_name}: {str(exc).rstrip('.')}. "
                "The first --rerank run downloads it, so check your network "
                "connection, or run the command without --rerank."
            ) from exc
