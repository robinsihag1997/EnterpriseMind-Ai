"""Sentence Transformers cross-encoder adapter and provider-independent reranking."""

from collections.abc import Callable, Sequence
import math
import time
from typing import TYPE_CHECKING, Protocol

from enterprisemind.core.config import RerankerSettings
from .models import RankedChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class RerankerError(RuntimeError):
    """The requested reranked mode cannot run; never silently downgrade."""


class PairScorer(Protocol):
    """Allows offline tests to score pairs without importing or loading a model."""

    def score_pairs(self, pairs: list[tuple[str, str]]) -> Sequence[float]: ...


class CrossEncoderScorer:
    """Lazy, once-per-instance local model. Own one instance per application lifecycle."""

    def __init__(self, settings: RerankerSettings, *, model_loader: Callable | None = None) -> None:
        self.settings = settings
        self._model_loader = model_loader
        self._model = None
        self.load_seconds = 0.0

    @property
    def details(self) -> dict[str, str | int]:
        return {"model": self.settings.name, "revision": self.settings.revision,
                "device": self.settings.device, "batch_size": self.settings.batch_size,
                "max_length": self.settings.max_length, "score_type": "raw_logit"}

    def _load_model(self) -> "CrossEncoder":
        if self._model is not None:
            return self._model
        started = time.perf_counter()
        try:
            if self._model_loader is None:
                from sentence_transformers import CrossEncoder
                loader = CrossEncoder
            else:
                loader = self._model_loader
            self._model = loader(self.settings.name, revision=self.settings.revision,
                                 device=self.settings.device, local_files_only=True,
                                 trust_remote_code=False, max_length=self.settings.max_length,
                                 token=False)
        except Exception as error:
            raise RerankerError(
                f"Cannot load local reranker {self.settings.name}@{self.settings.revision} "
                f"on {self.settings.device}; provision the exact model first: {error}") from error
        finally:
            self.load_seconds = time.perf_counter() - started
        return self._model

    def score_pairs(self, pairs: list[tuple[str, str]]) -> Sequence[float]:
        if not pairs:
            return []
        model = self._load_model()
        try:
            from torch.nn import Identity
            scores = model.predict(pairs, batch_size=self.settings.batch_size, show_progress_bar=False,
                                   activation_fn=Identity(), convert_to_numpy=True)
            return scores.tolist()
        except Exception as error:
            raise RerankerError(f"Cross-encoder scoring failed: {error}") from error


def rerank(question: str, candidates: list[RankedChunk], scorer: PairScorer) -> list[RankedChunk]:
    """Score every candidate once; preserve evidence and all earlier stage scores."""
    if not candidates:
        return []
    pairs = [(question, candidate.text) for candidate in candidates]
    try:
        scores = list(scorer.score_pairs(pairs))
    except RerankerError:
        raise
    except Exception as error:
        raise RerankerError(f"Pair scorer failed: {error}") from error
    if len(scores) != len(candidates):
        raise RerankerError(f"Reranker returned {len(scores)} scores for {len(candidates)} candidates")
    ranked = []
    for candidate, value in zip(candidates, scores):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RerankerError("Reranker returned a non-finite or non-numeric scalar score")
        ranked.append(candidate.model_copy(update={"reranker_score": float(value)}))
    return sorted(ranked, key=lambda hit: (-hit.reranker_score, hit.chunk_id))
