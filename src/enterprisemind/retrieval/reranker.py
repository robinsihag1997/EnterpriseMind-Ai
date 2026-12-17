"""Cross-encoder reranking (ms-marco-MiniLM-L6-v2 via Sentence Transformers).

A bi-encoder (the embedding model) encodes the question and each passage separately. A
cross-encoder reads the question and one passage together, so it judges relevance more
accurately but is too slow for the whole index. It therefore only re-orders the top hybrid
candidates. ``rerank_documents`` is the algorithm; ``CrossEncoderScorer`` loads the local model.
"""

from collections.abc import Callable, Sequence
import math
import time
from typing import TYPE_CHECKING, Literal, Protocol

from safetensors import SafetensorError

from enterprisemind.core.config import RerankerSettings
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.retrieval.models import RankedChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

# Missing, damaged or unsupported model files and device failures. Programming errors such as
# TypeError are left out on purpose, so they are never hidden behind the hybrid fallback.
LOAD_FAILURES = (OSError, RuntimeError, ImportError, ValueError, SafetensorError)
PREDICT_FAILURES = (OSError, RuntimeError)


class RerankerError(RuntimeError):
    """Typed operational failure; callers may explicitly report degraded retrieval."""

    def __init__(self, message: str, *,
                 stage: Literal["configuration", "load", "predict", "score_validation", "unknown"] = "unknown") -> None:
        super().__init__(message)
        self.stage = stage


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
        """Load the cross-encoder once, from the local cache only, at the pinned revision.

        Nothing is downloaded and no remote code runs. Raises RerankerError when the model is missing.
        """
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
        except StorageError:
            raise
        except LOAD_FAILURES as error:
            raise RerankerError(
                f"Cannot load local reranker {self.settings.name}@{self.settings.revision} "
                f"on {self.settings.device}; provision the exact model first: {error}", stage="load") from error
        finally:
            self.load_seconds = time.perf_counter() - started
        return self._model

    def score_pairs(self, pairs: list[tuple[str, str]]) -> Sequence[float]:
        """Score (question, passage) pairs; a higher raw score means a more relevant passage."""
        if not pairs:
            return []
        model = self._load_model()
        try:
            from torch.nn import Identity
            scores = model.predict(pairs, batch_size=self.settings.batch_size, show_progress_bar=False,
                                   activation_fn=Identity(), convert_to_numpy=True)
            return scores.tolist()
        except StorageError:
            raise
        except PREDICT_FAILURES as error:
            raise RerankerError(f"Cross-encoder scoring failed: {error}", stage="predict") from error


def rerank_documents(question: str, candidates: list[RankedChunk], scorer: PairScorer) -> list[RankedChunk]:
    """Return all candidates sorted by cross-encoder score; the caller keeps the top K.

    Every earlier stage score is kept on each passage for diagnostics.
    """
    if not candidates:
        return []
    # 1. Create (question, passage) pairs.
    pairs = [(question, candidate.text) for candidate in candidates]
    # 2. Predict one relevance score per pair (a raw logit: higher means more relevant).
    scores = list(scorer.score_pairs(pairs))
    if len(scores) != len(candidates):
        raise RerankerError(f"Reranker returned {len(scores)} scores for {len(candidates)} candidates", stage="score_validation")
    ranked = []
    for candidate, value in zip(candidates, scores):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RerankerError("Reranker returned a non-finite or non-numeric scalar score", stage="score_validation")
        ranked.append(candidate.model_copy(update={"reranker_score": float(value)}))
    # 3. Sort by score, best first; equal scores are ordered by chunk ID (deterministic).
    #    Step 4, keeping the top K, happens in RetrievalPipeline (``final_context_chunks``).
    return sorted(ranked, key=lambda hit: (-hit.reranker_score, hit.chunk_id))
