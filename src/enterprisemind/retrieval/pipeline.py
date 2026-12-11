"""Deterministic retrieval: validate, pin once, retrieve, fuse, optionally rerank."""

import time

from enterprisemind.core.config import IndexSettings, RetrievalSettings
from enterprisemind.embeddings.base import EmbeddingProvider
from enterprisemind.pipelines.indexing import PinnedIndex, open_active_index
from enterprisemind.storage.sqlite_utils import StorageError
from enterprisemind.storage.vector_store import chunk_metadata
from .fusion import reciprocal_rank_fusion
from .keyword import KeywordIndexCache
from .models import RankedChunk, RetrievalMode, RetrievalResult
from .reranker import CrossEncoderScorer, PairScorer, RerankerError, rerank
from .semantic import semantic_search


def validate_question(question: str) -> str:
    """Reject invalid queries before opening storage or resolving a model."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonempty string")
    return question.strip()


def _verify_evidence(hits: list[RankedChunk], expected: dict[str, RankedChunk]) -> None:
    """Refuse vector records that differ from this generation's published manifest."""
    for hit in hits:
        chunk = expected.get(hit.chunk_id)
        if chunk is None or hit.text != chunk.text or hit.metadata != chunk.metadata:
            raise StorageError("Retrieved evidence differs from the pinned published manifest")


class RetrievalPipeline:
    """Reuse one provider, keyword cache and optional scorer across sequential requests."""

    def __init__(self, index_settings: IndexSettings, settings: RetrievalSettings,
                 provider: EmbeddingProvider, *, scorer: PairScorer | None = None) -> None:
        self.index_settings = index_settings
        self.settings = settings
        self.provider = provider
        self.scorer = scorer
        self.keyword_cache = KeywordIndexCache()

    def retrieve(self, question: str, mode: RetrievalMode = "reranked", *,
                 pinned: PinnedIndex | None = None) -> RetrievalResult:
        """Return final context plus stage traces, all bound to one generation."""
        started = time.perf_counter()
        question = validate_question(question)
        if mode not in ("baseline", "hybrid", "reranked"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if mode == "reranked" and self.scorer is None:
            raise RerankerError("Reranked mode requires a configured pair scorer")
        if pinned is None:
            pinned = open_active_index(self.index_settings)
        timings = {"pin": time.perf_counter() - started}
        tick = time.perf_counter()
        semantic = semantic_search(self.index_settings, self.provider, pinned, question, self.settings.semantic_top_k)
        expected = {}
        for chunk in pinned.active.manifest.all_chunks():
            expected[chunk.chunk_id] = RankedChunk(chunk_id=chunk.chunk_id, text=chunk.text,
                                                   metadata=chunk_metadata(chunk))
        _verify_evidence(semantic, expected)
        timings["semantic"] = time.perf_counter() - tick
        stages = {"semantic": semantic}
        ranked = semantic
        if mode != "baseline":
            tick = time.perf_counter()
            keyword_index = self.keyword_cache.get(pinned.active)
            keyword = keyword_index.search(question, self.settings.keyword_top_k)
            timings["keyword"] = time.perf_counter() - tick
            tick = time.perf_counter()
            ranked = reciprocal_rank_fusion(semantic, keyword, self.settings.rrf_constant)
            timings["fusion"] = time.perf_counter() - tick
            stages.update(keyword=keyword, fused=ranked)
        if mode == "reranked":
            tick = time.perf_counter()
            candidates = ranked[:self.settings.rerank_candidates]
            ranked = rerank(question, candidates, self.scorer)
            timings["rerank"] = time.perf_counter() - tick
            stages["reranked"] = ranked
        timings["total"] = time.perf_counter() - started
        details = None
        if mode == "reranked" and isinstance(self.scorer, CrossEncoderScorer):
            details = self.scorer.details
        record = pinned.active.record
        return RetrievalResult(question=question, mode=mode, generation_id=record.generation_id,
                               embedding_fingerprint=record.embedding_fingerprint,
                               hits=ranked[:self.settings.final_context_chunks], stages=stages,
                               timings_seconds=timings, reranker=details)
