"""Retrieval for one question, in three modes:

* ``baseline``: semantic search only (Chroma vectors, nomic-embed-text);
* ``hybrid``:   semantic + BM25 keyword search, combined with Reciprocal Rank Fusion;
* ``reranked``: hybrid, then a cross-encoder re-orders the top candidates (default).

Every stage reads one pinned index generation, so a publication during the request cannot
mix passages from two index versions. The top ``final_context_chunks`` passages are returned.
"""

import logging
import time

from enterprisemind.core.config import IndexSettings, RetrievalSettings
from enterprisemind.embeddings.base import EmbeddingProvider
from enterprisemind.storage.vector.index_reader import PinnedIndex, open_active_index, query_active_index
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.storage.vector.vector_store import chunk_metadata
from enterprisemind.retrieval.fusion import reciprocal_rank_fusion
from enterprisemind.retrieval.keyword import KeywordIndexCache
from enterprisemind.retrieval.models import RankedChunk, RetrievalDegradation, RetrievalMode, RetrievalResult
from enterprisemind.retrieval.reranker import CrossEncoderScorer, PairScorer, RerankerError, rerank_documents

logger = logging.getLogger(__name__)


class QuestionValidationError(ValueError):
    """The user's input was refused. The message is fixed application text, safe to display."""


def validate_question(question: str) -> str:
    """Reject invalid queries before opening storage or resolving a model."""
    if not isinstance(question, str) or not question.strip():
        raise QuestionValidationError("Question must be a nonempty string")
    return question.strip()


def semantic_search(settings: IndexSettings, provider: EmbeddingProvider, pinned: PinnedIndex,
                    question: str, top_k: int) -> list[RankedChunk]:
    """Embed the question (with the query prefix) and find the nearest passages in Chroma."""
    _, hits = query_active_index(settings, provider, question, top_k=top_k, pinned=pinned)
    ranked = []
    for rank, hit in enumerate(hits, start=1):
        ranked.append(RankedChunk(chunk_id=hit.chunk_id, text=hit.text, metadata=hit.metadata,
                                  semantic_distance=hit.distance, semantic_similarity=hit.similarity,
                                  semantic_rank=rank))
    return ranked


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

    def retrieve_documents(self, question: str, mode: RetrievalMode = "reranked", *,
                           pinned: PinnedIndex | None = None) -> RetrievalResult:
        """Return final context plus stage traces, all bound to one generation."""
        started = time.perf_counter()
        question = validate_question(question)
        if mode not in ("baseline", "hybrid", "reranked"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if pinned is None:
            pinned = open_active_index(self.index_settings)
        timings = {"pin": time.perf_counter() - started}

        # 1. Semantic search, checked against the pinned generation's published passages.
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
        # 2. Hybrid: BM25 keyword search, then Reciprocal Rank Fusion of both rankings.
        if mode != "baseline":
            tick = time.perf_counter()
            keyword_index = self.keyword_cache.get(pinned.active, self.settings.lexical)
            keyword = keyword_index.search(question, self.settings.keyword_top_k)
            timings["keyword"] = time.perf_counter() - tick
            tick = time.perf_counter()
            ranked = reciprocal_rank_fusion(semantic, keyword, self.settings.rrf_constant)
            timings["fusion"] = time.perf_counter() - tick
            stages.update(keyword=keyword, fused=ranked)
        # 3. Reranked: the cross-encoder scores the top candidates; on failure keep the hybrid order.
        degradation = None
        effective_mode = mode
        if mode == "reranked":
            tick = time.perf_counter()
            candidates = ranked[:self.settings.rerank_candidates]
            try:
                if self.scorer is None:
                    raise RerankerError("No configured pair scorer", stage="configuration")
                ranked = rerank_documents(question, candidates, self.scorer)
            except RerankerError as error:
                # Assignment occurs only on success: ranked still holds the pinned hybrid list.
                effective_mode = "hybrid"
                degradation = RetrievalDegradation(failure_stage=error.stage,
                                                   candidate_count=len(candidates),
                                                   elapsed_seconds=time.perf_counter() - tick)
                logger.warning("Reranked retrieval degraded to hybrid: type=%s stage=%s candidates=%d elapsed=%.6f",
                               degradation.error_type, degradation.failure_stage,
                               degradation.candidate_count, degradation.elapsed_seconds)
            timings["rerank"] = time.perf_counter() - tick
            if degradation is None:
                stages["reranked"] = ranked
        timings["total"] = time.perf_counter() - started
        details = None
        if mode == "reranked" and isinstance(self.scorer, CrossEncoderScorer):
            details = self.scorer.details
        record = pinned.active.record
        return RetrievalResult(question=question, mode=mode, generation_id=record.generation_id,
                               effective_mode=effective_mode, degradation=degradation,
                               embedding_fingerprint=record.embedding_fingerprint,
                               hits=ranked[:self.settings.final_context_chunks], stages=stages,
                               timings_seconds=timings, reranker=details)
