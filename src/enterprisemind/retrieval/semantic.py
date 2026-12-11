"""Reuse the existing embedding compatibility check and Chroma query."""

from enterprisemind.core.config import IndexSettings
from enterprisemind.embeddings.base import EmbeddingProvider
from enterprisemind.pipelines.indexing import PinnedIndex, query_active_index
from .models import RankedChunk


def semantic_search(settings: IndexSettings, provider: EmbeddingProvider, pinned: PinnedIndex,
                    question: str, top_k: int) -> list[RankedChunk]:
    """Query exactly the pinned generation using the provider's query prefix."""
    _, hits = query_active_index(settings, provider, question, top_k=top_k, pinned=pinned)
    ranked = []
    for rank, hit in enumerate(hits, start=1):
        ranked.append(RankedChunk(chunk_id=hit.chunk_id, text=hit.text, metadata=hit.metadata,
                                  semantic_distance=hit.distance, semantic_similarity=hit.similarity,
                                  semantic_rank=rank))
    return ranked
