"""Small deterministic Reciprocal Rank Fusion, independent of score scales."""

from .models import RankedChunk


def reciprocal_rank_fusion(semantic: list[RankedChunk], keyword: list[RankedChunk],
                           constant: int = 60) -> list[RankedChunk]:
    """Sum 1/(constant + one-based rank), merging only identical occurrence IDs."""
    if isinstance(constant, bool) or not isinstance(constant, int) or constant <= 0:
        raise ValueError("RRF constant must be a positive integer")
    merged: dict[str, RankedChunk] = {}
    scores: dict[str, float] = {}
    for stage, hits in (("semantic", semantic), ("keyword", keyword)):
        seen: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            if hit.chunk_id in seen:
                raise ValueError("Duplicate occurrence ID in one retrieval list")
            seen.add(hit.chunk_id)
            previous = merged.get(hit.chunk_id)
            if previous is not None and (previous.text != hit.text or previous.metadata != hit.metadata):
                raise ValueError("Conflicting evidence for one occurrence ID")
            base = previous if previous is not None else hit
            updates = {f"{stage}_rank": rank}
            if stage == "semantic":
                updates.update(semantic_distance=hit.semantic_distance, semantic_similarity=hit.semantic_similarity)
            else:
                updates["keyword_score"] = hit.keyword_score
            merged[hit.chunk_id] = base.model_copy(update=updates)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (constant + rank)
    fused = []
    for chunk_id, hit in merged.items():
        fused.append(hit.model_copy(update={"rrf_score": scores[chunk_id]}))
    return sorted(fused, key=lambda hit: (-hit.rrf_score, hit.chunk_id))
