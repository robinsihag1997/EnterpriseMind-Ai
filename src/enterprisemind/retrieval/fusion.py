"""Reciprocal Rank Fusion (RRF): combine the semantic and BM25 rankings into one list.

score(passage) = sum over both lists of 1 / (constant + rank)

Only ranks are used, because cosine similarity and BM25 scores have different scales. A
passage near the top of both lists gets the highest combined score. Example with constant 60:
rank 1 in both lists gives 1/61 + 1/61 = 0.0328; rank 1 in only one list gives 0.0164.
"""

from enterprisemind.retrieval.models import RankedChunk


def reciprocal_rank_fusion(semantic: list[RankedChunk], keyword: list[RankedChunk],
                           constant: int = 60) -> list[RankedChunk]:
    """Fuse two ranked lists; the same passage (chunk ID) in both lists is merged into one."""
    if isinstance(constant, bool) or not isinstance(constant, int) or constant <= 0:
        raise ValueError("RRF constant must be a positive integer")
    scores: dict[str, float] = {}
    passages: dict[str, RankedChunk] = {}

    # 1. Iterate over each ranked list.
    for stage, hits in (("semantic", semantic), ("keyword", keyword)):
        seen_in_this_list: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            # One passage may vote only once per list.
            if hit.chunk_id in seen_in_this_list:
                raise ValueError("Duplicate occurrence ID in one retrieval list")
            seen_in_this_list.add(hit.chunk_id)

            # 2. Accumulate 1 / (constant + rank) for this passage.
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (constant + rank)
            passages[hit.chunk_id] = _with_stage_scores(passages.get(hit.chunk_id), hit, stage, rank)

    # 3. Sort by combined score; equal scores are ordered by chunk ID, so the result is deterministic.
    fused = []
    for chunk_id, score in scores.items():
        fused.append(passages[chunk_id].model_copy(update={"rrf_score": score}))
    fused.sort(key=lambda hit: (-hit.rrf_score, hit.chunk_id))
    return fused


def _with_stage_scores(previous: RankedChunk | None, hit: RankedChunk, stage: str, rank: int) -> RankedChunk:
    """Keep each list's own rank and score on the merged passage, for diagnostics."""
    if previous is not None and (previous.text != hit.text or previous.metadata != hit.metadata):
        raise ValueError("Conflicting evidence for one occurrence ID")
    base = previous if previous is not None else hit
    if stage == "semantic":
        updates = {"semantic_rank": rank, "semantic_distance": hit.semantic_distance,
                   "semantic_similarity": hit.semantic_similarity}
    else:
        updates = {"keyword_rank": rank, "keyword_score": hit.keyword_score}
    return base.model_copy(update=updates)
