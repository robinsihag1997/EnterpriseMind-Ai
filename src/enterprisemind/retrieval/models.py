"""Data passed between retrieval steps: each passage keeps its ID, source details and every score."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

RetrievalMode = Literal["baseline", "hybrid", "reranked"]


class RankedChunk(BaseModel):
    """Scores rank candidates; none establishes answerability or factual correctness."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    chunk_id: str
    text: str
    metadata: dict[str, str | int | float | bool]
    semantic_distance: float | None = None
    semantic_similarity: float | None = None
    semantic_rank: int | None = Field(default=None, gt=0)
    keyword_score: float | None = None
    keyword_rank: int | None = Field(default=None, gt=0)
    rrf_score: float | None = None
    reranker_score: float | None = None


class RetrievalDegradation(BaseModel):
    """Sanitized operational metadata; never include exception messages or passages."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    requested_mode: Literal["reranked"] = "reranked"
    effective_mode: Literal["hybrid"] = "hybrid"
    error_type: Literal["RerankerError"] = "RerankerError"
    failure_stage: Literal["configuration", "load", "predict", "score_validation", "unknown"]
    candidate_count: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)


class RetrievalResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    question: str
    mode: RetrievalMode
    effective_mode: RetrievalMode | None = None
    degradation: RetrievalDegradation | None = None
    generation_id: str
    embedding_fingerprint: str
    hits: list[RankedChunk]
    stages: dict[str, list[RankedChunk]]
    timings_seconds: dict[str, float]
    reranker: dict[str, str | int] | None = None
