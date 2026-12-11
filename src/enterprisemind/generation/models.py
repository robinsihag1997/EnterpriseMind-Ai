"""Model drafts are untrusted; application results contain only validated citations."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

from enterprisemind.retrieval.models import RetrievalMode


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class EvidenceSource(FrozenModel):
    """Trusted provenance copied from one retrieved occurrence."""

    chunk_id: str
    generation_id: str
    source_filename: str
    source_path: str
    section_id: str | None = None
    section_heading: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    policy_id: str | None = None
    document_version: str | None = None


class EvidenceItem(FrozenModel):
    label: str
    text: str
    sources: list[EvidenceSource]


class PreparedContext(FrozenModel):
    generation_id: str
    evidence: list[EvidenceItem]
    omitted_chunk_ids: list[str]
    estimated_prompt_tokens: int
    budget_method: Literal["utf8_bytes_plus_reserve", "utf8_bytes_per_token_calibrated"] = "utf8_bytes_plus_reserve"


class Support(FrozenModel):
    label: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class Claim(FrozenModel):
    text: str = Field(min_length=1)
    evidence: list[Support] = Field(min_length=1)


class AnswerDraft(FrozenModel):
    """Answer text is assembled from claims so there is no parallel uncited narrative."""

    status: Literal["answered", "insufficient_evidence"]
    claims: list[Claim]
    reason: str


class GenerationIdentity(FrozenModel):
    provider: Literal["ollama"] = "ollama"
    model: str
    digest: str
    quantization: str
    parameter_size: str
    model_context_length: int
    configured_context_window: int
    temperature: float


class GenerationResponse(FrozenModel):
    content: str
    identity: GenerationIdentity
    usage: dict[str, int] = Field(default_factory=dict)
    timings_seconds: dict[str, float] = Field(default_factory=dict)
    done_reason: str
    http_attempts: int = Field(default=1, ge=1)


class SourceCitation(FrozenModel):
    label: str
    source: EvidenceSource
    quotations: list[str]


class RetrievedEvidence(FrozenModel):
    """Read-only trace of one final retrieved occurrence (M5-06).

    Distinguishes retrieved, prompt-admitted, budget-omitted and cited evidence without
    repeating chunk text (admitted text is in ``PreparedContext``). Stage scores rank
    candidates; none proves that evidence supports an answer.
    """

    rank: int = Field(ge=1)
    chunk_id: str
    generation_id: str
    source_filename: str
    source_path: str
    section_id: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    context_status: Literal["admitted", "omitted", "not_prepared"]
    evidence_label: str | None = None
    cited: bool = False
    semantic_rank: int | None = None
    semantic_similarity: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None


class GenerationAttempt(FrozenModel):
    usage: dict[str, int]
    timings_seconds: dict[str, float]
    http_attempts: int
    done_reason: str
    validation_error: str | None = None


class AnswerResult(FrozenModel):
    """Operational/validation errors are distinct from a completed evidence abstention."""

    status: Literal["answered", "insufficient_evidence", "validation_failed", "operational_error"]
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    citations: list[SourceCitation] = Field(default_factory=list)
    question: str
    retrieval_mode: RetrievalMode
    generation_id: str | None = None
    generation_model: GenerationIdentity | None = None
    context: PreparedContext | None = None
    retrieved: list[RetrievedEvidence] = Field(default_factory=list)
    prompt_version: str
    prompt_sha256: str | None = None
    attempts: list[GenerationAttempt] = Field(default_factory=list)
    # True when a model call failed before returning metadata; it is not in ``attempts``.
    generation_call_failed: bool = False
    timings_seconds: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
    error: str | None = None
