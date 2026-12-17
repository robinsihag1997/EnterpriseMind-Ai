"""Data models for answers. Model output is untrusted until the checks have passed.

Draft models describe the JSON the model must return; ``AnswerResult`` is what the application
shows, and its citations are built only from validated quotes and the application's own sources.
An optional unverified preview is display-only and separate from those claims and citations.
"""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

from enterprisemind.retrieval.models import RetrievalDegradation, RetrievalMode

# Shared by memory, conversation, CLI, UI and evaluation so that every consumer agrees on
# which statuses carry validated claims and which ones end a request normally.
CLAIM_STATUSES = ("answered", "partially_answered")
COMPLETED_STATUSES = CLAIM_STATUSES + ("insufficient_evidence",)
MAX_UNRESOLVED_ITEMS = 5
MAX_UNRESOLVED_CHARACTERS = 160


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
    budget_method: Literal["utf8_bytes_plus_reserve", "model_payload_calibrated"] = "utf8_bytes_plus_reserve"
    # Size counted against ``max_evidence_bytes``; None in results saved before this field existed.
    evidence_bytes: int | None = None


class Support(FrozenModel):
    label: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class Claim(FrozenModel):
    text: str = Field(min_length=1)
    evidence: list[Support] = Field(min_length=1)


class QuotedClaim(FrozenModel):
    """A claim whose quotations are generated first, so its text follows the copied rule."""

    evidence: list[Support] = Field(min_length=1)
    text: str = Field(min_length=1)


class AnsweredNeed(FrozenModel):
    """One thing the question asks for, with the claims that answer it (none when unsupported)."""

    need: str = Field(min_length=1)
    claims: list[QuotedClaim]


class NeedsAnswerDraft(FrozenModel):
    """Model output contract of v8: the model never states a status or a separate list of gaps.

    Python derives both: a need without claims is a gap. The model therefore cannot list a gap
    beside a claim that covers it, or a gap for something the question never asked.
    """

    needs: list[AnsweredNeed] = Field(min_length=1, max_length=MAX_UNRESOLVED_ITEMS)


class ConsistencyFinding(FrozenModel):
    """One deterministic observation about a claim; never proof of support or completeness."""

    code: str
    claim_number: int = Field(ge=1)
    detail: str


class RejectedClaim(FrozenModel):
    """Why one claim of a rejected draft was withheld; the claim text itself is never kept."""

    need_number: int = Field(ge=1)
    claim_number: int = Field(ge=1)
    code: str


class ValidatedAnswer(FrozenModel):
    """Version-independent answer content after structure and citation checks."""

    status: Literal["answered", "partially_answered", "insufficient_evidence"]
    claims: list[Claim] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    unresolved_omitted: int = Field(default=0, ge=0)
    consistency: list[ConsistencyFinding] = Field(default_factory=list)
    # Set only when valid claims were kept from a draft that failed validation as a whole.
    rejected_claims: list[RejectedClaim] = Field(default_factory=list)


ChatProvider = Literal["ollama", "openai", "google", "anthropic", "openai_compatible"]
ModelStage = Literal["intent_classification", "query_understanding", "answer_generation"]


class ServiceFailure(FrozenModel):
    """Which model call failed and how, without any provider error text.

    Built from the typed error the provider raised. ``status_code`` is the HTTP status the
    provider reported, or None when no status was received (for example a timeout); it is
    never guessed. ``provider`` and ``model`` are None only for an error no provider tagged.
    """

    stage: ModelStage
    provider: ChatProvider | None = None
    model: str | None = None
    error_type: str
    status_code: int | None = None


class GenerationIdentity(FrozenModel):
    provider: ChatProvider = "ollama"
    model: str
    digest: str | None = None
    quantization: str | None = None
    parameter_size: str | None = None
    model_context_length: int | None = None
    configured_context_window: int
    temperature: float | None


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
    """What happened to one retrieved passage: admitted to the prompt, left out, cited or not."""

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


class UnverifiedDraft(FrozenModel):
    """Display-only prose from one failed response, never supported claims or memory input."""

    text: str
    quotation_checks_passed: int = Field(ge=0)
    quotation_checks_total: int = Field(ge=1)


class AnswerResult(FrozenModel):
    """Operational/validation errors are distinct from a completed evidence abstention."""

    status: Literal["answered", "partially_answered", "insufficient_evidence", "validation_failed",
                    "operational_error"]
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    unverified_draft: UnverifiedDraft | None = None
    # Topics the model says this answer leaves open. They do not show that documents lack them.
    unresolved: list[str] = Field(default_factory=list)
    # Entries withheld because they could read as policy statements.
    unresolved_omitted: int = Field(default=0, ge=0)
    consistency: list[ConsistencyFinding] = Field(default_factory=list)
    # Claims withheld from a partly valid draft (codes only), and which model response (1-based)
    # the kept claims came from. Empty and None for an answer whose whole draft passed.
    rejected_claims: list[RejectedClaim] = Field(default_factory=list)
    recovered_from_response: int | None = Field(default=None, ge=1)
    citations: list[SourceCitation] = Field(default_factory=list)
    question: str
    retrieval_mode: RetrievalMode
    effective_retrieval_mode: RetrievalMode | None = None
    retrieval_degradation: RetrievalDegradation | None = None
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
    # Set when the answer model call failed; None in results recorded before this field existed.
    failure: ServiceFailure | None = None
