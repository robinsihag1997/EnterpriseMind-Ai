"""Conversation memory, intent routing and rewriting contracts.

History is contextual information for resolving follow-ups. It is never company-policy
evidence: every turn still retrieves fresh documents and cites only that evidence.
"""

from typing import Literal

from pydantic import Field, StrictInt

from enterprisemind.generation.models import AnswerResult, FrozenModel, GenerationIdentity
from enterprisemind.retrieval.models import RetrievalMode

RewriteOutcome = Literal["not_needed", "disabled", "unchanged", "rewritten", "fallback_original",
                         "clarification_needed", "failed", "operational_error"]
# "direct_response": answered by the application without retrieval (see ``Route``).
ConversationStatus = Literal["answered", "insufficient_evidence", "validation_failed", "operational_error",
                             "clarification_needed", "rewrite_failed", "direct_response"]
# The fixed set of intents the router may report. The model cannot name anything else.
Intent = Literal["greeting", "assistant_capability", "document_discovery", "knowledge_search", "policy_question", "policy_summary",
                 "clarification_needed", "out_of_scope"]
# Old policy labels remain readable in historical result records, not selectable by new routing.
ClassifierAction = Literal["greeting", "assistant_capability", "document_discovery", "knowledge_search",
                           "clarification_needed", "out_of_scope"]
# What Python decided to do after validating the router's draft.
Route = Literal["retrieval_answer", "greeting", "assistant_capability", "document_discovery", "out_of_scope",
                "clarification", "none"]


class QuestionEmbedding(FrozenModel):
    fingerprint: str
    vector: tuple[float, ...]


class ConversationTurn(FrozenModel):
    """One completed exchange: a user question plus a validated answer or safe abstention."""

    session_id: str
    turn_index: int = Field(ge=1)
    original_question: str = Field(min_length=1)
    standalone_question: str = Field(min_length=1)
    rewrite_outcome: RewriteOutcome
    answer_status: Literal["answered", "insufficient_evidence"]
    # Claim text without citation markers; empty when compacted to fit the memory budget.
    answer_text: str
    answer_omitted: bool = False
    retrieval_mode: RetrievalMode
    generation_id: str | None = None
    created_at: str
    semantic_embedding: QuestionEmbedding | None = Field(default=None, exclude=True, repr=False)

    def memory_bytes(self) -> int:
        """UTF-8 bytes this turn costs in the bounded history: questions plus stored answer text."""
        total = len(self.original_question.encode("utf-8")) + len(self.answer_text.encode("utf-8"))
        if self.standalone_question != self.original_question:
            total += len(self.standalone_question.encode("utf-8"))
        return total


class PendingClarification(FrozenModel):
    """A question the assistant could not resolve and the clarification it asked for.

    Stored per session in the memory store (never evidence). Keep the original question
    only while replies actually refer to it; an independent question starts a new request.
    """

    original_question: str = Field(min_length=1)
    clarification: str = Field(min_length=1)
    options: tuple[str, ...] = ()
    explicit_reply: bool = False  # request-local copy for a clicked option/custom clarification reply


class HistorySnapshot(FrozenModel):
    """Immutable copy of one session's bounded history; ``epoch`` changes on every reset."""

    session_id: str
    epoch: int = Field(ge=0)
    turns: tuple[ConversationTurn, ...]
    pending: PendingClarification | None = None


class IntentDraft(FrozenModel):
    """Stage 1 selects only an application action; it never sees semantic history."""

    intent: ClassifierAction


class UnderstandingDraft(FrozenModel):
    """Stage 2 resolves search meaning; it cannot select a different application action.

    Resolution distinguishes pending context (which has no turn ID) from an independent
    query. References alone do not determine dependency. Empty questions mean clarify.
    """

    resolution: Literal["independent", "history", "pending", "unintelligible"]
    standalone_questions: list[str] = Field(max_length=5)
    relevant_turns: list[StrictInt] = Field(max_length=20)
    clarification: str | None = Field(default=None, max_length=300)
    clarification_options: list[str] = Field(default_factory=list, max_length=4)


class RewriteResult(FrozenModel):
    """Outcome of the routing-and-rewriting stage; usage is only what the provider reported.

    The class keeps its Module 6 name because evaluation records read it as ``rewrite``.
    ``performed`` is True when at least one logical routing call was made.
    """

    outcome: RewriteOutcome
    standalone_question: str | None = None
    standalone_questions: list[str] = Field(default_factory=list)
    selected_history_turns: list[int] = Field(default_factory=list)
    history_turns_per_call: list[list[int]] = Field(default_factory=list)
    recent_history_turns: list[int] = Field(default_factory=list)
    semantic_history_turns: list[int] = Field(default_factory=list)
    history_similarities: dict[int, float] = Field(default_factory=dict)
    rewrite_similarities: dict[str, float] = Field(default_factory=dict)
    semantic_error: str | None = None
    contextual_verification: bool = False
    additional_history_fetched: bool = False
    verification_reason: str | None = None
    performed: bool = False
    classifier_intent: ClassifierAction | None = None
    understanding_status: Literal["not_run", "completed", "clarification", "failed"] = "not_run"
    stage_usage: dict[str, dict[str, int]] = Field(default_factory=dict)
    history_turns_used: int = 0      # entries placed in the last routing prompt
    history_turns_omitted: int = 0   # stored entries left out of that prompt (window or budget)
    http_attempts: int | None = None  # provider HTTP attempts summed over routing calls, when reported
    # Routing diagnostics (all from the validated draft or from Python's own decisions).
    route: Route = "none"
    intent: Intent | None = None
    confidence: float | None = None   # model-reported, uncalibrated
    requires_history: bool | None = None
    relevant_turns: list[int] = Field(default_factory=list)
    more_history_requested: bool = False
    initial_history_turns: int = 0    # turns supplied to the first routing call
    expanded_history_turns: int = 0   # turns supplied to the second call; 0 when not expanded
    routing_calls: int = 0            # logical calls, at most 2; HTTP retries are counted separately
    fallback_reason: str | None = None
    history_topic: str | None = None  # untrusted model text, diagnostics only
    clarification_options: list[str] = Field(default_factory=list)  # safe, context-supported choices
    clarification_context_used: bool = False  # the question answered a pending clarification
    prompt_version: str
    generation_model: GenerationIdentity | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    timings_seconds: dict[str, float] = Field(default_factory=dict)
    done_reason: str | None = None
    validation_error: str | None = None
    validation_details: list[str] = Field(default_factory=list)
    # Untrusted model candidates that were rejected or not used (diagnostics only, shown as plain text).
    rejected_questions: list[str] = Field(default_factory=list)
    error: str | None = None
    clarification: str | None = None  # untrusted model text; shown only after safe_clarification checks


class ConversationResult(FrozenModel):
    """Original question, effective standalone question and the unchanged Module 5 answer."""

    session_id: str
    status: ConversationStatus
    message: str
    original_question: str
    effective_question: str | None = None
    retrieval_mode: RetrievalMode
    rewrite: RewriteResult
    answer: AnswerResult | None = None
    sub_answers: list[AnswerResult] = Field(default_factory=list)
    committed_turn_index: int | None = None
    notice: str | None = None  # fixed application note, for example limited summary coverage
    timings_seconds: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, dict[str, int]] = Field(default_factory=dict)
