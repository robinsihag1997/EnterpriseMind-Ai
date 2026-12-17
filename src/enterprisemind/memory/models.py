"""Conversation memory, intent routing and rewriting contracts.

History is contextual information for resolving follow-ups. It is never company-policy
evidence: every turn still retrieves fresh documents and cites only that evidence.
"""

from typing import Literal

from pydantic import Field

from enterprisemind.generation.models import AnswerResult, FrozenModel, GenerationIdentity, ServiceFailure
from enterprisemind.retrieval.models import RetrievalMode

RewriteOutcome = Literal["not_needed", "disabled", "unchanged", "rewritten", "fallback_original",
                         "clarification_needed", "failed", "operational_error"]
# "direct_response": answered by the application without retrieval (see ``Route``).
ConversationStatus = Literal["answered", "partially_answered", "insufficient_evidence", "validation_failed", "operational_error",
                             "clarification_needed", "rewrite_failed", "direct_response"]
# The fixed set of actions the stage 1 classifier may choose. The model cannot name anything else.
Intent = Literal["greeting", "assistant_capability", "document_discovery", "knowledge_search",
                 "clarification_needed", "out_of_scope"]
# How a remembered turn ended. The first three come from a completed answer. "direct_response":
# the application replied without searching (document list or out-of-scope reply).
# "not_answered": a service failed or the answer failed validation; nothing was claimed.
TurnStatus = Literal["answered", "partially_answered", "insufficient_evidence", "direct_response", "not_answered"]
# What Python decided to do after validating the router's draft.
Route = Literal["retrieval_answer", "greeting", "assistant_capability", "document_discovery", "out_of_scope",
                "clarification", "none"]


class ConversationTurn(FrozenModel):
    """One remembered user message and how it ended.

    Every meaningful message is remembered, also when it was not answered, so a later "they" or
    "what about ..." can refer to it. ``answer_status`` (name kept for saved evaluation records)
    tells later prompts how the turn ended; only answered turns carry claim text.
    """

    session_id: str
    turn_index: int = Field(ge=1)
    original_question: str = Field(min_length=1)
    standalone_question: str = Field(min_length=1)
    rewrite_outcome: RewriteOutcome
    answer_status: TurnStatus
    # Claim text without citation markers, or a fixed note; empty when compacted to fit the memory budget.
    answer_text: str
    answer_omitted: bool = False
    retrieval_mode: RetrievalMode
    generation_id: str | None = None
    created_at: str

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
    explicit_reply: bool = False  # request-local copy for a reply typed into the clarification box


class HistorySnapshot(FrozenModel):
    """Immutable copy of one session's bounded history; ``epoch`` changes on every reset."""

    session_id: str
    epoch: int = Field(ge=0)
    turns: tuple[ConversationTurn, ...]
    pending: PendingClarification | None = None


class IntentDraft(FrozenModel):
    """Stage 1 selects only an application action; it never sees the conversation history."""

    intent: Intent


class UnderstandingDraft(FrozenModel):
    """Stage 2 output: the search questions. An empty list means the message needs clarification.

    Field order matters: the model fills the fields from top to bottom, so it names the topic
    before it writes the questions.
    """

    follow_up: bool
    topic: str | None = Field(max_length=200)  # the earlier subject being continued; diagnostics only
    standalone_questions: list[str] = Field(max_length=5)


class RewriteResult(FrozenModel):
    """What the router decided for one message, with the model calls it made.

    The name is kept because saved evaluation records store this object under ``rewrite``.
    ``performed`` is True when at least one routing model call was made.
    """

    outcome: RewriteOutcome
    prompt_version: str
    # What Python decided to do, and the questions it will search.
    route: Route = "none"
    standalone_question: str | None = None
    standalone_questions: list[str] = Field(default_factory=list)
    # Stage 1: the model's label, then the action Python selected after checking it.
    classifier_intent: Intent | None = None
    intent: Intent | None = None
    # Stage 2: the history-aware rewrite.
    understanding_status: Literal["not_run", "completed", "clarification", "failed"] = "not_run"
    requires_history: bool | None = None
    selected_history_turns: list[int] = Field(default_factory=list)
    history_turns_used: int = 0      # turns placed in the rewrite prompt
    history_turns_omitted: int = 0   # stored turns left out of that prompt (prompt budget)
    history_topic: str | None = None  # untrusted model text, diagnostics only
    clarification_context_used: bool = False  # the question answered a pending clarification
    fallback_reason: str | None = None
    # Model calls: count, reported token usage and durations (per stage plus "rewrite" total).
    performed: bool = False
    routing_calls: int = 0           # at most 3; HTTP retries are not counted here
    usage: dict[str, int] = Field(default_factory=dict)
    timings_seconds: dict[str, float] = Field(default_factory=dict)
    # Per stage: the model the provider reported and its token usage (for the diagnostics panel).
    stage_models: dict[str, GenerationIdentity] = Field(default_factory=dict)
    stage_usage: dict[str, dict[str, int]] = Field(default_factory=dict)
    # Failures: a sanitized validation code, or an operational error from the model service.
    validation_error: str | None = None
    validation_details: list[str] = Field(default_factory=list)
    # Untrusted model candidates that were rejected or not used (diagnostics only, shown as plain text).
    rejected_questions: list[str] = Field(default_factory=list)
    error: str | None = None
    failure: ServiceFailure | None = None  # which routing model call failed, without provider text
    clarification: str | None = None  # fixed application text, never model text


class ConversationResult(FrozenModel):
    """One chat reply: the original question, the question searched and the answer (if any)."""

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
    # Request diagnostics; None in results recorded before these fields existed.
    request_id: str | None = None
    lock_wait_seconds: float | None = None
