"""Multi-turn orchestration around the unchanged single-turn AnsweringPipeline.

Flow: validate -> snapshot bounded history -> route (intent + history + rewrite, at most
two logical calls) -> Python executes the selected route:

* ``retrieval_answer``: answer each bounded standalone question; commit one completed exchange.
* ``greeting`` / ``assistant_capability`` / ``out_of_scope``: fixed reply, no retrieval.
* ``document_discovery``: list the active index's document metadata, no retrieval.
* ``clarification`` / ``none``: ask the user or report the failure, no retrieval.

History resolves references; it is never evidence. Each answer retrieves the currently
active index generation afresh. Only retrieval answers enter memory.

A clarification request is stored as the session's pending clarification (with the first
unresolved question). The next question is routed together with it; the pending state is
cleared once a question is resolved, answered directly or switches topic, and kept after a
routing or service failure so the user can retry.
"""

from collections.abc import Callable
from contextlib import nullcontext
import re
import threading
import time
from typing import Protocol

from enterprisemind.core.config import MemorySettings
from enterprisemind.generation.models import AnswerResult
from enterprisemind.ingestion.models import SourceMetadata
from enterprisemind.memory.models import (ConversationResult, ConversationStatus, HistorySnapshot,
                                          PendingClarification, RewriteResult)
from enterprisemind.memory.router import ROUTER_PROMPT_TOO_LARGE, IntentRouter
from enterprisemind.memory.store import ConversationMemoryStore
from enterprisemind.memory.semantic import ScopedQueryEmbeddings
from enterprisemind.retrieval.models import RetrievalMode
from enterprisemind.retrieval.pipeline import validate_question
from .answering import ServicesClosedError
from .direct_responses import (CAPABILITY_MESSAGE, DISCOVERY_UNAVAILABLE_MESSAGE, GREETING_MESSAGE,
                               OUT_OF_SCOPE_MESSAGE, DocumentListUnavailableError, format_document_list)
from .tracing import RequestTrace
from .indexing import PinnedIndex
from enterprisemind.storage.sqlite_utils import StorageError

CLARIFICATION_MESSAGE = ("I could not tell what your follow-up refers to from this conversation. "
                         "Please ask again and name the policy or topic you mean.")
REWRITE_FAILED_MESSAGE = ("Your follow-up could not be restated reliably as a complete question. "
                          "Please ask it again as a complete question.")
REWRITE_TOO_LONG_MESSAGE = ("Your question is too long to process with this conversation. "
                            "Please shorten it and ask again.")
REWRITE_UNAVAILABLE_MESSAGE = "The assistant could not process this question because the model service failed."
ANSWER_UNAVAILABLE_MESSAGE = "The assistant could not answer because a required service or index failed."
SUMMARY_NOTICE = ("Summary coverage is limited: this answer is built from the few passages that matched best, "
                  "not from the whole document. Open the cited sources for full details.")

DocumentLister = Callable[[], list[SourceMetadata]]


class StaleRequestError(LookupError):
    """The session was reset while this request waited for the shared lock (M7-01)."""


class Answerer(Protocol):
    """The part of AnsweringPipeline this module needs; lets tests inject a fake."""

    def answer(self, question: str, mode: RetrievalMode = "reranked", *,
               trace: RequestTrace | None = None, pinned: PinnedIndex | None = None) -> AnswerResult: ...

    def pin_index(self) -> PinnedIndex: ...


def validate_conversation_question(question: object, max_question_bytes: int) -> str:
    """Nonempty and within the configured byte limit, measured after trimming."""
    text = validate_question(question)
    if len(text.encode("utf-8")) > max_question_bytes:
        raise ValueError(f"Question exceeds {max_question_bytes} UTF-8 bytes; shorten it")
    return text


def _sum_usage(first: dict[str, int], second: dict[str, int]) -> dict[str, int]:
    totals = dict(first)
    for key, count in second.items():
        totals[key] = totals.get(key, 0) + count
    return totals


class ConversationPipeline:
    """Serializes requests on one shared answering stack; sessions live in the memory store.

    The retrieval/provider stack is not verified thread-safe, so ``ask`` holds a lock for the
    whole request. ``reset`` uses the store's own lock and may happen while a request is in
    flight; that request's turn is then discarded instead of being committed.

    M7-01: ``ask`` records the session's reset epoch before waiting for the lock. A request
    whose session was reset while it waited raises ``StaleRequestError`` and never runs, so
    it cannot commit into the freshly reset memory. M7-02: once ``closed`` is set (under the
    lock, by ApplicationServices.close) every new or queued request raises
    ``ServicesClosedError`` instead of touching closed providers.

    ``document_lister`` returns the active workspace's document metadata for discovery
    questions; without one, discovery answers that the list is unavailable.
    """

    def __init__(self, answering: Answerer, router: IntentRouter, store: ConversationMemoryStore,
                 settings: MemorySettings, *, document_lister: DocumentLister | None = None,
                 query_embeddings: ScopedQueryEmbeddings | None = None) -> None:
        self.answering = answering
        self.router = router
        self.store = store
        self.settings = settings
        self.document_lister = document_lister
        self.query_embeddings = query_embeddings
        # Public so ApplicationServices.close can wait for an in-flight request to finish.
        self.request_lock = threading.Lock()
        self.closed = False

    def ask(self, session_id: str, question: str, mode: RetrievalMode = "reranked", *,
            trace: RequestTrace | None = None, clarification_for: str | None = None) -> ConversationResult:
        """Invalid input/session raises; model and service failures return a typed status.

        Raises ``StaleRequestError`` if the session was reset while waiting for the lock and
        ``ServicesClosedError`` after the shared services closed.
        """
        question = validate_conversation_question(question, self.settings.max_question_bytes)
        if mode not in ("baseline", "hybrid", "reranked"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if self.closed:
            raise ServicesClosedError("Application services are closed")
        expected_epoch = self.store.snapshot(session_id).epoch
        wait_started = time.perf_counter()
        with self.request_lock:
            if trace is not None:
                trace.lock_wait_seconds = time.perf_counter() - wait_started
            if self.closed:
                raise ServicesClosedError("Application services are closed")
            scope = self.query_embeddings.request_scope() if self.query_embeddings is not None else nullcontext()
            with scope:
                return self._ask_serialized(session_id, question, mode, expected_epoch, trace, clarification_for)

    def _ask_serialized(self, session_id: str, question: str, mode: RetrievalMode, expected_epoch: int,
                        trace: RequestTrace | None, clarification_for: str | None = None) -> ConversationResult:
        started = time.perf_counter()
        snapshot = self.store.snapshot(session_id)
        if snapshot.epoch != expected_epoch:
            raise StaleRequestError("The conversation was reset while this request was waiting")
        if trace is not None:
            trace.history = snapshot.turns
        pending = snapshot.pending
        if clarification_for is not None:
            if pending is None or pending.original_question != clarification_for:
                raise ValueError("That clarification has changed or was cancelled. Please ask again.")
            pending = pending.model_copy(update={"explicit_reply": True})
        routing = self.router.route(question, snapshot.turns, pending)
        if routing.route == "retrieval_answer":
            if len(routing.standalone_questions) > 1:
                result = self._answer_multiple(session_id, question, mode, routing, snapshot, started)
            else:
                result = self._answer(session_id, question, mode, routing, snapshot, started, trace)
        elif routing.route in ("greeting", "assistant_capability", "document_discovery", "out_of_scope"):
            result = self._direct_response(session_id, question, mode, routing, started)
        else:
            result = self._without_answer(session_id, question, mode, routing, started)
        self._update_pending(snapshot, question, result)
        return result

    def _answer_multiple(self, session_id: str, question: str, mode: RetrievalMode, routing: RewriteResult,
                         snapshot: HistorySnapshot, started: float) -> ConversationResult:
        """Keep each validated answer and its local citations intact, including partial success."""
        answers = []
        usage: dict[str, int] = {}
        parts = []
        answer_started = time.perf_counter()
        try:
            pinned = self.answering.pin_index()
        except (StorageError, OSError):
            return self._result_without_answer(session_id, question, mode, routing, started,
                                               "operational_error", ANSWER_UNAVAILABLE_MESSAGE)
        for number, standalone in enumerate(routing.standalone_questions, start=1):
            answer = self.answering.answer(standalone, mode, pinned=pinned)
            answers.append(answer)
            usage = _sum_usage(usage, answer.token_usage)
            message = answer.answer if answer.status != "operational_error" else ANSWER_UNAVAILABLE_MESSAGE
            # Labels are scoped per answer, never merged with another answer's E1.
            message = re.sub(r"\[E(\d+)\]", lambda match: f"[Q{number}:E{match.group(1)}]", message)
            parts.append(f"Question {number}: {standalone}\n{message}")
        supported = [answer for answer in answers if answer.status == "answered"]
        completed = [answer for answer in answers if answer.status in ("answered", "insufficient_evidence")]
        if supported:
            status = "answered"
        elif any(answer.status == "operational_error" for answer in answers):
            status = "operational_error"
        elif any(answer.status == "validation_failed" for answer in answers):
            status = "validation_failed"
        else:
            status = "insufficient_evidence"
        committed_index = None
        if completed:
            # One user exchange remains one memory turn; history never supplies answer evidence.
            representative = supported[0] if supported else completed[0]
            turn = self.store.commit_turn(snapshot, original_question=question,
                                          standalone_question=routing.standalone_question,
                                          rewrite_outcome=routing.outcome, answer=representative)
            if turn is not None:
                committed_index = turn.turn_index
        notice = "Each question was searched separately; citations belong to its numbered answer."
        if len(supported) != len(answers):
            notice += " Some parts could not be answered; supported parts are retained."
        if routing.intent == "policy_summary":
            notice += " " + SUMMARY_NOTICE
        return ConversationResult(
            session_id=session_id, status=status, message="\n\n".join(parts), original_question=question,
            effective_question=routing.standalone_question, retrieval_mode=mode, rewrite=routing,
            sub_answers=answers, committed_turn_index=committed_index, notice=notice,
            timings_seconds={"rewrite": routing.timings_seconds.get("rewrite", 0.0),
                             "answer": time.perf_counter() - answer_started, "total": time.perf_counter() - started},
            token_usage={"rewrite": routing.usage, "answer": usage, "total": _sum_usage(routing.usage, usage)})

    def _update_pending(self, snapshot: HistorySnapshot, question: str, result: ConversationResult) -> None:
        """Remember a new clarification request, keep it after a failure, otherwise clear it.

        Epoch-guarded by the store: a reset during this request is never undone.
        """
        if result.status == "clarification_needed":
            if result.rewrite.fallback_reason == "unrecognizable_input":
                self.store.set_pending(snapshot, None)
                return
            original_question = question
            if snapshot.pending is not None and result.rewrite.clarification_context_used:
                original_question = snapshot.pending.original_question
            pending = PendingClarification(original_question=original_question, clarification=result.message,
                                           options=tuple(result.rewrite.clarification_options))
            self.store.set_pending(snapshot, pending)
        elif result.status in ("rewrite_failed", "operational_error"):
            return
        elif snapshot.pending is not None:
            self.store.set_pending(snapshot, None)

    def _answer(self, session_id: str, question: str, mode: RetrievalMode, routing: RewriteResult,
                snapshot: HistorySnapshot, started: float, trace: RequestTrace | None) -> ConversationResult:
        """Grounded answering with the validated standalone question; commit only a completed turn."""
        answer_started = time.perf_counter()
        answer = self.answering.answer(routing.standalone_question, mode, trace=trace)
        answer_seconds = time.perf_counter() - answer_started
        committed_index = None
        if answer.status in ("answered", "insufficient_evidence"):
            turn = self.store.commit_turn(snapshot, original_question=question,
                                          standalone_question=routing.standalone_question,
                                          rewrite_outcome=routing.outcome, answer=answer)
            if turn is not None:
                committed_index = turn.turn_index
        message = answer.answer
        if answer.status == "operational_error":
            message = ANSWER_UNAVAILABLE_MESSAGE
        notice = None
        if routing.intent == "policy_summary" and answer.status == "answered":
            notice = SUMMARY_NOTICE
        routing_seconds = routing.timings_seconds.get("rewrite", 0.0)
        timings = {"rewrite": routing_seconds, "answer": answer_seconds, "total": time.perf_counter() - started}
        usage = {"rewrite": routing.usage, "answer": answer.token_usage,
                 "total": _sum_usage(routing.usage, answer.token_usage)}
        return ConversationResult(session_id=session_id, status=answer.status, message=message,
                                  original_question=question, effective_question=routing.standalone_question,
                                  retrieval_mode=mode, rewrite=routing, answer=answer,
                                  committed_turn_index=committed_index, notice=notice, timings_seconds=timings,
                                  token_usage=usage)

    def _direct_response(self, session_id: str, question: str, mode: RetrievalMode, routing: RewriteResult,
                         started: float) -> ConversationResult:
        """Fixed reply or document list: no retrieval, no answer generation, no memory update."""
        status: ConversationStatus = "direct_response"
        if routing.route == "greeting":
            message = GREETING_MESSAGE
        elif routing.route == "assistant_capability":
            message = CAPABILITY_MESSAGE
        elif routing.route == "out_of_scope":
            message = OUT_OF_SCOPE_MESSAGE
        else:
            message = self._document_list_message()
            if message == DISCOVERY_UNAVAILABLE_MESSAGE:
                status = "operational_error"
        return self._result_without_answer(session_id, question, mode, routing, started, status, message)

    def _document_list_message(self) -> str:
        if self.document_lister is None:
            return DISCOVERY_UNAVAILABLE_MESSAGE
        try:
            return format_document_list(self.document_lister())
        except DocumentListUnavailableError:
            return DISCOVERY_UNAVAILABLE_MESSAGE

    def _without_answer(self, session_id: str, question: str, mode: RetrievalMode, routing: RewriteResult,
                        started: float) -> ConversationResult:
        """Clarification or routing failure: no retrieval, no answer and no memory update."""
        if routing.outcome == "clarification_needed":
            status, message = "clarification_needed", routing.clarification or CLARIFICATION_MESSAGE
        elif routing.outcome == "operational_error":
            status, message = "operational_error", REWRITE_UNAVAILABLE_MESSAGE
        elif routing.validation_error == ROUTER_PROMPT_TOO_LARGE:
            status, message = "rewrite_failed", REWRITE_TOO_LONG_MESSAGE
        else:
            status, message = "rewrite_failed", REWRITE_FAILED_MESSAGE
        return self._result_without_answer(session_id, question, mode, routing, started, status, message)

    @staticmethod
    def _result_without_answer(session_id: str, question: str, mode: RetrievalMode, routing: RewriteResult,
                               started: float, status: ConversationStatus, message: str) -> ConversationResult:
        timings = {"rewrite": routing.timings_seconds.get("rewrite", 0.0), "answer": 0.0,
                   "total": time.perf_counter() - started}
        usage = {"rewrite": routing.usage, "answer": {}, "total": dict(routing.usage)}
        return ConversationResult(session_id=session_id, status=status, message=message,
                                  original_question=question, retrieval_mode=mode, rewrite=routing,
                                  timings_seconds=timings, token_usage=usage)
