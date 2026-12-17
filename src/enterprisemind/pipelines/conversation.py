"""The main entry point for one chat message: ``ConversationPipeline.ask``.

Request flow (see ``_respond_and_update_session``):

1. Read this session's history as a frozen snapshot.
2. Understand the message (``IntentRouter.understand_question``): choose a route and, for a knowledge
   search, write standalone search question(s) using the conversation.
3. Act on the route:
   * ``retrieval_answer``: ``AnsweringPipeline.answer`` for each search question
     (retrieve -> prepare context -> generate -> verify citations);
   * ``greeting`` / ``assistant_capability`` / ``out_of_scope``: fixed reply, no retrieval;
   * ``document_discovery``: list the active index's documents, no retrieval;
   * ``clarification`` / ``none``: ask the user or report the failure, no retrieval.
4. Remember the message once (``_remember``): an answer with its claims, or a fixed note for a
   direct reply or a failed request. Greetings, capability questions and clarifications are not
   stored as turns; an open clarification is kept separately as the pending clarification.
5. Remember a clarification question the assistant asked, or clear an old one.

History only resolves references such as "it" or "what about interns?". It is never
evidence: every answer retrieves fresh passages from the currently published index.
"""

from collections.abc import Callable
import logging
import re
import threading
import time
from typing import Protocol

from enterprisemind.core.config import MemorySettings
from enterprisemind.generation.models import CLAIM_STATUSES, COMPLETED_STATUSES, AnswerResult
from enterprisemind.ingestion.models import SourceMetadata
from enterprisemind.memory.models import (ConversationResult, ConversationStatus, HistorySnapshot,
                                          PendingClarification, RewriteResult, TurnStatus)
from enterprisemind.memory.router import ROUTER_PROMPT_TOO_LARGE, IntentRouter
from enterprisemind.memory.store import ConversationMemoryStore, UnknownSessionError
from enterprisemind.retrieval.models import RetrievalMode
from enterprisemind.retrieval.pipeline import QuestionValidationError, validate_question
from enterprisemind.storage.vector.index_reader import PinnedIndex
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.pipelines.answering import ServicesClosedError
from enterprisemind.pipelines.support.direct_responses import (CAPABILITY_MESSAGE, DISCOVERY_UNAVAILABLE_MESSAGE, GREETING_MESSAGE,
                               OUT_OF_SCOPE_MESSAGE, DocumentListUnavailableError, format_document_list)
from enterprisemind.pipelines.support.failures import failure_message
from enterprisemind.pipelines.support.request_log import describe_exception, log_request, request_context
from enterprisemind.pipelines.support.tracing import RequestTrace

logger = logging.getLogger(__name__)
CLARIFICATION_MESSAGE = ("I could not tell what your follow-up refers to from this conversation. "
                         "Please ask again and name the policy or topic you mean.")
REWRITE_FAILED_MESSAGE = ("Your follow-up could not be restated reliably as a complete question. "
                          "Please ask it again as a complete question.")
REWRITE_TOO_LONG_MESSAGE = ("Your question is too long to process with this conversation. "
                            "Please shorten it and ask again.")
REWRITE_UNAVAILABLE_MESSAGE = "The assistant could not process this question because the model service failed."
ANSWER_UNAVAILABLE_MESSAGE = "The assistant could not answer because a required service or index failed."
MULTI_QUESTION_NOTICE = "Each question was searched separately; citations belong to its numbered answer."
DIRECT_REPLIES = {"greeting": GREETING_MESSAGE, "assistant_capability": CAPABILITY_MESSAGE,
                  "out_of_scope": OUT_OF_SCOPE_MESSAGE}
# Direct replies about a subject; later messages may refer back to them, so they are remembered.
TOPIC_DIRECT_ROUTES = ("document_discovery", "out_of_scope")

DocumentLister = Callable[[], list[SourceMetadata]]


class StaleRequestError(LookupError):
    """The session was reset while this request was waiting, so the request is not run."""


class UnexpectedRequestError(RuntimeError):
    """An internal fault that no typed failure covers; its cause is in the server log."""

    def __init__(self, request_id: str) -> None:
        super().__init__(f"Request {request_id} failed unexpectedly")
        self.request_id = request_id


class Answerer(Protocol):
    """The part of AnsweringPipeline this module needs; lets tests inject a fake."""

    def answer(self, question: str, mode: RetrievalMode = "reranked", *,
               trace: RequestTrace | None = None, pinned: PinnedIndex | None = None) -> AnswerResult: ...

    def pin_index(self) -> PinnedIndex: ...


def validate_conversation_question(question: object, max_question_bytes: int) -> str:
    """Nonempty and within the configured byte limit, measured after trimming."""
    text = validate_question(question)
    if len(text.encode("utf-8")) > max_question_bytes:
        raise QuestionValidationError(f"Question exceeds {max_question_bytes} UTF-8 bytes; shorten it")
    return text


def combined_status(statuses: list[str]) -> str:
    """Overall status: complete, partly supported, or the most serious failure."""
    if all(status == "answered" for status in statuses):
        return "answered"
    if any(status in CLAIM_STATUSES for status in statuses):
        return "partially_answered"
    for problem in ("operational_error", "validation_failed"):
        if problem in statuses:
            return problem
    return "insufficient_evidence"


def _sum_usage(first: dict[str, int], second: dict[str, int]) -> dict[str, int]:
    totals = dict(first)
    for key, count in second.items():
        totals[key] = totals.get(key, 0) + count
    return totals


def _answer_message(answer: AnswerResult) -> str:
    """The validated answer text, or a fixed message naming the service that failed."""
    if answer.status == "operational_error":
        return failure_message(answer.error, ANSWER_UNAVAILABLE_MESSAGE, answer.failure)
    return answer.answer


def unanswered_status(result: ConversationResult) -> TurnStatus | None:
    """How a message without a completed answer is remembered, or None when it is not remembered."""
    if result.status == "direct_response":
        if result.rewrite.route in TOPIC_DIRECT_ROUTES:
            return "direct_response"
        return None  # greeting or capability question: no topic to refer back to
    if result.status in ("operational_error", "validation_failed"):
        return "not_answered"
    return None  # clarification or unresolved rewrite: the pending clarification covers it


class ConversationPipeline:
    """Answers chat messages one at a time; each session's history lives in the memory store.

    The models and the index reader are not proven safe for parallel use, so ``ask`` holds
    ``request_lock`` for the whole request. A user may still press reset meanwhile: the store notices
    the new reset epoch and the finished answer is discarded instead of stored.

    ``ask`` notes the session's reset epoch before waiting for the lock, so a request whose session
    was reset while it waited raises ``StaleRequestError`` and never runs. After
    ``ApplicationServices.close`` sets ``closed``, new or waiting requests raise ``ServicesClosedError``.
    """

    def __init__(self, answering: Answerer, router: IntentRouter, store: ConversationMemoryStore,
                 settings: MemorySettings, *, document_lister: DocumentLister | None = None) -> None:
        self.answering = answering
        self.router = router
        self.store = store
        self.settings = settings
        self.document_lister = document_lister
        # Public so ApplicationServices.close can wait for an in-flight request to finish.
        self.request_lock = threading.Lock()
        self.closed = False

    def ask(self, session_id: str, question: str, mode: RetrievalMode = "reranked", *,
            trace: RequestTrace | None = None, clarification_for: str | None = None) -> ConversationResult:
        """Answer one chat message. Invalid input or session raises; service failures return a status.

        Raises ``StaleRequestError`` if the session was reset while waiting for the lock and
        ``ServicesClosedError`` after the shared services closed. Any other exception is logged
        with its request ID and raised as ``UnexpectedRequestError``.
        """
        question = validate_conversation_question(question, self.settings.max_question_bytes)
        if mode not in ("baseline", "hybrid", "reranked"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        with request_context() as request_id:
            try:
                result = self._ask_locked(session_id, question, mode, trace, clarification_for)
            except (UnknownSessionError, StaleRequestError, ServicesClosedError, QuestionValidationError) as error:
                logger.info("request refused: %s", type(error).__name__)
                raise
            except Exception as error:
                logger.error("request failed unexpectedly: %s", describe_exception(error))
                raise UnexpectedRequestError(request_id) from error
            result = result.model_copy(update={"request_id": request_id})
            log_request(result)
            return result

    def _ask_locked(self, session_id: str, question: str, mode: RetrievalMode, trace: RequestTrace | None,
                    clarification_for: str | None) -> ConversationResult:
        """Wait for the shared stack, then run the request; a reset meanwhile cancels it."""
        if self.closed:
            raise ServicesClosedError("Application services are closed")
        expected_epoch = self.store.snapshot(session_id).epoch
        wait_started = time.perf_counter()
        with self.request_lock:
            lock_wait_seconds = time.perf_counter() - wait_started
            if trace is not None:
                trace.lock_wait_seconds = lock_wait_seconds
            if self.closed:
                raise ServicesClosedError("Application services are closed")
            result = self._respond_and_update_session(session_id, question, mode, expected_epoch, trace, clarification_for)
        return result.model_copy(update={"lock_wait_seconds": lock_wait_seconds})

    def _respond_and_update_session(self, session_id: str, question: str, mode: RetrievalMode, expected_epoch: int,
                                    trace: RequestTrace | None, clarification_for: str | None) -> ConversationResult:
        """The request flow: history -> understand -> answer or reply directly -> update the session."""
        started = time.perf_counter()

        # 1. Frozen copy of this session's history.
        snapshot = self.store.snapshot(session_id)
        if snapshot.epoch != expected_epoch:
            raise StaleRequestError("The conversation was reset while this request was waiting")
        if trace is not None:
            trace.history = snapshot.turns
        pending = self._pending_for(snapshot, clarification_for)

        # 2. Understand the message: route, and standalone search question(s).
        routing = self.router.understand_question(question, snapshot.turns, pending)

        # 3. Act on the route.
        if routing.route == "retrieval_answer":
            result = self._answer_questions(snapshot, question, mode, routing, started, trace)
        elif routing.route in DIRECT_REPLIES or routing.route == "document_discovery":
            result = self._direct_response(session_id, question, mode, routing, started)
        else:
            result = self._without_answer(session_id, question, mode, routing, started)

        # 4. Store this message in memory once, then 5. remember or clear a clarification.
        result = self._remember(snapshot, question, result)
        self._update_pending(snapshot, question, result)
        return result

    @staticmethod
    def _pending_for(snapshot: HistorySnapshot, clarification_for: str | None) -> PendingClarification | None:
        """The open clarification; a reply typed into its box must still match the shown question."""
        pending = snapshot.pending
        if clarification_for is None:
            return pending
        if pending is None or pending.original_question != clarification_for:
            raise QuestionValidationError("That clarification has changed or was cancelled. Please ask again.")
        return pending.model_copy(update={"explicit_reply": True})

    # ----------------------------------------------------------------- retrieval answers

    def _answer_questions(self, snapshot: HistorySnapshot, question: str, mode: RetrievalMode,
                          routing: RewriteResult, started: float, trace: RequestTrace | None) -> ConversationResult:
        """Answer each standalone question from fresh evidence; store one completed turn."""
        questions = routing.standalone_questions
        answer_started = time.perf_counter()
        if len(questions) == 1:
            answers = [self.answering.answer(questions[0], mode, trace=trace)]
        else:
            # Pin one index version, so every part of the request reads the same documents.
            try:
                pinned = self.answering.pin_index()
            except (StorageError, OSError) as error:
                logger.warning("published index could not be opened: %s", type(error).__name__)
                message = failure_message(type(error).__name__, ANSWER_UNAVAILABLE_MESSAGE)
                return self._result_without_answer(snapshot.session_id, question, mode, routing, started,
                                                   "operational_error", message)
            answers = []
            for standalone in questions:
                answers.append(self.answering.answer(standalone, mode, pinned=pinned))
        answer_seconds = time.perf_counter() - answer_started

        answer_usage: dict[str, int] = {}
        for answer in answers:
            answer_usage = _sum_usage(answer_usage, answer.token_usage)
        result = ConversationResult(
            session_id=snapshot.session_id, status=combined_status([answer.status for answer in answers]),
            message=_answer_message(answers[0]), original_question=question,
            effective_question=routing.standalone_question, retrieval_mode=mode, rewrite=routing,
            timings_seconds={"rewrite": routing.timings_seconds.get("rewrite", 0.0), "answer": answer_seconds,
                             "total": time.perf_counter() - started},
            token_usage={"rewrite": routing.usage, "answer": answer_usage,
                         "total": _sum_usage(routing.usage, answer_usage)})
        if len(answers) == 1:
            return result.model_copy(update={"status": answers[0].status, "answer": answers[0]})
        return result.model_copy(update={"message": self._numbered_message(questions, answers), "sub_answers": answers,
                                         "notice": self._multi_question_notice(result.status)})

    # ----------------------------------------------------------------- memory

    def _remember(self, snapshot: HistorySnapshot, question: str, result: ConversationResult) -> ConversationResult:
        """Store this message as exactly one memory turn, or not at all, and report the turn number.

        A completed answer is stored with its claims. A document list, an out-of-scope reply or a
        failed request is stored with a fixed note, so a later "they" can still refer to it. A
        failure is never stored as an answer, and only once its question was resolved. Greetings,
        capability questions and clarifications carry no topic, so they are not stored.
        """
        answers = [result.answer] if result.answer is not None else list(result.sub_answers)
        routing = result.rewrite
        standalone = routing.standalone_question or question
        completed = [answer for answer in answers if answer.status in COMPLETED_STATUSES]
        if completed:
            supported = [answer for answer in completed if answer.status in CLAIM_STATUSES]
            representative = supported[0] if supported else completed[0]
            turn = self.store.commit_turn(snapshot, original_question=question, standalone_question=standalone,
                                          rewrite_outcome=routing.outcome, answer=representative)
        else:
            status = unanswered_status(result)
            if status is None:
                return result
            if status == "not_answered" and routing.standalone_question is None:
                return result  # failed before the question was resolved: nothing reliable to refer back to
            turn = self.store.commit_unanswered(snapshot, original_question=question, standalone_question=standalone,
                                                rewrite_outcome=routing.outcome, status=status,
                                                retrieval_mode=result.retrieval_mode)
        if turn is None:
            return result  # the conversation was reset while this request ran
        return result.model_copy(update={"committed_turn_index": turn.turn_index})

    @staticmethod
    def _numbered_message(questions: list[str], answers: list[AnswerResult]) -> str:
        """Each answer under its own question; its labels become Q1:E1 so they never mix."""
        parts = []
        for number, (standalone, answer) in enumerate(zip(questions, answers), start=1):
            message = re.sub(r"\[E(\d+)\]", lambda match: f"[Q{number}:E{match.group(1)}]", _answer_message(answer))
            parts.append(f"Question {number}: {standalone}\n{message}")
        return "\n\n".join(parts)

    @staticmethod
    def _multi_question_notice(status: str) -> str:
        if status == "answered":
            return MULTI_QUESTION_NOTICE
        return MULTI_QUESTION_NOTICE + " Some parts could not be answered; supported parts are retained."

    # ----------------------------------------------------------------- replies without retrieval

    def _direct_response(self, session_id: str, question: str, mode: RetrievalMode, routing: RewriteResult,
                         started: float) -> ConversationResult:
        """Fixed reply or document list: no retrieval and no answer generation."""
        status: ConversationStatus = "direct_response"
        if routing.route in DIRECT_REPLIES:
            message = DIRECT_REPLIES[routing.route]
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
        """Clarification or routing failure: no retrieval and no answer."""
        if routing.error is not None:
            # A model outage in the second routing stage also arrives as a clarification; asking
            # the user to rephrase would hide the real problem.
            status, message = "operational_error", failure_message(routing.error, REWRITE_UNAVAILABLE_MESSAGE,
                                                                   routing.failure)
        elif routing.validation_error == ROUTER_PROMPT_TOO_LARGE:
            status, message = "rewrite_failed", REWRITE_TOO_LONG_MESSAGE
        elif routing.outcome == "clarification_needed":
            status, message = "clarification_needed", routing.clarification or CLARIFICATION_MESSAGE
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

    # ----------------------------------------------------------------- pending clarification

    def _update_pending(self, snapshot: HistorySnapshot, question: str, result: ConversationResult) -> None:
        """Remember a new clarification request, keep it after a failure, otherwise clear it.

        Guarded by the store's epoch: a reset during this request is never undone.
        """
        if result.status == "clarification_needed":
            if result.rewrite.fallback_reason == "unrecognizable_input":
                self.store.set_pending(snapshot, None)
                return
            original_question = question
            if snapshot.pending is not None and result.rewrite.clarification_context_used:
                original_question = snapshot.pending.original_question
            pending = PendingClarification(original_question=original_question, clarification=result.message)
            self.store.set_pending(snapshot, pending)
        elif result.status in ("rewrite_failed", "operational_error"):
            return
        elif snapshot.pending is not None:
            self.store.set_pending(snapshot, None)
