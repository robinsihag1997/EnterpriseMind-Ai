"""One action-classification call, then at most one search-understanding call.

Stage 2 cannot change the selected action. It receives ranked context upfront and has no
repair, expansion or verification loop. Model references and rewrites remain untrusted.
"""

from dataclasses import dataclass
import json
import re
import time

from pydantic import ValidationError

from enterprisemind.core.config import MemorySettings
from enterprisemind.generation.base import GenerationError, GenerationProvider
from enterprisemind.generation.models import GenerationResponse
from enterprisemind.generation.prompts import estimated_prompt_tokens
from .models import ConversationTurn, IntentDraft, PendingClarification, RewriteResult, UnderstandingDraft
from .prompts import ROUTER_PROMPT_VERSION, build_classifier_messages, build_understanding_messages
from .query_understanding import meaningful_input, requested_segments, requests_available_documents, topic_words
from .semantic import SemanticMemory, SemanticSelection
from .validation import (RewriteValidationError, employee_groups, is_self_contained, safe_clarification,
                         supported_options, validate_rewritten_question)

ROUTER_PROMPT_TOO_LARGE = "router_prompt_exceeds_budget"
DIRECT_ACTIONS = ("greeting", "assistant_capability", "document_discovery", "out_of_scope")
NEUTRAL_CLARIFICATION = "Please name the topic or ask the complete question again."
MEANINGLESS_CLARIFICATION = "Please rephrase your message as a meaningful question or name a topic."
MAX_REJECTED_CANDIDATES = 5
MAX_CANDIDATE_CHARACTERS = 300


def diagnostic_candidates(questions: list[str]) -> list[str]:
    """Bounded, whitespace-normalized copies of model candidates for diagnostics only."""
    kept = []
    for question in questions[:MAX_REJECTED_CANDIDATES]:
        text = " ".join(str(question).split())[:MAX_CANDIDATE_CHARACTERS]
        if text:
            kept.append(text)
    return kept


def remove_redundant_questions(questions: list[str]) -> tuple[list[str], list[str]]:
    """Drop a question whose subject words are all covered by an earlier kept question.

    Conservative: only exact word-set containment counts as redundant, so differently worded
    questions about different subjects are never merged.
    """
    kept: list[str] = []
    kept_words: list[set[str]] = []
    removed: list[str] = []
    for question in questions:
        words = topic_words(question)
        redundant = False
        for earlier_words in kept_words:
            if words <= earlier_words:
                redundant = True
                break
        if redundant:
            removed.append(question)
            continue
        kept.append(question)
        kept_words.append(words)
    return kept, removed


def _shares_topic(question: str, words: set[str]) -> bool:
    return bool(topic_words(question) & words)


class RouterBudgetError(ValueError):
    """The request or required context cannot fit the configured prompt budget."""


@dataclass(frozen=True)
class RoutingCall:
    stage: str
    seconds: float
    response: GenerationResponse | None = None
    validation_error: str | None = None
    operational_error: str | None = None
    provider_called: bool = True


def sanitized_validation_details(error: ValidationError, stage: str) -> list[str]:
    """Only known field names and error codes; never inputs, arbitrary keys or messages."""
    known_fields = set(IntentDraft.model_fields) | set(UnderstandingDraft.model_fields)
    details = []
    for issue in error.errors(include_input=False, include_context=False, include_url=False)[:8]:
        code = issue["type"]
        if re.fullmatch(r"[a-z_]{1,80}", code) is None:
            code = "validation_error"
        location = []
        for part in issue["loc"]:
            if isinstance(part, str) and part in known_fields:
                location.append(part)
            elif isinstance(part, int):
                location.append(str(part))
        field_name = ".".join(location) or "response_object"
        details.append(f"{stage}: {field_name}: {code}")
    return details


def record_call(base: RewriteResult, call: RoutingCall) -> RewriteResult:
    """Accumulate actual provider usage and separate stage timings without estimating tokens."""
    timings = dict(base.timings_seconds)
    timings[call.stage] = call.seconds
    timings["rewrite"] = timings.get("rewrite", 0.0) + call.seconds
    update = {"timings_seconds": timings, "performed": base.performed or call.provider_called,
              "routing_calls": base.routing_calls + int(call.provider_called)}
    if call.response is not None:
        response = call.response
        usage = dict(base.usage)
        for key, count in response.usage.items():
            usage[key] = usage.get(key, 0) + count
        stage_usage = dict(base.stage_usage)
        stage_usage[call.stage] = dict(response.usage)
        attempts = response.http_attempts
        if base.performed:
            if attempts is None or base.http_attempts is None:
                attempts = None
            else:
                attempts += base.http_attempts
        update.update({"usage": usage, "stage_usage": stage_usage, "http_attempts": attempts,
                       "generation_model": response.identity, "done_reason": response.done_reason})
    elif call.provider_called:
        update["http_attempts"] = None
    return base.model_copy(update=update)


class IntentRouter:
    """Keep the existing conversation entry point, provider and semantic memory contracts."""

    def __init__(self, provider: GenerationProvider, settings: MemorySettings, prompt_budget: int, *,
                 semantic: SemanticMemory | None = None) -> None:
        self.provider = provider
        self.settings = settings
        self.prompt_budget = prompt_budget
        self.semantic = semantic

    def route(self, question: str, history: tuple[ConversationTurn, ...],
              pending: PendingClarification | None = None) -> RewriteResult:
        base = RewriteResult(outcome="failed", prompt_version=ROUTER_PROMPT_VERSION,
                             history_turns_omitted=len(history))
        if not meaningful_input(question):
            return self._clarify(base, meaningless=True)
        if not self.settings.rewrite_enabled:
            return self._original(question, base.model_copy(update={"intent": "knowledge_search"}), disabled=True)
        call = self._call("intent_classification", build_classifier_messages(question, pending),
                          IntentDraft.model_json_schema())
        base = record_call(base, call)
        if call.response is None or call.validation_error or call.operational_error:
            return self._call_failure(base, call)
        try:
            action = IntentDraft.model_validate_json(call.response.content).intent
        except ValidationError as error:
            return self._schema_failure(base, error, "intent_classification")
        base = base.model_copy(update={"classifier_intent": action, "history_turns_per_call": [[]]})
        if action == "clarification_needed":
            return self._clarify(base.model_copy(update={"intent": action}), meaningless=True)
        # A collection label needs positive collection wording, not just a valid enum.
        if action == "document_discovery" and not requests_available_documents(question):
            action = "knowledge_search"
            base = base.model_copy(update={"fallback_reason": "discovery_request_not_established"})
        elif action == "knowledge_search" and pending is None and requests_available_documents(question):
            # Generic collection grammar ("which documents/policies are available", "list the
            # files"), not a phrase list; without pending context a collection request needs no search.
            action = "document_discovery"
            base = base.model_copy(update={"fallback_reason": "discovery_request_established"})
        if pending is not None and pending.explicit_reply:
            if action != "knowledge_search":
                base = base.model_copy(update={"fallback_reason": "explicit_pending_reply_bound"})
            action = "knowledge_search"
        base = base.model_copy(update={"intent": action})
        if action in DIRECT_ACTIONS:
            return base.model_copy(update={"outcome": "not_needed", "route": action})
        return self._understand(question, history, pending, base)

    def _call(self, stage: str, messages: list[dict[str, str]], schema: dict) -> RoutingCall:
        if estimated_prompt_tokens(messages, schema) > self.prompt_budget:
            return RoutingCall(stage, 0.0, validation_error=ROUTER_PROMPT_TOO_LARGE, provider_called=False)
        started = time.perf_counter()
        try:
            response = self.provider.generate(messages, schema)
        except GenerationError as error:
            return RoutingCall(stage, time.perf_counter() - started,
                               operational_error=f"{type(error).__name__}: {error}")
        seconds = time.perf_counter() - started
        if response.done_reason != "stop":
            return RoutingCall(stage, seconds, response, validation_error="generation_did_not_finish")
        return RoutingCall(stage, seconds, response)

    def _understand(self, question: str, history: tuple[ConversationTurn, ...],
                    pending: PendingClarification | None, base: RewriteResult) -> RewriteResult:
        base = base.model_copy(update={"clarification_context_used": bool(pending and pending.explicit_reply)})
        selection = self._select_history(question, history)
        base = base.model_copy(update={"recent_history_turns": selection.recent_ids,
                                       "semantic_history_turns": selection.semantic_ids,
                                       "history_similarities": selection.similarities, "semantic_error": selection.error})
        try:
            turns = self.fit_to_budget(question, selection.priority[:self.settings.max_history_turns], pending)
        except RouterBudgetError:
            base = base.model_copy(update={"validation_error": ROUTER_PROMPT_TOO_LARGE,
                                           "understanding_status": "failed"})
            return self._understanding_failure(question, pending, base)
        supplied_ids = [turn.turn_index for turn in turns]
        base = base.model_copy(update={"selected_history_turns": supplied_ids, "history_turns_used": len(turns),
                                       "initial_history_turns": len(turns), "history_turns_omitted": len(history) - len(turns),
                                       "history_turns_per_call": [[], supplied_ids]})
        messages = build_understanding_messages(question, turns, pending=pending,
                                                max_standalone_questions=self.settings.max_standalone_questions)
        call = self._call("query_understanding", messages, UnderstandingDraft.model_json_schema())
        base = record_call(base, call)
        if call.response is None or call.validation_error or call.operational_error:
            failed = self._call_failure(base, call).model_copy(update={"understanding_status": "failed"})
            return self._understanding_failure(question, pending, failed, call.response)
        try:
            draft = UnderstandingDraft.model_validate_json(call.response.content)
        except ValidationError as error:
            failed = self._schema_failure(base, error, "query_understanding")
            return self._understanding_failure(question, pending, failed, call.response)
        try:
            return self._prepare_questions(question, turns, pending, draft, base)
        except RewriteValidationError as error:
            failed = base.model_copy(update={"validation_error": str(error), "understanding_status": "failed",
                                             "rejected_questions": diagnostic_candidates(draft.standalone_questions)})
            if str(error) == "too_many_standalone_questions":
                result = self._clarify(failed, reason=str(error))
                return result.model_copy(update={
                    "clarification": f"Please divide your request into at most {self.settings.max_standalone_questions} questions at a time."})
            return self._understanding_failure(question, pending, failed, call.response)

    def _select_history(self, question: str, history: tuple[ConversationTurn, ...]) -> SemanticSelection:
        if self.semantic is not None:
            return self.semantic.select(question, history, self.settings.initial_history_turns,
                                         self.settings.semantic_history_top_k)
        recent = tuple(reversed(history[-self.settings.initial_history_turns:]))
        return SemanticSelection(recent, tuple(reversed(history)), [turn.turn_index for turn in recent],
                                 error="not_configured")

    def fit_to_budget(self, question: str, candidates: tuple[ConversationTurn, ...],
                      pending: PendingClarification | None) -> tuple[ConversationTurn, ...]:
        """Fit complete ranked turns upfront; no unused repair note or expansion reserve."""
        schema = UnderstandingDraft.model_json_schema()
        empty = build_understanding_messages(question, (), pending=pending,
                                             max_standalone_questions=self.settings.max_standalone_questions)
        if estimated_prompt_tokens(empty, schema) > self.prompt_budget:
            raise RouterBudgetError("Understanding request exceeds the prompt budget")
        kept = []
        for turn in candidates:
            proposed = sorted(kept + [turn], key=lambda item: item.turn_index)
            messages = build_understanding_messages(question, tuple(proposed), pending=pending,
                                                    max_standalone_questions=self.settings.max_standalone_questions)
            if estimated_prompt_tokens(messages, schema) <= self.prompt_budget:
                kept = proposed
        if candidates and not kept and not is_self_contained(question) and pending is None:
            raise RouterBudgetError("No reference history fits the prompt budget")
        return tuple(kept)

    def _prepare_questions(self, question: str, turns: tuple[ConversationTurn, ...],
                           pending: PendingClarification | None, draft: UnderstandingDraft,
                           base: RewriteResult) -> RewriteResult:
        supplied_ids = {turn.turn_index for turn in turns}
        if not set(draft.relevant_turns).issubset(supplied_ids):
            raise RewriteValidationError("unknown_history_turn")
        if draft.resolution == "unintelligible":
            return self._clarify(base, meaningless=True)
        resolution = draft.resolution
        if pending is not None and pending.explicit_reply:
            resolution = "pending"
        if resolution == "pending" and pending is None:
            raise RewriteValidationError("missing_pending_context")
        relevant_ids = list(draft.relevant_turns)
        if resolution in ("history", "independent") and not is_self_contained(question):
            # The model's label is untrusted in both directions. A referring message whose
            # rewrite carries subjects from supplied turns used history even if labelled
            # "independent" or returned without turn IDs; validate it as a history rewrite.
            if not relevant_ids:
                relevant_ids = self._turns_supplying_subjects(question, draft.standalone_questions, turns)
            if relevant_ids:
                if resolution == "independent":
                    base = base.model_copy(update={"verification_reason": "resolution_relabelled_history"})
                resolution = "history"
        if resolution == "history" and not relevant_ids:
            raise RewriteValidationError("missing_relevant_history")
        if resolution == "independent" and not is_self_contained(question):
            raise RewriteValidationError("unresolved_reference")
        relevant = ()
        if resolution != "independent":
            relevant = tuple(turn for turn in turns if turn.turn_index in relevant_ids)
        used_pending = resolution == "pending"
        base = base.model_copy(update={"requires_history": resolution != "independent",
                                       "relevant_turns": [turn.turn_index for turn in relevant],
                                       "clarification_context_used": used_pending})
        if not draft.standalone_questions:
            return self._clarify(base, question=question, turns=relevant, pending=pending, draft=draft)
        checked_question = question
        if used_pending:
            checked_question = f"{pending.original_question}\n{question}"
        cleaned = self._validated_questions(draft.standalone_questions, checked_question, relevant,
                                             latest_question=question)
        cleaned, unused, limit_reason = self._limit_to_request(question, cleaned, resolution, relevant, pending)
        if limit_reason is not None:
            base = base.model_copy(update={"rejected_questions": diagnostic_candidates(unused),
                                           "fallback_reason": limit_reason})
        if len(cleaned) == 1 and cleaned[0] == question.strip():
            if used_pending and pending.original_question.strip() != question.strip():
                raise RewriteValidationError("pending_reply_not_resolved")
            if resolution == "history" and not is_self_contained(question):
                raise RewriteValidationError("unresolved_reference")
        if resolution == "independent" and len(cleaned) == 1:
            cleaned = [question]  # Preserve the user's exact single-topic request.
        if self.semantic is not None:
            scores, error = self.semantic.compare(question, cleaned, relevant)
            base = base.model_copy(update={"rewrite_similarities": scores, "semantic_error": error or base.semantic_error})
        standalone = "\n".join(cleaned)
        outcome = "unchanged" if standalone == question else "rewritten"
        return base.model_copy(update={"outcome": outcome, "route": "retrieval_answer",
                                       "standalone_question": standalone, "standalone_questions": cleaned,
                                       "understanding_status": "completed"})

    @staticmethod
    def _turns_supplying_subjects(question: str, candidates: list[str],
                                  turns: tuple[ConversationTurn, ...]) -> list[int]:
        """Supplied turns whose subject words appear in the rewrite but not in the latest message."""
        added_words: set[str] = set()
        for candidate in candidates:
            added_words |= topic_words(candidate)
        added_words -= topic_words(question)
        supplying = []
        for turn in turns:
            turn_words = topic_words(turn.original_question) | topic_words(turn.standalone_question)
            if turn_words & added_words:
                supplying.append(turn.turn_index)
        return supplying

    def _limit_to_request(self, question: str, cleaned: list[str], resolution: str,
                          relevant: tuple[ConversationTurn, ...],
                          pending: PendingClarification | None) -> tuple[list[str], list[str], str | None]:
        """Apply the minimum transformation the request supports.

        Language-only checks, not proof of meaning (cosine scores are diagnostics only):
        no more questions than separately requested subjects, every question about a
        subject the user wrote, every written subject kept, redundant questions dropped.
        An independent request that fails falls back to the user's own words; a contextual
        one is rejected, because history must not add requests and the bare text is unresolved.
        Returns (questions, unused candidates, reason) with reason None when unchanged.
        """
        request_text = question
        allowed = max(1, len(requested_segments(question)))
        if resolution == "pending" and pending is not None:
            request_text = f"{pending.original_question}\n{question}"
            allowed = max(allowed, len(requested_segments(pending.original_question)))
        if resolution == "history":
            for turn in relevant:
                allowed = max(allowed, len(turn.standalone_question.splitlines()))
        kept, redundant = remove_redundant_questions(cleaned)
        request_words = topic_words(request_text)
        problem = None
        if len(kept) > allowed:
            problem = "unrequested_additional_questions"
        elif len(kept) > 1 and request_words:
            for candidate in kept:
                if not _shares_topic(candidate, request_words):
                    problem = "question_not_requested_by_user"
                    break
        if problem is None:
            combined_words = topic_words("\n".join(kept))
            for segment in requested_segments(request_text):
                if not segment & combined_words:
                    problem = "dropped_requested_topic"
                    break
        if problem is None:
            return kept, redundant, "redundant_questions_removed" if redundant else None
        if resolution == "independent":
            return [question], cleaned, f"original_kept_{problem}"
        raise RewriteValidationError(problem)

    def _validated_questions(self, questions: list[str], question: str,
                             relevant: tuple[ConversationTurn, ...], *, latest_question: str) -> list[str]:
        """Reuse the existing multi-question bounds and per-question safety validation."""
        cleaned = []
        seen = set()
        for candidate in questions:
            text = candidate.strip()
            key = " ".join(text.casefold().split()).rstrip("?.!")
            if text and key not in seen:
                seen.add(key)
                cleaned.append(text)
        if not cleaned:
            raise RewriteValidationError("empty_rewritten_question")
        if len(cleaned) > self.settings.max_standalone_questions:
            raise RewriteValidationError("too_many_standalone_questions")
        combined = "\n".join(cleaned)
        # A reply may supply the topic while the pending question supplies the category.
        # A category explicitly named in the latest reply still replaces the earlier one.
        group_question = latest_question if employee_groups(latest_question) else question
        validate_rewritten_question(combined, question, relevant, self.settings.max_question_bytes, relevant=relevant,
                                    latest_question=group_question)
        for text in cleaned:
            validate_rewritten_question(text, question, relevant, self.settings.max_question_bytes,
                                        relevant=relevant, preserve_request=False, latest_question=group_question)
        return cleaned

    def _understanding_failure(self, question: str, pending: PendingClarification | None,
                               base: RewriteResult, response: GenerationResponse | None = None) -> RewriteResult:
        """Fallback never changes the classified action and never adds a model call."""
        resolution = None
        explicit_clarification = False
        if response is not None:
            try:
                payload = json.loads(response.content)
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict):
                resolution = payload.get("resolution")
                explicit_clarification = payload.get("standalone_questions") == []
        if resolution == "unintelligible":
            return self._clarify(base, meaningless=True)
        if resolution == "pending" and pending is not None:
            base = base.model_copy(update={"clarification_context_used": True})
        if (base.intent == "knowledge_search" and pending is None and is_self_contained(question)
                and resolution in (None, "independent") and not explicit_clarification):
            return self._original(question, base)
        return self._clarify(base, reason=base.validation_error or "understanding_failed")

    @staticmethod
    def _original(question: str, base: RewriteResult, *, disabled: bool = False) -> RewriteResult:
        return base.model_copy(update={"outcome": "disabled" if disabled else "fallback_original",
                                       "route": "retrieval_answer", "requires_history": False,
                                       "relevant_turns": [], "standalone_question": question,
                                       "standalone_questions": [question],
                                       "fallback_reason": None if disabled else base.validation_error or "understanding_failed"})

    @staticmethod
    def _clarify(base: RewriteResult, *, meaningless: bool = False, question: str = "",
                 turns: tuple[ConversationTurn, ...] = (), pending: PendingClarification | None = None,
                 draft: UnderstandingDraft | None = None, reason: str | None = None) -> RewriteResult:
        clarification = NEUTRAL_CLARIFICATION
        options = []
        if meaningless:
            clarification = MEANINGLESS_CLARIFICATION
            reason = "unrecognizable_input"
            base = base.model_copy(update={"clarification_context_used": False,
                                           "requires_history": False, "relevant_turns": []})
        elif draft is not None:
            clarification = safe_clarification(draft.clarification, question, turns) or NEUTRAL_CLARIFICATION
            pending_text = pending.original_question if pending and base.clarification_context_used else ""
            options = supported_options(draft.clarification_options, question, turns, pending_text)
        status = base.understanding_status
        if base.intent == "knowledge_search" and status != "failed":
            status = "clarification"
        return base.model_copy(update={"outcome": "clarification_needed", "route": "clarification",
                                       "clarification": clarification, "clarification_options": options,
                                       "standalone_question": None, "standalone_questions": [],
                                       "understanding_status": status, "fallback_reason": reason or base.fallback_reason})

    @staticmethod
    def _call_failure(base: RewriteResult, call: RoutingCall) -> RewriteResult:
        if call.operational_error:
            return base.model_copy(update={"outcome": "operational_error", "error": call.operational_error})
        return base.model_copy(update={"outcome": "failed", "validation_error": call.validation_error})

    @staticmethod
    def _schema_failure(base: RewriteResult, error: ValidationError, stage: str) -> RewriteResult:
        details = base.validation_details + sanitized_validation_details(error, stage)
        return base.model_copy(update={"outcome": "failed", "validation_error": f"invalid_{stage}_schema",
                                       "validation_details": details,
                                       "understanding_status": "failed" if stage == "query_understanding" else "not_run"})
