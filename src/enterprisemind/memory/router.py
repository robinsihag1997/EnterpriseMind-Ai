"""Understand one message: choose an action, then prepare the search questions.

Two LangChain chains, one model call each (stage 2 may run twice, see below):

1. Classification (``CLASSIFIER_PROMPT``): greeting, capability question, document list,
   knowledge search, unclear text or out of scope. It sees the latest message and, as context
   only, the user's previous question.
2. Understanding (``UNDERSTANDING_PROMPT``): for a knowledge search, rewrite the message as
   standalone search question(s), using the newest conversation turns that fit the prompt.

Each chain is ``prompt | model | parser``: LangChain formats the messages and parses the JSON
reply into a Pydantic object. The LLM decides what the user means; Python only checks that the
rewrite kept the user's numbers and negation (``validation.py``). There is no repair call.

One structural safeguard: during a conversation, a stage-1 choice of "document list" or "out of
scope" is not executed at once, because a short follow-up such as "What about interns?" can be
mistaken for one. Stage 2, which sees the conversation, runs first: if it says the message
continues an earlier question, the resolved question is searched, unless that question only
repeats an earlier one word for word (the latest message added nothing); otherwise the direct
reply is given. Greetings and capability questions do not depend on a topic and are answered directly.

A second safeguard keeps old topics out of new requests: when stage 2 says the latest message is
self-contained, it is rewritten once more without the conversation. That rewrite is searched if
the message also stands alone; otherwise the message is a follow-up and the first rewrite is kept.
"""

from dataclasses import dataclass
import re
import time

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import convert_to_openai_messages
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompt_values import PromptValue
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langsmith import tracing_context
from pydantic import BaseModel, ValidationError

from enterprisemind.core.config import MemorySettings
from enterprisemind.generation.base import GenerationError, GenerationProvider, service_failure
from enterprisemind.generation.models import GenerationResponse
from enterprisemind.generation.prompts import estimated_prompt_tokens
from enterprisemind.memory.models import ConversationTurn, IntentDraft, PendingClarification, RewriteResult, UnderstandingDraft
from enterprisemind.memory.prompts import (CLASSIFIER_PROMPT, ROUTER_PROMPT_VERSION, UNDERSTANDING_PROMPT, classifier_inputs,
                      understanding_inputs)
from enterprisemind.memory.validation import RewriteValidationError, check_rewrite, has_words

ROUTER_PROMPT_TOO_LARGE = "router_prompt_exceeds_budget"
DIRECT_ACTIONS = ("greeting", "assistant_capability", "document_discovery", "out_of_scope")
# Direct actions that stage 2 must confirm when the conversation has history (see module docstring).
CONTEXT_CHECKED_ACTIONS = ("document_discovery", "out_of_scope")
NEUTRAL_CLARIFICATION = "Please name the topic or ask the complete question again."
MEANINGLESS_CLARIFICATION = "Please rephrase your message as a meaningful question or name a topic."
CLARIFICATIONS = {"unrecognizable_input": MEANINGLESS_CLARIFICATION,
                  "too_many_standalone_questions": "Please ask about fewer topics in one message."}
MAX_CANDIDATE_CHARACTERS = 300


class StageError(ValueError):
    """A model call gave no usable draft; the message is a fixed code, never model text."""


@dataclass
class StageCall:
    """What one model call reported. Kept outside the chain, so a failed parse still has its usage."""

    stage: str
    called: bool = False
    seconds: float = 0.0
    response: GenerationResponse | None = None


def prompt_messages(prompt_value: PromptValue) -> list[dict[str, str]]:
    """LangChain messages as the role/content dictionaries the provider and the budget check use."""
    return convert_to_openai_messages(prompt_value.to_messages())


def schema_error_codes(error: BaseException | None, stage: str, draft_type: type[BaseModel]) -> list[str]:
    """Known field names and error codes only; never model text."""
    if not isinstance(error, ValidationError):
        return [f"{stage}: response_object: json_invalid"]
    details = []
    for issue in error.errors(include_input=False, include_context=False, include_url=False)[:8]:
        field = issue["loc"][0] if issue["loc"] else None
        field_name = field if field in draft_type.model_fields else "response_object"
        code = issue["type"] if re.fullmatch(r"[a-z_]{1,80}", issue["type"]) else "validation_error"
        details.append(f"{stage}: {field_name}: {code}")
    return details


def record_call(result: RewriteResult, call: StageCall) -> RewriteResult:
    """Add one model call's duration and reported token usage to the result."""
    if not call.called:
        return result
    timings = dict(result.timings_seconds)
    timings[call.stage] = timings.get(call.stage, 0.0) + call.seconds  # stage 2 can run twice
    timings["rewrite"] = timings.get("rewrite", 0.0) + call.seconds
    usage = dict(result.usage)
    stage_models = dict(result.stage_models)
    stage_usage = dict(result.stage_usage)
    if call.response is not None:
        for key, count in call.response.usage.items():
            usage[key] = usage.get(key, 0) + count
        stage_models[call.stage] = call.response.identity
        stage_total = dict(stage_usage.get(call.stage, {}))
        for key, count in call.response.usage.items():
            stage_total[key] = stage_total.get(key, 0) + count
        stage_usage[call.stage] = stage_total
    return result.model_copy(update={"performed": True, "routing_calls": result.routing_calls + 1,
                                     "timings_seconds": timings, "usage": usage, "stage_models": stage_models,
                                     "stage_usage": stage_usage})


def only_repeats_earlier_questions(questions: list[str], earlier_questions: list[str]) -> bool:
    """True when every rewritten question is word for word an earlier question (case and spacing ignored)."""
    earlier = set()
    for text in earlier_questions:
        for line in text.split("\n"):  # several questions of one turn are stored on separate lines
            earlier.add(" ".join(line.casefold().split()))
    rewritten = [" ".join(text.casefold().split()) for text in questions if text.strip()]
    return bool(rewritten) and all(text in earlier for text in rewritten)


def passes_rewrite_check(question: str, questions: list[str]) -> bool:
    """The usual number and negation check for a history-free rewrite (no history allowed)."""
    search_questions = []
    for text in questions:
        stripped_text = text.strip()
        if stripped_text:
            search_questions.append(stripped_text)
    if not search_questions:
        return False
    try:
        check_rewrite(question, search_questions, [])
    except RewriteValidationError:
        return False
    return True


def stands_alone(draft: UnderstandingDraft) -> bool:
    """A history-free rewrite that is not a follow-up and has a question: the message needs no history."""
    return not draft.follow_up and bool(draft.standalone_questions)


def diagnostic_text(candidates: list[str] | None) -> list[str]:
    """Rejected model text for the diagnostics panel: one line each, with a length limit."""
    return [" ".join(text.split())[:MAX_CANDIDATE_CHARACTERS] for text in candidates or []]


class IntentRouter:
    """Understands one chat message with two LangChain chains (see the module docstring)."""

    def __init__(self, provider: GenerationProvider, settings: MemorySettings, prompt_budget: int, *,
                 intent_provider: GenerationProvider | None = None, intent_budget: int | None = None) -> None:
        self.provider = provider
        self.settings = settings
        self.prompt_budget = prompt_budget
        self.intent_provider = intent_provider if intent_provider is not None else provider
        self.intent_budget = intent_budget if intent_budget is not None else prompt_budget

    def understand_question(self, question: str, history: tuple[ConversationTurn, ...],
                            pending: PendingClarification | None = None) -> RewriteResult:
        """Return the selected route and, for a knowledge search, the questions to search."""
        result = RewriteResult(outcome="failed", prompt_version=ROUTER_PROMPT_VERSION,
                               history_turns_omitted=len(history))
        if not has_words(question):
            return self._clarify(result, "unrecognizable_input")
        if not self.settings.rewrite_enabled:
            result = result.model_copy(update={"intent": "knowledge_search"})
            return self._search(question, [question], result, outcome="disabled")

        # Stage 1: classify the latest message; the previous question is context only.
        draft, result = self._run_stage("intent_classification", CLASSIFIER_PROMPT,
                                        self._classifier_inputs(question, history, pending), IntentDraft, result)
        if draft is None:
            return result
        result = result.model_copy(update={"classifier_intent": draft.intent, "intent": draft.intent})
        if draft.intent == "clarification_needed" and not history and pending is None:
            return self._clarify(result, "unrecognizable_input")

        replies_to_clarification = pending is not None and pending.explicit_reply
        if draft.intent in DIRECT_ACTIONS and not replies_to_clarification:
            if draft.intent in CONTEXT_CHECKED_ACTIONS and history:
                # A follow-up can look like a direct request; stage 2 decides with the conversation.
                result = result.model_copy(update={"intent": "knowledge_search"})
                return self._rewrite_question(question, history, pending, result, direct_action=draft.intent)
            return result.model_copy(update={"outcome": "not_needed", "route": draft.intent})

        # An unclear message ("will they get it?") is tried as a follow-up using the conversation.
        result = result.model_copy(update={"intent": "knowledge_search"})
        return self._rewrite_question(question, history, pending, result)

    def _classifier_inputs(self, question: str, history: tuple[ConversationTurn, ...],
                           pending: PendingClarification | None) -> dict[str, str]:
        """Stage-1 input with the newest earlier question, left out if it alone would exceed the budget.

        The earlier question only helps; the stage-2 check of direct actions still protects a follow-up.
        """
        plain = classifier_inputs(question, pending)
        if not history:
            return plain
        with_context = classifier_inputs(question, pending, history[-1].standalone_question)
        with tracing_context(enabled=False):
            messages = prompt_messages(CLASSIFIER_PROMPT.invoke(with_context))
        if estimated_prompt_tokens(messages, IntentDraft.model_json_schema()) > self.intent_budget:
            return plain
        return with_context

    def _run_stage(self, stage: str, prompt: ChatPromptTemplate, inputs: dict, draft_type: type[BaseModel],
                   result: RewriteResult) -> tuple[BaseModel | None, RewriteResult]:
        """Run ``prompt | model | parser``. Returns the parsed draft, or None with the failure recorded."""
        call = StageCall(stage)
        schema = draft_type.model_json_schema()
        provider = self.intent_provider if stage == "intent_classification" else self.provider
        budget = self.intent_budget if stage == "intent_classification" else self.prompt_budget

        def call_model(prompt_value: PromptValue) -> str:
            """Send the rendered router prompt to the provider and record the call for diagnostics."""
            messages = prompt_messages(prompt_value)
            if estimated_prompt_tokens(messages, schema) > budget:
                raise StageError(ROUTER_PROMPT_TOO_LARGE)
            call.called = True
            started = time.perf_counter()
            try:
                call.response = provider.generate(messages, schema)
            finally:
                call.seconds = time.perf_counter() - started
            if call.response.done_reason != "stop":
                raise StageError("generation_did_not_finish")
            return call.response.content

        chain = prompt | RunnableLambda(call_model) | PydanticOutputParser(pydantic_object=draft_type)
        failure = {"outcome": "failed"}
        try:
            with tracing_context(enabled=False):
                draft = chain.invoke(inputs)
            return draft, record_call(result, call)
        except GenerationError as error:
            failure = {"outcome": "operational_error", "error": f"{type(error).__name__}: {error}",
                       "failure": service_failure(stage, error)}
        except OutputParserException as error:
            failure.update({"validation_error": f"invalid_{stage}_schema",
                            "validation_details": schema_error_codes(error.__cause__, stage, draft_type)})
        except StageError as error:
            failure["validation_error"] = str(error)
        return None, record_call(result, call).model_copy(update=failure)

    def _rewrite_question(self, question: str, history: tuple[ConversationTurn, ...],
                          pending: PendingClarification | None, result: RewriteResult, *,
                          direct_action: str | None = None) -> RewriteResult:
        """Stage 2: the LLM writes standalone search question(s); Python checks numbers and negation.

        ``direct_action`` is the stage-1 direct reply being checked: it is given unless stage 2
        says the message continues the conversation.
        """
        newest_first = tuple(reversed(history))[:self.settings.max_history_turns]
        turns = self.fit_to_budget(question, newest_first, pending)
        needs_history = (result.classifier_intent == "clarification_needed"
                         or (pending is not None and pending.explicit_reply))
        result = result.model_copy(update={
            "selected_history_turns": [turn.turn_index for turn in turns],
            "history_turns_used": len(turns), "history_turns_omitted": len(history) - len(turns),
            "clarification_context_used": pending is not None and pending.explicit_reply})
        inputs = understanding_inputs(question, turns, pending, self.settings.max_standalone_questions)
        draft, result = self._run_stage("query_understanding", UNDERSTANDING_PROMPT, inputs, UnderstandingDraft,
                                        result)
        if draft is None:
            return self._fallback_after_missing_rewrite(question, result, direct_action=direct_action,
                                                         needs_history=needs_history or bool(turns))

        earlier_questions = []
        for turn in turns:
            earlier_questions.extend((turn.original_question, turn.standalone_question))
        if pending is not None:
            earlier_questions.append(pending.original_question)
        is_follow_up = draft.follow_up or needs_history
        result = result.model_copy(update={"history_topic": draft.topic, "understanding_status": "completed",
                                           "requires_history": is_follow_up and bool(earlier_questions)})
        if direct_action is not None and is_follow_up and not needs_history:
            # Stage 1 chose a direct reply (for example a document list) and stage 2 a follow-up. A
            # "follow-up" that only repeats an earlier question uses nothing from the latest
            # message, so stage 1's reading of that message is kept.
            if only_repeats_earlier_questions(draft.standalone_questions, earlier_questions):
                is_follow_up = False
                result = result.model_copy(update={"requires_history": False})
        if direct_action is not None and not is_follow_up:
            return self._direct(result, direct_action)
        history_questions: list[str] = []  # the first rewrite, kept for diagnostics if it is replaced
        unused_alone_questions: list[str] = []  # history-free rewrite not used, tried if the first fails its check
        if not is_follow_up and inputs["chat_history"]:
            alone, result = self._rewrite_without_history(question, result)
            if alone is None and result.error is not None:
                return result
            if alone is not None and not stands_alone(alone):
                # Without the conversation the message cannot stand alone: it is a follow-up after all.
                is_follow_up = True
                result = result.model_copy(update={"requires_history": bool(earlier_questions)})
                unused_alone_questions = alone.standalone_questions
            elif alone is not None:
                history_questions = draft.standalone_questions
                draft = alone

        search_questions = []
        for text in draft.standalone_questions:
            stripped_text = text.strip()
            if stripped_text and stripped_text not in search_questions:
                search_questions.append(stripped_text)
        if not search_questions:
            return self._clarify(result, "model_asked_for_clarification")
        if len(search_questions) > self.settings.max_standalone_questions:
            return self._clarify(result, "too_many_standalone_questions")
        # A follow-up must be completed from history; an unchanged copy of the message was not.
        if is_follow_up and (not earlier_questions or search_questions == [question]):
            unresolved = result.model_copy(update={"validation_error": "unresolved_reference"})
            return self._clarify(unresolved, "unresolved_reference")

        allowed_history = earlier_questions if is_follow_up else []
        try:
            check_rewrite(question, search_questions, allowed_history)
        except RewriteValidationError as error:
            if passes_rewrite_check(question, unused_alone_questions):
                # The rewrite lost a number or negation the history-free rewrite kept: search that one,
                # whatever follow-up label the model gave it.
                return self._search(question, unused_alone_questions, result, reason=str(error),
                                    rejected=search_questions)
            if is_follow_up:
                failed = result.model_copy(update={"validation_error": str(error), "understanding_status": "failed"})
                return self._clarify(failed, str(error), rejected=search_questions)
            return self._search(question, [question], result, outcome="fallback_original",
                                reason=str(error), rejected=search_questions)
        if history_questions == search_questions:
            history_questions = []
        return self._search(question, search_questions, result, rejected=history_questions)

    def _fallback_after_missing_rewrite(self, question: str, result: RewriteResult, *,
                                        direct_action: str | None, needs_history: bool) -> RewriteResult:
        """Keep a service failure, a direct reply or a clarification ahead of searching original words."""
        result = result.model_copy(update={"understanding_status": "failed"})
        if result.error is not None or result.validation_error == ROUTER_PROMPT_TOO_LARGE:
            return result
        if direct_action is not None:
            # No usable rewrite shows a follow-up, so keep the classifier's direct reply.
            return self._direct(result, direct_action)
        if needs_history:
            # Original words alone could search the wrong topic for a follow-up.
            return self._clarify(result, result.validation_error or "understanding_failed")
        return self._search(question, [question], result, outcome="fallback_original",
                            reason=result.validation_error)

    def _rewrite_without_history(self, question: str,
                                 result: RewriteResult) -> tuple[UnderstandingDraft | None, RewriteResult]:
        """Rewrite a message stage 2 called self-contained again, this time without the conversation.

        The first rewrite was written while reading the history and can carry an earlier subject
        into a new request (a switch to a new topic after several unanswered questions). If the
        message also stands alone, its history-free rewrite is searched, as for the first message
        of a conversation. If it does not (``follow_up`` or no question), the caller treats it as
        a follow-up and keeps the first rewrite. A failed call returns None; the caller then keeps
        the first rewrite unless the model service failed.
        """
        inputs = understanding_inputs(question, (), None, self.settings.max_standalone_questions)
        draft, checked = self._run_stage("query_understanding", UNDERSTANDING_PROMPT, inputs, UnderstandingDraft,
                                         result)
        if draft is None and checked.error is None:
            # A malformed second reply changes nothing: the first rewrite is still used.
            checked = checked.model_copy(update={"validation_error": None, "validation_details": [],
                                                 "outcome": result.outcome})
        return draft, checked

    def fit_to_budget(self, question: str, newest_first: tuple[ConversationTurn, ...],
                      pending: PendingClarification | None) -> tuple[ConversationTurn, ...]:
        """Keep whole turns, newest first, while the complete prompt fits; returned oldest first."""
        schema = UnderstandingDraft.model_json_schema()
        kept: list[ConversationTurn] = []
        for turn in newest_first:
            proposed = sorted(kept + [turn], key=lambda item: item.turn_index)
            inputs = understanding_inputs(question, tuple(proposed), pending, self.settings.max_standalone_questions)
            with tracing_context(enabled=False):
                messages = prompt_messages(UNDERSTANDING_PROMPT.invoke(inputs))
            if estimated_prompt_tokens(messages, schema) <= self.prompt_budget:
                kept = proposed
        return tuple(kept)

    # ----------------------------------------------------------------- final decisions

    @staticmethod
    def _direct(result: RewriteResult, action: str) -> RewriteResult:
        """Give stage 1's direct reply after stage 2 found no dependence on the conversation."""
        return result.model_copy(update={"outcome": "not_needed", "route": action, "intent": action})

    @staticmethod
    def _search(question: str, questions: list[str], result: RewriteResult, *, outcome: str | None = None,
                reason: str | None = None, rejected: list[str] | None = None) -> RewriteResult:
        """Search these questions."""
        standalone = "\n".join(questions)
        if outcome is None:
            outcome = "unchanged" if standalone == question else "rewritten"
        return result.model_copy(update={
            "outcome": outcome, "route": "retrieval_answer", "standalone_question": standalone,
            "standalone_questions": questions, "fallback_reason": reason or result.fallback_reason,
            "rejected_questions": diagnostic_text(rejected)})

    @staticmethod
    def _clarify(result: RewriteResult, reason: str, *, rejected: list[str] | None = None) -> RewriteResult:
        """Ask the user with a fixed message; nothing is searched."""
        if result.classifier_intent == "clarification_needed":
            reason = "unrecognizable_input"  # history did not give the message a meaning either
        status = result.understanding_status
        if result.routing_calls > 1 and status != "failed":
            status = "clarification"
        return result.model_copy(update={
            "outcome": "clarification_needed", "route": "clarification", "fallback_reason": reason,
            "clarification": CLARIFICATIONS.get(reason, NEUTRAL_CLARIFICATION),
            "understanding_status": status, "rejected_questions": diagnostic_text(rejected)})
