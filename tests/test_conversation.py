"""Offline conversation pipeline: rewriting, history rules, fresh retrieval and lifecycle."""

import json
import logging
from pathlib import Path
import threading
import time

import httpx
import pytest

from enterprisemind.core.config import AnsweringSettings, GenerationSettings, MemorySettings, RetrievalSettings
from enterprisemind.embeddings.ollama import OllamaEmbeddingProvider
from enterprisemind.generation.base import GenerationUnavailableError
from enterprisemind.generation.models import AnswerResult, GenerationResponse
from enterprisemind.generation.ollama import OllamaGenerationProvider
from enterprisemind.memory.prompts import NOT_FOUND_NOTE
from enterprisemind.memory.router import NEUTRAL_CLARIFICATION, IntentRouter
from enterprisemind.memory.store import (INSUFFICIENT_HISTORY_NOTE, UNANSWERED_NOTES, ConversationMemoryStore,
                                         UnknownSessionError)
from enterprisemind.pipelines.answering import AnsweringPipeline
from enterprisemind.pipelines.conversation import (REWRITE_TOO_LONG_MESSAGE, ConversationPipeline,
                                                   UnexpectedRequestError)
from enterprisemind.pipelines.support.failures import OLLAMA_UNAVAILABLE
from enterprisemind.pipelines.indexing import build_index
from enterprisemind.storage.vector.index_reader import inspect_index
from enterprisemind.retrieval.pipeline import RetrievalPipeline
from enterprisemind.services.factory import ApplicationServices, build_application_services
from fakes import (REWRITE_BUDGET, ROOT, FakeEmbeddingProvider, RecordingRetriever, ScriptedGenerationProvider,
                   corpus_copy, earlier_questions, index_settings, policy_hit, rewrite_json, understanding_json)

PASSWORD_TEXT = "Passwords must contain at least 14 characters."
MFA_TEXT = "Multi-factor authentication is mandatory for all named accounts."


def generation_settings() -> GenerationSettings:
    return GenerationSettings(name="qwen2.5:7b", base_url="http://ollama.test:11434", retry_backoff_seconds=0)


def answer_json(claim: str = "Passwords need at least 14 characters.", quote: str = PASSWORD_TEXT) -> str:
    return json.dumps({"status": "answered", "reason": "",
                       "claims": [{"text": claim, "evidence": [{"label": "E1", "quote": quote}]}]})


def build(rewrites: list | None = None, answers: list | None = None, hits: list | None = None,
          settings: MemorySettings | None = None):
    settings = settings if settings is not None else MemorySettings()
    provider = ScriptedGenerationProvider(rewrites, answers)
    retriever = RecordingRetriever(hits)
    answering = AnsweringPipeline(retriever, provider, generation_settings(), AnsweringSettings())
    store = ConversationMemoryStore(settings)
    conversation = ConversationPipeline(answering, IntentRouter(provider, settings, REWRITE_BUDGET), store, settings)
    return conversation, provider, retriever, store


def user_payload(messages: list[dict[str, str]]) -> dict:
    return json.loads(messages[1]["content"].split("\n", 1)[1])


def test_first_turn_uses_both_routing_stages_and_follow_up_uses_standalone_question() -> None:
    standalone = "Is the minimum password length mandatory for contractors?"
    conversation, provider, retriever, store = build(rewrites=[rewrite_json(question=standalone)],
                                                     answers=[answer_json(), answer_json()])
    session_id = store.create_session()
    first = conversation.ask(session_id, "What is the minimum password length?")
    # Every question is routed (intent detection), but an independent question keeps the user's words.
    assert first.status == "answered" and first.rewrite.outcome == "unchanged" and first.rewrite.routing_calls == 2
    assert first.effective_question == first.original_question and first.committed_turn_index == 1
    follow_up = conversation.ask(session_id, "Is it mandatory for contractors?")
    assert follow_up.rewrite.outcome == "rewritten" and follow_up.rewrite.performed
    assert follow_up.original_question == "Is it mandatory for contractors?"
    assert follow_up.effective_question == standalone and follow_up.answer.question == standalone
    assert retriever.calls == [("What is the minimum password length?", "reranked"), (standalone, "reranked")]
    for title in ("IntentDraft", "UnderstandingDraft", "AnswerDraft"):
        assert len(provider.calls_for(title)) == 2
    for messages in provider.calls_for("IntentDraft"):
        assert "history" not in user_payload(messages)  # stage 1 sees at most the newest earlier question
    assert "earlier_question" not in user_payload(provider.calls_for("IntentDraft")[0])
    assert user_payload(provider.calls_for("IntentDraft")[1])["earlier_question"] == "What is the minimum password length?"
    history = store.history(session_id)
    assert history[1].original_question == "Is it mandatory for contractors?"
    assert history[1].standalone_question == standalone and history[1].rewrite_outcome == "rewritten"


def test_explicit_topic_switch_retrieves_with_users_exact_question() -> None:
    new_topic = "When must I report a lost company laptop and to whom?"
    conversation, provider, retriever, store = build(rewrites=[rewrite_json("unchanged", "lost laptop?")],
                                                     answers=[answer_json(), answer_json()])
    session_id = store.create_session()
    conversation.ask(session_id, "How much earned leave do employees get?")
    result = conversation.ask(session_id, new_topic)
    assert result.rewrite.outcome == "unchanged" and result.effective_question == new_topic
    assert retriever.calls[-1] == (new_topic, "reranked")


@pytest.mark.parametrize("mode", ["baseline", "hybrid", "reranked"])
def test_retrieval_mode_propagates_to_every_turn(mode: str) -> None:
    conversation, _, retriever, store = build(rewrites=[rewrite_json(question="Is MFA mandatory for passwords?")],
                                              answers=[answer_json(), answer_json()])
    session_id = store.create_session()
    first = conversation.ask(session_id, "What is the password rule?", mode)
    second = conversation.ask(session_id, "And MFA?", mode)
    assert [call[1] for call in retriever.calls] == [mode, mode]
    assert first.retrieval_mode == second.retrieval_mode == second.answer.retrieval_mode == mode
    assert store.history(session_id)[1].retrieval_mode == mode


@pytest.mark.parametrize("rewrite_output,status,message", [
    (rewrite_json("clarification_needed"), "clarification_needed", NEUTRAL_CLARIFICATION),
    # An unusable stage 2 draft for an unresolved reference asks the user; it never guesses a search.
    ("{malformed", "clarification_needed", NEUTRAL_CLARIFICATION),
    (rewrite_json(question=""), "clarification_needed", NEUTRAL_CLARIFICATION),
    # An outage is reported as an outage, not as a request to rephrase.
    (GenerationUnavailableError("Ollama is unreachable"), "operational_error", OLLAMA_UNAVAILABLE),
])
def test_rewrite_failures_skip_retrieval_answering_and_memory(rewrite_output, status: str, message: str) -> None:
    conversation, provider, retriever, store = build(rewrites=[rewrite_output], answers=[answer_json()])
    session_id = store.create_session()
    conversation.ask(session_id, "What is the minimum password length?")
    result = conversation.ask(session_id, "What about that one?")
    assert result.status == status and result.message == message
    assert result.answer is None and result.effective_question is None and result.committed_turn_index is None
    assert len(retriever.calls) == 1 and len(provider.calls_for("AnswerDraft")) == 1
    # First turn + follow-up, no repair call in either stage.
    assert len(provider.calls_for("IntentDraft")) == 2 and len(provider.calls_for("UnderstandingDraft")) == 2
    assert len(store.history(session_id)) == 1


def test_failed_answers_are_not_committed_and_user_retry_succeeds() -> None:
    standalone = "Is MFA mandatory for passwords?"
    conversation, provider, _, store = build(
        rewrites=[rewrite_json(question=standalone), rewrite_json(question=standalone),
                  rewrite_json(question=standalone)],
        answers=[answer_json(), "bad draft", answer_json(quote="invented quote"),
                 GenerationUnavailableError("timed out"), answer_json()])
    session_id = store.create_session()
    conversation.ask(session_id, "What is the password rule?")
    invalid = conversation.ask(session_id, "And MFA?")
    assert invalid.status == "validation_failed" and invalid.committed_turn_index == 2
    unavailable = conversation.ask(session_id, "And MFA?")
    assert unavailable.status == "operational_error" and unavailable.message == OLLAMA_UNAVAILABLE
    assert unavailable.committed_turn_index == 3
    # A failure is remembered as "not answered" with no claims, never as a successful answer.
    for turn in store.history(session_id)[1:]:
        assert turn.answer_status == "not_answered" and turn.answer_text == UNANSWERED_NOTES["not_answered"]
    retry = conversation.ask(session_id, "And MFA?")
    assert retry.status == "answered" and retry.committed_turn_index == 4
    stored = json.dumps([turn.model_dump() for turn in store.history(session_id)])
    assert "bad draft" not in stored and "invented quote" not in stored and "timed out" not in stored
    # Each retry sees the earlier failures as questions with a "not answered" note.
    understanding_calls = provider.calls_for("UnderstandingDraft")[1:]
    assert [len(earlier_questions(messages)) for messages in understanding_calls] == [1, 2, 3]


def test_insufficient_evidence_is_kept_as_a_note_not_a_fact() -> None:
    abstention = json.dumps({"status": "insufficient_evidence", "claims": [], "reason": "Missing salary data"})
    conversation, provider, _, store = build(rewrites=[rewrite_json("unchanged", "x")],
                                             answers=[abstention, answer_json()])
    session_id = store.create_session()
    result = conversation.ask(session_id, "What is the CEO salary?")
    assert result.status == "insufficient_evidence" and result.committed_turn_index == 1
    assert store.history(session_id)[0].answer_text == INSUFFICIENT_HISTORY_NOTE
    conversation.ask(session_id, "What is the password rule?")
    assert provider.calls_for("UnderstandingDraft")[1][2]["content"] == NOT_FOUND_NOTE
    assert "Missing salary data" not in json.dumps(provider.calls)


def test_previous_answer_is_never_evidence_and_citations_come_from_current_retrieval() -> None:
    previous_claim = "Passwords need at least 14 characters."
    conversation, provider, retriever, store = build(
        rewrites=[rewrite_json(question="Is MFA mandatory for passwords?"),
                  rewrite_json(question="Is MFA mandatory for passwords?")],
        answers=[answer_json(previous_claim), answer_json("MFA is mandatory.", MFA_TEXT),
                 answer_json("Passwords need 14.", previous_claim), answer_json("Passwords need 14.", previous_claim)])
    session_id = store.create_session()
    first = conversation.ask(session_id, "What is the password rule?")
    retriever.hits = [policy_hit("occurrence-mfa", MFA_TEXT)]
    retriever.generation_id = "generation-2"
    second = conversation.ask(session_id, "And MFA?")
    answer_messages = provider.calls_for("AnswerDraft")[1]
    assert [item["text"] for item in user_payload(answer_messages)["evidence"]] == [MFA_TEXT]
    assert previous_claim not in json.dumps(answer_messages)
    assert second.answer.generation_id == "generation-2" and first.answer.generation_id == "generation-1"
    assert [citation.source.chunk_id for citation in second.answer.citations] == ["occurrence-mfa"]
    assert all(citation.source.generation_id == "generation-2" for citation in second.answer.citations)
    # Quoting the remembered previous answer is rejected: it is not in the current evidence.
    third = conversation.ask(session_id, "And MFA again?")
    assert third.status == "validation_failed" and third.answer.citations == []
    assert [attempt.validation_error for attempt in third.answer.attempts] == ["quotation_not_in_evidence"] * 2


def test_usage_and_latency_are_aggregated_only_from_reported_calls() -> None:
    conversation, _, _, store = build(
        rewrites=[rewrite_json(question="Is MFA mandatory for passwords?"), GenerationUnavailableError("down")],
        answers=[answer_json(), "bad", answer_json()])
    session_id = store.create_session()
    first = conversation.ask(session_id, "What is the password rule?")
    assert first.token_usage["rewrite"] == {"prompt_eval_count": 100, "eval_count": 20}  # two routing stages
    assert first.token_usage["total"] == {"prompt_eval_count": 200, "eval_count": 60}
    repaired = conversation.ask(session_id, "And MFA?")
    assert repaired.token_usage["rewrite"] == {"prompt_eval_count": 100, "eval_count": 20}
    assert repaired.token_usage["answer"] == {"prompt_eval_count": 200, "eval_count": 80}
    assert repaired.token_usage["total"] == {"prompt_eval_count": 300, "eval_count": 100}
    assert set(repaired.timings_seconds) == {"rewrite", "answer", "total"}
    assert repaired.timings_seconds["total"] >= repaired.timings_seconds["answer"]
    failed = conversation.ask(session_id, "And then?")
    # Stage 1 reported usage before stage 2 failed; the failed call adds nothing.
    stage_one = {"prompt_eval_count": 50, "eval_count": 10}
    assert failed.token_usage == {"rewrite": stage_one, "answer": {}, "total": stage_one}


def test_invalid_questions_modes_and_sessions_are_rejected_before_model_work() -> None:
    conversation, provider, retriever, store = build()
    session_id = store.create_session()
    for question in ("", "   ", None, 12, "x" * 2001, "é" * 1001):
        with pytest.raises(ValueError):
            conversation.ask(session_id, question)
    with pytest.raises(ValueError):
        conversation.ask(session_id, "Valid question?", "semantic")
    with pytest.raises(UnknownSessionError):
        conversation.ask("missing-session", "Valid question?")
    assert provider.calls == [] and retriever.calls == []


def test_unexpected_fault_has_a_request_id_and_never_logs_private_text(caplog) -> None:
    conversation, _, _, store = build(answers=[answer_json()])
    session_id = store.create_session()
    question = "What is the password rule?"
    real_answering = conversation.answering

    class BrokenAnswerer:
        def answer(self, question: str, mode: str = "reranked", *, trace=None) -> AnswerResult:
            raise KeyError("PRIVATE DOCUMENT TEXT")

    conversation.answering = BrokenAnswerer()
    with caplog.at_level(logging.INFO, logger="enterprisemind"):
        with pytest.raises(UnexpectedRequestError) as failure:
            conversation.ask(session_id, question)
        conversation.answering = real_answering
        recovered = conversation.ask(session_id, question)  # the shared lock was released
    assert len(failure.value.request_id) == 12 and recovered.status == "answered"
    assert recovered.request_id not in (None, failure.value.request_id)
    assert "KeyError" in caplog.text and "status=answered" in caplog.text
    assert "PRIVATE DOCUMENT TEXT" not in caplog.text and question not in caplog.text


def test_reset_during_in_flight_request_discards_that_turn() -> None:
    conversation, _, _, store = build(answers=[answer_json()])
    session_id = store.create_session()
    real_answering = conversation.answering

    class ResettingAnswerer:
        def answer(self, question: str, mode: str = "reranked", *, trace=None) -> AnswerResult:
            store.reset(session_id)  # e.g. the user pressed "clear" in another UI thread
            return real_answering.answer(question, mode)

    conversation.answering = ResettingAnswerer()
    result = conversation.ask(session_id, "What is the password rule?")
    assert result.status == "answered" and result.committed_turn_index is None
    assert store.history(session_id) == ()


def test_shared_pipeline_serializes_concurrent_requests() -> None:
    conversation, _, _, store = build()
    active = []
    overlaps = []

    class SlowAnswerer:
        def answer(self, question: str, mode: str = "reranked", *, trace=None) -> AnswerResult:
            active.append(question)
            if len(active) > 1:
                overlaps.append(question)
            time.sleep(0.05)
            active.remove(question)
            return AnswerResult(status="insufficient_evidence", answer="none", question=question,
                                retrieval_mode=mode, prompt_version="v")

    conversation.answering = SlowAnswerer()
    sessions = [store.create_session(), store.create_session()]
    threads = [threading.Thread(target=conversation.ask, args=(session_id, f"Question {index}?"))
               for index, session_id in enumerate(sessions)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert overlaps == []
    assert [len(store.history(session_id)) for session_id in sessions] == [1, 1]


class QuotingProvider(ScriptedGenerationProvider):
    """Answers by quoting the first supplied evidence item, so real-index tests stay valid."""

    def generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse:
        if schema["title"] == "AnswerDraft":
            evidence = user_payload(messages)["evidence"][0]
            self.outputs["AnswerDraft"] = [json.dumps({"status": "answered", "reason": "", "claims": [{
                "text": "The support evidence is cited.",
                "evidence": [{"label": evidence["label"], "quote": evidence["text"]}]}]})]
        return super().generate(messages, schema)


def test_conversation_across_index_publication_uses_latest_generation_and_never_writes(tmp_path: Path) -> None:
    settings = index_settings(tmp_path, corpus_copy(tmp_path))
    first_build = build_index(settings, FakeEmbeddingProvider())
    state_before = inspect_index(settings)
    provider = QuotingProvider(rewrites=[rewrite_json(question="How many desk working hours apply to support?")])
    answering = AnsweringPipeline(RetrievalPipeline(settings, RetrievalSettings(), FakeEmbeddingProvider()),
                                  provider, generation_settings(), AnsweringSettings())
    memory = MemorySettings()
    store = ConversationMemoryStore(memory)
    conversation = ConversationPipeline(answering, IntentRouter(provider, memory, REWRITE_BUDGET), store, memory)
    session_id = store.create_session()
    first = conversation.ask(session_id, "desk working hours for support", "hybrid")
    assert first.answer.generation_id == first_build.generation_id
    assert inspect_index(settings) == state_before
    # Explicitly simulated external writer publishes between turns.
    path = settings.ingestion.documents / "it_support_guide.txt"
    path.write_text(path.read_text(encoding="utf-8").replace("4 desk working hours", "9 desk working hours"),
                    encoding="utf-8")
    second_build = build_index(settings, FakeEmbeddingProvider())
    state_after_publication = inspect_index(settings)
    second = conversation.ask(session_id, "And what about them now?", "hybrid")
    assert second.answer.generation_id == second_build.generation_id != first_build.generation_id
    for result, generation_id in ((first, first_build.generation_id), (second, second_build.generation_id)):
        assert result.answer.citations
        for citation in result.answer.citations:
            assert citation.source.generation_id == generation_id
        for item in result.answer.retrieved:
            assert item.generation_id == generation_id
    assert any("9 desk working hours" in item.text for item in second.answer.context.evidence)
    assert all("4 desk working hours" not in item.text for item in second.answer.context.evidence)
    assert [turn.generation_id for turn in store.history(session_id)] == [first_build.generation_id,
                                                                          second_build.generation_id]
    assert inspect_index(settings) == state_after_publication


def test_module5_cli_wrapper_and_single_turn_api_remain_compatible() -> None:
    from scripts.ask import configured_pipeline
    pipeline = configured_pipeline(ROOT / "config.yaml")
    try:
        assert isinstance(pipeline, AnsweringPipeline)
        assert pipeline.generation_settings.name == "qwen2.5:14b"
    finally:
        pipeline.provider.close()
        pipeline.retrieval.provider.close()
    legacy = AnswerResult(status="insufficient_evidence", answer="x", question="q", retrieval_mode="hybrid",
                          prompt_version="v")
    assert legacy.retrieved == [] and legacy.citations == []
    single = AnsweringPipeline(RecordingRetriever(), ScriptedGenerationProvider(answers=[answer_json()]),
                               generation_settings(), AnsweringSettings()).answer("Password rule?", "hybrid")
    assert single.status == "answered" and single.question == "Password rule?"


class RecordingTransport(httpx.MockTransport):
    """Counts how often it is closed; no request is sent in the lifecycle test."""

    def __init__(self) -> None:
        super().__init__(lambda request: httpx.Response(500))
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


def test_application_services_close_owned_clients_once_and_never_injected_ones(monkeypatch) -> None:
    owned_transport = RecordingTransport()
    monkeypatch.setattr("enterprisemind.generation.ollama.httpx.HTTPTransport", lambda: owned_transport)
    services = build_application_services(ROOT / "config.yaml")
    assert isinstance(services, ApplicationServices)
    assert services.conversation.router.provider is services.answering.provider
    assert services.conversation.document_lister is not None
    session_id = services.memory.create_session()
    assert services.memory.history(session_id) == ()
    with services:
        pass
    assert services.closed
    assert owned_transport.close_count == 1
    assert services.answering.retrieval.provider._client.is_closed
    services.close()  # idempotent
    assert owned_transport.close_count == 1
    injected_transport = RecordingTransport()
    OllamaGenerationProvider(generation_settings(), transport=injected_transport).close()
    assert injected_transport.close_count == 0
    injected = httpx.Client(base_url="http://ollama.test:11434")
    embedding_settings = services.answering.retrieval.index_settings.embeddings
    OllamaEmbeddingProvider(embedding_settings, client=injected).close()
    assert not injected.is_closed
    injected.close()


def test_routing_prompt_over_budget_is_a_safe_failure_without_any_model_call() -> None:
    settings = MemorySettings()
    provider = ScriptedGenerationProvider(answers=[answer_json()])
    retriever = RecordingRetriever()
    answering = AnsweringPipeline(retriever, provider, generation_settings(), AnsweringSettings())
    store = ConversationMemoryStore(settings)
    conversation = ConversationPipeline(answering, IntentRouter(provider, settings, 100), store, settings)
    session_id = store.create_session()
    # Every question is routed now, so an impossible budget refuses even a first question.
    result = conversation.ask(session_id, "What is the minimum password length?")
    assert result.status == "rewrite_failed" and result.message == REWRITE_TOO_LONG_MESSAGE
    assert result.answer is None and retriever.calls == [] and store.history(session_id) == ()
    assert provider.calls == []


def test_services_close_waits_for_an_in_flight_request() -> None:
    conversation, provider, retriever, store = build(answers=[answer_json()])
    retriever.provider = None  # the fake retriever owns no embedding client
    services = ApplicationServices(answering=conversation.answering, conversation=conversation, memory=store)
    events: list[str] = []
    conversation.request_lock.acquire()  # simulate a request holding the shared stack
    closer = threading.Thread(target=lambda: (services.close(), events.append("closed")))
    closer.start()
    time.sleep(0.05)
    events.append("request finished")
    conversation.request_lock.release()
    closer.join(timeout=2)
    assert events == ["request finished", "closed"] and services.closed


def test_topic_switch_after_failed_turns_searches_the_new_topic_and_keeps_follow_ups() -> None:
    """Observed live on 16 December: two answers failed validation, then "okay tell me about leaves"
    was called self-contained but rewritten with the old subject's wording. The history-free second
    rewrite is searched instead; the failed turns stay in memory and a later follow-up still works."""
    first, second = "What are the onboarding formalities?", "Which formalities do I complete when joining?"
    contaminated, clean = "What leave formalities apply to onboarding employees?", "What is the leave policy?"
    carry_forward = "Can earned leave be carried forward?"
    rejected = answer_json(quote="Text that is not in the evidence.")
    conversation, provider, retriever, store = build(
        rewrites=[understanding_json(False, (second,)), understanding_json(False, (contaminated,)),
                  rewrite_json(question=carry_forward)],
        answers=[rejected, rejected, rejected, rejected, answer_json(), answer_json()])
    provider.alone_rewrites = [understanding_json(False, (first,)), understanding_json(False, (second,)),
                               understanding_json(False, (clean,))]
    session_id = store.create_session()
    assert conversation.ask(session_id, first).status == "validation_failed"
    assert conversation.ask(session_id, second).status == "validation_failed"
    assert [turn.answer_status for turn in store.history(session_id)] == ["not_answered", "not_answered"]

    switch = conversation.ask(session_id, "okay tell me about leaves")
    assert switch.status == "answered" and switch.effective_question == clean
    assert retriever.calls[-1][0] == clean and switch.rewrite.requires_history is False
    assert switch.rewrite.rejected_questions == [contaminated]

    follow_up = conversation.ask(session_id, "What about carry-forward?")
    assert follow_up.effective_question == carry_forward and follow_up.rewrite.requires_history is True
    assert follow_up.rewrite.routing_calls == 2  # follow-ups are not rewritten a second time
    assert clean in earlier_questions(provider.calls_for("UnderstandingDraft")[-1])


def test_legitimate_partial_sub_answer_keeps_the_multi_question_partial_contract(monkeypatch) -> None:
    """Question 1 passes; question 2 has one supported need and one unanswered need."""
    from enterprisemind.generation.prompts import LATEST_ANSWER_PROMPT_VERSION as version

    def draft(*claims: tuple[str, str]) -> str:
        needs = []
        for number, (quote, text) in enumerate(claims, start=1):
            needs.append({"need": f"need {number}", "claims": [{"evidence": [{"label": "E1", "quote": quote}],
                                                                "text": text}]})
        return json.dumps({"needs": needs})

    password = draft((PASSWORD_TEXT, "Passwords need at least 14 characters."))
    partial_data = json.loads(password)
    partial_data["needs"].append({"need": "password expiry", "claims": []})
    partial = json.dumps(partial_data)
    questions = ("What is the password length?", "What are the password rules?")
    provider = ScriptedGenerationProvider(answers=[password, partial],
                                          alone_rewrites=[understanding_json(questions=questions)] * 2)
    settings = MemorySettings()
    answering = AnsweringPipeline(RecordingRetriever(), provider, generation_settings(),
                                  AnsweringSettings(prompt_version=version))
    store = ConversationMemoryStore(settings)
    conversation = ConversationPipeline(answering, IntentRouter(provider, settings, REWRITE_BUDGET), store, settings)
    session_id = store.create_session()
    from contextlib import nullcontext
    monkeypatch.setattr(answering, "pin_index", lambda: nullcontext(None))
    result = conversation.ask(session_id, "Password length and rules?")
    assert [answer.status for answer in result.sub_answers] == ["answered", "partially_answered"]
    assert result.status == "partially_answered"
    assert "Topics not covered in this answer:" in result.message
    assert "expire every 30" not in result.message and "[Q2:E1]" in result.message
    assert all("expire" not in turn.answer_text for turn in store.history(session_id))
