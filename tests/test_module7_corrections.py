"""UI reliability: request locking and reset, closed services, citation wording and unknown usage (offline, scripted models)."""

from pathlib import Path
import threading

import pytest

from enterprisemind.generation.base import GenerationUnavailableError
from enterprisemind.pipelines.answering import ServicesClosedError
from enterprisemind.pipelines.conversation import StaleRequestError
from enterprisemind.retrieval.pipeline import QuestionValidationError
from enterprisemind.ui.components.diagnostics import STATUS_BADGES, diagnostic_rows
from enterprisemind.ui.state import (SERVICES_CLOSED_NOTICE, BrowserConversation, ChatExchange, ask_question,
                                     get_browser_conversation, reset_conversation)
from ui_fakes import answer_json, make_services


def new_conversation(services) -> BrowserConversation:
    return get_browser_conversation({}, services.memory)


def run_in_thread(target) -> tuple[threading.Thread, list]:
    outcome: list = []
    worker = threading.Thread(target=lambda: outcome.append(target()))
    worker.start()
    return worker, outcome


def wait_until_queued(lock: threading.Lock, worker: threading.Thread) -> None:
    """Give the worker time to reach the lock; it must still be alive (blocked)."""
    worker.join(timeout=0.2)
    assert worker.is_alive() and lock.locked()


def test_queued_request_from_a_browser_that_reset_never_commits(tmp_path: Path) -> None:
    """Sequence: A holds the lock, B queues, B resets, A releases, B resumes."""
    services, provider, retriever = make_services(tmp_path, answers=[answer_json()])
    browser_a = new_conversation(services)
    browser_b = new_conversation(services)
    lock = services.conversation.request_lock
    lock.acquire()  # 1. the first request holds the pipeline lock
    worker, outcome = run_in_thread(lambda: ask_question(browser_b, services.conversation, services.memory,
                                                         "Minimum password length?", "reranked"))
    wait_until_queued(lock, worker)  # 2. B's request is queued
    reset_conversation(browser_b, services.memory)  # 3. B resets before acquiring the lock
    lock.release()  # 4. the first request releases the lock
    worker.join(timeout=2)  # 5. the old queued request resumes
    assert outcome == [None]
    assert browser_b.exchanges == [] and browser_b.notice is None
    assert services.memory.history(browser_b.session_id) == ()  # backend memory unaffected
    assert provider.calls == [] and retriever.calls == []  # the stale request never ran
    assert browser_a.exchanges == []


def test_pipeline_refuses_a_request_whose_session_was_reset_while_waiting(tmp_path: Path) -> None:
    services, provider, _ = make_services(tmp_path, answers=[answer_json()])
    session_id = services.memory.create_session()
    lock = services.conversation.request_lock
    lock.acquire()
    errors: list = []

    def queued_ask() -> None:
        try:
            services.conversation.ask(session_id, "Minimum password length?")
        except StaleRequestError as error:
            errors.append(error)

    worker = threading.Thread(target=queued_ask)
    worker.start()
    wait_until_queued(lock, worker)
    services.memory.reset(session_id)
    lock.release()
    worker.join(timeout=2)
    assert len(errors) == 1 and provider.calls == []
    assert services.memory.history(session_id) == ()


def test_reset_during_inference_still_discards_the_turn(tmp_path: Path) -> None:
    """The request started before reset; epoch blocks commit, revision blocks display."""
    services, _, _ = make_services(tmp_path, answers=[answer_json()])
    conversation = new_conversation(services)
    real_ask = services.conversation.ask

    class ResetDuringRequest:
        def ask(self, session_id: str, question: str, mode: str):
            result = real_ask(session_id, question, mode)
            reset_conversation(conversation, services.memory)
            return result

    assert ask_question(conversation, ResetDuringRequest(), services.memory, "Password length?", "reranked") is None
    assert conversation.exchanges == [] and services.memory.history(conversation.session_id) == ()


def test_stale_validation_notice_does_not_reappear_after_reset(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path)
    conversation = new_conversation(services)

    class RejectAfterReset:
        def ask(self, session_id: str, question: str, mode: str):
            reset_conversation(conversation, services.memory)
            raise QuestionValidationError("Question must be a nonempty string")

    assert ask_question(conversation, RejectAfterReset(), services.memory, " ", "reranked") is None
    assert conversation.notice is None


def test_validation_notice_is_shown_when_no_reset_happened(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path)
    conversation = new_conversation(services)
    assert ask_question(conversation, services.conversation, services.memory, "   ", "reranked") is None
    assert conversation.notice is not None


def test_new_request_after_close_raises_and_never_touches_providers(tmp_path: Path) -> None:
    """Closed services refuse new requests with a typed error."""
    services, provider, retriever = make_services(tmp_path, answers=[answer_json()])
    session_id = services.memory.create_session()
    services.close()
    with pytest.raises(ServicesClosedError):
        services.conversation.ask(session_id, "Minimum password length?")
    with pytest.raises(ServicesClosedError):
        services.answering.answer("Minimum password length?")
    assert provider.calls == [] and retriever.calls == []


def test_close_during_an_active_request_waits_and_later_requests_are_refused(tmp_path: Path) -> None:
    services, provider, _ = make_services(tmp_path, answers=[answer_json()])
    session_id = services.memory.create_session()
    started, release = threading.Event(), threading.Event()
    real_generate = provider.generate

    def slow_generate(messages, schema):
        started.set()
        release.wait(timeout=2)
        return real_generate(messages, schema)

    provider.generate = slow_generate
    active, active_outcome = run_in_thread(lambda: services.conversation.ask(session_id, "Minimum password length?"))
    started.wait(timeout=2)
    closer, _ = run_in_thread(services.close)
    closer.join(timeout=0.2)
    assert closer.is_alive() and services.closed is False  # close waits for the active request
    release.set()
    active.join(timeout=2)
    closer.join(timeout=2)
    assert active_outcome[0].status == "answered" and services.closed is True
    with pytest.raises(ServicesClosedError):
        services.conversation.ask(session_id, "Another question?")


def test_close_with_a_queued_request_never_uses_closed_providers(tmp_path: Path) -> None:
    services, provider, _ = make_services(tmp_path, answers=[answer_json()])
    session_id = services.memory.create_session()
    lock = services.conversation.request_lock
    used_after_close: list[bool] = []
    real_generate = provider.generate

    def checking_generate(messages, schema):
        used_after_close.append(services.closed)
        return real_generate(messages, schema)

    provider.generate = checking_generate
    outcomes: list = []

    def queued_ask() -> None:
        try:
            outcomes.append(services.conversation.ask(session_id, "Minimum password length?").status)
        except ServicesClosedError:
            outcomes.append("refused")

    lock.acquire()
    asker = threading.Thread(target=queued_ask)
    asker.start()
    closer = threading.Thread(target=services.close)
    closer.start()
    asker.join(timeout=0.2)
    lock.release()
    asker.join(timeout=2)
    closer.join(timeout=2)
    # Either order is safe: the request ran before close, or it was refused after close.
    assert outcomes in (["answered"], ["refused"])
    assert True not in used_after_close and services.closed is True


def test_ui_shows_a_notice_when_services_closed(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path)
    conversation = new_conversation(services)
    services.close()
    assert ask_question(conversation, services.conversation, services.memory, "Password length?", "reranked") is None
    assert conversation.notice == SERVICES_CLOSED_NOTICE and conversation.exchanges == []


def test_answer_badge_does_not_claim_grounded_correctness() -> None:
    """Citation integrity is not factual correctness."""
    label, _ = STATUS_BADGES["answered"]
    assert label == "Answer with citations" and "ground" not in label.lower()


def test_failed_generation_call_is_not_reported_as_zero_attempts(tmp_path: Path) -> None:
    """A call that failed before returning metadata is reported as unknown, not zero."""
    services, _, _ = make_services(tmp_path, answers=[GenerationUnavailableError("down")])
    session_id = services.memory.create_session()
    result = services.conversation.ask(session_id, "Minimum password length?")
    assert result.status == "operational_error" and result.answer.generation_call_failed is True
    rows = diagnostic_rows(ChatExchange(question="Minimum password length?", result=result, ui_elapsed_seconds=0.1))
    attempts = [row["Value"] for row in rows if row["Item"] == "Model responses received"]
    assert attempts == ["0 (HTTP attempts for these: 0); one further call failed before returning metadata "
                        "(HTTP attempts not reported)"]
