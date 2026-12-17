"""Opt-in real Ollama/Qwen conversation checks; development-style questions only.

These are smoke checks of real rewriting behaviour, not a formal evaluation.
"""

import pytest

from enterprisemind.services.factory import build_application_services
from fakes import ROOT

pytestmark = [pytest.mark.integration, pytest.mark.requires_models]


@pytest.fixture(scope="module")
def services():
    application = build_application_services(ROOT / "config.yaml")
    yield application
    application.close()


def test_real_follow_up_resolves_earned_leave_carry_forward(services) -> None:
    session_id = services.memory.create_session()
    first = services.conversation.ask(session_id, "How much earned leave do regular full-time employees get?")
    assert first.status == "answered", first.model_dump_json()
    follow_up = services.conversation.ask(session_id, "What about carry-forward and its expiry?")
    assert follow_up.rewrite.outcome == "rewritten", follow_up.model_dump_json()
    standalone = follow_up.effective_question.casefold()
    assert "leave" in standalone and "carry" in standalone
    assert follow_up.original_question == "What about carry-forward and its expiry?"
    assert follow_up.status in ("answered", "insufficient_evidence"), follow_up.model_dump_json()
    assert any(item.source_filename == "leave_policy.pdf" for item in follow_up.answer.retrieved)
    for citation in follow_up.answer.citations:
        assert citation.source.generation_id == follow_up.answer.generation_id
    assert follow_up.token_usage["rewrite"]["eval_count"] > 0


def test_real_topic_switch_does_not_inject_previous_topic(services) -> None:
    session_id = services.memory.create_session()
    services.conversation.ask(session_id, "How much earned leave do regular full-time employees get?")
    switched = services.conversation.ask(session_id, "When must I report a lost company laptop and to whom?")
    assert switched.rewrite.outcome in ("unchanged", "rewritten"), switched.model_dump_json()
    assert "leave" not in switched.effective_question.casefold()
    assert switched.status in ("answered", "insufficient_evidence"), switched.model_dump_json()


def test_real_reset_removes_history_from_rewriting(services) -> None:
    session_id = services.memory.create_session()
    services.conversation.ask(session_id, "How much earned leave do regular full-time employees get?")
    services.memory.reset(session_id)
    after_reset = services.conversation.ask(session_id, "What about carry-forward?")
    # The router is still called (intent detection) but sees no history after the reset.
    assert after_reset.rewrite.history_turns_used == 0 and after_reset.rewrite.selected_history_turns == []
    assert after_reset.effective_question in (None, "What about carry-forward?"), after_reset.model_dump_json()
