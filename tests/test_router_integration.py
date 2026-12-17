"""Opt-in real Ollama/Qwen intent-routing checks (pytest -m requires_models).

Synthetic or public development-style questions only. These check routing behaviour of the
real model on a few scenarios; they are smoke checks, not an accuracy evaluation, and a
pass says nothing about whether the final answer is factually correct.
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


def ask_all(services, *questions: str):
    session_id = services.memory.create_session()
    results = []
    for question in questions:
        results.append(services.conversation.ask(session_id, question))
    return results


def test_real_scenario_a_independent_question_keeps_original(services) -> None:
    (result,) = ask_all(services, "What is the minimum password length?")
    assert result.rewrite.intent == "knowledge_search", result.rewrite.model_dump_json()
    assert result.effective_question == "What is the minimum password length?"
    assert result.rewrite.routing_calls == 2


def test_real_scenario_b_follow_up_drops_full_time_constraint(services) -> None:
    _, follow_up = ask_all(services, "How many earned leave days do full-time employees receive?",
                           "What about interns?")
    assert follow_up.rewrite.outcome == "rewritten", follow_up.rewrite.model_dump_json()
    standalone = follow_up.effective_question.casefold()
    assert "intern" in standalone and "leave" in standalone and "full-time" not in standalone


def test_real_scenario_c_topic_switch_has_no_password_contamination(services) -> None:
    _, switched = ask_all(services, "What is the password policy?", "Tell me the notice period.")
    assert switched.rewrite.intent == "knowledge_search", switched.rewrite.model_dump_json()
    assert "password" not in (switched.effective_question or "").casefold()


def test_real_scenario_d_discovery_uses_metadata_without_retrieval(services) -> None:
    *_, discovery = ask_all(services, "What is the minimum password length?", "What policies do you have?")
    assert discovery.rewrite.route == "document_discovery", discovery.rewrite.model_dump_json()
    assert discovery.answer is None and "leave_policy.pdf" in discovery.message


def test_real_scenario_e_capability_question_is_not_a_policy_search(services) -> None:
    (result,) = ask_all(services, "Do you know about me?")
    assert result.rewrite.route == "assistant_capability", result.rewrite.model_dump_json()
    assert result.answer is None


def test_real_scenario_m_security_overview_is_not_narrowed_to_earlier_topic(services) -> None:
    _, summary = ask_all(services, "What is the minimum password length?", "Tell me about the security policy.")
    assert summary.rewrite.intent == "knowledge_search", summary.rewrite.model_dump_json()
    assert "length" not in (summary.effective_question or "").casefold()
