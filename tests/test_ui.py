"""Offline Streamlit AppTest checks of the Module 7 page with scripted model services.

AppTest runs the real page script in-process. Two AppTest instances have separate
session_state but share the process-wide cache_resource, like two browser sessions on one
server. This simulates, but does not prove, every property of a real multi-browser run.
"""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from enterprisemind.core.config import RetrievalSettings
from enterprisemind.generation.base import GenerationUnavailableError
from enterprisemind.generation.validation import INSUFFICIENT_MESSAGE
from enterprisemind.pipelines.conversation import (ANSWER_UNAVAILABLE_MESSAGE, CLARIFICATION_MESSAGE,
                                                   REWRITE_FAILED_MESSAGE)
from enterprisemind.pipelines.indexing import build_index, inspect_index
from enterprisemind.retrieval.pipeline import RetrievalPipeline
from enterprisemind.ui.state import EXPIRED_NOTICE, STATE_KEY
import ui_fakes
from fakes import FakeEmbeddingProvider, corpus_copy, index_settings, policy_hit
from ui_fakes import answer_json, insufficient_json, make_services, rewrite_json

QUESTION = "What is the minimum password length?"


@pytest.fixture(autouse=True)
def clear_resource_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def start(services) -> AppTest:
    ui_fakes.install(services)
    app = AppTest.from_file(str(ui_fakes.SCRIPT), default_timeout=30)
    app.run()
    assert not app.exception
    return app


def submit(app: AppTest, question: str) -> AppTest:
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    return app


def texts(app: AppTest) -> list[str]:
    return [element.value for element in app.text]


def markdown(app: AppTest) -> list[str]:
    return [element.value for element in app.markdown]


def expander_labels(app: AppTest) -> list[str]:
    return [element.label for element in app.expander]


def test_initial_page_shows_title_welcome_examples_and_default_reranked_mode(tmp_path: Path) -> None:
    services, provider, retriever = make_services(tmp_path)
    app = start(services)
    assert app.title[0].value == "EnterpriseMind AI"
    assert app.subheader[0].value == "Employee Knowledge Assistant"
    assert app.button(key="example_0").label.startswith("How many earned leave days")
    assert app.sidebar.radio[0].value == "reranked" and app.toggle(key="show_diagnostics").value is False
    assert app.sidebar.warning[0].value.startswith("No published index")  # real metadata, tmp path empty
    assert provider.calls == [] and retriever.calls == [] and len(app.chat_input) == 1


def test_answer_with_citations_and_evidence_runs_once_and_reruns_never_repeat_it(tmp_path: Path) -> None:
    services, provider, retriever = make_services(tmp_path, answers=[answer_json()])
    app = submit(start(services), QUESTION)
    assert ":green-badge[Answer with citations]" in markdown(app)
    assert "Passwords need at least 14 characters. [E1]" in texts(app)
    assert any(label.startswith("E1") and "security" in label for label in expander_labels(app))
    assert any("Page: 2" in value for value in texts(app))
    assert "“Passwords must contain at least 14 characters.”" in texts(app)
    assert "Retrieved evidence (1 passages)" in expander_labels(app)
    evidence_table = app.dataframe[0].value
    assert list(evidence_table["Context"]) == ["In prompt"] and list(evidence_table["Cited"]) == ["yes"]
    calls_after_answer = (len(provider.calls), list(retriever.calls))
    app.toggle(key="show_diagnostics").set_value(True).run()
    app.sidebar.radio[0].set_value("hybrid").run()
    app.run()
    assert (len(provider.calls), retriever.calls) == calls_after_answer
    assert texts(app).count(QUESTION) == 1


def test_mode_selection_propagates_to_retrieval(tmp_path: Path) -> None:
    services, _, retriever = make_services(tmp_path, answers=[answer_json()])
    app = start(services)
    app.sidebar.radio[0].set_value("baseline").run()
    submit(app, QUESTION)
    assert retriever.calls == [(QUESTION, "baseline")]


def test_example_button_submits_its_question_once(tmp_path: Path) -> None:
    services, _, retriever = make_services(tmp_path, answers=[answer_json()])
    app = start(services)
    app.button(key="example_1").click().run()
    assert retriever.calls == [("What is the minimum password length and is MFA mandatory?", "reranked")]
    app.run()
    assert len(retriever.calls) == 1


def test_multi_turn_history_reset_and_memory(tmp_path: Path) -> None:
    standalone = "Is the minimum password length mandatory for contractors?"
    services, provider, retriever = make_services(tmp_path, rewrites=[rewrite_json(question=standalone)],
                                                  answers=[answer_json(), answer_json()])
    app = submit(start(services), QUESTION)
    submit(app, "Is it mandatory for contractors?")
    assert texts(app).count(QUESTION) == 1 and "Is it mandatory for contractors?" in texts(app)
    assert retriever.calls[-1] == (standalone, "reranked")
    conversation = app.session_state[STATE_KEY]
    assert len(conversation.exchanges) == 2 and len(services.memory.history(conversation.session_id)) == 2
    app.button[-1].click().run()  # "New conversation" is the last button (sidebar)
    assert app.session_state[STATE_KEY].exchanges == [] and services.memory.history(conversation.session_id) == ()
    assert app.button(key="example_0")  # welcome state is back
    assert services.closed is False and ui_fakes.LOAD_COUNT == 1


def test_two_browser_sessions_are_isolated_and_share_one_cached_service(tmp_path: Path) -> None:
    services, _, retriever = make_services(tmp_path, answers=[answer_json(), answer_json()])
    first = submit(start(services), QUESTION)
    second = AppTest.from_file(str(ui_fakes.SCRIPT), default_timeout=30)
    second.run()
    assert second.session_state[STATE_KEY].exchanges == []  # nothing leaks across sessions
    submit(second, "What is the password rule?")
    first_id = first.session_state[STATE_KEY].session_id
    second_id = second.session_state[STATE_KEY].session_id
    assert first_id != second_id
    assert [turn.original_question for turn in services.memory.history(first_id)] == [QUESTION]
    assert [turn.original_question for turn in services.memory.history(second_id)] == ["What is the password rule?"]
    assert ui_fakes.LOAD_COUNT == 1  # cached resource reused, never rebuilt per session or rerun


def test_evicted_session_shows_notice_and_starts_fresh(tmp_path: Path) -> None:
    services, _, retriever = make_services(tmp_path, answers=[answer_json()])
    app = submit(start(services), QUESTION)
    old_id = app.session_state[STATE_KEY].session_id
    services.memory.delete_session(old_id)
    submit(app, "Is it mandatory for contractors?")
    assert app.warning[0].value.replace("\\", "") == EXPIRED_NOTICE
    assert app.session_state[STATE_KEY].session_id != old_id and app.session_state[STATE_KEY].exchanges == []
    assert QUESTION not in texts(app) and len(retriever.calls) == 1


@pytest.mark.parametrize(("rewrites", "answers", "status_label", "message"), [
    ([], [insufficient_json("Reason text the user must not see.")], "Insufficient evidence", INSUFFICIENT_MESSAGE),
    ([rewrite_json("clarification_needed", "", "UNTRUSTED clarification at http://evil.test")], [answer_json()],
     "Clarification needed", CLARIFICATION_MESSAGE),
    (["not json"], [answer_json()], "Follow-up not understood", REWRITE_FAILED_MESSAGE),
    ([], ["RAW DRAFT not json", "RAW DRAFT again"], "Answer not validated", "A grounded answer could not be validated."),
    ([], [GenerationUnavailableError("Ollama at http://secret-host:11434 unreachable")], "Service error",
     ANSWER_UNAVAILABLE_MESSAGE),
])
def test_every_status_uses_a_safe_fixed_message(tmp_path: Path, rewrites, answers, status_label, message) -> None:
    needs_history = bool(rewrites)
    services, _, _ = make_services(tmp_path, rewrites=rewrites, answers=([answer_json()] if needs_history else [])
                                   + answers)
    app = start(services)
    if needs_history:
        submit(app, QUESTION)
    submit(app, "What about that one?" if needs_history else QUESTION)
    assert any(status_label in value for value in markdown(app))
    assert message in texts(app)
    page_text = " ".join(texts(app) + markdown(app))
    for hidden in ("Reason text", "UNTRUSTED clarification", "RAW DRAFT", "secret-host"):
        assert hidden not in page_text


def test_missing_index_is_an_operational_error_not_insufficient_evidence(tmp_path: Path) -> None:
    settings = index_settings(tmp_path, corpus_copy(tmp_path))
    retriever = RetrievalPipeline(settings, RetrievalSettings(), FakeEmbeddingProvider(), scorer=None)
    services, provider, _ = make_services(tmp_path, retriever=retriever)
    app = start(services)
    app.sidebar.radio[0].set_value("hybrid").run()
    submit(app, QUESTION)
    assert any("Service error" in value for value in markdown(app))
    assert ANSWER_UNAVAILABLE_MESSAGE in texts(app) and INSUFFICIENT_MESSAGE not in texts(app)
    assert provider.calls_for("AnswerDraft") == [] and not settings.storage.metadata_db.exists()


def test_invalid_question_shows_warning_without_inference(tmp_path: Path) -> None:
    services, provider, retriever = make_services(tmp_path)
    app = submit(start(services), "    ")
    assert app.warning and "nonempty" in app.warning[0].value
    assert provider.calls == [] and retriever.calls == []


def test_diagnostics_are_hidden_by_default_and_shown_on_toggle(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path, answers=[answer_json()])
    app = submit(start(services), QUESTION)
    assert "Request diagnostics" not in expander_labels(app)
    app.toggle(key="show_diagnostics").set_value(True).run()
    assert "Request diagnostics" in expander_labels(app)
    diagnostics = "\n".join(texts(app))
    assert f"Original question: {QUESTION}" in diagnostics and "Retrieval mode: reranked" in diagnostics
    assert "Pinned index generation: generation-1" in diagnostics
    assert "**Timing**" in markdown(app) and "**Tokens**" in markdown(app)


def test_untrusted_question_answer_and_metadata_are_never_rendered_as_markdown(tmp_path: Path) -> None:
    hostile = "See ![tracker](http://evil.test/pixel.png) and [the real policy](http://evil.test/fake)"
    hit = policy_hit(source="pol](http://evil.test).pdf")
    services, _, _ = make_services(tmp_path, answers=[answer_json(claim=hostile)], hits=[hit])
    app = submit(start(services), f"Question with <img src=x onerror=alert(1)> {hostile}")
    assert any(hostile in value for value in texts(app))
    for value in markdown(app) + expander_labels(app):
        assert "](http" not in value and "<img" not in value


def test_ui_conversation_does_not_mutate_the_index(tmp_path: Path) -> None:
    settings = index_settings(tmp_path, corpus_copy(tmp_path))
    embedder = FakeEmbeddingProvider()
    build_index(settings, embedder)
    before = inspect_index(settings)
    retriever = RetrievalPipeline(settings, RetrievalSettings(), embedder, scorer=None)
    services, _, _ = make_services(tmp_path, retriever=retriever, answers=[insufficient_json()])
    app = start(services)
    assert app.sidebar.metric[0].value == str(before["generations"][0]["documents"])
    app.sidebar.radio[0].set_value("hybrid").run()
    submit(app, "What is the current salary of the head of engineering?")
    assert inspect_index(settings) == before
    assert app.session_state[STATE_KEY].exchanges[0].result.answer.generation_id == before["active_generation_id"]


def test_direct_route_badge_and_summary_notice_render_safely(tmp_path: Path) -> None:
    from fakes import router_json
    from enterprisemind.pipelines.conversation import SUMMARY_NOTICE
    services, _, retriever = make_services(tmp_path, routes=[router_json("document_discovery"),
                                                             router_json("policy_summary")],
                                           answers=[answer_json()], document_lister=lambda: [])
    app = submit(start(services), "What policies do you have?")
    assert ":violet-badge[Available documents]" in markdown(app)
    assert retriever.calls == []
    submit(app, "Tell me about the security policy.")
    assert any(SUMMARY_NOTICE in element.value for element in app.info)
    assert retriever.calls == [("Tell me about the security policy.", "reranked")]
