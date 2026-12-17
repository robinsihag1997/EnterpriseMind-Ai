"""The AI assistant page, for one Streamlit script run.

Streamlit reruns the whole script after every click. A model call happens only in the run in
which a question was submitted: that run calls ``ConversationPipeline.ask`` once through
``ask_question`` and then reruns. Later runs only redraw stored results, so changing a widget
never repeats a model call.
"""

from collections.abc import Callable
from functools import partial
import logging

import streamlit as st

from enterprisemind.core.config import GenerationSettings
from enterprisemind.services.factory import ApplicationServices
from enterprisemind.memory.models import PendingClarification
from enterprisemind.memory.store import ConversationMemoryStore, UnknownSessionError
from enterprisemind.ui.components.chat import (APP_TITLE, CUSTOM_REPLY_FLAG_KEY, close_custom_reply, render_clarification_choices, render_exchange, render_header,
                         render_pending, render_sidebar, render_welcome, selected_mode, MODE_LABELS)
from enterprisemind.ui.components.diagnostics import (MODEL_STAGES, escape_markdown, model_label,
                                                      read_knowledge_base_status)
from enterprisemind.ui.state import ask_question, get_browser_conversation, reset_conversation

logger = logging.getLogger(__name__)
PENDING_KEY = "enterprisemind_pending_question"
CLARIFICATION_FOR_KEY = "enterprisemind_clarification_for"
STARTUP_ERROR = ("EnterpriseMind AI could not start because its configuration is invalid or unreadable. "
                 "Check config.yaml and the server log, then restart.")
SPINNER_TEXT = "Searching company documents and preparing an answer with citations…"


def _queue_example(question: str) -> None:
    st.session_state.pop(CLARIFICATION_FOR_KEY, None)
    st.session_state[PENDING_KEY] = question


def _queue_clarification_reply(reply: str, *, original_question: str) -> None:
    """Bind a selected/custom reply to the pending question displayed with that control."""
    close_custom_reply()
    st.session_state[PENDING_KEY] = reply
    st.session_state[CLARIFICATION_FOR_KEY] = original_question


def _pending_clarification(memory: ConversationMemoryStore, session_id: str) -> PendingClarification | None:
    """Read from this browser's own memory session, so pending state never crosses sessions."""
    try:
        return memory.pending_clarification(session_id)
    except UnknownSessionError:
        return None  # session released; the next question starts a fresh one


def active_models(services: ApplicationServices) -> dict[str, GenerationSettings]:
    """The settings of each model stage these services use."""
    chat = services.chat
    if chat is None:
        answer = services.answering.generation_settings
        return {stage: answer for stage in MODEL_STAGES}
    return {"intent_classification": chat.intent, "query_understanding": chat.understanding,
            "answer_generation": chat.answer}


def model_summary(services: ApplicationServices) -> str:
    """One line: execution mode, the chat model(s) and the search method.

    When every stage uses the same model it is named once; otherwise each stage is listed.
    """
    mode = services.chat.mode.title() if services.chat is not None else "Offline"
    models = active_models(services)
    labels = []
    for settings in models.values():
        labels.append(model_label(settings.provider, settings.name))
    if len(set(labels)) == 1:
        model_text = f"Model: {labels[0]} (all stages)"
    else:
        parts = []
        for stage, label in zip(models, labels):
            parts.append(f"{MODEL_STAGES[stage]}: {label}")
        model_text = " | ".join(parts)
    return f"{mode} mode · {model_text} · Search: {MODE_LABELS[selected_mode()]}"


def render_model_header(services: ApplicationServices) -> None:
    """The active mode and models, as plain text (model names come from settings)."""
    st.text(model_summary(services))


def run_app(load_services: Callable[[], ApplicationServices], *, configure_page: bool = True,
            on_view_change: Callable[[], None] | None = None) -> None:
    """Render one run using the services selected for this browser."""
    if configure_page:
        st.set_page_config(page_title=APP_TITLE, page_icon="📘", layout="wide", initial_sidebar_state="auto")
    try:
        services = load_services()
    except (OSError, ValueError, KeyError, TypeError) as error:
        logger.error("Service construction failed: %s", type(error).__name__)
        st.error(STARTUP_ERROR)
        st.stop()
    conversation = get_browser_conversation(st.session_state, services.memory)

    def reset_this_conversation() -> None:
        st.session_state.pop(PENDING_KEY, None)
        st.session_state.pop(CLARIFICATION_FOR_KEY, None)
        close_custom_reply()
        reset_conversation(conversation, services.memory)  # also clears the pending clarification

    def cancel_clarification() -> None:
        st.session_state.pop(PENDING_KEY, None)
        st.session_state.pop(CLARIFICATION_FOR_KEY, None)
        close_custom_reply()
        try:
            services.memory.clear_pending(conversation.session_id)
        except UnknownSessionError:
            pass

    status = read_knowledge_base_status(services.answering.retrieval.index_settings)
    render_sidebar(services, status, reset_this_conversation, on_view_change)
    render_header()
    render_model_header(services)
    show_diagnostics = bool(st.session_state.get("show_diagnostics", False))
    if not conversation.exchanges and conversation.notice is None:
        render_welcome(_queue_example)
    for position, exchange in enumerate(conversation.exchanges):
        render_exchange(exchange, show_diagnostics, position)
    if conversation.notice:
        st.warning(escape_markdown(conversation.notice), icon=":material/info:")
    last_status = conversation.exchanges[-1].result.status if conversation.exchanges else None
    if last_status == "clarification_needed":
        pending = _pending_clarification(services.memory, conversation.session_id)
        if pending is not None:
            on_reply = partial(_queue_clarification_reply, original_question=pending.original_question)
            render_clarification_choices(pending, on_reply, cancel_clarification,
                                         len(conversation.exchanges))

    typed = st.chat_input("Ask about NexaCore policies…", max_chars=services.memory.settings.max_question_bytes)
    queued = st.session_state.pop(PENDING_KEY, None)
    clarification_for = st.session_state.pop(CLARIFICATION_FOR_KEY, None)
    question = typed or queued
    if not question:
        return
    if typed:
        # The text widget already rendered in this run, so only hide it; Streamlit drops its value.
        st.session_state[CUSTOM_REPLY_FLAG_KEY] = False
    render_pending(question)
    with st.chat_message("assistant"):
        with st.spinner(SPINNER_TEXT, show_time=True):
            ask_question(conversation, services.conversation, services.memory, question, selected_mode(),
                         clarification_for=clarification_for if not typed and queued else None,
                         models=active_models(services))
    st.rerun()
