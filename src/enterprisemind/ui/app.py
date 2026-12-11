"""Page flow for one Streamlit script run.

Streamlit reruns this whole script on every interaction. Inference happens only on the
run in which a question was submitted (chat input or example button); that run calls
ConversationPipeline.ask exactly once through ``ask_question`` and then reruns, so every
later run only redraws stored results. Widget changes therefore never repeat a model call.
"""

from collections.abc import Callable
from functools import partial
import logging

import streamlit as st

from enterprisemind.services.factory import ApplicationServices
from enterprisemind.memory.models import PendingClarification
from enterprisemind.memory.store import ConversationMemoryStore, UnknownSessionError
from .components import (APP_TITLE, CUSTOM_REPLY_FLAG_KEY, close_custom_reply, render_clarification_choices, render_exchange, render_header,
                         render_pending, render_sidebar, render_welcome, selected_mode)
from .diagnostics import escape_markdown, read_knowledge_base_status
from .state import ask_question, get_browser_conversation, reset_conversation

logger = logging.getLogger(__name__)
PENDING_KEY = "enterprisemind_pending_question"
CLARIFICATION_FOR_KEY = "enterprisemind_clarification_for"
STARTUP_ERROR = ("EnterpriseMind AI could not start because its configuration is invalid or unreadable. "
                 "Check config.yaml and the server log.")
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


def run_app(load_services: Callable[[], ApplicationServices], *, configure_page: bool = True) -> None:
    """Render one run. ``load_services`` must return the process-wide cached services."""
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
    render_sidebar(services, status, reset_this_conversation)
    render_header()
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
                         clarification_for=clarification_for if not typed and queued else None)
    st.rerun()
