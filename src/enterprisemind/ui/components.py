"""Streamlit rendering for the Employee Knowledge Assistant.

Safe rendering rule: questions, model output and document text are untrusted. They are
shown with ``st.text`` (no Markdown or HTML parsing) or inside ``st.dataframe`` cells, so
embedded links or images cannot trigger remote requests or fake source navigation.
``st.markdown``/captions/labels receive only fixed application text or values passed
through ``escape_markdown``. ``unsafe_allow_html`` is never used.
"""

import streamlit as st

from enterprisemind.generation.models import AnswerResult
from enterprisemind.memory.models import PendingClarification
from enterprisemind.pipelines.conversation import ANSWER_UNAVAILABLE_MESSAGE
from enterprisemind.retrieval.models import RetrievalMode
from enterprisemind.services.factory import ApplicationServices
from . import help_content
from .diagnostics import (KnowledgeBaseStatus, admitted_evidence, citation_details, citation_title, diagnostic_rows,
                          escape_markdown, retrieved_rows, status_badge)
from .state import MAX_DISPLAYED_EXCHANGES, ChatExchange

APP_TITLE = "EnterpriseMind AI"
APP_SUBTITLE = "Employee Knowledge Assistant"
APP_DESCRIPTION = ("Ask about NexaCore Technologies Pvt Ltd policies. Answers are generated only from "
                   "retrieved company documents and cite their sources; when the documents do not "
                   "support an answer, the assistant says so.")
# Development-set questions (NC-Q001, NC-Q006, NC-Q007, NC-Q033); never held-out cases.
EXAMPLE_QUESTIONS = (
    "How many earned leave days does a regular full-time employee accrue per completed month?",
    "What is the minimum password length and is MFA mandatory?",
    "When must I report a lost company laptop and to whom?",
    "For a domestic trip to Pune estimated at INR 30,000, what approvals, hotel room cap and claim deadline apply?",
)
MODE_LABELS = {"baseline": "Semantic search", "hybrid": "Hybrid search", "reranked": "Hybrid + reranking (recommended)"}
DEFAULT_MODE: RetrievalMode = "reranked"
MODE_DESCRIPTIONS = {
    "baseline": "Matches by meaning only (vector search). Fastest; may miss exact terms.",
    "hybrid": "Combines meaning and keyword (BM25) matches using Reciprocal Rank Fusion.",
    "reranked": "Hybrid search, then a second model re-orders results for relevance. Default.",
}
SCORE_COLUMNS = {
    "Rank": st.column_config.NumberColumn(width=45),
    "Label": st.column_config.TextColumn(width=45),
    "Cited": st.column_config.TextColumn(width=45),
    "Semantic": st.column_config.NumberColumn(format="%.3f", help="Cosine similarity (semantic stage)"),
    "BM25": st.column_config.NumberColumn(format="%.2f", help="BM25 keyword score"),
    "RRF": st.column_config.NumberColumn(format="%.4f", help="Reciprocal Rank Fusion score"),
    "Reranker": st.column_config.NumberColumn(format="%.2f", help="Cross-encoder raw logit"),
}
CITATION_NOTE = ("Each quotation was checked to appear in the cited passage. This checks citation "
                 "integrity only; it does not prove the answer is correct or complete.")
SCORE_NOTE = ("Scores rank passages within this request. Each column has its own scale; none is a "
              "calibrated confidence or a probability that the answer is correct.")
OMITTED_NOTE = ("Passages marked *Omitted (budget)* were retrieved but did not fit the prompt budget. "
                "Only their provenance and scores are kept with the answer, so their text is not shown.")


def render_header() -> None:
    st.title(APP_TITLE)
    st.subheader(APP_SUBTITLE, divider="gray")
    st.markdown(APP_DESCRIPTION)
    with st.expander("How to read an answer", icon=":material/lightbulb:"):
        for line in help_content.ANSWER_GUIDE:
            st.markdown("- " + line)


def render_welcome(on_example) -> None:
    """Empty-state guidance with clickable development-set example questions."""
    with st.container(border=True):
        st.markdown(":material/chat: **New here? Try one of these questions**")
        st.caption("Click a question to ask it, or type your own in the box at the bottom of the page.")
        columns = st.columns(2)
        for index, question in enumerate(EXAMPLE_QUESTIONS):
            columns[index % 2].button(question, key=f"example_{index}", on_click=on_example, args=(question,),
                                      width="stretch")
    st.caption(":material/info: "
               "Follow-up questions such as “What about carry-forward?” use this conversation's "
               "recent questions to restate the request before searching.")


def render_sidebar(services: ApplicationServices, status: KnowledgeBaseStatus, on_reset) -> None:
    sidebar = st.sidebar
    sidebar.markdown("#### :material/forum: Conversation")
    sidebar.button("New conversation", icon=":material/restart_alt:", on_click=on_reset, width="stretch",
                   help="Clears only this browser's conversation. Models and the index stay loaded.")
    modes = list(MODE_LABELS)
    sidebar.markdown("#### :material/manage_search: Answer settings")
    sidebar.radio("Search method", options=modes, index=modes.index(DEFAULT_MODE), format_func=MODE_LABELS.get,
                  key="retrieval_mode", captions=[MODE_DESCRIPTIONS[mode] for mode in modes],
                  help="How the assistant searches the documents. Keep the default unless you are comparing methods.")
    sidebar.toggle("Show technical details", key="show_diagnostics",
                   help="Developer diagnostics: show rewrite, retrieval, timing and token metadata under each answer.")
    sidebar.divider()
    _render_knowledge_base(status)
    _render_configuration(services)


def _render_knowledge_base(status: KnowledgeBaseStatus) -> None:
    sidebar = st.sidebar
    sidebar.markdown("#### :material/database: Knowledge base")
    if not status.available:
        sidebar.warning(status.message)
        return
    columns = sidebar.columns(2)
    columns[0].metric("Documents", status.documents if status.documents is not None else "—")
    columns[1].metric("Passages", status.chunks if status.chunks is not None else "—")
    sidebar.caption(f"Active generation: {escape_markdown(status.generation_id or '')}")
    if status.published_at:
        sidebar.caption(f"Published: {escape_markdown(status.published_at[:19].replace('T', ' '))} UTC")


def _render_configuration(services: ApplicationServices) -> None:
    sidebar = st.sidebar
    generation = services.answering.generation_settings
    retrieval = services.answering.retrieval
    memory = services.memory.settings
    with sidebar.expander("Models in use"):
        lines = [f"Generation: {generation.name}",
                 f"Digest: {(generation.expected_digest or 'not pinned')[:12]}",
                 f"Temperature {generation.temperature}, context {generation.context_window} tokens",
                 f"Embeddings: {retrieval.index_settings.embeddings.model}"]
        scorer = getattr(retrieval, "scorer", None)
        scorer_settings = getattr(scorer, "settings", None)
        if scorer_settings is not None:
            lines.append(f"Reranker: {scorer_settings.name}")
        for line in lines:
            st.caption(escape_markdown(line))
    with sidebar.expander("Conversation memory"):
        rewrite_state = "on" if memory.rewrite_enabled else "off"
        st.caption(f"Intent routing and follow-up rewriting: {rewrite_state}. Remembers the last "
                   f"{memory.max_history_turns} completed questions, at most {memory.max_history_bytes:,} bytes, "
                   "in this server process only.")
        st.caption(f"The router starts with {memory.initial_history_turns} recent questions plus up to "
                   f"{memory.semantic_history_top_k} older semantic candidates, within the prompt budget. "
                   f"It may request up to {memory.max_history_turns} retained turns once.")
        st.caption(f"The screen keeps the last {MAX_DISPLAYED_EXCHANGES} exchanges; older ones are removed. "
                   "Earlier answers are never used as evidence.")


def render_exchange(exchange: ChatExchange, show_diagnostics: bool, position: int) -> None:
    """One stored question and its validated result; nothing here calls a model."""
    with st.chat_message("user"):
        st.text(exchange.question)
    with st.chat_message("assistant"):
        result = exchange.result
        label, color = status_badge(result.status, result.rewrite.route)
        st.badge(label, color=color)
        if not result.sub_answers:
            st.text(result.message)
        if result.notice:
            st.info(result.notice, icon=":material/info:")
        if result.status != "direct_response":
            st.caption(help_content.STATUS_EXPLANATIONS[result.status])
        if result.answer is not None:
            _render_citations(result.answer)
            _render_retrieved(result.answer, position)
        for number, answer in enumerate(result.sub_answers, start=1):
            st.markdown(f"**Question {number}**")
            st.text(answer.question)
            st.text(ANSWER_UNAVAILABLE_MESSAGE if answer.status == "operational_error" else answer.answer)
            label, color = status_badge(answer.status, result.rewrite.route)
            st.badge(label, color=color)
            st.caption("Citation labels below belong only to this numbered answer.")
            _render_citations(answer)
            _render_retrieved(answer, f"{position}_question_{number}")
        if show_diagnostics:
            _render_diagnostics(exchange)


def _render_citations(answer: AnswerResult) -> None:
    if not answer.citations:
        return
    st.markdown("**Sources used in this answer**")
    st.caption(CITATION_NOTE)
    for citation in answer.citations:
        with st.expander(escape_markdown(citation_title(citation)), icon=":material/description:"):
            detail_lines = [f"{name}: {value}" for name, value in citation_details(citation)]
            st.text("\n".join(detail_lines))
            st.markdown("**Supporting quotation**")
            for quote in citation.quotations:
                st.text(f"“{quote}”")


def _render_retrieved(answer: AnswerResult, position: int | str) -> None:
    if not answer.retrieved:
        return
    with st.expander(f"Retrieved evidence ({len(answer.retrieved)} passages)", icon=":material/search:"):
        ranking_tab, text_tab = st.tabs(["How passages were ranked", "Text the model read"])
        with ranking_tab:
            st.caption(SCORE_NOTE)
            st.dataframe(retrieved_rows(answer), hide_index=True, key=f"retrieved_{position}",
                         column_config=SCORE_COLUMNS)
            if any(item.context_status == "omitted" for item in answer.retrieved):
                st.caption(OMITTED_NOTE)
        with text_tab:
            evidence_items = admitted_evidence(answer)
            if not evidence_items:
                st.caption("No evidence was placed in the prompt for this request.")
            for label, sources, text in evidence_items:
                st.markdown(f"**{escape_markdown(label)}** · {escape_markdown(sources)}")
                st.text(text)


def _render_diagnostics(exchange: ChatExchange) -> None:
    with st.expander("Request diagnostics", icon=":material/monitoring:"):
        groups: dict[str, list[str]] = {}
        for row in diagnostic_rows(exchange):
            groups.setdefault(row["Group"], []).append(f"{row['Item']}: {row['Value']}")
        for group, lines in groups.items():
            st.markdown(f"**{group}**")
            st.text("\n".join(lines))


CUSTOM_REPLY_FLAG_KEY = "enterprisemind_custom_reply_open"
CUSTOM_REPLY_TEXT_KEY = "enterprisemind_custom_reply_text"


def render_clarification_choices(pending: PendingClarification, on_choice, on_cancel, position: int) -> None:
    """Choices for the pending clarification; the user may also just type a reply in the chat box.

    Option labels are model text: escaped for the button label, queued as plain text.
    ``position`` keeps widget keys distinct when a new clarification follows an old one.
    """
    with st.container(border=True):
        st.markdown(":material/help: **Choose an option, or type your answer in the box below**")
        for index, option in enumerate(pending.options):
            st.button(escape_markdown(option), key=f"clarify_{position}_{index}", on_click=on_choice,
                      args=(option,), width="stretch")
        columns = st.columns(2)
        columns[0].button("Something else", key=f"clarify_{position}_other", icon=":material/edit:",
                          on_click=_open_custom_reply, width="stretch")
        columns[1].button("Cancel", key=f"clarify_{position}_cancel", icon=":material/close:",
                          on_click=on_cancel, width="stretch",
                          help="Forget this clarification; your next message is treated as a new question.")
        if st.session_state.get(CUSTOM_REPLY_FLAG_KEY):
            st.text_input("Your answer", key=CUSTOM_REPLY_TEXT_KEY, placeholder="Describe what you meant…")
            st.button("Send", key=f"clarify_{position}_send", icon=":material/send:",
                      on_click=_send_custom_reply, args=(on_choice,))


def _open_custom_reply() -> None:
    st.session_state[CUSTOM_REPLY_FLAG_KEY] = True


def _send_custom_reply(on_choice) -> None:
    text = str(st.session_state.get(CUSTOM_REPLY_TEXT_KEY, "")).strip()
    if text:
        on_choice(text)


def close_custom_reply() -> None:
    """Hide and empty the custom reply box (after sending, cancelling or resetting)."""
    st.session_state[CUSTOM_REPLY_FLAG_KEY] = False
    st.session_state[CUSTOM_REPLY_TEXT_KEY] = ""


def render_pending(question: str) -> None:
    """Show the submitted question while the single pipeline call runs."""
    with st.chat_message("user"):
        st.text(question)


def selected_mode() -> RetrievalMode:
    mode = st.session_state.get("retrieval_mode", DEFAULT_MODE)
    if mode not in MODE_LABELS:
        return DEFAULT_MODE
    return mode
