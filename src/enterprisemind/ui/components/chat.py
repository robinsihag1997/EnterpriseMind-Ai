"""Streamlit drawing of chat messages, answers, sources and status badges.

Safety rule: questions, model output and document text are untrusted. They are shown with
``st.text`` (no Markdown or HTML) or inside table cells, so a link or image hidden in a document
cannot load anything or fake a source link. ``st.markdown`` and captions get only fixed
application text or values passed through ``escape_markdown``. ``unsafe_allow_html`` is never used.
"""

import streamlit as st

from enterprisemind.generation.models import AnswerResult
from enterprisemind.memory.models import PendingClarification
from enterprisemind.pipelines.conversation import ANSWER_UNAVAILABLE_MESSAGE
from enterprisemind.pipelines.support.failures import failure_message
from enterprisemind.retrieval.models import RetrievalMode
from enterprisemind.services.factory import ApplicationServices
from enterprisemind.ui.components import help_content
from enterprisemind.ui.components.diagnostics import (KnowledgeBaseStatus, admitted_evidence, answer_model, citation_details,
                                                      citation_title, diagnostic_rows, escape_markdown, model_label,
                                                      retrieved_rows, status_badge)
from enterprisemind.ui.state import MAX_DISPLAYED_EXCHANGES, ChatExchange

APP_TITLE = "EnterpriseMind AI"
APP_DESCRIPTION = ("Employee Knowledge Assistant for NexaCore company policies. Answers come only from the "
                   "company documents, with citations. If the documents do not answer a question, it says so.")
# Development questions only, never held-out cases. Each was answered correctly from the company
# documents in a recorded development run.
# Clicking one sends it through the normal conversation pipeline; no answer is stored here.
EXAMPLE_QUESTIONS = (
    "How many earned leave days does a regular full-time employee accrue per completed month?",
    "What is the minimum password length and is MFA mandatory?",
    "What is the maximum hotel reimbursement in Mumbai?",
    "What is the broadband reimbursement policy?",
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
    """Project name and a one-line description."""
    st.title(APP_TITLE)
    st.caption(APP_DESCRIPTION)


def render_welcome(on_example) -> None:
    """Shown before the first question: clickable example questions."""
    st.markdown("**Try an example question**, or type your own in the box at the bottom.")
    columns = st.columns(2)
    for index, question in enumerate(EXAMPLE_QUESTIONS):
        columns[index % 2].button(question, key=f"example_{index}", on_click=on_example, args=(question,),
                                  width="stretch")
    st.caption("You can ask follow-up questions such as “What about carry-forward?”.")


def render_sidebar(services: ApplicationServices, status: KnowledgeBaseStatus, on_reset, on_view_change=None) -> None:
    """New conversation first, then search options, the knowledge base and session details."""
    sidebar = st.sidebar
    sidebar.button("New conversation", icon=":material/restart_alt:", on_click=on_reset, width="stretch",
                   type="primary", help="Clears this conversation and its memory. Models and the index stay loaded.")
    modes = list(MODE_LABELS)
    # The widget reads its value from session state; giving it a default index as well makes
    # Streamlit show a warning, so the default is written to session state instead.
    st.session_state.setdefault("retrieval_mode", DEFAULT_MODE)
    with sidebar.expander("Search options", icon=":material/manage_search:"):
        st.radio("Search method", options=modes, format_func=MODE_LABELS.get,
                 key="retrieval_mode", captions=[MODE_DESCRIPTIONS[mode] for mode in modes],
                 on_change=on_view_change,
                 help="How the assistant searches the documents. Keep the default unless you are comparing methods.")
        st.toggle("Show technical details", key="show_diagnostics", on_change=on_view_change,
                  help="Show rewrite, retrieval, timing and token details under each answer.")
    _render_knowledge_base(status)
    _render_session_details(services)


def _render_knowledge_base(status: KnowledgeBaseStatus) -> None:
    sidebar = st.sidebar
    sidebar.markdown("**Knowledge base**")
    if not status.available:
        sidebar.warning(status.message)
        return
    columns = sidebar.columns(2)
    columns[0].metric("Documents", status.documents if status.documents is not None else "—")
    columns[1].metric("Passages", status.chunks if status.chunks is not None else "—")
    sidebar.caption(f"Active generation: {escape_markdown(status.generation_id or '')}")
    if status.published_at:
        sidebar.caption(f"Published: {escape_markdown(status.published_at[:19].replace('T', ' '))} UTC")


def _render_session_details(services: ApplicationServices) -> None:
    """Models and memory limits, in one collapsed section."""
    generation = services.answering.generation_settings
    retrieval = services.answering.retrieval
    memory = services.memory.settings
    with st.sidebar.expander("Models and memory", icon=":material/info:"):
        lines = [f"Answer model: {generation.name} (temperature {generation.temperature}, "
                 f"context {generation.context_window} tokens)",
                 f"Embeddings: {retrieval.index_settings.embeddings.model}"]
        scorer_settings = getattr(getattr(retrieval, "scorer", None), "settings", None)
        if scorer_settings is not None:
            lines.append(f"Reranker: {scorer_settings.name}")
        rewrite_state = "on" if memory.rewrite_enabled else "off"
        lines.append(f"Follow-up rewriting: {rewrite_state}. Memory keeps the last {memory.max_history_turns} "
                     f"questions of this conversation, in this server process only.")
        lines.append(f"The screen shows the last {MAX_DISPLAYED_EXCHANGES} exchanges. "
                     "Earlier answers are never used as evidence.")
        for line in lines:
            st.caption(escape_markdown(line))


def render_exchange(exchange: ChatExchange, show_diagnostics: bool, position: int) -> None:
    """One stored question and its validated result; nothing here calls a model."""
    with st.chat_message("user"):
        st.text(exchange.question)
    with st.chat_message("assistant"):
        result = exchange.result
        label, color = status_badge(result.status, result.rewrite.route)
        st.badge(label, color=color)
        if (result.answer is not None and result.answer.generation_id is not None
                and result.answer.question != result.original_question):
            st.caption(escape_markdown(f"Searched as: {result.answer.question}"))
        if result.answer is not None and result.answer.status == "validation_failed":
            _render_failed_validation(result.answer)
        elif not result.sub_answers:
            st.text(result.message)
        identity = answer_model(result)
        if identity is not None:
            st.caption(escape_markdown(f"Answer model: {model_label(identity.provider, identity.model)}"))
        if result.notice:
            st.info(result.notice, icon=":material/info:")
        if result.status != "validation_failed":
            _render_status_explanation(result.status)
        if result.answer is not None:
            _render_citations(result.answer)
            _render_retrieved(result.answer, position)
        for number, answer in enumerate(result.sub_answers, start=1):
            st.markdown(f"**Question {number}**")
            st.caption(escape_markdown(f"Searched as: {answer.question}"))
            if answer.status == "validation_failed":
                _render_failed_validation(answer)
            elif answer.status == "operational_error":
                st.text(failure_message(answer.error, ANSWER_UNAVAILABLE_MESSAGE, answer.failure))
            else:
                st.text(answer.answer)
            label, color = status_badge(answer.status, result.rewrite.route)
            st.badge(label, color=color)
            st.caption("Citation labels below belong only to this numbered answer.")
            _render_citations(answer)
            _render_retrieved(answer, f"{position}_question_{number}")
        if show_diagnostics:
            _render_diagnostics(exchange)


def _render_failed_validation(answer: AnswerResult) -> None:
    """The draft is plain text, separate from verified citations and conversation memory."""
    draft = answer.unverified_draft
    if draft is None:
        st.text(answer.answer)
        st.caption("Verification incomplete. Review the original passages below.")
    else:
        st.warning("AI-generated draft — Verification incomplete")
        total = draft.quotation_checks_total
        passed = draft.quotation_checks_passed
        if total > 0 and 0 <= passed <= total:
            st.progress(passed / total, text=f"Quotation checks passed: {passed}/{total}")
        else:
            st.caption("Verification incomplete")
        st.text(draft.text)
        st.caption("Some supporting quotations could not be verified. "
                   "Check the original documents before relying on this answer. "
                   "Valid quotations do not prove that the claims are supported.")
    st.markdown("**Retrieved documents — not verified claim citations**")
    sources = []
    if answer.context is not None:
        for item in answer.context.evidence:
            for source in item.sources:
                label = source.source_filename
                if source.section_heading or source.section_id:
                    label += f" — {source.section_heading or source.section_id}"
                if label not in sources:
                    sources.append(label)
    if sources:
        st.text("\n".join(sources))


# How each status is explained under the answer. A full answer needs no extra note; the others
# get a coloured box so a partial answer, missing evidence or an error is easy to notice.
STATUS_CALLOUTS = {
    "partially_answered": st.warning,
    "insufficient_evidence": st.info,
    "validation_failed": st.error,
    "operational_error": st.error,
}


def _render_status_explanation(status: str) -> None:
    """Explain what the status means in plain words (fixed application text only)."""
    if status in ("answered", "direct_response"):
        return
    explanation = help_content.STATUS_EXPLANATIONS[status]
    show_callout = STATUS_CALLOUTS.get(status)
    if show_callout is None:
        st.caption(explanation)
    else:
        show_callout(explanation)


def _render_citations(answer: AnswerResult) -> None:
    """Show each validated citation with its source details and the exact supporting quotation.

    Document text is shown with st.text, so it can never be interpreted as Markdown or HTML.
    """
    if answer.retrieval_degradation is not None:
        st.warning("Reranking was unavailable. This answer used hybrid retrieval instead.")
    if not answer.citations:
        return
    st.markdown("**Sources**")
    st.caption(CITATION_NOTE)
    for citation in answer.citations:
        with st.expander(escape_markdown(citation_title(citation)), icon=":material/description:"):
            detail_lines = [f"{name}: {value}" for name, value in citation_details(citation)]
            st.text("\n".join(detail_lines))
            st.markdown("**Supporting quotation**")
            for quote in citation.quotations:
                st.text(f"“{quote}”")


def _render_retrieved(answer: AnswerResult, position: int | str) -> None:
    """Show how the retrieved passages were ranked and the exact text the model read."""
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
    """Reply or cancel controls for the pending clarification; the user may also type in the chat box.

    ``position`` keeps widget keys distinct when a new clarification follows an old one.
    """
    with st.container(border=True):
        st.markdown(":material/help: **Answer here, or ask a new question in the box below**")
        columns = st.columns(2)
        columns[0].button("Answer", key=f"clarify_{position}_other", icon=":material/edit:",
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
