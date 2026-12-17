"""Native Streamlit workspace navigation and document-management views.

Presentation rule (same as components.py): document names, document text and error
messages are untrusted. They are shown with ``st.text``, inside dataframes or JSON, or
passed through ``escape_markdown``; fixed explanatory text comes from ``help_content``.
"""

import json
import logging
from pathlib import Path

import streamlit as st
from enterprisemind.core.config import IndexSettings, load_dashboard_settings
from enterprisemind.generation.base import GenerationError
from enterprisemind.services.factory import ApplicationServices

from enterprisemind.services.documents import DocumentWorkspace, validate_upload
from enterprisemind.services.readiness import check_readiness
from enterprisemind.ingestion.documents.extraction import extract_units
from enterprisemind.pipelines.support.failures import failure_message
from enterprisemind.storage.vector.index_reader import inspect_index
from enterprisemind.pipelines.support.request_log import describe_exception
from enterprisemind.storage.metadata.registry import ActiveGeneration, GenerationRegistry
from enterprisemind.ui.components import help_content
from enterprisemind.ui.screens.assistant import STARTUP_ERROR, run_app
from enterprisemind.ui.screens.chat_settings import (
    Preferences, browser_chat, clear_chat_turn, load_preferences, operator_preferences_path, render_chat_settings,
)
from enterprisemind.ui.components.diagnostics import STATUS_BADGES, escape_markdown, read_knowledge_base_status

# The first page is the default for a new browser session.
PAGES = ["AI Assistant", "Overview", "Knowledge Base", "Document Ingestion", "Analytics and Evaluation", "Settings",
         "Help and Glossary"]
DEVELOPMENT_RESULTS_FILE = Path("docs/evaluation/development_results.json")
NAV_KEY = "dashboard_page"
NO_VALUE = "—"
UNEXPECTED_STEP_ERROR = "This step stopped because of an unexpected problem. Check the server log, then try again."
PAGE_ERROR = ("This page could not be displayed. The server log records the error type and location. "
              "Reload the page; if it repeats, restart the application.")

logger = logging.getLogger(__name__)


def document_error_text(error: Exception) -> str:
    """Safe text for a failed upload, analysis or publication.

    Document validation raises plain ``ValueError`` with text written for the user. Any other
    type can carry internal details, so it is logged by type and location only.
    """
    if type(error) is ValueError:
        return str(error)
    logger.error("document step failed: %s", describe_exception(error))
    return failure_message(type(error).__name__, UNEXPECTED_STEP_ERROR)


def read_active(settings: IndexSettings) -> ActiveGeneration | None:
    registry = GenerationRegistry(settings.storage.metadata_db)
    try:
        return registry.resolve_active(settings.ingestion.corpus_id)
    finally:
        registry.close()


def go_to_page(page: str) -> None:
    """Button callback: runs before the next rerun, so the sidebar radio picks up the new page."""
    st.session_state[NAV_KEY] = page


def format_bytes(size: int | None) -> str:
    if size is None:
        return NO_VALUE
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def show_value(value: object) -> object:
    """st.metric needs something visible for values the backend did not report."""
    if value is None:
        return NO_VALUE
    return value


def format_timestamp(value: str | None) -> str:
    if not value:
        return NO_VALUE
    return value[:19].replace("T", " ") + " UTC"


# --------------------------------------------------------------------------- Overview

def overview(services: ApplicationServices) -> None:
    """Dashboard home: index status, how the assistant works, models and technical details."""
    settings = services.answering.retrieval.index_settings
    active = read_active(settings)
    st.markdown(help_content.PRODUCT_SUMMARY)
    _overview_status(active)
    _overview_how_it_works()
    _overview_next_steps()
    _overview_models(services)
    inspection = inspect_index(settings)
    with st.expander("Technical details: embedding cache and recent index builds", icon=":material/code:"):
        st.caption("Raw index metadata for developers. The embedding cache stores previously computed embeddings "
                   "so unchanged passages are not re-embedded.")
        st.json(inspection["embedding_cache"])
        st.dataframe(inspection["generations"][-10:], hide_index=True)
        if "publication_report" in st.session_state:
            st.json(st.session_state["publication_report"])


def _overview_status(active: ActiveGeneration | None) -> None:
    """Show whether an index is published and how many documents and passages it holds."""
    st.subheader("System status", divider="gray")
    columns = st.columns(4)
    if active:
        columns[0].metric("Knowledge base", "Ready", help="A published index is available to the assistant.")
    else:
        columns[0].metric("Knowledge base", "Not published",
                          help="No index is published yet, so the assistant cannot answer.")
    columns[1].metric("Indexed documents", active.record.document_count if active else 0,
                      help="Number of documents the assistant can search.")
    columns[2].metric("Chunk occurrences", active.record.occurrence_count if active else 0,
                      help="Number of passages (chunks) the documents were split into for searching.")
    columns[3].metric("Unique content hashes", active.record.unique_content_count if active else 0,
                      help="Passages with distinct text. Identical text shares one embedding but keeps every source.")
    if active:
        st.caption(f"Active generation: {escape_markdown(active.record.generation_id)} · "
                   f"Last published: {escape_markdown(format_timestamp(active.record.published_at))}")
    else:
        st.warning("No documents are published in this workspace yet. Open **Document Ingestion** to add some.",
                   icon=":material/warning:")


def _overview_how_it_works() -> None:
    st.subheader("How it works", divider="gray")
    columns = st.columns(len(help_content.HOW_IT_WORKS))
    for column, (icon, title, explanation) in zip(columns, help_content.HOW_IT_WORKS):
        with column.container(border=True, height="stretch"):
            st.markdown(f"{icon} **{title}**")
            st.caption(explanation)


def _overview_next_steps() -> None:
    st.subheader("Where to go next", divider="gray")
    columns = st.columns(len(help_content.NEXT_STEPS))
    for column, (page, explanation) in zip(columns, help_content.NEXT_STEPS):
        with column.container(border=True, height="stretch"):
            st.markdown(f"{help_content.PAGE_ICONS[page]} **{page}**")
            st.caption(explanation)
            st.button(f"Open {page}", key=f"goto_{page}", on_click=go_to_page, args=(page,), width="stretch")


def _overview_models(services: ApplicationServices) -> None:
    """Show the answer model and, on request, run the local readiness checks."""
    st.subheader("Models and readiness", divider="gray")
    settings = services.answering.generation_settings
    st.caption(f"Answer model · {escape_markdown(settings.provider)} · {escape_markdown(settings.name)}. "
               "System readiness checks local prerequisites. Use Settings to test hosted inference.")
    if not st.button("Check system readiness", icon=":material/checklist:"):
        st.caption("Readiness has not been checked in this view.")
        return
    with st.spinner("Checking Ollama, models and index…"):
        checks = check_readiness(services)
    if all(check.ready for check in checks if check.required):
        st.success("Local prerequisites are ready.", icon=":material/check_circle:")
    else:
        st.error("Something needed to answer questions is missing. See the steps below.", icon=":material/error:")
    for check in checks:
        icon = ":material/check_circle:"
        if not check.ready:
            icon = ":material/error:" if check.required else ":material/info:"
        st.markdown(f"{icon} **{escape_markdown(check.name)}** · {escape_markdown(check.detail)}")
        if check.fix:
            st.text(check.fix)


# ----------------------------------------------------------------------- Knowledge base

def knowledge_base(services: ApplicationServices, mutable: bool) -> None:
    """List the published documents with a filename and format filter."""
    settings = services.answering.retrieval.index_settings
    active = read_active(settings)
    filter_columns = st.columns([3, 1])
    query = filter_columns[0].text_input("Search filenames", placeholder="Type part of a file name…",
                                         icon=":material/search:")
    extension = filter_columns[1].selectbox("Document format", ["All", "pdf", "docx", "txt"])
    if not active:
        st.info("No documents are published in this workspace. Open Document Ingestion to upload files.",
                icon=":material/info:")
        return
    _knowledge_base_summary(active)
    source_sizes = _source_sizes(settings, active, mutable)
    rows = []
    documents = {}
    for document in active.manifest.documents:
        metadata = document.metadata
        if query.lower() not in metadata.source_filename.lower():
            continue
        if extension != "All" and extension != metadata.file_type:
            continue
        documents[metadata.source_path] = document
        rows.append({"Document": metadata.source_path, "Format": metadata.file_type,
                     "Size": format_bytes(source_sizes.get(metadata.source_path)),
                     "Passages": len(document.chunks), "Status": "Indexed",
                     "Published": format_timestamp(active.record.published_at),
                     "SHA-256": metadata.file_hash[:16]})
    st.caption(f"Showing {len(rows)} of {len(active.manifest.documents)} documents.")
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Passages": st.column_config.NumberColumn(help="Number of searchable passages (chunks) in the document"),
        "SHA-256": st.column_config.TextColumn(help="Start of the file's fingerprint; it changes when the file changes"),
    })
    preview = st.session_state.get("document_preview")
    if mutable and preview:
        st.info("A change is waiting to be published on **Document Ingestion**. "
                "The table above still shows the currently published documents.", icon=":material/pending:")
        with st.expander("Pending change summary"):
            st.json(preview.summary())
    if not documents:
        if query or extension != "All":
            st.caption("No documents match the current filters.")
        return
    selected = _document_details(documents)
    if mutable:
        _deletion_controls(settings, selected)
    else:
        st.caption(f"Assessment documents are read-only. Switch to {help_content.EDITABLE_WORKSPACE_NAME} "
                   "in the sidebar to manage documents.")


def _knowledge_base_summary(active: ActiveGeneration) -> None:
    """How many documents are indexed, by format, and which index version is active."""
    format_counts: dict[str, int] = {}
    for document in active.manifest.documents:
        file_type = document.metadata.file_type.upper()
        format_counts[file_type] = format_counts.get(file_type, 0) + 1
    formats = ", ".join(f"{count} {file_type}" for file_type, count in sorted(format_counts.items()))
    st.success(f"Ready: {len(active.manifest.documents)} documents indexed ({formats}), "
               f"{active.record.occurrence_count} passages.", icon=":material/check_circle:")
    st.caption(f"Active index version: {escape_markdown(active.record.generation_id)} · "
               f"Published {escape_markdown(format_timestamp(active.record.published_at))}")


def _source_sizes(settings: IndexSettings, active: ActiveGeneration, mutable: bool) -> dict[str, int | None]:
    source_sizes = {}
    if mutable:
        snapshot = DocumentWorkspace(settings).sources(active)
        source_sizes = {file.source_path: len(file.content) for file in snapshot.files}
    else:
        for document in active.manifest.documents:
            path = settings.ingestion.documents / document.metadata.source_path
            source_sizes[document.metadata.source_path] = path.stat().st_size if path.exists() else None
    return source_sizes


def _document_details(documents: dict) -> str:
    """Show one selected document's passages and metadata; returns the selected source path."""
    st.subheader("Look inside a document", divider="gray")
    selected = st.selectbox("Document details", list(documents),
                            help="Choose a document to see how it was split into passages.")
    document = documents[selected]
    with st.expander("Source metadata and chunk preview", expanded=True):
        passages_tab, metadata_tab = st.tabs(["Passages", "Technical metadata"])
        with passages_tab:
            st.caption(f"This document was split into {len(document.chunks)} passages. "
                       "These are the units the search engine finds and the assistant cites.")
            for index, chunk in enumerate(document.chunks):
                st.caption(f"Passage {index + 1} · Page {chunk.metadata.page_number or 'not applicable'}")
                st.text(chunk.text)
        with metadata_tab:
            st.json(document.metadata.model_dump())
    return selected


def _deletion_controls(settings: IndexSettings, selected: str) -> None:
    with st.container(border=True):
        st.markdown(":material/delete: **Remove this document**")
        st.caption("Removal is staged first, then reviewed and published on Document Ingestion. "
                   "Use Document Ingestion to upload or replace files.")
        confirmed = st.checkbox("Confirm deletion of the selected document")
        if st.button("Analyze document deletion", disabled=not confirmed):
            st.session_state["document_preview"] = DocumentWorkspace(settings).preview((), set(), {selected})
            st.session_state["deletion_preview"] = True
            st.success("Deletion staged. Review and publish it on Document Ingestion.")
            st.button("Go to Document Ingestion", on_click=go_to_page, args=("Document Ingestion",))


# ------------------------------------------------------------------- Document ingestion

def ingestion(services: ApplicationServices, mutable: bool, limits: dict[str, int]) -> None:
    """Upload, preview and publish documents; only in the editable workspace, never the assessment corpus."""
    if not mutable:
        st.info(f"Uploading is only available in the {help_content.EDITABLE_WORKSPACE_NAME}. Choose it from the "
                "**Workspace** menu in the sidebar. The assessment documents are read-only.", icon=":material/lock:")
        return
    manager = DocumentWorkspace(services.answering.retrieval.index_settings)
    st.markdown("Updating the knowledge base takes four steps: **Upload** → **Analyze** → **Publish** → **Done**. "
                "Nothing changes for the assistant until you click *Process and Publish*.")
    if "publication_report" in st.session_state:
        with st.expander("Last processing result", expanded=True):
            render_publication_report(st.session_state["publication_report"], show_status=True)

    with st.container(border=True):
        validated, errors, replacements = _upload_step(manager, limits)
    signature = tuple((file.source_path, file.file_hash) for file in validated), tuple(replacements)
    if signature != st.session_state.get("upload_signature"):
        if not st.session_state.pop("deletion_preview", False):
            st.session_state.pop("document_preview", None)
        st.session_state["upload_signature"] = signature

    with st.container(border=True):
        st.subheader("2. Analyze changes")
        st.caption("Compares your files with the published documents and shows what would change. "
                   "Nothing is published yet.")
        if st.button("Analyze changes", disabled=errors or not validated, icon=":material/difference:"):
            try:
                st.session_state["document_preview"] = manager.preview(tuple(validated), set(replacements), set())
            except Exception as error:
                st.error(escape_markdown(document_error_text(error)))
        preview = st.session_state.get("document_preview")
        if preview is None:
            st.caption("Upload at least one valid file, then click Analyze changes.")
            return
        render_change_summary(preview.summary())

    with st.container(border=True):
        _publish_step(services, manager, preview)
    if "publication_report" in st.session_state:
        with st.container(border=True):
            st.subheader("4. Completion")
            render_publication_report(st.session_state["publication_report"], show_status=False)


def _upload_step(manager: DocumentWorkspace, limits: dict[str, int]) -> tuple[list, bool, list[str]]:
    """Step 1: validate and preview uploads. Returns (validated files, any errors, confirmed replacements)."""
    st.subheader("1. Upload and preview")
    st.caption(f"Accepted: PDF, DOCX and TXT · up to {limits['max_files']} files · {limits['max_file_mb']} MB per "
               f"file · {limits['max_batch_mb']} MB in total. Files stay pending until you publish; remove one "
               "with the ✕ next to its name.")
    uploads = st.file_uploader("PDF, DOCX or TXT documents", type=["pdf", "docx", "txt"], accept_multiple_files=True,
                               max_upload_size=limits["max_file_mb"])
    validated = []
    errors = False
    if len(uploads) > limits["max_files"] or sum(file.size for file in uploads) > limits["max_batch_mb"] * 1024 * 1024:
        st.error("Batch exceeds the configured file count or total size limit.")
        errors = True
    if not errors:
        for upload in uploads:
            try:
                file = validate_upload(upload.name, upload.getvalue(), limits["max_file_mb"] * 1024 * 1024)
                validated.append(file)
                _show_pending_file(file)
            except Exception as error:
                st.error("Upload rejected: " + escape_markdown(document_error_text(error)))
                errors = True
    active = manager.active()
    existing = []
    if active:
        existing = [document.metadata.source_path for document in active.manifest.documents]
        published_hashes = {document.metadata.file_hash for document in active.manifest.documents}
        for file in validated:
            if file.file_hash in published_hashes:
                st.caption("Duplicate published bytes: " + escape_markdown(file.source_path) +
                           ". Unchanged content can reuse compatible embeddings; distinct source occurrences remain.")
    replacements = st.multiselect("Explicitly confirm replacements", existing,
                                  placeholder="Choose published documents to overwrite",
                                  help="If an upload has the same name as a published document, select that "
                                       "document here to confirm it should be replaced.")
    return validated, errors, replacements


def _show_pending_file(file) -> None:
    st.text(f"Pending: {file.source_path} · {format_bytes(len(file.content))} · SHA-256 {file.file_hash[:16]}")
    with st.expander("Preview " + escape_markdown(file.source_path)):
        units = extract_units(file.content, Path(file.source_path).suffix.lstrip("."))
        text = "\n".join(unit.text for unit in units)
        st.text(text[:3000])
        if len(text) > 3000:
            st.caption("Preview limited to the first 3,000 characters.")


def _publish_step(services: ApplicationServices, manager: DocumentWorkspace, preview) -> None:
    """Build and publish a new index version; on any failure the current version stays active."""
    st.subheader("3. Process and publish")
    st.caption("Builds a new version of the index and switches to it only if every check passes. If anything "
               "fails, the current version stays active. Questions in this workspace wait until publishing finishes.")
    with st.expander("What happens when I click Process and Publish?"):
        st.markdown("1. Each file is validated and fingerprinted (SHA-256).\n"
                    "2. Text is extracted, cleaned and split into passages.\n"
                    "3. Previously computed embeddings are reused where compatible; new passages are embedded.\n"
                    "4. A candidate index is built and validated.\n"
                    "5. The active pointer switches to the new version in a single step.")
        st.caption("Per-stage live progress is unavailable; a spinner is shown while processing.")
    if st.button("Process and Publish", type="primary", disabled=preview.plan.status != "ready_candidate",
                 icon=":material/publish:"):
        # Consume before starting: reruns or double-clicks cannot resubmit this preview.
        st.session_state.pop("document_preview", None)
        try:
            with st.spinner("Validating sources, resolving embeddings and publishing candidate…", show_time=True):
                with services.conversation.request_lock:
                    report = manager.publish(preview, services.answering.retrieval.provider)
            st.session_state["publication_report"] = report.model_dump(mode="json")
            if report.status == "blocked":
                st.warning("Publication blocked: " + escape_markdown(report.reason or "Review validation errors."))
            else:
                st.success("Workspace index is ready. New assistant requests use the active generation.")
        except Exception as error:
            st.error("Publication failed; the previous generation remains active. "
                     + escape_markdown(document_error_text(error)))
    elif preview.plan.status != "ready_candidate":
        st.caption("Publishing is disabled because the analysis found blocking errors.")


def render_change_summary(summary: dict) -> None:
    """Plain-language view of a DocumentPreview summary; the raw summary stays available."""
    if summary["status"] == "ready_candidate":
        st.success("Analysis complete. These changes are ready to publish.", icon=":material/check_circle:")
    else:
        st.error("Analysis found problems. Fix the errors below before publishing.", icon=":material/error:")
    counts = summary["change_counts"]
    count_labels = (("new", "New", "Documents being added"), ("modified", "Modified", "Documents whose content changed"),
                    ("unchanged", "Unchanged", "Documents that stay as they are"),
                    ("deleted", "Deleted", "Documents being removed"),
                    ("reprocess", "Reprocess", "Documents re-read because processing settings changed"))
    columns = st.columns(len(count_labels))
    for column, (key, label, help_text) in zip(columns, count_labels):
        column.metric(label, show_value(counts.get(key)), help=help_text)
    columns = st.columns(4)
    columns[0].metric("Documents after publishing", show_value(summary.get("document_count")))
    columns[1].metric("Passages after publishing", show_value(summary.get("chunk_count")))
    columns[2].metric("New passages", show_value(summary.get("new_chunk_occurrences")),
                      help="Passages that are not in the published index yet")
    columns[3].metric("Possible embedding reuse", show_value(summary.get("potential_embedding_reuse")),
                      help="Unique passages whose text is already known. Reuse is only confirmed during processing.")
    if summary.get("errors"):
        st.markdown("**Errors**")
        st.dataframe(summary["errors"], hide_index=True, width="stretch")
    st.caption("Content matches indicate potential reuse. Compatible cached vectors are verified only during processing.")
    with st.expander("Technical details (raw analysis)"):
        st.json(summary)


def render_publication_report(report: dict, *, show_status: bool) -> None:
    """Plain-language view of an IndexBuildReport dump; the raw report stays available."""
    if show_status:
        status = report.get("status")
        if status == "published":
            st.success("Published. The assistant now answers from the updated documents.",
                       icon=":material/check_circle:")
        elif status == "unchanged":
            st.info("Nothing needed to change; the published index was already up to date.", icon=":material/info:")
        else:
            st.warning("Publication blocked: " + escape_markdown(report.get("reason") or "Review validation errors."))
    columns = st.columns(4)
    columns[0].metric("Documents", show_value(report.get("document_count")))
    columns[1].metric("Passages", show_value(report.get("occurrence_count")))
    columns[2].metric("Embeddings reused", show_value(report.get("cache_hits")),
                      help="Passages whose stored embeddings were verified compatible and reused")
    columns[3].metric("Newly embedded", show_value(report.get("texts_embedded")),
                      help="Passages sent to the embedding model in this run")
    with st.expander("Technical details (raw report)"):
        st.json(report)


# ------------------------------------------------------------- Analytics, settings, help

def analytics(root: Path) -> None:
    """Recorded evaluation results only; this page never runs an evaluation."""
    latest_tab, history_tab = st.tabs(["Latest development check", "Historical benchmark (9 December)"])
    with latest_tab:
        _latest_development_results(root)
    with history_tab:
        _historical_benchmark(root)


def _latest_development_results(root: Path) -> None:
    """Show the recorded development-run summary; nothing is evaluated live in the UI."""
    results = json.loads((root / DEVELOPMENT_RESULTS_FILE).read_text(encoding="utf-8"))
    latest = results["latest"]
    total = results["question_count"]
    st.markdown(f"**{escape_markdown(latest['name'])}** · {latest['date']} · "
                f"{escape_markdown(latest['router_prompt'])} / {escape_markdown(latest['answer_prompt'])}")
    st.info(f"Development check: {total} repeated development questions, one run each, graded by one "
            "unblinded reviewer. This is not held-out accuracy and is not statistically conclusive.",
            icon=":material/info:")
    answers_with_citations = latest.get("answers_with_citations", total)
    columns = st.columns(3)
    columns[0].metric("Complete answers", f"{latest['complete']} / {total}")
    columns[1].metric("Partial answers", f"{latest['partial']} / {total}")
    columns[2].metric("Failed answers", f"{latest['failed']} / {total}")
    st.markdown("**Other measurements**")
    st.dataframe([
        {"Measure": "Intent correct (stage 1 / after the stage-2 check)",
         "Result": f"{latest['intent_stage_one_correct']} / {latest['intent_after_check_correct']} of {total}"},
        {"Measure": "Follow-up rewritten into a correct standalone question",
         "Result": f"{latest['standalone_question_correct']} of {total}"},
        {"Measure": "Answers whose quotes all appear exactly in the cited passage",
         "Result": f"{latest['answers_with_exact_quotes']} of {answers_with_citations} answers with citations"},
        {"Measure": "Answers with an unsupported claim (found by the reviewer)",
         "Result": f"{latest['answers_with_unsupported_claim']} of {total}"},
        {"Measure": "Passages admitted to the prompt / retrieved",
         "Result": f"{latest['passages_admitted']} / {latest['passages_retrieved']}"},
        {"Measure": "Median time per question", "Result": f"{latest['warm_median_seconds']} s"},
    ], hide_index=True, width="stretch")
    st.caption("Exact quotes show that the cited text exists in the source. They do not prove that an "
               "answer is correct or complete.")
    st.markdown("**Chat-model comparison and historical runs**")
    comparison = []
    for row in results["comparison"]:
        comparison.append({"Configuration": row["configuration"], "Date": row["date"], "Prompts": row["prompts"],
                           "Questions": row.get("questions", total), "Complete": row["complete"],
                           "Partial": row["partial"], "Failed": row["failed"]})
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption("Hosted rows use Gemini for chat stages only; retrieval stays local. HTTP 503 outages count as "
               "failures, hosted latency includes deliberate request pacing, and Gemini ignores the requested "
               "temperature for this model. No current verified RAGAS scores are available.")
    st.markdown("**Remaining problems and where they come from**")
    issues = []
    for issue in results["remaining_issues"]:
        issues.append({"Case": issue["case"], "Result": issue["result"], "Component": issue["component"],
                       "Explanation": issue["explanation"]})
    st.dataframe(issues, hide_index=True, width="stretch")


def _historical_benchmark(root: Path) -> None:
    st.warning("Historical results from 9 December, measured with Qwen2.5:7b, answer prompt v4 and an older "
               "source revision (freeze 404d94002b05…). They compare baseline, hybrid and reranked search "
               "on a fixed benchmark. They are not the accuracy of the current application.")
    reports = (("Development vs held-out", "DEVELOPMENT_VS_HELD_OUT.md"),
               ("Final summary", "FINAL_EVALUATION_SUMMARY.md"),
               ("Limitations", "EVALUATION_LIMITATIONS.md"),
               ("Exposure incident", "HELD_OUT_EXPOSURE_INCIDENT.md"))
    tabs = st.tabs([title for title, _ in reports])
    for tab, (_, filename) in zip(tabs, reports):
        with tab:
            st.markdown((root / "docs/evaluation" / filename).read_text(encoding="utf-8"))


def help_page() -> None:
    """Show the quick start, how to read an answer, the status labels, a glossary and the FAQ."""
    st.subheader("Quick start", divider="gray")
    for number, step in enumerate(help_content.QUICK_START, start=1):
        st.markdown(f"{number}. {step}")
    st.subheader("How to read an answer", divider="gray")
    for line in help_content.ANSWER_GUIDE:
        st.markdown("- " + line)
    st.subheader("What the answer labels mean", divider="gray")
    for status, (label, color) in STATUS_BADGES.items():
        badge_column, text_column = st.columns([1, 3])
        with badge_column:
            st.badge(label, color=color)
        text_column.markdown(help_content.STATUS_EXPLANATIONS[status])
    st.subheader("Glossary", divider="gray")
    for term, explanation in help_content.GLOSSARY:
        st.markdown(f"**{term}** — {explanation}")
    st.subheader("Frequently asked questions", divider="gray")
    for question, answer in help_content.FAQ:
        with st.expander(question):
            st.markdown(answer)


# ---------------------------------------------------------------------------- Shell

def _render_navigation() -> tuple[str, str]:
    """Sidebar workspace selector and page list; returns (workspace, page)."""
    sidebar = st.sidebar
    sidebar.markdown("**EnterpriseMind AI**")
    workspace = sidebar.selectbox("Workspace", list(help_content.WORKSPACE_LABELS),
                                  format_func=help_content.WORKSPACE_LABELS.get, help=help_content.WORKSPACE_HELP,
                                  filter_mode=None)  # pick from the list only; no typing
    if NAV_KEY not in st.session_state:
        st.session_state[NAV_KEY] = PAGES[0]
    page = sidebar.radio("Navigate", PAGES, key=NAV_KEY,
                         format_func=lambda name: f"{help_content.PAGE_ICONS[name]} {name}")
    sidebar.divider()
    return workspace, page


def _render_sidebar_status(services: ApplicationServices) -> None:
    status = read_knowledge_base_status(services.answering.retrieval.index_settings)
    if status.available:
        st.sidebar.caption(f":material/check_circle: Knowledge base ready · {show_value(status.documents)} documents "
                           f"· {show_value(status.chunks)} passages")
    else:
        st.sidebar.caption(":material/warning: " + escape_markdown(status.message))
    if services.chat is not None and services.chat.mode == "hybrid":
        st.sidebar.caption("Hybrid chat · see Settings for data destinations")
    else:
        st.sidebar.caption("Offline chat · models and retrieval run locally")


def run_dashboard(load_services, root: Path, *, build_services=None) -> None:
    """Draw one page for this browser. Streamlit calls this again after every click."""
    st.set_page_config(page_title="EnterpriseMind AI", page_icon="📘", layout="wide")
    session = browser_chat()
    _load_saved_preferences(session, root)
    workspace, page = _render_navigation()
    _remember_page(session, page)
    _reset_when_workspace_changes(session, workspace)
    if page == "Settings":
        st.title(page)
        try:
            render_chat_settings(root, workspace, build_services or load_services)
        except Exception as error:
            _show_service_error(error)
        return
    services = _services_for_this_browser(session, workspace, load_services, build_services)
    if services is not None:
        _render_page(page, services, workspace, root, session)


def _load_saved_preferences(session, root: Path) -> None:
    """Read saved preferences once per browser session and open the last page that was used."""
    if session.preferences is not None:
        return
    session.preferences_path = operator_preferences_path(root)
    session.preferences = load_preferences(session.preferences_path)
    if session.preferences.page in PAGES:
        st.session_state.setdefault(NAV_KEY, session.preferences.page)


def _remember_page(session, page: str) -> None:
    preferences = session.preferences
    if page == preferences.page:
        return
    try:
        session.save(Preferences(**{**preferences.model_dump(), "page": page}))
    except OSError:
        st.warning("Could not save the selected page.")


def _reset_when_workspace_changes(session, workspace: str) -> None:
    """Another workspace has other documents, so its chat, pending uploads and keys start fresh."""
    if st.session_state.get("workspace_previous") == workspace:
        return
    session.close()
    clear_chat_turn()
    for key in ("document_preview", "publication_report", "upload_signature", "deletion_preview"):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith(("chat_api_key_", "chat_consent_")):
            st.session_state.pop(key, None)
    st.session_state["workspace_previous"] = workspace


def _show_service_error(error: Exception) -> None:
    """Model errors already carry a safe message; anything else is only logged by type."""
    if isinstance(error, GenerationError):
        st.error(str(error))
        return
    logger.error("workspace services could not be built: %s", describe_exception(error))
    st.error(STARTUP_ERROR)


def _uses_hosted_model(chat) -> bool:
    for model in (chat.intent, chat.understanding, chat.answer):
        if model.provider != "ollama":
            return True
    return False


def _services_for_this_browser(session, workspace: str, load_services, build_services) -> ApplicationServices | None:
    """The services this browser should use, or None when a message was shown instead.

    A saved hosted profile is never reconnected automatically: hosted models need fresh consent
    in Settings, so no request is sent to a provider just because the page was reloaded.
    """
    saved_chat = session.preferences.chat
    try:
        if session.services is None and saved_chat is not None:
            if _uses_hosted_model(saved_chat):
                st.warning("Saved hosted settings are waiting for consent. Open Settings to reconnect the selected models.")
                st.button("Open Settings", on_click=go_to_page, args=("Settings",))
                return None
            if build_services is not None:
                session.replace(build_services(workspace, chat=saved_chat, consent=False))
        return session.services or load_services(workspace)
    except Exception as error:
        _show_service_error(error)
        return None


def _render_page(page: str, services: ApplicationServices, workspace: str, root: Path, session) -> None:
    """Draw the selected page; an unexpected error is shown as a short message, not a traceback."""
    try:
        if page == "AI Assistant":
            _run_assistant(services, session)
            return
        _render_sidebar_status(services)
        st.title(page)
        st.caption(help_content.PAGE_INTROS[page] + " · Workspace: "
                   + help_content.WORKSPACE_LABELS.get(workspace, workspace))
        mutable = workspace == "Mutable workspace"
        if page == "Overview":
            overview(services)
        elif page == "Knowledge Base":
            knowledge_base(services, mutable)
        elif page == "Document Ingestion":
            limits = load_dashboard_settings(root / "config.yaml")
            ingestion(services, mutable, limits.model_dump())
        elif page == "Analytics and Evaluation":
            analytics(root)
        elif page == "Help and Glossary":
            help_page()
    except Exception as error:
        logger.error("page %s failed: %s", page, describe_exception(error))
        st.error(PAGE_ERROR)
        st.caption("Error type: " + type(error).__name__)


def _run_assistant(services: ApplicationServices, session) -> None:
    """The chat page, starting from the search options saved for this browser."""
    st.session_state.setdefault("retrieval_mode", session.preferences.retrieval_mode)
    st.session_state.setdefault("show_diagnostics", session.preferences.show_diagnostics)

    def save_answer_view():
        values = session.preferences.model_dump()
        values.update(retrieval_mode=st.session_state["retrieval_mode"],
                      show_diagnostics=st.session_state["show_diagnostics"])
        try:
            session.save(Preferences(**values))
        except OSError:
            st.warning("Could not save answer display preferences.")

    run_app(lambda: services, configure_page=False, on_view_change=save_answer_view)
