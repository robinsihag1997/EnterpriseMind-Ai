"""Native Streamlit workspace navigation and document-management views.

Presentation rule (same as components.py): document names, document text and error
messages are untrusted. They are shown with ``st.text``, inside dataframes or JSON, or
passed through ``escape_markdown``; fixed explanatory text comes from ``help_content``.
"""

import json
from pathlib import Path
import urllib.request
import urllib.error

import streamlit as st
from enterprisemind.core.config import IndexSettings, load_dashboard_settings
from enterprisemind.services.factory import ApplicationServices

from enterprisemind.services.documents import DocumentWorkspace, validate_upload
from enterprisemind.ingestion.extraction import extract_units
from enterprisemind.pipelines.indexing import inspect_index
from enterprisemind.storage.registry import ActiveGeneration, GenerationRegistry
from . import help_content
from .app import run_app
from .diagnostics import STATUS_BADGES, escape_markdown, read_knowledge_base_status
from .state import STATE_KEY

PAGES = ["Overview", "AI Assistant", "Knowledge Base", "Document Ingestion", "Analytics and Evaluation", "Settings",
         "Help and Glossary"]
NAV_KEY = "dashboard_page"
NO_VALUE = "—"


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
    st.subheader("Local AI models", divider="gray")
    st.caption(f"The assistant uses the local model {escape_markdown(services.answering.generation_settings.name)} "
               "through Ollama. Use the button to list the models Ollama has installed.")
    if st.button("Check available models", icon=":material/refresh:"):
        try:
            endpoint = services.answering.generation_settings.base_url
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(endpoint.rstrip("/") + "/api/tags", timeout=3) as response:
                data = json.load(response)
            rows = []
            for model in data["models"]:
                rows.append({"Model": model["name"], "Digest": model["digest"][:12]})
            st.success("Ollama is running.", icon=":material/check_circle:")
            st.dataframe(rows, hide_index=True)
        except (OSError, ValueError, KeyError):
            st.error("Local Ollama model status is unavailable. Start Ollama, then check again.")
    else:
        st.caption("Model availability has not been checked in this run.")


# ----------------------------------------------------------------------- Knowledge base

def knowledge_base(services: ApplicationServices, mutable: bool) -> None:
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
                st.error(escape_markdown(str(error)))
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
                st.error("Upload rejected: " + escape_markdown(str(error)))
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
    st.subheader("3. Process and publish")
    st.caption("Builds a new version of the index in the background and switches to it only if every check "
               "passes. If anything fails, the current version stays active.")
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
            st.error("Publication failed; the previous generation remains active. " + escape_markdown(type(error).__name__))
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
    st.markdown("The system was tested on a fixed set of questions with known answers. Three search methods were "
                "compared: **baseline** (meaning-based search only), **hybrid** (meaning + keyword search) and "
                "**reranked** (hybrid, then re-ordered by a second model).")
    st.warning("Historical results for the frozen original corpus. These are not live accuracy measurements for uploaded documents.")
    st.caption("Source freeze: 404d94002b05b4e43fc08c0385aca7b1cd67aaa99b45607bd343f8f950a02c52. "
               "The dashboard revision has a different source fingerprint.")
    reports = (("Development vs held-out", "DEVELOPMENT_VS_HELD_OUT.md"),
               ("Final summary", "FINAL_EVALUATION_SUMMARY.md"),
               ("Limitations", "EVALUATION_LIMITATIONS.md"),
               ("Exposure incident", "HELD_OUT_EXPOSURE_INCIDENT.md"))
    tabs = st.tabs([title for title, _ in reports])
    for tab, (_, filename) in zip(tabs, reports):
        with tab:
            st.markdown((root / "docs/evaluation" / filename).read_text(encoding="utf-8"))


def settings_view(services: ApplicationServices, workspace: str) -> None:
    st.info("Configuration is read-only. The historical evaluated configuration remains recorded in the approved freeze.",
            icon=":material/lock:")
    generation = services.answering.generation_settings
    retriever = services.answering.retrieval
    scorer_settings = getattr(getattr(retriever, "scorer", None), "settings", None)
    columns = st.columns(4)
    columns[0].metric("Workspace", help_content.WORKSPACE_LABELS.get(workspace, workspace).split(" (")[0])
    columns[1].metric("Answer model", generation.name, help="Local language model that writes the answers")
    columns[2].metric("Embedding model", retriever.index_settings.embeddings.model,
                      help="Model that converts passages and questions into embeddings for semantic search")
    columns[3].metric("Reranker", scorer_settings.name.split("/")[-1] if scorer_settings else "not configured",
                      help="Model that re-orders search results in reranked mode")
    st.caption(f"Temperature {generation.temperature} (0 = most consistent output) · "
               f"context window {generation.context_window:,} tokens · "
               f"{retriever.settings.final_context_chunks} passages given to the model per question.")
    sections = [("Answer generation", "How the local language model is called.", generation.model_dump(mode="json")),
                ("Index and storage", "Where documents, the index and its metadata are stored.",
                 retriever.index_settings.model_dump(mode="json")),
                ("Search", "How many results each search stage keeps and how they are combined.",
                 retriever.settings.model_dump(mode="json"))]
    if scorer_settings is not None:
        sections.append(("Reranker", "The cross-encoder used to re-order results.", scorer_settings.model_dump(mode="json")))
    tabs = st.tabs([title for title, _, _ in sections])
    for tab, (_, description, values) in zip(tabs, sections):
        with tab:
            st.caption(description)
            st.json(values)


def help_page() -> None:
    st.subheader("Quick start", divider="gray")
    for number, step in enumerate(help_content.QUICK_START, start=1):
        st.markdown(f"{number}. {step}")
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
    sidebar.title("EnterpriseMind AI")
    sidebar.caption("Private, source-grounded company knowledge assistant")
    workspace = sidebar.selectbox("Workspace", list(help_content.WORKSPACE_LABELS),
                                  format_func=help_content.WORKSPACE_LABELS.get, help=help_content.WORKSPACE_HELP)
    if NAV_KEY not in st.session_state:
        st.session_state[NAV_KEY] = PAGES[0]
    page = sidebar.radio("Navigate", PAGES, key=NAV_KEY,
                         format_func=lambda name: f"{help_content.PAGE_ICONS[name]} {name}",
                         captions=[help_content.PAGE_CAPTIONS[name] for name in PAGES])
    sidebar.divider()
    return workspace, page


def _render_sidebar_status(services: ApplicationServices) -> None:
    status = read_knowledge_base_status(services.answering.retrieval.index_settings)
    if status.available:
        st.sidebar.caption(f":material/check_circle: Knowledge base ready · {show_value(status.documents)} documents "
                           f"· {show_value(status.chunks)} passages")
    else:
        st.sidebar.caption(":material/warning: " + escape_markdown(status.message))
    st.sidebar.caption("Runs locally · nothing leaves this computer")


def run_dashboard(load_services, root: Path) -> None:
    st.set_page_config(page_title="EnterpriseMind AI", page_icon="📘", layout="wide")
    workspace, page = _render_navigation()
    if st.session_state.get("workspace_previous") != workspace:
        for key in (STATE_KEY, "document_preview", "publication_report", "upload_signature", "deletion_preview", "enterprisemind_pending_question"):
            st.session_state.pop(key, None)
        st.session_state["workspace_previous"] = workspace
    try:
        services = load_services(workspace)
        mutable = workspace == "Mutable workspace"
        if page == "AI Assistant":
            run_app(lambda: services, configure_page=False)
            return
        _render_sidebar_status(services)
        st.title(page)
        st.caption(help_content.PAGE_INTROS[page] + " · Workspace: "
                   + help_content.WORKSPACE_LABELS.get(workspace, workspace))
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
        else:
            settings_view(services, workspace)
    except Exception as error:
        st.error("This workspace could not be loaded. Check local services and storage, then retry.")
        st.caption("Error type: " + type(error).__name__)
