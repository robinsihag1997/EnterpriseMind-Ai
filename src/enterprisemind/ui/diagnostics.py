"""Plain presentation data for citations, retrieved evidence, diagnostics and index status.

Everything here is derived from the stored ConversationResult or from index metadata; no
value is estimated or invented. Missing values are shown as "not reported" or left out.
No Streamlit import, so these functions are unit-tested directly.
"""

from dataclasses import dataclass
import re
import sqlite3

from enterprisemind.core.config import IndexSettings
from enterprisemind.generation.models import AnswerResult, SourceCitation
from enterprisemind.storage.registry import GenerationRegistry
from enterprisemind.storage.sqlite_utils import StorageError
from .state import ChatExchange

NOT_REPORTED = "not reported"
# Fixed status labels and badge colours; messages themselves come from the pipeline.
STATUS_BADGES = {
    "answered": ("Answer with citations", "green"),
    "insufficient_evidence": ("Insufficient evidence", "orange"),
    "clarification_needed": ("Clarification needed", "blue"),
    "rewrite_failed": ("Follow-up not understood", "orange"),
    "validation_failed": ("Answer not validated", "red"),
    "operational_error": ("Service error", "red"),
    "direct_response": ("Assistant response", "blue"),
}
# Badge for each no-retrieval route; status "direct_response" alone does not say which one.
ROUTE_BADGES = {
    "greeting": ("Greeting", "blue"),
    "assistant_capability": ("About the assistant", "blue"),
    "document_discovery": ("Available documents", "violet"),
    "out_of_scope": ("Outside the knowledge base", "gray"),
}
ROUTE_LABELS = {
    "retrieval_answer": "grounded answering (retrieval)",
    "greeting": "greeting reply (no retrieval)",
    "assistant_capability": "capability reply (no retrieval)",
    "document_discovery": "document list from index metadata (no retrieval)",
    "out_of_scope": "out-of-scope reply (no retrieval)",
    "clarification": "ask the user to clarify (no retrieval)",
    "none": "none (routing failed; no retrieval)",
}
CONTEXT_STATUS_LABELS = {"admitted": "In prompt", "omitted": "Omitted (budget)", "not_prepared": "Not prepared"}
MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~:$])")
ERROR_TYPE = re.compile(r"^([A-Z][A-Za-z]*Error)\b")


def status_badge(status: str, route: str) -> tuple[str, str]:
    """Label and colour for a result; direct responses are labelled by their route."""
    if status == "direct_response" and route in ROUTE_BADGES:
        return ROUTE_BADGES[route]
    return STATUS_BADGES[status]


def escape_markdown(text: str) -> str:
    """Backslash-escape Markdown syntax so labels cannot form links, images or formatting."""
    return MARKDOWN_SPECIAL.sub(r"\\\1", text)


def format_seconds(value: float | None) -> str:
    if value is None:
        return NOT_REPORTED
    return f"{value:.2f} s"


def error_category(error: str | None) -> str:
    """Only the exception type name: raw messages may hold paths or service details."""
    if not error:
        return "none"
    match = ERROR_TYPE.match(error)
    if match is None:
        return "operational error (details in server log)"
    return match.group(1)


def citation_title(citation: SourceCitation) -> str:
    """Plain text; callers escape it before using it as a Markdown-capable label."""
    source = citation.source
    parts = [citation.label, source.source_filename]
    if source.section_id:
        section = source.section_id
        if source.section_heading:
            section = f"{section} {source.section_heading}"
        parts.append(section)
    return " · ".join(parts)


def citation_details(citation: SourceCitation) -> list[tuple[str, str]]:
    """Only metadata the application recorded; no DOCX/TXT page number is ever invented."""
    source = citation.source
    details = [("Source file", source.source_path)]
    if source.section_id:
        details.append(("Section", source.section_id))
    if source.section_heading:
        details.append(("Heading", source.section_heading))
    if source.page_number is not None:
        details.append(("Page", str(source.page_number)))
    if source.policy_id:
        details.append(("Policy", source.policy_id))
    if source.document_version:
        details.append(("Version", source.document_version))
    details.append(("Index generation", source.generation_id))
    return details


def _location(section_id: str | None, page_number: int | None) -> str:
    """Section and page when recorded; DOCX/TXT sources have no page and none is invented."""
    parts = []
    if section_id:
        parts.append(section_id)
    if page_number is not None:
        parts.append(f"p. {page_number}")
    return " · ".join(parts)


def retrieved_rows(answer: AnswerResult) -> list[dict[str, object]]:
    """Final retrieved occurrences in rank order; each score keeps its own column and scale."""
    rows = []
    for item in answer.retrieved:
        rows.append({
            "Rank": item.rank,
            "Source": item.source_filename,
            "Location": _location(item.section_id, item.page_number),
            "Label": item.evidence_label or "",
            "Context": CONTEXT_STATUS_LABELS[item.context_status],
            "Cited": "yes" if item.cited else "no",
            "Semantic": item.semantic_similarity,
            "BM25": item.keyword_score,
            "RRF": item.rrf_score,
            "Reranker": item.reranker_score,
        })
    return rows


def admitted_evidence(answer: AnswerResult) -> list[tuple[str, str, str]]:
    """(label, sources, text) for evidence actually placed in the prompt; omitted text is not kept."""
    if answer.context is None:
        return []
    items = []
    for evidence in answer.context.evidence:
        source_names = []
        for source in evidence.sources:
            location = source.source_filename
            if source.section_id:
                location = f"{location} {source.section_id}"
            source_names.append(location)
        items.append((evidence.label, ", ".join(source_names), evidence.text))
    return items


def _token(usage: dict[str, int], key: str) -> str:
    value = usage.get(key)
    if value is None:
        return NOT_REPORTED
    return str(value)


def _yes_no(value: bool | None) -> str:
    if value is None:
        return NOT_REPORTED
    return "yes" if value else "no"


def _routing_rows(exchange: ChatExchange) -> list[tuple[str, str, str]]:
    """Separate classification from understanding; all values come from the stored result."""
    rewrite = exchange.result.rewrite
    relevant = ", ".join(str(turn) for turn in rewrite.relevant_turns) or "none"
    rows = [("Routing", "Stage 1 classified intent", rewrite.classifier_intent or NOT_REPORTED),
            ("Routing", "Selected application action", rewrite.intent or NOT_REPORTED),
            ("Routing", "Direct response executed", _yes_no(exchange.result.status == "direct_response")),
            ("Routing", "Stage 2 status", rewrite.understanding_status),
            ("Routing", "History required", _yes_no(rewrite.requires_history)),
            ("Routing", "Turns supplied to understanding", str(rewrite.history_turns_used)),
            ("Routing", "Relevant turn IDs", relevant),
            ("Routing", "Selected history turn IDs", ", ".join(str(turn) for turn in rewrite.selected_history_turns) or "none"),
            ("Routing", "Recent history candidates", ", ".join(str(turn) for turn in rewrite.recent_history_turns) or "none"),
            ("Routing", "Semantic older candidates (before prompt trimming)",
             ", ".join(str(turn) for turn in rewrite.semantic_history_turns) or "none"),
            ("Routing", "Logical routing calls", str(rewrite.routing_calls)),
            ("Routing", "Selected route", ROUTE_LABELS[rewrite.route])]
    if rewrite.fallback_reason:
        rows.append(("Routing", "Clarification or fallback reason", rewrite.fallback_reason))
    for stage in ("intent_classification", "query_understanding"):
        rows.append(("Routing", f"{stage} model-call duration", format_seconds(rewrite.timings_seconds.get(stage))))
        usage = rewrite.stage_usage.get(stage, {})
        rows.append(("Routing", f"{stage} prompt / output tokens",
                     f"{_token(usage, 'prompt_eval_count')} / {_token(usage, 'eval_count')}"))
    supplied = set(rewrite.selected_history_turns)
    for label, candidates in (("Supplied recent history IDs", rewrite.recent_history_turns),
                               ("Supplied semantic history IDs", rewrite.semantic_history_turns)):
        admitted = [turn_id for turn_id in candidates if turn_id in supplied]
        rows.append(("Routing", label, ", ".join(str(turn_id) for turn_id in admitted) or "none"))
    for number, question in enumerate(rewrite.standalone_questions, start=1):
        rows.append(("Routing", f"Final standalone question {number}", question))
    for detail in rewrite.validation_details:
        rows.append(("Routing", "Sanitized validation field/code", detail))
    for number, candidate in enumerate(rewrite.rejected_questions, start=1):
        rows.append(("Routing", f"Rejected/unused candidate {number} (model text)", candidate))
    for number, turn_ids in enumerate(rewrite.history_turns_per_call, start=1):
        rows.append(("Routing", f"History IDs in call {number}", ", ".join(str(turn) for turn in turn_ids) or "none"))
    for turn_id, similarity in rewrite.history_similarities.items():
        rows.append(("Semantic relevance", f"Original / turn {turn_id} cosine", f"{similarity:.4f}"))
    for comparison, similarity in rewrite.rewrite_similarities.items():
        rows.append(("Semantic relevance", comparison, f"{similarity:.4f}"))
    if rewrite.history_similarities or rewrite.rewrite_similarities:
        rows.append(("Semantic relevance", "Interpretation", "Cosine relevance only; not calibrated confidence or meaning equivalence."))
    if rewrite.semantic_error:
        rows.append(("Semantic relevance", "Fallback/error type", rewrite.semantic_error))
    if rewrite.verification_reason:
        rows.append(("Routing", "Contextual verification reason (model-reported)", rewrite.verification_reason))
    return rows


def _rewrite_rows(exchange: ChatExchange) -> list[tuple[str, str, str]]:
    result = exchange.result
    rewrite = result.rewrite
    calls_text = "no"
    if rewrite.performed:
        noun = "call" if rewrite.routing_calls == 1 else "calls"
        calls_text = f"yes ({rewrite.routing_calls} logical {noun})"
    rows = [("Rewrite", "Original question", result.original_question),
            ("Rewrite", "Effective standalone question", result.effective_question or "none (no retrieval run)"),
            ("Rewrite", "Outcome", rewrite.outcome),
            ("Rewrite", "Model call performed", calls_text),
            ("Rewrite", "HTTP attempts", NOT_REPORTED if rewrite.http_attempts is None else str(rewrite.http_attempts)),
            ("Rewrite", "History turns used", str(rewrite.history_turns_used)),
            ("Rewrite", "History turns omitted (window or prompt budget)", str(rewrite.history_turns_omitted))]
    if rewrite.validation_error:
        rows.append(("Rewrite", "Validation code", rewrite.validation_error))
    if rewrite.error:
        rows.append(("Rewrite", "Error type", error_category(rewrite.error)))
    return rows


def _answer_rows(answer: AnswerResult) -> list[tuple[str, str, str]]:
    counts = {"admitted": 0, "omitted": 0, "not_prepared": 0}
    cited = 0
    for item in answer.retrieved:
        counts[item.context_status] += 1
        if item.cited:
            cited += 1
    model = "not called"
    if answer.generation_model is not None:
        identity = answer.generation_model
        model = (f"{identity.model} · digest {identity.digest[:12]} · {identity.quantization} · "
                 f"temperature {identity.temperature} · context {identity.configured_context_window}")
    http_attempts = 0
    validation_codes = []
    for attempt in answer.attempts:
        http_attempts += attempt.http_attempts
        if attempt.validation_error:
            validation_codes.append(attempt.validation_error)
    # M7-06: counts cover only responses that returned metadata; a failed call is unknown.
    attempts_text = f"{len(answer.attempts)} (HTTP attempts for these: {http_attempts})"
    if answer.generation_call_failed:
        attempts_text += "; one further call failed before returning metadata (HTTP attempts not reported)"
    omitted_ids = answer.context.omitted_chunk_ids if answer.context is not None else []
    rows = [("Retrieval", "Retrieval mode", answer.retrieval_mode),
            ("Retrieval", "Pinned index generation", answer.generation_id or "not reached"),
            ("Retrieval", "Retrieved passages", f"{len(answer.retrieved)} (in prompt {counts['admitted']}, "
                                                f"omitted {counts['omitted']}, not prepared {counts['not_prepared']}, "
                                                f"cited {cited})"),
            ("Retrieval", "Context omissions (occurrences)", str(len(omitted_ids))),
            ("Generation", "Generation model", model),
            ("Generation", "Prompt version", answer.prompt_version),
            ("Generation", "Model responses received", attempts_text),
            ("Generation", "Validation failure codes", ", ".join(validation_codes) or "none")]
    if answer.error:
        rows.append(("Generation", "Error type", error_category(answer.error)))
    return rows


def diagnostic_rows(exchange: ChatExchange) -> list[dict[str, str]]:
    """Actual request metadata; separate rows for separate scales, nothing estimated."""
    result = exchange.result
    rewrite = result.rewrite
    answer = result.answer
    rows = _routing_rows(exchange)
    rows.extend(_rewrite_rows(exchange))
    if answer is not None:
        rows.extend(_answer_rows(answer))
    for number, sub_answer in enumerate(result.sub_answers, start=1):
        group = f"Question {number}"
        rows.append((group, "Standalone question", sub_answer.question))
        rows.append((group, "Answer status", sub_answer.status))
        rows.append((group, "Answer prompt / output tokens",
                     f"{_token(sub_answer.token_usage, 'prompt_eval_count')} / {_token(sub_answer.token_usage, 'eval_count')}"))
        documents = []
        for item in sub_answer.retrieved:
            if item.source_filename not in documents:
                documents.append(item.source_filename)
        rows.append((group, "Retrieved documents", ", ".join(documents) or "none"))
        for original_group, item, value in _answer_rows(sub_answer):
            rows.append((f"{group} / {original_group}", item, value))
    rewrite_seconds = rewrite.timings_seconds.get("rewrite") if rewrite.performed else None
    answer_timings = answer.timings_seconds if answer is not None else {}
    rows.extend([
        ("Timing", "Routing and rewrite (all calls)", format_seconds(rewrite_seconds) if rewrite.performed else "not run"),
        ("Timing", "Retrieval", format_seconds(answer_timings.get("retrieval"))),
        ("Timing", "Generation (all attempts)", format_seconds(answer_timings.get("generation"))),
        ("Timing", "Pipeline total (after request lock acquired)", format_seconds(result.timings_seconds.get("total"))),
        ("Timing", "UI server elapsed (includes lock wait)", format_seconds(exchange.ui_elapsed_seconds)),
    ])
    if rewrite.performed:
        rows.append(("Tokens", "Routing prompt / output (all calls)",
                     f"{_token(rewrite.usage, 'prompt_eval_count')} / {_token(rewrite.usage, 'eval_count')}"))
    else:
        rows.append(("Tokens", "Routing prompt / output (all calls)", "not run"))
    if answer is not None:
        rows.append(("Tokens", "Answer prompt / output (all attempts)",
                     f"{_token(answer.token_usage, 'prompt_eval_count')} / {_token(answer.token_usage, 'eval_count')}"))
    stored = "not stored" if result.committed_turn_index is None else f"turn {result.committed_turn_index}"
    rows.append(("Memory", "Stored in conversation memory", stored))
    table = []
    for group, item, value in rows:
        table.append({"Group": group, "Item": item, "Value": value})
    return table


@dataclass(frozen=True)
class KnowledgeBaseStatus:
    """Counts read from the SQLite generation registry, never hard-coded."""

    available: bool
    message: str
    generation_id: str | None = None
    documents: int | None = None
    chunks: int | None = None
    unique_contents: int | None = None
    published_at: str | None = None


def read_knowledge_base_status(settings: IndexSettings) -> KnowledgeBaseStatus:
    """Read the active pointer and its record; never creates or changes index files."""
    metadata_db = settings.storage.metadata_db
    if not metadata_db.exists():
        return KnowledgeBaseStatus(available=False, message="No published index. Run ingestion with --publish.")
    try:
        registry = GenerationRegistry(metadata_db)
        try:
            active_id = registry.active_generation_id(settings.ingestion.corpus_id)
            record = registry.get(active_id) if active_id is not None else None
        finally:
            registry.close()
    except (StorageError, sqlite3.Error, OSError):
        return KnowledgeBaseStatus(available=False, message="Index metadata could not be read.")
    if record is None:
        return KnowledgeBaseStatus(available=False, message="No published index. Run ingestion with --publish.")
    return KnowledgeBaseStatus(available=True, message="Published index", generation_id=record.generation_id,
                               documents=record.document_count, chunks=record.occurrence_count,
                               unique_contents=record.unique_content_count, published_at=record.published_at)
