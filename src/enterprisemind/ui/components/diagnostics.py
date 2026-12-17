"""Plain data for the citations, retrieved passages, diagnostics and index-status tables.

Every value comes from the stored ``ConversationResult`` or the index metadata; nothing is
invented, and the prompt-token figure is labelled as an estimate. Missing values show as
"not reported". No Streamlit import, so these functions are unit-tested directly.
"""

from dataclasses import dataclass
import re
import sqlite3

from enterprisemind.core.config import GenerationSettings, IndexSettings
from enterprisemind.generation.models import AnswerResult, GenerationIdentity, ServiceFailure, SourceCitation
from enterprisemind.memory.models import ConversationResult
from enterprisemind.pipelines.support.failures import error_type_name
from enterprisemind.storage.metadata.registry import GenerationRegistry
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.ui.state import ChatExchange

NOT_REPORTED = "not reported"
# Fixed status labels and badge colours; messages themselves come from the pipeline.
STATUS_BADGES = {
    "answered": ("Answer with citations", "green"),
    "partially_answered": ("Partial answer with citations", "yellow"),
    "insufficient_evidence": ("Insufficient evidence", "orange"),
    "clarification_needed": ("Clarification needed", "blue"),
    "rewrite_failed": ("Follow-up not understood", "orange"),
    "validation_failed": ("Answer not validated", "red"),
    "operational_error": ("Request not completed", "red"),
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
PROVIDER_LABELS = {"ollama": "Ollama", "openai": "OpenAI", "google": "Google Gemini", "anthropic": "Anthropic Claude",
                   "openai_compatible": "OpenAI-compatible"}
MODEL_STAGES = {"intent_classification": "Intent classification", "query_understanding": "Query understanding",
                "answer_generation": "Answer generation"}
CONTEXT_STATUS_LABELS = {"admitted": "In prompt", "omitted": "Omitted (budget)", "not_prepared": "Not prepared"}
MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~:$])")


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
    return error_type_name(error) or "unclassified error"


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


def model_label(provider: str, name: str) -> str:
    """Provider and model as one plain-text label, for example "Google Gemini · gemini-2.5-flash"."""
    return f"{PROVIDER_LABELS.get(provider, provider)} · {name}"


def answer_model(result: ConversationResult) -> GenerationIdentity | None:
    """The model that actually produced this result's answer, if an answer model replied."""
    answers = [result.answer] if result.answer is not None else list(result.sub_answers)
    for answer in answers:
        if answer.generation_model is not None:
            return answer.generation_model
    return None


def _token(usage: dict[str, int], key: str) -> str:
    value = usage.get(key)
    if value is None:
        return NOT_REPORTED
    return str(value)


def _yes_no(value: bool | None) -> str:
    if value is None:
        return NOT_REPORTED
    return "yes" if value else "no"


def _stage_failure(exchange: ChatExchange) -> ServiceFailure | None:
    """The failed model call of this request, if any (routing first, then answering)."""
    result = exchange.result
    answers = [result.answer] if result.answer is not None else list(result.sub_answers)
    for failure in [result.rewrite.failure] + [answer.failure for answer in answers]:
        if failure is not None:
            return failure
    return None


def _model_rows(exchange: ChatExchange) -> list[tuple[str, str, str]]:
    """Per stage: configured and reported model, sampling, duration and tokens.

    Requested temperature is the configured value; None means none was sent, so the provider's
    default applies. No provider reports the sampling it used, so it is never claimed.
    """
    result = exchange.result
    rewrite = result.rewrite
    answer = result.answer
    rows = []
    for stage, label in MODEL_STAGES.items():
        settings: GenerationSettings | None = exchange.models.get(stage)
        configured = model_label(settings.provider, settings.name) if settings is not None else NOT_REPORTED
        if stage == "answer_generation":
            identity = answer_model(result)
            seconds = answer.timings_seconds.get("generation") if answer is not None else None
            usage = answer.token_usage if answer is not None else {}
        else:
            identity = rewrite.stage_models.get(stage)
            seconds = rewrite.timings_seconds.get(stage)
            usage = rewrite.stage_usage.get(stage, {})
        reported = model_label(identity.provider, identity.model) if identity is not None else "no reply received"
        if settings is None:
            requested, effective = NOT_REPORTED, NOT_REPORTED
        elif settings.temperature is None:
            requested, effective = "not sent", "Provider default"
        else:
            requested, effective = str(settings.temperature), "Not reported"
        rows.extend([(label, "Configured model", configured),
                     (label, "Model reported by the provider", reported),
                     (label, "Requested temperature / effective sampling", f"{requested} / {effective}"),
                     (label, "Model-call duration", format_seconds(seconds)),
                     (label, "Prompt / output tokens",
                      f"{_token(usage, 'prompt_eval_count')} / {_token(usage, 'eval_count')}")])
    failure = _stage_failure(exchange)
    if failure is not None:
        status = str(failure.status_code) if failure.status_code is not None else "none received"
        provider = PROVIDER_LABELS.get(failure.provider or "", NOT_REPORTED)
        rows.append(("Failure", "Stage · provider · model · HTTP status",
                     f"{MODEL_STAGES[failure.stage]} · {provider} · {failure.model or NOT_REPORTED} · {status}"))
    return rows


def _routing_rows(exchange: ChatExchange) -> list[tuple[str, str, str]]:
    """Separate classification from understanding; all values come from the stored result."""
    rewrite = exchange.result.rewrite
    rows = [("Routing", "Stage 1 classified intent", rewrite.classifier_intent or NOT_REPORTED),
            ("Routing", "Selected application action", rewrite.intent or NOT_REPORTED),
            ("Routing", "Direct response executed", _yes_no(exchange.result.status == "direct_response")),
            ("Routing", "Stage 2 status", rewrite.understanding_status),
            ("Routing", "History required", _yes_no(rewrite.requires_history)),
            ("Routing", "Turns supplied to understanding", str(rewrite.history_turns_used)),
            ("Routing", "Selected history turn IDs", ", ".join(str(turn) for turn in rewrite.selected_history_turns) or "none"),
            ("Routing", "Topic named by the model", rewrite.history_topic or "none"),
            ("Routing", "Routing model calls", str(rewrite.routing_calls)),
            ("Routing", "Selected route", ROUTE_LABELS[rewrite.route])]
    if rewrite.fallback_reason:
        rows.append(("Routing", "Clarification or fallback reason", rewrite.fallback_reason))
    for stage in ("intent_classification", "query_understanding"):
        rows.append(("Routing", f"{stage} model-call duration", format_seconds(rewrite.timings_seconds.get(stage))))
    for number, question in enumerate(rewrite.standalone_questions, start=1):
        rows.append(("Routing", f"Final standalone question {number}", question))
    for detail in rewrite.validation_details:
        rows.append(("Routing", "Sanitized validation field/code", detail))
    for number, candidate in enumerate(rewrite.rejected_questions, start=1):
        rows.append(("Routing", f"Rejected/unused candidate {number} (model text)", candidate))
    return rows


def _rewrite_rows(exchange: ChatExchange) -> list[tuple[str, str, str]]:
    result = exchange.result
    rewrite = result.rewrite
    rows = [("Rewrite", "Original question", result.original_question),
            ("Rewrite", "Effective standalone question", result.effective_question or "none (no retrieval run)"),
            ("Rewrite", "Outcome", rewrite.outcome),
            ("Rewrite", "History turns omitted (prompt budget)", str(rewrite.history_turns_omitted))]
    if rewrite.validation_error:
        rows.append(("Rewrite", "Validation code", rewrite.validation_error))
    if rewrite.error:
        rows.append(("Rewrite", "Error type", error_category(rewrite.error)))
    return rows


def _budget_text(answer: AnswerResult) -> str:
    """The estimate made before the call; the actual count is in the token rows."""
    if answer.context is None:
        return NOT_REPORTED
    return f"{answer.context.estimated_prompt_tokens} / {answer.context.budget_method}"


def _answer_rows(answer: AnswerResult) -> list[tuple[str, str, str]]:
    """Summarize one answer for the diagnostics table: evidence counts, model, attempts and checks."""
    counts = {"admitted": 0, "omitted": 0, "not_prepared": 0}
    cited = 0
    for item in answer.retrieved:
        counts[item.context_status] += 1
        if item.cited:
            cited += 1
    model = "not called"
    if answer.generation_model is not None:
        identity = answer.generation_model
        model = f"{identity.provider} · {identity.model} · context {identity.configured_context_window}"
        if identity.digest:
            model += f" · digest {identity.digest[:12]} · {identity.quantization}"
    http_attempts = 0
    validation_codes = []
    for attempt in answer.attempts:
        http_attempts += attempt.http_attempts
        if attempt.validation_error:
            validation_codes.append(attempt.validation_error)
    # Counts cover only replies that returned metadata; a failed call reports nothing.
    attempts_text = f"{len(answer.attempts)} (HTTP attempts for these: {http_attempts})"
    if answer.generation_call_failed:
        attempts_text += "; one further call failed before returning metadata (HTTP attempts not reported)"
    omitted_ids = answer.context.omitted_chunk_ids if answer.context is not None else []
    rows = [("Retrieval", "Retrieval mode", answer.retrieval_mode),
            ("Retrieval", "Effective retrieval mode", answer.effective_retrieval_mode or answer.retrieval_mode),
            ("Retrieval", "Pinned index generation", answer.generation_id or "not reached"),
            ("Retrieval", "Retrieved passages", f"{len(answer.retrieved)} (in prompt {counts['admitted']}, "
                                                f"omitted {counts['omitted']}, not prepared {counts['not_prepared']}, "
                                                f"cited {cited})"),
            ("Retrieval", "Context omissions (occurrences)", str(len(omitted_ids))),
            ("Retrieval", "Estimated prompt tokens / budget method", _budget_text(answer)),
            ("Generation", "Generation model", model),
            ("Generation", "Prompt version", answer.prompt_version),
            ("Generation", "Model responses received", attempts_text),
            ("Generation", "Validation failure codes", ", ".join(validation_codes) or "none"),
            ("Generation", "Topics not covered (shown / withheld)",
             f"{len(answer.unresolved)} / {answer.unresolved_omitted}")]
    if answer.rejected_claims:
        # Codes and positions only: the text of a withheld claim is never shown.
        rows.append(("Generation", "Partial recovery",
                     f"{len(answer.claims)} claims kept from response {answer.recovered_from_response}, "
                     f"{len(answer.rejected_claims)} withheld"))
        for rejected in answer.rejected_claims:
            rows.append(("Withheld claim", f"Need {rejected.need_number}, claim {rejected.claim_number}",
                         rejected.code))
    for finding in answer.consistency:
        rows.append(("Consistency observation (not a verdict)", f"Claim {finding.claim_number}: {finding.code}",
                     finding.detail))
    if answer.retrieval_degradation is not None:
        for name, value in answer.retrieval_degradation.model_dump().items():
            rows.append(("Retrieval fallback", name, str(value)))
    if answer.error:
        rows.append(("Generation", "Error type", error_category(answer.error)))
    return rows


def diagnostic_rows(exchange: ChatExchange) -> list[dict[str, str]]:
    """Actual request metadata; separate rows for separate scales."""
    result = exchange.result
    rewrite = result.rewrite
    answer = result.answer
    rows = [("Request", "Request ID (matches the server log)", result.request_id or NOT_REPORTED)]
    rows.extend(_model_rows(exchange))
    rows.extend(_routing_rows(exchange))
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
        ("Timing", "Wait for earlier requests", format_seconds(result.lock_wait_seconds)),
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
