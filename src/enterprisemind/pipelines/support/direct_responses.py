"""Fixed replies for routes that need no retrieval, and the document list for discovery.

Greeting, capability and out-of-scope replies are fixed application text: they never
include model output, so they cannot claim knowledge the system does not have. The
document list is read from the active index generation of the current workspace.
"""

import sqlite3

from enterprisemind.core.config import IndexSettings
from enterprisemind.ingestion.models import SourceMetadata
from enterprisemind.storage.metadata.registry import GenerationRegistry
from enterprisemind.storage.metadata.sqlite_utils import StorageError

GREETING_MESSAGE = ("Hello! I am EnterpriseMind AI, the company knowledge assistant. Ask me about company "
                    "policies, for example leave, travel or IT security, or ask “What policies do you have?”.")
CAPABILITY_MESSAGE = (
    "I am EnterpriseMind AI, an assistant that answers questions from the company documents in this "
    "knowledge base. Each answer cites the passages it is based on, and I say so when the documents do not "
    "contain an answer.\n"
    "I do not know who you are and I have no access to personal employee records, HR systems or email. "
    "Within this conversation I remember your last few questions so that follow-ups such as "
    "“What about interns?” make sense; that memory is cleared when you start a new conversation or the "
    "server restarts.")
OUT_OF_SCOPE_MESSAGE = ("That question is outside what I can help with. I answer questions about the company "
                        "documents in this knowledge base, such as policies, benefits and procedures. "
                        "Ask “What policies do you have?” to see what is available.")
NO_DOCUMENTS_MESSAGE = "No documents are published in this workspace yet, so there is nothing to list."
DISCOVERY_UNAVAILABLE_MESSAGE = "The list of available documents could not be read. Please try again later."
OTHER_CATEGORY = "Other"


class DocumentListUnavailableError(RuntimeError):
    """Index metadata could not be read."""


def list_active_documents(settings: IndexSettings) -> list[SourceMetadata]:
    """Metadata of every document in the active generation; empty when nothing is published."""
    if not settings.storage.metadata_db.exists():
        return []
    try:
        registry = GenerationRegistry(settings.storage.metadata_db)
        try:
            active = registry.resolve_active(settings.ingestion.corpus_id)
        finally:
            registry.close()
    except (StorageError, sqlite3.Error, OSError) as error:
        raise DocumentListUnavailableError(type(error).__name__) from error
    if active is None:
        return []
    documents = []
    for document in active.manifest.documents:
        documents.append(document.metadata)
    return documents


def policy_category(metadata: SourceMetadata) -> str:
    """Category code from a policy ID such as NC-HR-LEAVE-002 ("HR"); "Other" when there is none."""
    if not metadata.policy_id:
        return OTHER_CATEGORY
    parts = metadata.policy_id.split("-")
    if len(parts) < 3:
        return OTHER_CATEGORY
    return parts[1]


def format_document_list(documents: list[SourceMetadata]) -> str:
    """Plain-text list grouped by category code; only recorded metadata, nothing invented."""
    if not documents:
        return NO_DOCUMENTS_MESSAGE
    groups: dict[str, list[str]] = {}
    for metadata in sorted(documents, key=lambda item: item.source_path):
        line = f"• {metadata.source_path}"
        details = []
        if metadata.policy_id:
            details.append(metadata.policy_id)
        if metadata.document_version:
            details.append(f"version {metadata.document_version}")
        if details:
            line += f" ({', '.join(details)})"
        groups.setdefault(policy_category(metadata), []).append(line)
    lines = [f"I can answer questions from these {len(documents)} documents:"]
    for category in sorted(groups):
        lines.append("")
        lines.append(f"{category}:")
        lines.extend(groups[category])
    lines.append("")
    lines.append("Ask me a question about any of them.")
    return "\n".join(lines)
