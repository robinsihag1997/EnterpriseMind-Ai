"""Map typed failures to fixed, actionable user messages.

Pipelines record failures as ``"ErrorType: details"``. Only the type name is used here:
details can hold paths or service addresses, so they are never shown to the user. A failed
model call also carries a ``ServiceFailure`` (stage, provider, model, HTTP status), which is
used to name the hosted service that actually failed.
"""

import re

from enterprisemind.generation.models import ServiceFailure

ERROR_TYPE = re.compile(r"^([A-Z][A-Za-z]*Error)\b")

OLLAMA_UNAVAILABLE = ("The local Ollama service could not be reached or did not reply in time. "
                      "Start Ollama, then try again.")
UNUSABLE_REPLY = "The local model service returned an unusable reply. Try again; if it repeats, restart Ollama."
MODEL_CHECK_HINT = "Open Overview and choose “Check system readiness” to see which model is expected."
INDEX_UNREADABLE = ("The published index could not be read. Try again; if it repeats, restart the application "
                    "and check the server log.")

FAILURE_MESSAGES = {
    "GenerationUnavailableError": OLLAMA_UNAVAILABLE,
    "EmbeddingUnavailableError": OLLAMA_UNAVAILABLE,
    "GenerationResponseError": UNUSABLE_REPLY,
    "EmbeddingResponseError": UNUSABLE_REPLY,
    "GenerationModelError": "The answer model is missing from Ollama or is a different version. " + MODEL_CHECK_HINT,
    "EmbeddingModelMissingError": "The embedding model is missing from Ollama or cannot create embeddings. "
                                  + MODEL_CHECK_HINT,
    "EmbeddingModelMismatchError": "The installed embedding model is not the one this application expects, so "
                                   "search was stopped to avoid wrong results. " + MODEL_CHECK_HINT,
    "IncompatibleEmbeddingError": "The published index was built with a different embedding model, so search was "
                                  "stopped to avoid wrong results. " + MODEL_CHECK_HINT,
    "NoActiveIndexError": "No documents are published in this workspace yet. In the Editable workspace, use "
                          "Document Ingestion. For the assessment documents, follow “Index, launch and ask” in the "
                          "README.",
    "ContextBudgetError": "Your question is too long to leave room for the document passages needed to answer it. "
                          "Shorten it or split it, then ask again.",
    "StorageError": INDEX_UNREADABLE,
    "EvidenceProvenanceError": INDEX_UNREADABLE,
}


HOSTED_SERVICE_NAMES = {"openai": "OpenAI", "google": "Google Gemini", "anthropic": "Anthropic Claude",
                        "openai_compatible": "The OpenAI-compatible chat service"}
STAGE_NAMES = {"intent_classification": "intent classification", "query_understanding": "query understanding",
               "answer_generation": "answer generation"}


def hosted_failure_message(failure: ServiceFailure) -> str:
    """Name the hosted service and stage that failed; add the HTTP status only when one was received."""
    service = HOSTED_SERVICE_NAMES.get(failure.provider or "", "The hosted chat service")
    stage = STAGE_NAMES[failure.stage]
    status = failure.status_code
    where = f"during {stage}" if status is None else f"during {stage} (HTTP {status})"
    if status in (401, 403):
        return f"{service} rejected the API key or its permissions {where}. Check the key in Settings, then try again."
    if status == 429:
        return f"{service} rate limit or quota was reached {where}. Wait a minute, then try again."
    if failure.error_type == "GenerationUnavailableError" and status is not None:
        return f"{service} is temporarily unavailable {where}. Please try again."
    if failure.error_type == "GenerationUnavailableError":
        return f"{service} did not reply in time or could not be reached {where}. Please try again."
    if failure.error_type == "GenerationModelError":
        return f"{service} rejected the model or its settings {where}. Check the model in Settings."
    return f"{service} returned an unusable reply {where}. Try again; if it repeats, choose another model in Settings."


def error_type_name(error: str | None) -> str | None:
    """The leading exception type of a recorded error, or None when there is none."""
    if not error:
        return None
    match = ERROR_TYPE.match(error)
    if match is None:
        return None
    return match.group(1)


def failure_message(error: str | None, fallback: str, failure: ServiceFailure | None = None) -> str:
    """Actionable text for a recorded error; ``fallback`` when its type is unknown.

    A failed hosted model call gets a message naming that provider and stage. Every other failure
    (local Ollama, embeddings, index) keeps the local, Ollama-specific advice below.
    """
    if failure is not None and failure.provider not in (None, "ollama"):
        return hosted_failure_message(failure)
    return FAILURE_MESSAGES.get(error_type_name(error) or "", fallback)
