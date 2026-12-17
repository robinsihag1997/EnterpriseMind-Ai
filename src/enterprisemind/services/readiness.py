"""On-demand checks that everything the assistant needs is present and compatible.

The checks read metadata only: no inference, no model load, no download and no index write.
They reuse the real providers and index reader, so they apply the same identity rules as a
request. A passing check does not prove that inference itself will succeed.
"""

from dataclasses import dataclass

from huggingface_hub import try_to_load_from_cache

from enterprisemind.core.config import EmbeddingSettings, GenerationSettings, IndexSettings, RerankerSettings
from enterprisemind.embeddings.base import EmbeddingError, EmbeddingIdentity, EmbeddingUnavailableError
from enterprisemind.embeddings.ollama import OllamaEmbeddingProvider
from enterprisemind.generation.base import GenerationError, GenerationUnavailableError
from enterprisemind.generation.ollama import OllamaGenerationProvider
from enterprisemind.storage.vector.index_reader import NoActiveIndexError, open_active_index
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.services.factory import ApplicationServices

CHECK_TIMEOUT_SECONDS = 5.0
NOT_CHECKED = "Not checked because Ollama could not be reached."
# The scorer loads local files only, so all of these must already be in the Hugging Face cache.
RERANKER_FILES = ("config.json", "tokenizer_config.json")
RERANKER_WEIGHTS = ("model.safetensors", "pytorch_model.bin")


@dataclass(frozen=True)
class ReadinessCheck:
    """One requirement. ``fix`` is empty when it is ready; optional checks do not block answers."""

    name: str
    ready: bool
    detail: str
    fix: str = ""
    required: bool = True


def check_readiness(services: ApplicationServices) -> list[ReadinessCheck]:
    """Check Ollama, both models, the published index and the reranker files, in setup order."""
    generation_settings = services.answering.generation_settings
    index_settings = services.answering.retrieval.index_settings
    identity, embedding_error = _embedding_identity(index_settings.embeddings)
    chat = services.chat
    stages = {"Answer": generation_settings}
    if chat is not None and (chat.intent != generation_settings or chat.understanding != generation_settings):
        stages.update({"Intent": chat.intent, "Understanding": chat.understanding})
    local_errors = {}
    checks = []
    for stage, settings in stages.items():
        if settings.provider != "ollama":
            checks.append(ReadinessCheck(f"{stage} model ({settings.name})", False,
                                         "Configured. Use Test Connection in Settings to check hosted inference.",
                                         required=False))
            continue
        if settings not in local_errors:
            local_errors[settings] = _generation_error(settings)
        check = _generation_check(settings, local_errors[settings])
        checks.append(ReadinessCheck(f"{stage} model ({settings.name})", check.ready, check.detail, check.fix))
    offline_service = _ollama_check(local_errors.get(generation_settings), embedding_error)
    checks = [offline_service, *checks, _embedding_check(index_settings.embeddings, identity, embedding_error),
              _index_check(index_settings, identity)]
    reranker_settings = getattr(services.answering.retrieval.scorer, "settings", None)
    if reranker_settings is not None:
        checks.append(_reranker_check(reranker_settings))
    return checks


def _generation_error(settings: GenerationSettings) -> GenerationError | None:
    """Resolve the answer model's identity through a short-lived provider; None when it is usable."""
    quick_settings = settings.model_copy(update={"timeout_seconds": CHECK_TIMEOUT_SECONDS, "max_retries": 0})
    provider = OllamaGenerationProvider(quick_settings)
    try:
        provider.identity  # noqa: B018 - reading the property performs the metadata checks
    except GenerationError as error:
        return error
    finally:
        provider.close()
    return None


def _embedding_identity(settings: EmbeddingSettings) -> tuple[EmbeddingIdentity | None, EmbeddingError | None]:
    quick_settings = settings.model_copy(update={"timeout_seconds": CHECK_TIMEOUT_SECONDS, "max_retries": 0})
    provider = OllamaEmbeddingProvider(quick_settings)
    try:
        return provider.resolve_identity(), None
    except EmbeddingError as error:
        return None, error
    finally:
        provider.close()


def _ollama_check(generation_error: GenerationError | None, embedding_error: EmbeddingError | None) -> ReadinessCheck:
    unreachable = (isinstance(generation_error, GenerationUnavailableError)
                   or isinstance(embedding_error, EmbeddingUnavailableError))
    if unreachable:
        return ReadinessCheck("Ollama service", False, "The configured address did not respond.",
                              "Start Ollama, then check again.")
    return ReadinessCheck("Ollama service", True, "Responding.")


def _generation_check(settings: GenerationSettings, error: GenerationError | None) -> ReadinessCheck:
    name = f"Answer model ({settings.name})"
    if isinstance(error, GenerationUnavailableError):
        return ReadinessCheck(name, False, NOT_CHECKED, "Start Ollama first.")
    if error is not None:
        return ReadinessCheck(name, False, "Missing, or not the version and capability config.yaml expects.",
                              _model_fix(settings.name, settings.expected_digest))
    return ReadinessCheck(name, True, "Installed and matches the configured version.")


def _embedding_check(settings: EmbeddingSettings, identity: EmbeddingIdentity | None,
                     error: EmbeddingError | None) -> ReadinessCheck:
    name = f"Embedding model ({settings.model})"
    if isinstance(error, EmbeddingUnavailableError):
        return ReadinessCheck(name, False, NOT_CHECKED, "Start Ollama first.")
    if identity is None:
        return ReadinessCheck(name, False, "Missing, or not the version and capability config.yaml expects.",
                              _model_fix(settings.model, settings.expected_digest))
    return ReadinessCheck(name, True, f"Installed and matches the configured version ({identity.dimensions} dimensions).")


def _model_fix(model: str, expected_digest: str | None) -> str:
    expected = f" (expected version {expected_digest[:12]})" if expected_digest else ""
    return (f"Install it with: ollama pull {model}{expected}. If the installed version differs, do not just change "
            "the digest in config.yaml: the index or the evaluation results depend on it.")


def _index_check(settings: IndexSettings, identity: EmbeddingIdentity | None) -> ReadinessCheck:
    """The active generation must open and must have been built with the installed embedding model."""
    name = "Published index"
    try:
        record = open_active_index(settings).active.record
    except NoActiveIndexError:
        return ReadinessCheck(name, False, "No documents are published in this workspace.",
                              "Editable workspace: use Document Ingestion. Assessment documents: run "
                              "python -m scripts.ingest_documents --publish")
    except (StorageError, OSError):
        return ReadinessCheck(name, False, "The published index could not be opened.",
                              "Restart the application and check the server log. Do not delete index files.")
    published = f"{record.document_count} documents, {record.occurrence_count} passages."
    if identity is None:
        return ReadinessCheck(name, False, f"{published} Model compatibility could not be checked.",
                              "Make the embedding model ready first.")
    if identity.fingerprint != record.embedding_fingerprint:
        return ReadinessCheck(name, False, f"{published} It was built with a different embedding model or settings.",
                              "Restore the original embedding model and settings, or publish a new index deliberately.")
    return ReadinessCheck(name, True, f"{published} Compatible with the installed embedding model.")


def _reranker_check(settings: RerankerSettings) -> ReadinessCheck:
    """File presence only; the model is loaded on the first reranked question."""
    name = f"Reranker ({settings.name})"
    missing = [filename for filename in RERANKER_FILES if not _is_cached(settings, filename)]
    if not any(_is_cached(settings, filename) for filename in RERANKER_WEIGHTS):
        missing.append("model weights")
    if missing:
        return ReadinessCheck(name, False, "Local files are incomplete: " + ", ".join(missing) + ".",
                              "Optional: answers use hybrid search until it is installed. The download command is in "
                              "the README under Windows setup.", required=False)
    return ReadinessCheck(name, True, "Local files are present (not loaded by this check).", required=False)


def _is_cached(settings: RerankerSettings, filename: str) -> bool:
    """A path means cached; None or the library's "known missing" marker means not available."""
    return isinstance(try_to_load_from_cache(settings.name, filename, revision=settings.revision), str)
