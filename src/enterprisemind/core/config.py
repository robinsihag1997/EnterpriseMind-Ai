"""Load ``config.yaml`` and check every setting before any model or index is used.

Each section becomes a frozen Pydantic model, so a typo or an impossible value (for example an
overlap larger than the chunk size) stops the program at start-up with a clear message.
"""

from __future__ import annotations

from importlib.metadata import version
import os
from pathlib import Path
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from enterprisemind.ingestion.processing.hashing import hash_structure


LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
# Packages whose version can change extracted text or chunk boundaries.
PROCESSING_PACKAGES = ("pypdf", "python-docx", "langchain-core", "langchain-text-splitters")


def _parser_versions() -> tuple[tuple[str, str], ...]:
    versions = []
    for package in PROCESSING_PACKAGES:
        versions.append((package, version(package)))
    return tuple(versions)


class ProcessingConfig(BaseModel):
    """Settings that change the text or the chunk boundaries.

    ``chunk_size`` (800 characters) keeps a chunk around one policy rule or paragraph: big enough to
    be understood alone, small enough that five chunks fit in the model's prompt. ``chunk_overlap``
    (100) repeats the end of one chunk at the start of the next, so a sentence cut at the boundary
    is still complete in one of them. Any change here changes the fingerprint and forces re-chunking.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    strategy: Literal["section_aware_recursive"] = "section_aware_recursive"
    units: Literal["characters"] = "characters"
    chunk_size: int = Field(default=800, gt=0, strict=True)
    chunk_overlap: int = Field(default=100, ge=0, strict=True)
    processor_version: str = "ingestion-v1"
    dependency_versions: tuple[tuple[str, str], ...] = Field(default_factory=_parser_versions)

    @model_validator(mode="after")
    def valid_overlap(self) -> ProcessingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def fingerprint(self) -> str:
        """Invalidate fast-path reuse after processing or extractor version changes."""
        return hash_structure(self.model_dump(mode="json"))


class IngestionSettings(BaseModel):
    """Resolved paths and implemented ingestion configuration only."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    documents: Path
    evaluation: Path
    processed: Path
    corpus_id: str = Field(default="nexacore-documents-v1", min_length=1)
    processing: ProcessingConfig


class EmbeddingSettings(BaseModel):
    """Embedding model settings; the installed model digest is read and checked at runtime."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    provider: Literal["ollama"] = "ollama"
    model: str = Field(min_length=1)
    base_url: str = Field(pattern=r"^https?://[^\s/]+(:\d+)?/?$")
    expected_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    expected_dimensions: int | None = Field(default=None, gt=0, strict=True)
    timeout_seconds: float = Field(default=120.0, gt=0)
    batch_size: int = Field(default=32, gt=0, le=512, strict=True)
    max_retries: int = Field(default=2, ge=0, le=5, strict=True)
    retry_backoff_seconds: float = Field(default=1.0, ge=0, le=30)
    document_prefix: str = "search_document: "
    query_prefix: str = "search_query: "
    input_preprocessing_version: str = Field(default="prefix-v1", min_length=1)

    @model_validator(mode="after")
    def valid_model_name(self) -> EmbeddingSettings:
        if self.model != self.model.strip():
            raise ValueError("Embedding model name must not have surrounding whitespace")
        return self


class StorageSettings(BaseModel):
    """Resolved local index paths for the versioned-generation publisher."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    publication_strategy: Literal["versioned_generation_pointer"] = "versioned_generation_pointer"
    indexes: Path
    metadata_db: Path
    embedding_cache_db: Path
    chroma_path: Path
    writer_lock: Path
    collection_prefix: str = Field(default="emind", pattern=r"^[a-z][a-z0-9]{1,20}$")


class IndexSettings(BaseModel):
    """Everything required to build, publish and query a generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    ingestion: IngestionSettings
    embeddings: EmbeddingSettings
    storage: StorageSettings


class LexicalSettings(BaseModel):
    """Derived BM25 processing; original published evidence is never rewritten."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    # "legacy": lower-cased words; "english_snowball_v1": also stems words ("approvals" -> "approv").
    normalization: Literal["legacy", "english_snowball_v1"] = "legacy"


class RetrievalSettings(BaseModel):
    """How many passages each retrieval step keeps (starting values, not tuned optima).

    * ``semantic_top_k`` (10): passages taken from the embedding (meaning) search.
    * ``keyword_top_k`` (10): passages taken from the BM25 (exact word) search.
    * ``rrf_constant`` (60): the standard Reciprocal Rank Fusion constant; a larger value makes the
      difference between rank 1 and rank 2 matter less.
    * ``rerank_candidates`` (15): fused passages the cross-encoder scores (it is slow, so not all).
    * ``final_context_chunks`` (5): passages given to the answer model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    fusion: Literal["rrf"] = "rrf"
    semantic_top_k: int = Field(default=10, gt=0, strict=True)
    keyword_top_k: int = Field(default=10, gt=0, strict=True)
    rrf_constant: int = Field(default=60, gt=0, strict=True)
    rerank_candidates: int = Field(default=15, gt=0, strict=True)
    final_context_chunks: int = Field(default=5, gt=0, strict=True)
    lexical: LexicalSettings = Field(default_factory=LexicalSettings)

    @model_validator(mode="after")
    def valid_counts(self) -> RetrievalSettings:
        if self.final_context_chunks > self.semantic_top_k:
            raise ValueError("final_context_chunks must not exceed semantic_top_k")
        if self.final_context_chunks > self.rerank_candidates:
            raise ValueError("final_context_chunks must not exceed rerank_candidates")
        if self.rerank_candidates > self.semantic_top_k + self.keyword_top_k:
            raise ValueError("rerank_candidates must not exceed the combined candidate limit")
        return self


class RerankerSettings(BaseModel):
    """Pinned local cross-encoder; runtime never implicitly downloads weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["cross_encoder"] = "cross_encoder"
    name: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    device: Literal["cpu", "cuda"] = "cpu"
    batch_size: int = Field(default=16, gt=0, le=128, strict=True)
    max_length: int = Field(default=512, gt=0, le=512, strict=True)


def load_retrieval_settings(config_path: Path) -> tuple[RetrievalSettings, RerankerSettings]:
    """Validate retrieval and reranker settings before any model or index work."""
    data = _read_config(config_path)
    reranker = dict(data["models"]["reranker"])
    device_override = _environment_override("ENTERPRISEMIND_RERANKER_DEVICE")
    if device_override:
        reranker["device"] = device_override
    return RetrievalSettings(**data["retrieval"]), RerankerSettings(**reranker)


class GenerationSettings(BaseModel):
    """Chat settings shared by answering and routing."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)
    provider: Literal["ollama", "openai", "google", "anthropic", "openai_compatible"] = "ollama"
    name: str = Field(min_length=1, pattern=r"^\S+$")
    base_url: str | None = None
    expected_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    temperature: float | None = Field(default=None, ge=0, le=2)
    context_window: int = Field(default=8192, ge=1024, strict=True)
    output_tokens: int = Field(default=1024, gt=0, strict=True)
    timeout_seconds: float = Field(default=180, gt=0)
    max_retries: int = Field(default=1, ge=0, le=2, strict=True)
    retry_backoff_seconds: float = Field(default=0.5, ge=0, le=5)
    keep_alive: str = Field(default="10m", pattern=r"^\d+[smh]$")

    @model_validator(mode="after")
    def valid_output_allowance(self) -> GenerationSettings:
        """Check the settings that depend on each other, and on the chosen provider.

        Ollama needs a plain origin URL and defaults to temperature 0; only Ollama can pin a
        model digest; only an OpenAI-compatible provider takes a custom URL. Raises ValueError.
        """
        if self.output_tokens >= self.context_window:
            raise ValueError("output_tokens must be smaller than context_window")
        if self.provider == "ollama":
            if not self.base_url or not re.fullmatch(r"https?://[^\s/@?#]+/?", self.base_url):
                raise ValueError("Ollama needs a base URL containing only an origin")
            if self.temperature is None:
                object.__setattr__(self, "temperature", 0.0)
        elif self.expected_digest is not None:
            raise ValueError("Only Ollama supports a SHA-256 model digest")
        elif (self.base_url is not None) != (self.provider == "openai_compatible"):
            raise ValueError("A custom base URL is required only for OpenAI-compatible chat")
        elif self.provider == "anthropic" and self.temperature is not None and self.temperature > 1:
            raise ValueError("Anthropic temperature must be at most 1")
        return self


class ChatSettings(BaseModel):
    """Resolved model settings for the three interactive stages."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    mode: Literal["offline", "hybrid"] = "offline"
    intent: GenerationSettings
    understanding: GenerationSettings
    answer: GenerationSettings

    @model_validator(mode="after")
    def offline_uses_loopback(self) -> ChatSettings:
        for settings in (self.intent, self.understanding, self.answer):
            if self.mode == "offline" and settings.provider != "ollama":
                raise ValueError("Offline chat requires Ollama for every stage")
            if settings.provider == "ollama" and urlsplit(settings.base_url or "").hostname not in (
                "127.0.0.1", "localhost", "::1"
            ):
                raise ValueError("Ollama chat must use a loopback address")
        return self


class AnsweringSettings(BaseModel):
    """Settings for building the answer prompt and checking the answer.

    ``max_evidence_bytes`` (5,000) caps the evidence text; ``prompt_reserve_tokens`` (512) leaves room
    for the instructions; ``repair_attempts`` (1) lets the model fix a rejected answer once.
    Passages are always added whole, never cut in the middle.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    max_evidence_bytes: int = Field(default=5000, gt=0, strict=True)
    prompt_reserve_tokens: int = Field(default=512, gt=0, strict=True)
    repair_attempts: int = Field(default=1, ge=0, le=1, strict=True)
    # v10 is selected in config.yaml. The reference candidate is unapproved and opt-in only.
    prompt_version: Literal["grounded-single-turn-v3", "grounded-single-turn-v4",
                            "grounded-single-turn-v5", "grounded-single-turn-v6",
                            "grounded-single-turn-v7", "grounded-single-turn-v8",
                            "grounded-single-turn-v9", "grounded-single-turn-v10",
                            "grounded-reference-v1"] = "grounded-single-turn-v3"
    # "conservative_bytes" counts one token per UTF-8 byte of the whole request (default).
    # "calibrated_payload" counts only the text sent to the model; see generation/context.py.
    context_budget_mode: Literal["conservative_bytes", "calibrated_payload"] = "conservative_bytes"
    # Letters and spaces per estimated token in calibrated mode; every other byte counts as
    # one token. At most 3.5, below the smallest audited whole-prompt ratio (3.81).
    calibrated_letters_per_token: float = Field(default=3.0, ge=1.0, le=3.5)
    # Reject reliably detected number, date, unit and negation errors (one bounded repair).
    consistency_checks: bool = Field(default=False, strict=True)


class MemorySettings(BaseModel):
    """Limits for the in-memory conversation history (starting values, not tuned optima).

    * ``max_history_turns`` (10): earlier questions kept per session.
    * ``max_history_bytes`` (8,000) and ``max_question_bytes`` (2,000): size limits, so one long
      conversation cannot fill the rewrite prompt.
    * ``max_standalone_questions`` (3): search questions one message may become.
    * ``max_sessions`` (100): browser sessions kept; the least recently used one is dropped first.

    The classifier sees no history. The rewrite step gets the newest turns that fit its prompt.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    persistence: Literal["in_memory"] = "in_memory"
    max_history_turns: int = Field(default=10, gt=0, le=20, strict=True)
    max_standalone_questions: int = Field(default=3, gt=0, le=5, strict=True)
    max_history_bytes: int = Field(default=8000, gt=0, strict=True)
    max_question_bytes: int = Field(default=2000, gt=0, strict=True)
    rewrite_enabled: bool = Field(default=True, strict=True)
    max_sessions: int = Field(default=100, gt=0, strict=True)

    @model_validator(mode="after")
    def limits_are_consistent(self) -> MemorySettings:
        # A turn stored without its answer keeps two questions; that must always fit.
        if self.max_history_bytes < 2 * self.max_question_bytes:
            raise ValueError("max_history_bytes must be at least twice max_question_bytes")
        return self


class DashboardSettings(BaseModel):
    """Bounded local upload budgets; no user-controlled paths or endpoints."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    max_file_mb: int = Field(default=10, gt=0, le=100, strict=True)
    max_batch_mb: int = Field(default=30, gt=0, le=300, strict=True)
    max_files: int = Field(default=10, gt=0, le=50, strict=True)


def load_dashboard_settings(config_path: Path) -> DashboardSettings:
    return DashboardSettings(**_read_config(config_path).get("dashboard", {}))


def load_log_level(config_path: Path) -> str:
    """Return the validated ``logging.level``; INFO when it is not configured."""
    logging_settings = _read_config(config_path).get("logging") or {}
    level = logging_settings.get("level", "INFO")
    if level not in LOG_LEVELS:
        raise ValueError(f"logging.level must be one of {', '.join(LOG_LEVELS)}")
    return level


def load_memory_settings(config_path: Path) -> MemorySettings:
    """Validate conversation-memory settings before any model or session work."""
    data = _read_config(config_path)
    memory = data.get("memory")
    if not isinstance(memory, dict):
        raise ValueError("memory settings must be a YAML mapping")
    return MemorySettings(**memory)


class RagasSettings(BaseModel):
    """RAGAS runs in a separate interpreter so the application environment stays unchanged."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    python: Path
    version: str = Field(min_length=1)
    metrics: tuple[Literal["faithfulness", "answer_relevancy", "context_precision_with_reference",
                           "context_recall"], ...]


class EvaluationSettings(BaseModel):
    """Evaluation settings, used only by the evaluation scripts, never by the assistant."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    modes: tuple[Literal["baseline", "hybrid", "reranked"], ...]
    retrieval_cutoffs: tuple[int, ...] = Field(min_length=1)
    output_dir: Path
    judge: GenerationSettings
    ragas: RagasSettings
    thresholds: None = None


def load_evaluation_settings(config_path: Path) -> EvaluationSettings:
    """Validate evaluation settings; paths resolve relative to config.yaml."""
    data = _read_config(config_path)
    base = config_path.resolve().parent
    raw = dict(data["evaluation"])
    raw["output_dir"] = _resolve_path(base, raw["output_dir"])
    ragas = dict(raw["ragas"])
    ragas["python"] = _resolve_path(base, ragas["python"])
    raw["ragas"] = ragas
    judge = dict(raw["judge"])
    if judge.get("provider", "ollama") != "ollama":
        raise ValueError("The evaluation judge uses the existing Ollama configuration in Phase 1")
    judge["base_url"] = _environment_override("ENTERPRISEMIND_OLLAMA_BASE_URL") or judge["base_url"]
    raw["judge"] = judge
    return EvaluationSettings(**raw)


def load_answering_settings(config_path: Path) -> tuple[GenerationSettings, AnsweringSettings]:
    """Validate generation and budgeting before loading models or reading indexes."""
    chat, answering = load_chat_settings(config_path)
    return chat.answer, answering


def load_chat_settings(config_path: Path) -> tuple[ChatSettings, AnsweringSettings]:
    """Resolve YAML defaults, the shared model and optional per-stage overrides."""
    data = _read_config(config_path)
    models = data["models"]
    mode = _environment_override("ENTERPRISEMIND_CHAT_MODE") or data.get("chat", {}).get("mode", "offline")
    shared = dict(models["generation"])
    shared["name"] = _environment_override("ENTERPRISEMIND_GENERATION_MODEL") or shared["name"]
    resolved = {}
    answering = AnsweringSettings(**data["answering"])
    for stage in ("intent", "understanding", "answer"):
        override = models.get(stage, {})
        # A different provider must supply its own model and provider-specific options.
        shared_provider = shared.get("provider", "ollama")
        if override.get("provider", shared_provider) != shared_provider:
            options = dict(override)
        else:
            options = {**shared, **override}
            if options["name"] != shared["name"] and "expected_digest" not in override:
                options.pop("expected_digest", None)
        if options.get("provider", "ollama") == "ollama":
            endpoint = _environment_override("ENTERPRISEMIND_OLLAMA_BASE_URL")
            if endpoint:
                options["base_url"] = endpoint
        model = GenerationSettings(**options)
        if model.output_tokens + answering.prompt_reserve_tokens >= model.context_window:
            raise ValueError(f"{stage}: output allowance and prompt reserve exhaust the context window")
        resolved[stage] = model
    return ChatSettings(mode=mode, **resolved), answering


def _environment_override(name: str) -> str | None:
    """Return a non-empty environment override; empty strings never become settings."""
    value = os.environ.get(name, "").strip()
    return value or None


def _read_config(config_path: Path) -> dict:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return data


def _resolve_path(base: Path, relative: str) -> Path:
    """Resolve a config path relative to the folder containing config.yaml."""
    return (base / relative).resolve()


def _embedding_settings(models: dict) -> EmbeddingSettings:
    """Translate ``models.embeddings``; environment variables may override model and endpoint."""
    raw = dict(models["embeddings"])
    configured_name = raw.pop("name", None)
    if configured_name is None:
        raise ValueError("models.embeddings.name must be configured before indexing")
    configured_url = raw.pop("base_url", None)

    raw["model"] = _environment_override("ENTERPRISEMIND_EMBEDDING_MODEL") or configured_name
    # Without its own base_url, the embedding model uses the shared Ollama endpoint.
    raw["base_url"] = (_environment_override("ENTERPRISEMIND_OLLAMA_BASE_URL")
                       or configured_url
                       or (models["generation"].get("base_url")
                           if models["generation"].get("provider", "ollama") == "ollama" else None)
                       or "http://127.0.0.1:11434")

    # A null YAML value means "use the validated default".
    values = {}
    for key, value in raw.items():
        if value is not None:
            values[key] = value
    return EmbeddingSettings(**values)


def _storage_settings(data: dict, base: Path, ingestion: IngestionSettings) -> StorageSettings:
    """Resolve index paths and refuse any inside the document or evaluation roots."""
    storage = data["storage"]
    paths = data["paths"]
    settings = StorageSettings(
        publication_strategy=storage.get("publication_strategy") or "versioned_generation_pointer",
        indexes=_resolve_path(base, paths["indexes"]),
        metadata_db=_resolve_path(base, paths["metadata"]),
        embedding_cache_db=_resolve_path(base, storage["embedding_cache"]),
        chroma_path=_resolve_path(base, storage["chroma_path"]),
        writer_lock=_resolve_path(base, storage["writer_lock"]),
        collection_prefix=storage.get("collection_prefix", "emind"),
    )
    index_paths = (settings.metadata_db, settings.embedding_cache_db, settings.chroma_path, settings.writer_lock)
    for path in index_paths:
        for protected in (ingestion.documents, ingestion.evaluation):
            if path.is_relative_to(protected):
                raise ValueError("Index storage must not be inside document or evaluation roots")
    return settings


def load_index_settings(config_path: Path) -> IndexSettings:
    """Load ingestion, embedding and storage settings; environment may override model/endpoint."""
    ingestion = load_ingestion_settings(config_path)
    data = _read_config(config_path)
    base = config_path.resolve().parent
    return IndexSettings(
        ingestion=ingestion,
        embeddings=_embedding_settings(data["models"]),
        storage=_storage_settings(data, base, ingestion),
    )


def load_ingestion_settings(config_path: Path) -> IngestionSettings:
    """Resolve relative paths against YAML location and reject unsupported settings."""
    data = _read_config(config_path)
    ingestion = data["ingestion"]
    if ingestion["hash_algorithm"] != "sha256" or set(ingestion["supported_extensions"]) != {"pdf", "docx", "txt"}:
        raise ValueError("Module 2 supports SHA-256 and PDF/DOCX/TXT only")
    chunking = dict(ingestion["chunking"])
    # Existing YAML names are translated to the validated application contract.
    chunking["chunk_size"] = chunking.pop("size")
    chunking["chunk_overlap"] = chunking.pop("overlap")
    base = config_path.resolve().parent
    paths = data["paths"]
    return IngestionSettings(
        documents=_resolve_path(base, paths["documents"]),
        evaluation=_resolve_path(base, paths["evaluation"]),
        processed=_resolve_path(base, paths["processed"]),
        corpus_id=ingestion.get("corpus_id", "nexacore-documents-v1"),
        processing=ProcessingConfig(**chunking),
    )
