"""Load and validate config.yaml for ingestion (Module 2) and indexing (Module 3)."""

from __future__ import annotations

from importlib.metadata import version
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from enterprisemind.ingestion.hashing import hash_structure


# Packages whose version can change extracted text or chunk boundaries.
PROCESSING_PACKAGES = ("pypdf", "python-docx", "langchain-core", "langchain-text-splitters")


def _parser_versions() -> tuple[tuple[str, str], ...]:
    versions = []
    for package in PROCESSING_PACKAGES:
        versions.append((package, version(package)))
    return tuple(versions)


class ProcessingConfig(BaseModel):
    """All settings that affect canonical text, provenance or chunk boundaries."""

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
    """Module 3 embedding request settings; the model digest is resolved at runtime."""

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


class RetrievalSettings(BaseModel):
    """Initial candidate counts, not evaluated optimal values."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    fusion: Literal["rrf"] = "rrf"
    semantic_top_k: int = Field(default=10, gt=0, strict=True)
    keyword_top_k: int = Field(default=10, gt=0, strict=True)
    rrf_constant: int = Field(default=60, gt=0, strict=True)
    rerank_candidates: int = Field(default=15, gt=0, strict=True)
    final_context_chunks: int = Field(default=5, gt=0, strict=True)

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
    """Single-turn Ollama settings; output/context allowances are explicit."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    provider: Literal["ollama"] = "ollama"
    name: str = Field(min_length=1, pattern=r"^\S+$")
    base_url: str = Field(pattern=r"^https?://[^\s/]+(:\d+)?/?$")
    expected_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    temperature: float = Field(default=0.0, ge=0, le=2)
    context_window: int = Field(default=8192, ge=1024, strict=True)
    output_tokens: int = Field(default=1024, gt=0, strict=True)
    timeout_seconds: float = Field(default=180, gt=0)
    max_retries: int = Field(default=1, ge=0, le=2, strict=True)
    retry_backoff_seconds: float = Field(default=0.5, ge=0, le=5)
    keep_alive: str = Field(default="10m", pattern=r"^\d+[smh]$")

    @model_validator(mode="after")
    def valid_output_allowance(self) -> GenerationSettings:
        if self.output_tokens >= self.context_window:
            raise ValueError("output_tokens must be smaller than context_window")
        return self


class AnsweringSettings(BaseModel):
    """Whole-chunk budgeting with a conservative byte estimate, never text slicing."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    max_evidence_bytes: int = Field(default=5000, gt=0, strict=True)
    prompt_reserve_tokens: int = Field(default=512, gt=0, strict=True)
    repair_attempts: int = Field(default=1, ge=0, le=1, strict=True)
    # Module 8: selectable generation prompt; v3 is the original Module 5-7 prompt.
    prompt_version: Literal["grounded-single-turn-v3", "grounded-single-turn-v4",
                            "grounded-single-turn-v5", "grounded-single-turn-v6"] = "grounded-single-turn-v3"
    # Module 8: UTF-8 bytes counted as one estimated prompt token. 1.0 is the original rule;
    # values up to 4.0 are allowed, below the smallest measured ratio (5.41), so the
    # estimate stays an over-estimate and the context window is never silently exceeded.
    estimate_bytes_per_token: float = Field(default=1.0, ge=1.0, le=4.0)


class MemorySettings(BaseModel):
    """Bounded, process-local conversation memory; initial defaults, not evaluated optima.

    Classification sees no semantic history. Search understanding receives recent and
    semantic context upfront, capped by ``max_history_turns`` and the prompt budget.
    ``max_history_expansions`` remains a legacy configuration key; the two-stage router
    never makes an expansion call. ``rewrite_enabled: false`` skips model routing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    persistence: Literal["in_memory"] = "in_memory"
    initial_history_turns: int = Field(default=3, gt=0, le=20, strict=True)
    max_history_turns: int = Field(default=10, gt=0, le=20, strict=True)
    semantic_history_top_k: int = Field(default=2, ge=0, le=20, strict=True)
    max_history_expansions: int = Field(default=1, ge=0, le=1, strict=True)
    max_standalone_questions: int = Field(default=3, gt=0, le=5, strict=True)
    max_history_bytes: int = Field(default=8000, gt=0, strict=True)
    max_question_bytes: int = Field(default=2000, gt=0, strict=True)
    rewrite_enabled: bool = Field(default=True, strict=True)
    max_sessions: int = Field(default=100, gt=0, strict=True)

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_window_name(cls, values: object) -> object:
        # Older configs used ``history_window_turns`` for the retained-turn limit.
        if not isinstance(values, dict) or "history_window_turns" not in values:
            return values
        if "max_history_turns" in values:
            raise ValueError("Use max_history_turns or the legacy history_window_turns, not both")
        updated = dict(values)
        updated["max_history_turns"] = updated.pop("history_window_turns")
        return updated

    @model_validator(mode="after")
    def limits_are_consistent(self) -> MemorySettings:
        # A turn stored without its answer keeps two questions; that must always fit.
        if self.max_history_bytes < 2 * self.max_question_bytes:
            raise ValueError("max_history_bytes must be at least twice max_question_bytes")
        if self.initial_history_turns > self.max_history_turns:
            raise ValueError("initial_history_turns cannot exceed max_history_turns")
        return self


class DashboardSettings(BaseModel):
    """Bounded local upload budgets; no user-controlled paths or endpoints."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    max_file_mb: int = Field(default=10, gt=0, le=100, strict=True)
    max_batch_mb: int = Field(default=30, gt=0, le=300, strict=True)
    max_files: int = Field(default=10, gt=0, le=50, strict=True)


def load_dashboard_settings(config_path: Path) -> DashboardSettings:
    return DashboardSettings(**_read_config(config_path).get("dashboard", {}))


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
    """Module 8 settings, used only by evaluation scripts, never by the assistant."""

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
    judge["base_url"] = _environment_override("ENTERPRISEMIND_OLLAMA_BASE_URL") or judge["base_url"]
    raw["judge"] = judge
    return EvaluationSettings(**raw)


def load_answering_settings(config_path: Path) -> tuple[GenerationSettings, AnsweringSettings]:
    """Validate generation and budgeting before loading models or reading indexes."""
    data = _read_config(config_path)
    generation = dict(data["models"]["generation"])
    generation["name"] = _environment_override("ENTERPRISEMIND_GENERATION_MODEL") or generation["name"]
    generation["base_url"] = _environment_override("ENTERPRISEMIND_OLLAMA_BASE_URL") or generation["base_url"]
    model = GenerationSettings(**generation)
    answering = AnsweringSettings(**data["answering"])
    if model.output_tokens + answering.prompt_reserve_tokens >= model.context_window:
        raise ValueError("Output allowance and prompt reserve exhaust the context window")
    return model, answering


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
                       or models["generation"]["base_url"])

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
