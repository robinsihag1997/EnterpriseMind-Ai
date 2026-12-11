"""Versioned-generation indexing: plan, embed via cache, build, validate, publish.

Writer flow (under :class:`WriterLock`), as implemented by :func:`build_index`:
  1. mark crashed builds failed, retaining their staging collections
  2. resolve the active generation (pointer -> generation -> manifest)
  3. capture sources and plan a candidate with the Module 2 planner
  4. short-circuit when candidate manifest and embedding fingerprint are unchanged
  5. resolve vectors through the persistent cache; embed only misses
  6. build a brand-new Chroma collection and validate it completely
  7. recheck the source snapshot, then switch the pointer in one SQLite transaction
Any failure before step 7 commits leaves the previous active generation untouched.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import sqlite3
import time
from typing import Literal

from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.errors import ChromaError, NotFoundError
from pydantic import BaseModel, ConfigDict, Field

from enterprisemind.core.config import IndexSettings
from enterprisemind.embeddings.base import EmbeddingIdentity, EmbeddingProvider, embed_unique_texts, validate_vectors
from enterprisemind.ingestion.discovery import capture_document_snapshot
from enterprisemind.ingestion.models import CorpusSnapshot, IngestionPlan, Manifest
from enterprisemind.ingestion.planner import plan_ingestion
from enterprisemind.storage.embedding_cache import EmbeddingCache
from enterprisemind.storage.locking import WriterLock
from enterprisemind.storage.registry import (ActiveGeneration, GenerationRecord, GenerationRegistry,
                                             manifest_digest, new_generation_id)
from enterprisemind.storage.sqlite_utils import StorageError
from enterprisemind.storage.vector_store import (QueryHit, build_collection, collection_name, open_client,
                                                 semantic_query, validate_collection, verify_collection_summary)

logger = logging.getLogger(__name__)
SnapshotFunction = Callable[[], CorpusSnapshot]


class IndexingError(RuntimeError):
    """Indexing refused or failed; the previous active generation remains active."""


class NoActiveIndexError(StorageError):
    """No generation has been published for this corpus yet."""


class IncompatibleEmbeddingError(StorageError):
    """Query embeddings would not be comparable with the active generation's vectors."""


class IndexBuildReport(BaseModel):
    """Actual measured outcome of one writer run."""

    model_config = ConfigDict(frozen=True)
    status: Literal["published", "unchanged", "blocked"]
    corpus_id: str
    generation_id: str | None = None
    previous_generation_id: str | None = None
    active_generation_id: str | None = None
    embedding_model: str
    embedding_digest: str
    embedding_dimensions: int
    embedding_fingerprint: str
    document_count: int = 0
    occurrence_count: int = 0
    unique_content_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    corrupt_cache_entries: int = 0
    embedding_requests: int = 0
    texts_embedded: int = 0
    change_counts: dict[str, int] = Field(default_factory=dict)
    obsolete_occurrences: int = 0
    abandoned_builds: list[str] = Field(default_factory=list)
    repaired_active_state: str | None = None
    reason: str | None = None
    errors: list[dict[str, str]] = Field(default_factory=list)
    timings_seconds: dict[str, float] = Field(default_factory=dict)


@dataclass
class ResolvedVectors:
    """One vector per unique content hash, and where each came from."""

    vectors: dict[str, list[float]]
    cache_hits: int
    cache_misses: int
    corrupt_entries: int
    texts_embedded: int


def default_snapshot_function(settings: IndexSettings) -> SnapshotFunction:
    """Capture the configured document root, refusing the evaluation root."""
    ingestion = settings.ingestion

    def capture() -> CorpusSnapshot:
        return capture_document_snapshot(ingestion.documents, corpus_id=ingestion.corpus_id,
                                         protected_roots=(ingestion.evaluation,))
    return capture


def unique_texts_by_content_hash(manifest: Manifest) -> dict[str, str]:
    """Identical chunk text appears once here, however many occurrences share it."""
    texts_by_hash: dict[str, str] = {}
    for chunk in manifest.all_chunks():
        if chunk.content_hash not in texts_by_hash:
            texts_by_hash[chunk.content_hash] = chunk.text
    return texts_by_hash


def _source_state(snapshot: CorpusSnapshot) -> list[tuple[str, str]]:
    """(path, file hash) pairs used to detect edits made while a build was running."""
    return [(file.source_path, file.file_hash) for file in snapshot.files]


def _identity_fields(corpus_id: str, identity: EmbeddingIdentity) -> dict[str, object]:
    """Report fields shared by every outcome."""
    return {
        "corpus_id": corpus_id,
        "embedding_model": identity.model,
        "embedding_digest": identity.model_digest,
        "embedding_dimensions": identity.dimensions,
        "embedding_fingerprint": identity.fingerprint,
    }


def _count_fields(plan: IngestionPlan, candidate: Manifest, texts_by_hash: dict[str, str]) -> dict[str, object]:
    """Report fields describing the planned candidate."""
    return {
        "document_count": len(candidate.documents),
        "occurrence_count": len(candidate.all_chunks()),
        "unique_content_count": len(texts_by_hash),
        "change_counts": plan.changes.counts(),
        "obsolete_occurrences": len(plan.obsolete_chunk_ids),
    }


def _collection_metadata(generation_id: str, corpus_id: str, fingerprint: str, manifest_sha256: str,
                         dimensions: int) -> dict[str, str | int]:
    """Binds a Chroma collection to exactly one registry generation."""
    return {
        "generation_id": generation_id,
        "corpus_id": corpus_id,
        "embedding_fingerprint": fingerprint,
        "manifest_sha256": manifest_sha256,
        "dimensions": dimensions,
    }


def _retain_abandoned_builds(registry: GenerationRegistry, corpus_id: str) -> list[str]:
    """Mark crashed builds failed; retain collections for future controlled cleanup."""
    abandoned_ids = []
    for record in registry.abandon_stale_builds(corpus_id):
        abandoned_ids.append(record.generation_id)
    return abandoned_ids


def _resolve_previous_active(registry: GenerationRegistry,
                             corpus_id: str) -> tuple[ActiveGeneration | None, str | None]:
    """Return (active generation, repair note). Unusable metadata forces a full rebuild."""
    try:
        return registry.resolve_active(corpus_id), None
    except StorageError as error:
        return None, f"active metadata unusable, full rebuild: {error}"


def _is_unchanged(active: ActiveGeneration | None, candidate_sha: str, identity: EmbeddingIdentity) -> bool:
    if active is None:
        return False
    same_manifest = active.record.manifest_sha256 == candidate_sha
    same_embeddings = active.record.embedding_fingerprint == identity.fingerprint
    return same_manifest and same_embeddings


def _resolve_vectors(cache: EmbeddingCache, provider: EmbeddingProvider, identity: EmbeddingIdentity,
                     texts_by_hash: dict[str, str]) -> ResolvedVectors:
    """Reuse compatible cached vectors and embed (then cache) only the misses."""
    lookup = cache.lookup(texts_by_hash, identity)
    missing_texts = [texts_by_hash[content_hash] for content_hash in lookup.misses]
    new_vectors = dict(zip(lookup.misses, embed_unique_texts(provider, missing_texts)))
    cache.store(new_vectors, identity)

    vectors = dict(lookup.hits)
    vectors.update(new_vectors)
    return ResolvedVectors(vectors=vectors, cache_hits=len(lookup.hits), cache_misses=len(lookup.misses),
                           corrupt_entries=len(lookup.corrupt), texts_embedded=len(new_vectors))


def _ensure_sources_unchanged(snapshot_function: SnapshotFunction, planned: CorpusSnapshot) -> None:
    """Refuse to publish if a source file changed after it was planned."""
    if _source_state(snapshot_function()) != _source_state(planned):
        raise IndexingError("Sources changed during the build; rerun ingestion")


def _record_failed_build(registry: GenerationRegistry, generation_id: str, error: BaseException) -> None:
    """Record failure without deleting collections or masking the original error.

    Chroma 1.5.9 intermittently failed to open the previous HNSW reader after a
    staging deletion. Retention avoids that unsafe operation on the serving path.
    """
    try:
        registry.mark_failed(generation_id, f"{type(error).__name__}: {error}")
    except Exception as record_error:  # noqa: BLE001 - never mask the original failure
        logger.warning("Could not record failed generation %s: %s", generation_id, record_error)


def build_index(settings: IndexSettings, provider: EmbeddingProvider, *,
                snapshot_function: SnapshotFunction | None = None) -> IndexBuildReport:
    """Run one writer pass. Returns a report, or raises with the previous generation intact."""
    if snapshot_function is None:
        snapshot_function = default_snapshot_function(settings)
    storage = settings.storage
    corpus_id = settings.ingestion.corpus_id
    timings: dict[str, float] = {}
    started = time.perf_counter()

    with WriterLock(storage.writer_lock):
        registry = GenerationRegistry(storage.metadata_db)
        cache = EmbeddingCache(storage.embedding_cache_db)
        try:
            client = open_client(storage.chroma_path)

            # 1-2. Record crashed builds and resolve the generation readers currently see.
            abandoned_ids = _retain_abandoned_builds(registry, corpus_id)
            identity = provider.identity
            requests_before = provider.request_count
            expected_active = registry.active_generation_id(corpus_id)
            active, repaired = _resolve_previous_active(registry, corpus_id)
            report_fields = _identity_fields(corpus_id, identity)
            report_fields["previous_generation_id"] = expected_active
            report_fields["abandoned_builds"] = abandoned_ids

            # 3. Capture and plan the candidate.
            tick = time.perf_counter()
            snapshot = snapshot_function()
            previous_manifest = active.manifest if active else None
            plan = plan_ingestion(snapshot, settings.ingestion.processing, previous_manifest)
            timings["plan"] = time.perf_counter() - tick
            if plan.status == "blocked" or plan.candidate_manifest is None:
                plan_errors = [error.model_dump() for error in plan.errors]
                return IndexBuildReport(status="blocked", active_generation_id=expected_active,
                                        reason="planning blocked", errors=plan_errors,
                                        timings_seconds=timings, **report_fields)
            candidate = plan.candidate_manifest
            texts_by_hash = unique_texts_by_content_hash(candidate)
            report_fields.update(_count_fields(plan, candidate, texts_by_hash))
            if not texts_by_hash:
                return IndexBuildReport(status="blocked", active_generation_id=expected_active,
                                        reason="empty corpus: refusing to publish an empty generation",
                                        timings_seconds=timings, **report_fields)

            # 4. Unchanged short-circuit: identical manifest and embedding identity, verified storage.
            candidate_sha = manifest_digest(candidate.model_dump_json())
            if _is_unchanged(active, candidate_sha, identity):
                try:
                    _open_verified_collection(client, active)
                except StorageError as error:
                    repaired = f"active collection unusable, rebuilding: {error}"
                else:
                    return IndexBuildReport(status="unchanged", active_generation_id=expected_active,
                                            reason="sources, processing and embedding identity unchanged",
                                            embedding_requests=provider.request_count - requests_before,
                                            timings_seconds=timings, **report_fields)

            # Record the staging build before touching Chroma, so a crash leaves a trace.
            generation_id = new_generation_id()
            name = collection_name(storage.collection_prefix, generation_id)
            registry.create_building(corpus_id=corpus_id, collection_name=name, generation_id=generation_id,
                                     parent_generation_id=expected_active, embedding_fingerprint=identity.fingerprint,
                                     embedding_identity_json=identity.model_dump_json(),
                                     processing_fingerprint=candidate.processing_fingerprint)
            try:
                # 5. Resolve vectors through the compatible cache; embed only misses.
                tick = time.perf_counter()
                resolved = _resolve_vectors(cache, provider, identity, texts_by_hash)
                timings["embed"] = time.perf_counter() - tick

                # 6. Build and fully validate a separate replacement collection.
                tick = time.perf_counter()
                metadata = _collection_metadata(generation_id, corpus_id, identity.fingerprint, candidate_sha,
                                                identity.dimensions)
                collection = build_collection(client, name, candidate, resolved.vectors, collection_metadata=metadata)
                validate_collection(collection, candidate, resolved.vectors, dimensions=identity.dimensions,
                                    collection_metadata=metadata)
                timings["build_validate"] = time.perf_counter() - tick

                # 7. Recheck sources, record readiness and switch the pointer atomically.
                _ensure_sources_unchanged(snapshot_function, snapshot)
                registry.mark_ready(generation_id, manifest=candidate, unique_content_count=len(texts_by_hash))
                registry.publish(generation_id, corpus_id=corpus_id, expected_active=expected_active)
            except BaseException as error:
                _record_failed_build(registry, generation_id, error)
                raise

            timings["total"] = time.perf_counter() - started
            return IndexBuildReport(
                status="published",
                generation_id=generation_id,
                active_generation_id=generation_id,
                cache_hits=resolved.cache_hits,
                cache_misses=resolved.cache_misses,
                corrupt_cache_entries=resolved.corrupt_entries,
                embedding_requests=provider.request_count - requests_before,
                texts_embedded=resolved.texts_embedded,
                repaired_active_state=repaired,
                timings_seconds=timings,
                **report_fields,
            )
        finally:
            cache.close()
            registry.close()


def _open_verified_collection(client: ClientAPI, active: ActiveGeneration) -> Collection:
    """Open the active generation's collection and check it matches the registry record."""
    record = active.record
    try:
        collection = client.get_collection(record.collection_name)
    except NotFoundError as error:
        raise StorageError(f"Active collection {record.collection_name} is missing") from error
    expected_metadata = {
        "generation_id": record.generation_id,
        "corpus_id": record.corpus_id,
        "embedding_fingerprint": record.embedding_fingerprint,
        "manifest_sha256": record.manifest_sha256 or "",
    }
    verify_collection_summary(collection, occurrence_count=record.occurrence_count or 0,
                              collection_metadata=expected_metadata)
    return collection


class PinnedIndex(BaseModel):
    """A reader's generation, resolved once; later pointer switches do not affect it."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    active: ActiveGeneration
    collection: Collection


def open_active_index(settings: IndexSettings) -> PinnedIndex:
    """Resolve and pin the active generation, verifying its collection exists and matches."""
    storage = settings.storage
    if not storage.metadata_db.exists():
        raise NoActiveIndexError("No index metadata found; run ingestion with --publish first")
    # Reader path only: expected SQLite/Chroma failures become StorageError so callers
    # can report an operational error. The writer keeps its own repair handling.
    try:
        registry = GenerationRegistry(storage.metadata_db)
        try:
            active = registry.resolve_active(settings.ingestion.corpus_id)
        finally:
            registry.close()
    except sqlite3.Error as error:
        raise StorageError(f"Cannot read the generation registry: {type(error).__name__}: {error}") from error
    if active is None:
        raise NoActiveIndexError("No published generation exists; run ingestion with --publish first")
    if not storage.chroma_path.exists():
        raise StorageError("Active generation's Chroma storage directory is missing")
    try:
        collection = _open_verified_collection(open_client(storage.chroma_path), active)
    except ChromaError as error:
        raise StorageError(f"Cannot open the active Chroma collection: {type(error).__name__}: {error}") from error
    return PinnedIndex(active=active, collection=collection)


def query_active_index(settings: IndexSettings, provider: EmbeddingProvider, text: str,
                       *, top_k: int = 3, pinned: PinnedIndex | None = None) -> tuple[PinnedIndex, list[QueryHit]]:
    """Minimal semantic query; refuses an embedding identity different from the generation's."""
    if pinned is None:
        pinned = open_active_index(settings)
    if provider.identity.fingerprint != pinned.active.record.embedding_fingerprint:
        raise IncompatibleEmbeddingError(
            "Query embedding identity differs from the active generation; republish with the current model")
    query_vector = provider.embed_query(text)
    validated = validate_vectors([query_vector], expected_count=1, dimensions=provider.identity.dimensions)
    return pinned, semantic_query(pinned.collection, validated[0], top_k=top_k)


def _generation_summary(record: GenerationRecord, active_id: str | None,
                        collection_names: list[str]) -> dict[str, object]:
    return {
        "generation_id": record.generation_id,
        "status": record.status,
        "active": record.generation_id == active_id,
        "collection": record.collection_name,
        "collection_present": record.collection_name in collection_names,
        "documents": record.document_count,
        "occurrences": record.occurrence_count,
        "unique_contents": record.unique_content_count,
        "parent": record.parent_generation_id,
        "embedding_fingerprint": record.embedding_fingerprint[:16],
        "published_at": record.published_at,
        "error": record.error,
    }


def _cache_statistics(settings: IndexSettings) -> dict[str, int] | None:
    if not settings.storage.embedding_cache_db.exists():
        return None
    cache = EmbeddingCache(settings.storage.embedding_cache_db)
    try:
        return cache.statistics()
    finally:
        cache.close()


def inspect_index(settings: IndexSettings) -> dict[str, object]:
    """Summarize the pointer, every generation, Chroma collections and cache size."""
    storage = settings.storage
    corpus_id = settings.ingestion.corpus_id
    if not storage.metadata_db.exists():
        return {"corpus_id": corpus_id, "active_generation_id": None, "generations": [], "note": "no index metadata"}
    registry = GenerationRegistry(storage.metadata_db)
    try:
        active_id = registry.active_generation_id(corpus_id)
        generations = registry.list_generations(corpus_id)
    finally:
        registry.close()

    collection_names: list[str] = []
    if storage.chroma_path.exists():
        for collection in open_client(storage.chroma_path).list_collections():
            collection_names.append(collection.name)
        collection_names.sort()

    # Failed staging is known retained state, distinct from untracked/crashed collections.
    ready_collections = {record.collection_name for record in generations if record.status == "ready"}
    failed_collections = {record.collection_name for record in generations if record.status == "failed"}
    retained_failed = []
    orphans = []
    for name in collection_names:
        if name in failed_collections:
            retained_failed.append(name)
        elif name not in ready_collections:
            orphans.append(name)
    summaries = [_generation_summary(record, active_id, collection_names) for record in generations]
    return {
        "corpus_id": corpus_id,
        "active_generation_id": active_id,
        "generations": summaries,
        "orphan_collections": orphans,
        "retained_failed_collections": retained_failed,
        "embedding_cache": _cache_statistics(settings),
    }
