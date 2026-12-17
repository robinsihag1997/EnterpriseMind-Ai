"""Build a new index generation and publish it only after it has been checked.

Steps of ``build_index`` (only one writer at a time, see ``storage/locking.py``):

1. Mark builds left over from a crash as failed (their collections are kept, not deleted).
2. Read the live generation and plan the changes (new, modified, unchanged, deleted files).
3. Stop early when nothing changed and the embedding model is the same.
4. Reuse cached embeddings by content hash; embed only text that is not cached yet.
5. Write all chunks into a brand-new Chroma collection and check it against the plan.
6. Refuse to publish if a source file changed while the build was running.
7. Publish by switching the SQLite active pointer. If anything fails, the old index stays live.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from enterprisemind.core.config import IndexSettings
from enterprisemind.embeddings.base import EmbeddingIdentity, EmbeddingProvider, embed_unique_texts
from enterprisemind.ingestion.documents.discovery import capture_document_snapshot
from enterprisemind.ingestion.models import CorpusSnapshot, IngestionPlan, Manifest
from enterprisemind.ingestion.processing.planner import plan_ingestion
from enterprisemind.storage.metadata.embedding_cache import EmbeddingCache
from enterprisemind.storage.locking import WriterLock
from enterprisemind.storage.metadata.registry import (ActiveGeneration, GenerationRegistry,
                                             manifest_digest, new_generation_id)
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.storage.vector.vector_store import build_collection, collection_name, open_client, validate_collection
from enterprisemind.storage.vector.index_reader import open_verified_collection

logger = logging.getLogger(__name__)
SnapshotFunction = Callable[[], CorpusSnapshot]


class IndexingError(RuntimeError):
    """Indexing refused or failed; the previous active generation remains active."""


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
    """Get one vector per unique chunk text: reuse cached vectors, embed and cache only the misses."""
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

            # 1. Mark builds left by a crash as failed, then find the generation users see now.
            abandoned_ids = _retain_abandoned_builds(registry, corpus_id)
            identity = provider.identity
            requests_before = provider.request_count
            expected_active = registry.active_generation_id(corpus_id)
            active, repaired = _resolve_previous_active(registry, corpus_id)
            report_fields = _identity_fields(corpus_id, identity)
            report_fields["previous_generation_id"] = expected_active
            report_fields["abandoned_builds"] = abandoned_ids

            # 2. Read the source files once and plan the changes.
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

            # 3. Stop early if nothing changed (same documents, same embedding model, collection intact).
            candidate_sha = manifest_digest(candidate.model_dump_json())
            if _is_unchanged(active, candidate_sha, identity):
                try:
                    open_verified_collection(client, active)
                except StorageError as error:
                    repaired = f"active collection unusable, rebuilding: {error}"
                else:
                    return IndexBuildReport(status="unchanged", active_generation_id=expected_active,
                                            reason="sources, processing and embedding identity unchanged",
                                            embedding_requests=provider.request_count - requests_before,
                                            timings_seconds=timings, **report_fields)

            # Record the new build before touching Chroma, so a crash leaves a visible record.
            generation_id = new_generation_id()
            name = collection_name(storage.collection_prefix, generation_id)
            registry.create_building(corpus_id=corpus_id, collection_name=name, generation_id=generation_id,
                                     parent_generation_id=expected_active, embedding_fingerprint=identity.fingerprint,
                                     embedding_identity_json=identity.model_dump_json(),
                                     processing_fingerprint=candidate.processing_fingerprint)
            try:
                # 4. Reuse cached vectors for known text; embed (and cache) only new text.
                tick = time.perf_counter()
                resolved = _resolve_vectors(cache, provider, identity, texts_by_hash)
                timings["embed"] = time.perf_counter() - tick

                # 5. Write a brand-new collection and check it against the plan.
                tick = time.perf_counter()
                metadata = _collection_metadata(generation_id, corpus_id, identity.fingerprint, candidate_sha,
                                                identity.dimensions)
                collection = build_collection(client, name, candidate, resolved.vectors, collection_metadata=metadata)
                validate_collection(collection, candidate, resolved.vectors, dimensions=identity.dimensions,
                                    collection_metadata=metadata)
                timings["build_validate"] = time.perf_counter() - tick

                # 6-7. Make sure no file changed meanwhile, then publish in one SQLite transaction.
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
