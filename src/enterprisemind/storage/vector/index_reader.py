"""Open the published index for searching; this module never builds or publishes.

A request "pins" the live generation once and uses it until it finishes, so a publication that
happens in the middle of a request cannot mix passages from two different indexes.
"""

import sqlite3

from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.errors import ChromaError, NotFoundError
from pydantic import BaseModel, ConfigDict

from enterprisemind.core.config import IndexSettings
from enterprisemind.embeddings.base import EmbeddingProvider, validate_vectors
from enterprisemind.storage.metadata.embedding_cache import EmbeddingCache
from enterprisemind.storage.metadata.registry import ActiveGeneration, GenerationRecord, GenerationRegistry
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.storage.vector.vector_store import QueryHit, open_client, semantic_query, verify_collection_summary


class NoActiveIndexError(StorageError):
    """No generation has been published for this corpus yet."""


class IncompatibleEmbeddingError(StorageError):
    """Query embeddings would not be comparable with the active generation's vectors."""


def open_verified_collection(client: ClientAPI, active: ActiveGeneration) -> Collection:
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
        collection = open_verified_collection(open_client(storage.chroma_path), active)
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
    """Summarize one index generation for the status report (fingerprint shortened)."""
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
