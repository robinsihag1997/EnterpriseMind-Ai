"""Persistent ChromaDB storage: one collection per generation, explicit embeddings only.

Collections are created with ``embedding_function=None`` so Chroma can never
compute vectors with an implicit default model; adding or querying without explicit
embeddings raises. Collections use cosine space: returned ``distance`` equals
``1 - cosine_similarity`` (0 = same direction, 1 = orthogonal, 2 = opposite).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.errors import ChromaError
from pydantic import BaseModel, ConfigDict

from enterprisemind.ingestion.models import Chunk, Manifest
from .sqlite_utils import StorageError

# Float32 storage inside Chroma loses precision relative to cached float64 vectors.
VECTOR_TOLERANCE = 1e-5
MAX_ADD_BATCH = 1000


class VectorValidationError(StorageError):
    """A replacement collection does not exactly match its candidate manifest."""


class QueryHit(BaseModel):
    """One semantic match. ``distance`` is cosine distance; ``similarity`` = 1 - distance."""

    model_config = ConfigDict(frozen=True)
    chunk_id: str
    distance: float
    similarity: float
    text: str
    metadata: dict[str, str | int | float | bool]


def open_client(path: Path) -> ClientAPI:
    """Open local persistent Chroma with telemetry disabled (local-first, no reporting)."""
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False,
                                                                       allow_reset=False))


def collection_name(prefix: str, generation_id: str) -> str:
    """Chroma names allow [a-zA-Z0-9._-], 3-512 chars, starting/ending alphanumeric."""
    return f"{prefix}-gen-{generation_id}"


def chunk_metadata(chunk: Chunk) -> dict[str, str | int]:
    """Flatten provenance; omit unavailable (None) fields instead of inventing values.

    Chroma rejects ``None`` metadata values, so absence is represented by omission.
    """
    flattened = chunk.metadata.model_dump()
    flattened["content_hash"] = chunk.content_hash
    metadata = {}
    for key, value in flattened.items():
        if value is not None:
            metadata[key] = value
    return metadata


def build_collection(client: ClientAPI, name: str, manifest: Manifest, vectors: Mapping[str, list[float]],
                     *, collection_metadata: Mapping[str, str | int]) -> Collection:
    """Create a brand-new collection and add every occurrence with its content's vector.

    ``get_or_create`` is False, so an existing (possibly active) collection is never mutated.
    Duplicate content is stored once per occurrence ID, sharing the same vector.
    """
    collection = client.create_collection(name=name, embedding_function=None,
                                          configuration={"hnsw": {"space": "cosine"}},
                                          metadata=dict(collection_metadata), get_or_create=False)
    chunks = manifest.all_chunks()
    batch_size = max(1, min(client.get_max_batch_size(), MAX_ADD_BATCH))
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            embeddings=[vectors[chunk.content_hash] for chunk in batch],
            documents=[chunk.text for chunk in batch],
            metadatas=[chunk_metadata(chunk) for chunk in batch],
        )
    return collection


def _mismatched_metadata_key(collection: Collection, expected: Mapping[str, str | int]) -> str | None:
    """Name of the first collection-metadata key that differs from ``expected``, if any."""
    stored = collection.metadata or {}
    for key, value in expected.items():
        if stored.get(key) != value:
            return key
    return None


def _check_stored_record(chunk: Chunk, text: str, metadata: Mapping, embedding: Sequence[float],
                         reference: list[float], dimensions: int) -> None:
    """Compare one stored record with the candidate chunk and its cached vector."""
    short_id = chunk.chunk_id[:12]
    if text != chunk.text:
        raise VectorValidationError(f"Stored text differs for {short_id}")
    if dict(metadata) != chunk_metadata(chunk):
        raise VectorValidationError(f"Stored provenance differs for {short_id}")
    vector = [float(value) for value in embedding]
    if len(vector) != dimensions:
        raise VectorValidationError(f"Stored vector invalid for {short_id}")
    largest_difference = 0.0
    for stored_value, reference_value in zip(vector, reference):
        if not math.isfinite(stored_value):
            raise VectorValidationError(f"Stored vector invalid for {short_id}")
        largest_difference = max(largest_difference, abs(stored_value - reference_value))
    if largest_difference > VECTOR_TOLERANCE:
        raise VectorValidationError(f"Stored vector differs from cached embedding for {short_id}")


def validate_collection(collection: Collection, manifest: Manifest, vectors: Mapping[str, list[float]],
                        *, dimensions: int, collection_metadata: Mapping[str, str | int]) -> int:
    """Verify count, IDs, canonical text, provenance, vectors and cosine configuration.

    Returns the number of validated occurrences. Raises ``VectorValidationError``.
    Cost is O(N * d) for N occurrences and d dimensions (reads every stored vector).
    """
    expected = {chunk.chunk_id: chunk for chunk in manifest.all_chunks()}
    if not expected:
        raise VectorValidationError("Refusing to validate an empty generation")

    hnsw_configuration = (collection.configuration or {}).get("hnsw") or {}
    space = hnsw_configuration.get("space")
    if space != "cosine":
        raise VectorValidationError(f"Collection space is {space!r}, expected 'cosine'")
    mismatched_key = _mismatched_metadata_key(collection, collection_metadata)
    if mismatched_key is not None:
        raise VectorValidationError(f"Collection metadata {mismatched_key!r} mismatch")
    stored_count = collection.count()
    if stored_count != len(expected):
        raise VectorValidationError(f"Collection has {stored_count} records, expected {len(expected)}")

    stored = collection.get(ids=list(expected), include=["embeddings", "documents", "metadatas"])
    if sorted(stored["ids"]) != sorted(expected):
        raise VectorValidationError("Collection IDs differ from candidate occurrence IDs")
    for position, chunk_id in enumerate(stored["ids"]):
        chunk = expected[chunk_id]
        _check_stored_record(
            chunk,
            text=stored["documents"][position],
            metadata=stored["metadatas"][position],
            embedding=stored["embeddings"][position],
            reference=vectors[chunk.content_hash],
            dimensions=dimensions,
        )
    return len(expected)


def verify_collection_summary(collection: Collection, *, occurrence_count: int,
                              collection_metadata: Mapping[str, str | int]) -> None:
    """Cheap reader-side check: metadata binding and record count, without reading vectors."""
    mismatched_key = _mismatched_metadata_key(collection, collection_metadata)
    if mismatched_key is not None:
        raise StorageError(f"Active collection metadata {mismatched_key!r} does not match the registry")
    if collection.count() != occurrence_count:
        raise StorageError(f"Active collection has {collection.count()} records; registry expects {occurrence_count}")


def semantic_query(collection: Collection, query_vector: Sequence[float], *, top_k: int) -> list[QueryHit]:
    """Minimal nearest-neighbour query used to verify storage/embedding compatibility.

    Full retrieval orchestration (BM25, RRF, reranking) belongs to Module 4.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    try:
        result = collection.query(query_embeddings=[list(query_vector)], n_results=top_k,
                                  include=["distances", "documents", "metadatas"])
    except ChromaError as error:
        raise StorageError(f"Chroma query failed: {type(error).__name__}: {error}") from error
    # Chroma returns one result list per query vector; we sent exactly one.
    ids = result["ids"][0]
    distances = result["distances"][0]
    texts = result["documents"][0]
    metadatas = result["metadatas"][0]
    hits = []
    for position, chunk_id in enumerate(ids):
        distance = float(distances[position])
        hits.append(QueryHit(chunk_id=chunk_id, distance=distance, similarity=1.0 - distance,
                             text=texts[position], metadata=dict(metadatas[position])))
    return hits
