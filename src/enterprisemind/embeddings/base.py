"""What the rest of the application needs from an embedding model, independent of Ollama.

An embedding is a list of numbers (768 for nomic-embed-text) that represents the meaning of a
text; similar texts get vectors that point in similar directions. ``EmbeddingIdentity`` records
everything that makes two vectors comparable, and its fingerprint is the embedding-cache key.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from enterprisemind.ingestion.processing.hashing import hash_structure


class EmbeddingError(RuntimeError):
    """Base class for embedding failures; previous index state is never affected."""


class EmbeddingUnavailableError(EmbeddingError):
    """The embedding service could not be reached after bounded retries."""


class EmbeddingModelMissingError(EmbeddingError):
    """The configured model is not installed or does not support embeddings."""


class EmbeddingModelMismatchError(EmbeddingModelMissingError):
    """The installed model is not the pinned one, or its tag changed while the application ran."""


class EmbeddingResponseError(EmbeddingError):
    """The service answered, but the response is unusable (shape, values, status)."""


class EmbeddingIdentity(BaseModel):
    """Everything that makes two vectors comparable. Its fingerprint keys the cache."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_digest: str = Field(min_length=1)
    dimensions: int = Field(gt=0)
    document_prefix: str
    query_prefix: str
    input_preprocessing_version: str = Field(min_length=1)

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the canonical identity JSON; any change invalidates reuse."""
        return hash_structure(self.model_dump(mode="json"))


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal interface used by indexing; fakes implement it in offline tests."""

    @property
    def identity(self) -> EmbeddingIdentity: ...

    @property
    def request_count(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _validate_single_vector(index: int, vector: object, dimensions: int | None) -> list[float]:
    """Return the vector as floats, or raise if it cannot be used for cosine similarity."""
    if not isinstance(vector, list) or not vector:
        raise EmbeddingResponseError(f"Embedding {index} is empty or not a list")
    if dimensions is not None and len(vector) != dimensions:
        raise EmbeddingResponseError(f"Embedding {index} has {len(vector)} dimensions, expected {dimensions}")

    floats: list[float] = []
    for value in vector:
        # bool is a subclass of int in Python, so it must be rejected explicitly.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingResponseError(f"Embedding {index} contains non-numeric values")
        number = float(value)
        if not math.isfinite(number):
            raise EmbeddingResponseError(f"Embedding {index} contains NaN or infinite values")
        floats.append(number)

    squared_length = sum(number * number for number in floats)
    if squared_length == 0.0:
        raise EmbeddingResponseError(f"Embedding {index} is a zero vector; cosine similarity is undefined")
    return floats


def validate_vectors(vectors: object, *, expected_count: int, dimensions: int | None) -> list[list[float]]:
    """Reject missing, ragged, wrong-size, non-numeric, non-finite or zero vectors."""
    if not isinstance(vectors, list):
        raise EmbeddingResponseError(f"Expected {expected_count} embeddings, received {type(vectors).__name__}")
    if len(vectors) != expected_count:
        raise EmbeddingResponseError(f"Expected {expected_count} embeddings, received {len(vectors)}")

    validated = []
    for index, vector in enumerate(vectors):
        validated.append(_validate_single_vector(index, vector, dimensions))

    if dimensions is None:
        observed_lengths = {len(vector) for vector in validated}
        if len(observed_lengths) > 1:
            raise EmbeddingResponseError("Embeddings in one response have inconsistent dimensions")
    return validated


def embed_unique_texts(provider: EmbeddingProvider, texts: Sequence[str]) -> list[list[float]]:
    """Embed document texts and revalidate against the provider identity (defence in depth)."""
    if not texts:
        return []
    vectors = provider.embed_documents(list(texts))
    return validate_vectors(vectors, expected_count=len(texts), dimensions=provider.identity.dimensions)
