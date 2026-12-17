"""Embedding calls to the local Ollama server; the only file that knows Ollama's HTTP API.

nomic-embed-text expects a task prefix: ``search_document:`` for chunks and ``search_query:``
for questions. The installed model digest is checked on every call, so a changed model cannot
be mixed with vectors already in the index.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import time

import httpx
from langchain_core.embeddings import Embeddings

from enterprisemind.core.config import EmbeddingSettings
from enterprisemind.embeddings.base import (EmbeddingIdentity, EmbeddingModelMismatchError, EmbeddingModelMissingError,
                   EmbeddingResponseError, EmbeddingUnavailableError, validate_vectors)

logger = logging.getLogger(__name__)


def _with_default_tag(model_name: str) -> str:
    """Ollama treats an omitted tag as ':latest' (the tag follows any '/namespace')."""
    last_part = model_name.rsplit("/", 1)[-1]
    if ":" in last_part:
        return model_name
    return f"{model_name}:latest"


def _same_model(requested: str, installed: str) -> bool:
    return _with_default_tag(requested) == _with_default_tag(installed)


class OllamaEmbeddingProvider(Embeddings):
    """LangChain-compatible embeddings over Ollama's local ``/api/embed`` endpoint.

    ``client`` may be injected (for example ``httpx.Client(transport=MockTransport)``)
    so unit tests exercise real request/validation code without a running service.
    ``sleep`` may be injected so retry tests do not actually wait.
    """

    def __init__(self, settings: EmbeddingSettings, *, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings
        self._owns_client = client is None
        if client is None:
            client = httpx.Client(base_url=settings.base_url.rstrip("/"), timeout=settings.timeout_seconds)
        self._client = client
        self._sleep = sleep
        self._identity: EmbeddingIdentity | None = None
        self.request_count = 0  # every /api/embed HTTP attempt, including retries
        self.texts_embedded = 0

    def close(self) -> None:
        """Close only a client this provider created; an injected client belongs to its caller."""
        if self._owns_client:
            self._client.close()

    # Identity ---------------------------------------------------------------------

    @property
    def identity(self) -> EmbeddingIdentity:
        """Resolved once on first use, then reused; every embedding call rechecks the digest."""
        if self._identity is None:
            self._identity = self.resolve_identity()
        return self._identity

    def resolve_identity(self) -> EmbeddingIdentity:
        """Read the installed digest and embedding length; does not embed any text."""
        return EmbeddingIdentity(
            provider="ollama",
            model=self.settings.model,
            model_digest=self._installed_model_digest(),
            dimensions=self._embedding_dimensions(),
            document_prefix=self.settings.document_prefix,
            query_prefix=self.settings.query_prefix,
            input_preprocessing_version=self.settings.input_preprocessing_version,
        )

    def _installed_model_digest(self) -> str:
        """Find the configured model in ``/api/tags`` and check its SHA-256 digest."""
        model_name = self.settings.model
        tags = self._request_json("GET", "/api/tags")
        models = tags.get("models", [])
        if not isinstance(models, list):
            raise EmbeddingResponseError("Ollama model inventory is not a list")
        installed_entry = None
        for entry in models:
            # Malformed external metadata becomes a typed error, not an AttributeError.
            if not isinstance(entry, dict) or not isinstance(entry.get("name", ""), str):
                raise EmbeddingResponseError("Ollama model inventory entry is invalid")
            if _same_model(model_name, entry.get("name", "")):
                installed_entry = entry
                break
        if installed_entry is None:
            raise EmbeddingModelMissingError(f"Ollama model '{model_name}' is not installed; run: ollama pull {model_name}")

        digest = installed_entry.get("digest", "")
        if not isinstance(digest, str) or len(digest) != 64:
            raise EmbeddingResponseError(f"Ollama returned no verifiable digest for '{model_name}'")
        expected = self.settings.expected_digest
        if expected and digest != expected:
            raise EmbeddingModelMismatchError(
                f"Installed digest {digest[:12]} differs from configured expected_digest {expected[:12]}")
        return digest

    def _require_unchanged_model(self, identity: EmbeddingIdentity) -> None:
        """Refuse if the Ollama tag now points to another model than the resolved identity.

        Otherwise the old fingerprint would label vectors made by a different model.
        """
        if self._installed_model_digest() != identity.model_digest:
            raise EmbeddingModelMismatchError("The embedding model changed while the application was running")

    def _embedding_dimensions(self) -> int:
        """Read the embedding length that ``/api/show`` reports for the model."""
        model_name = self.settings.model
        details = self._request_json("POST", "/api/show", json={"model": model_name})
        capabilities = details.get("capabilities")
        if isinstance(capabilities, list) and "embedding" not in capabilities:
            raise EmbeddingModelMissingError(f"Model '{model_name}' does not report embedding capability")

        # The key is architecture-specific, for example 'nomic-bert.embedding_length'.
        dimensions = None
        model_info = details.get("model_info") or {}
        if not isinstance(model_info, dict):
            raise EmbeddingResponseError("Ollama model_info metadata is invalid")
        for key, value in model_info.items():
            if key.endswith(".embedding_length"):
                dimensions = value
                break
        if dimensions is None:
            raise EmbeddingResponseError("Ollama model_info does not report embedding_length")
        if type(dimensions) is not int or dimensions <= 0:
            raise EmbeddingResponseError("Ollama embedding_length metadata is not a positive integer")

        expected = self.settings.expected_dimensions
        if expected and dimensions != expected:
            raise EmbeddingModelMissingError(f"Model reports {dimensions} dimensions; configuration expects {expected}")
        return dimensions

    # LangChain Embeddings interface -------------------------------------------------

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed canonical chunk texts with the document task prefix, in bounded batches."""
        prefixed = [self.settings.document_prefix + text for text in texts]
        return self._embed(prefixed)

    def embed_query(self, text: str) -> list[float]:
        """Embed one user query with the query task prefix."""
        if not text.strip():
            raise ValueError("Query text must not be empty")
        return self._embed([self.settings.query_prefix + text])[0]

    # Requests ---------------------------------------------------------------------

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        identity = self.identity
        batch_size = self.settings.batch_size
        # Checked before and after, so no vector is returned (or cached) under a wrong fingerprint.
        self._require_unchanged_model(identity)
        vectors: list[list[float]] = []
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start:start + batch_size]
            vectors.extend(self._embed_batch(batch, identity.dimensions))
            self.texts_embedded += len(batch)
        self._require_unchanged_model(identity)
        return vectors

    def _embed_batch(self, batch: list[str], dimensions: int) -> list[list[float]]:
        # truncate=False: overlong input is an error, never a silently shortened vector.
        request_body = {"model": self.settings.model, "input": batch, "truncate": False}
        response = self._request_json("POST", "/api/embed", json=request_body, counts_as_embedding=True)
        answering_model = str(response.get("model", self.settings.model))
        if not _same_model(self.settings.model, answering_model):
            raise EmbeddingResponseError(f"Response came from unexpected model {answering_model!r}")
        return validate_vectors(response.get("embeddings"), expected_count=len(batch), dimensions=dimensions)

    def _request_json(self, method: str, path: str, *, json: dict | None = None,
                      counts_as_embedding: bool = False) -> dict:
        """Send a request with bounded retries for connection errors, timeouts and 5xx; never for 4xx."""
        attempts = self.settings.max_retries + 1
        for attempt in range(1, attempts + 1):
            is_last_attempt = attempt == attempts
            if counts_as_embedding:
                self.request_count += 1
            try:
                response = self._client.request(method, path, json=json)
            except httpx.TransportError as error:  # connection errors and timeouts
                if is_last_attempt:
                    raise EmbeddingUnavailableError(
                        f"Ollama unavailable at {self.settings.base_url} after {attempts} attempt(s): {error}"
                    ) from error
                self._wait_before_retry(method, path, type(error).__name__, attempt, attempts)
                continue
            if response.status_code >= 500 and not is_last_attempt:
                self._wait_before_retry(method, path, f"HTTP {response.status_code}", attempt, attempts)
                continue
            return self._parse_response(path, response)
        raise AssertionError("unreachable")  # pragma: no cover

    def _wait_before_retry(self, method: str, path: str, reason: str, attempt: int, attempts: int) -> None:
        """Log and back off linearly: backoff, 2 x backoff, ..."""
        logger.warning("Ollama %s %s failed (%s); retry %d/%d", method, path, reason, attempt, attempts - 1)
        self._sleep(self.settings.retry_backoff_seconds * attempt)

    def _parse_response(self, path: str, response: httpx.Response) -> dict:
        """Map HTTP status and body to a JSON object or a specific embedding error."""
        if response.status_code == 404:
            raise EmbeddingModelMissingError(
                f"Ollama reports model '{self.settings.model}' missing: {response.text[:200]}")
        if response.status_code != 200:
            raise EmbeddingResponseError(f"Ollama {path} returned HTTP {response.status_code}: {response.text[:200]}")
        try:
            body = response.json()
        except ValueError as error:
            raise EmbeddingResponseError(f"Ollama {path} returned invalid JSON") from error
        if not isinstance(body, dict):
            raise EmbeddingResponseError(f"Ollama {path} returned a non-object response")
        return body


def create_embedding_provider(settings: EmbeddingSettings) -> OllamaEmbeddingProvider:
    """Construct a provider without contacting the model service."""
    if settings.provider == "ollama":
        return OllamaEmbeddingProvider(settings)
    raise ValueError(f"Unsupported embedding provider: {settings.provider}")
