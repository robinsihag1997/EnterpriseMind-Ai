"""Embedding provider, configuration and persistent cache tests (offline)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3

import httpx
import pytest

from enterprisemind.core.config import EmbeddingSettings, load_index_settings
from enterprisemind.embeddings.base import (EmbeddingModelMismatchError, EmbeddingModelMissingError,
                                            EmbeddingResponseError, EmbeddingUnavailableError, validate_vectors)
from enterprisemind.embeddings.ollama import OllamaEmbeddingProvider
from enterprisemind.storage.metadata.embedding_cache import EmbeddingCache
from fakes import ROOT, FakeEmbeddingProvider

DIGEST = "a" * 64


def settings(**overrides) -> EmbeddingSettings:
    values = {"model": "nomic-embed-text", "base_url": "http://ollama.test:11434", "batch_size": 2,
              "max_retries": 2, "retry_backoff_seconds": 0.0, "expected_dimensions": 3}
    return EmbeddingSettings(**{**values, **overrides})


def metadata_response(request: httpx.Request, models=({"name": "nomic-embed-text:latest", "digest": DIGEST},),
                      dimensions: int = 3) -> httpx.Response:
    """Serve Ollama's model inventory (/api/tags) and model details (/api/show)."""
    if request.url.path == "/api/tags":
        return httpx.Response(200, json={"models": list(models)})
    return httpx.Response(200, json={"capabilities": ["embedding"],
                                     "model_info": {"nomic-bert.embedding_length": dimensions}})


def mock_ollama(embed_handler, *, models=({"name": "nomic-embed-text:latest", "digest": DIGEST},), dimensions=3):
    """MockTransport implementing /api/tags, /api/show and a custom /api/embed handler."""
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/embed":
            return metadata_response(request, models, dimensions)
        body = json.loads(request.content)
        calls.append(body)
        return embed_handler(body)

    client = httpx.Client(base_url="http://ollama.test:11434", transport=httpx.MockTransport(handler))
    return client, calls


def unit_vectors(body: dict) -> httpx.Response:
    return httpx.Response(200, json={"model": body["model"], "embeddings": [[0.6, 0.8, 0.0] for _ in body["input"]]})


@pytest.mark.parametrize(("vectors", "count", "dimensions", "message"), [
    ([], 1, 3, "Expected 1 embeddings"),
    ({"x": 1}, 1, 3, "Expected 1 embeddings"),
    ([[1.0, 0.0]], 1, 3, "2 dimensions"),
    ([[1.0, float("nan"), 0.0]], 1, 3, "NaN or infinite"),
    ([[1.0, float("inf"), 0.0]], 1, 3, "NaN or infinite"),
    ([[0.0, 0.0, 0.0]], 1, 3, "zero vector"),
    ([[1.0, "x", 0.0]], 1, 3, "non-numeric"),
    ([[True, 0.0, 0.0]], 1, 3, "non-numeric"),
    ([[]], 1, 3, "empty"),
    ([[1.0, 0.0], [1.0, 0.0, 0.0]], 2, None, "inconsistent"),
])
def test_validate_vectors_rejects_invalid_responses(vectors, count, dimensions, message) -> None:
    with pytest.raises(EmbeddingResponseError, match=message):
        validate_vectors(vectors, expected_count=count, dimensions=dimensions)


def test_ollama_provider_identity_batches_prefixes_and_no_truncation() -> None:
    client, calls = mock_ollama(unit_vectors)
    provider = OllamaEmbeddingProvider(settings(), client=client)
    vectors = provider.embed_documents(["a", "b", "c", "d", "e"])
    assert len(vectors) == 5 and provider.request_count == 3 and provider.texts_embedded == 5
    assert [len(call["input"]) for call in calls] == [2, 2, 1]
    assert calls[0]["input"][0] == "search_document: a" and all(call["truncate"] is False for call in calls)
    assert provider.identity.model_digest == DIGEST and provider.identity.dimensions == 3
    query = provider.embed_query("leave carry forward")
    assert calls[-1]["input"] == ["search_query: leave carry forward"] and len(query) == 3
    with pytest.raises(ValueError):
        provider.embed_query("   ")


def test_fingerprint_changes_with_digest_prefix_or_preprocessing() -> None:
    def identity(**overrides):
        client, _ = mock_ollama(unit_vectors, models=({"name": "nomic-embed-text:latest",
                                                       "digest": overrides.pop("digest", DIGEST)},))
        return OllamaEmbeddingProvider(settings(**overrides), client=client).identity.fingerprint
    reference = identity()
    assert reference == identity()
    assert len({reference, identity(digest="b" * 64), identity(document_prefix=""),
                identity(input_preprocessing_version="prefix-v2")}) == 4


def test_transient_connection_errors_are_retried_then_reported() -> None:
    sleeps: list[float] = []
    attempts = {"embed": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            attempts["embed"] += 1
            raise httpx.ConnectError("connection refused", request=request)
        return metadata_response(request)

    client = httpx.Client(base_url="http://ollama.test:11434", transport=httpx.MockTransport(handler))
    provider = OllamaEmbeddingProvider(settings(retry_backoff_seconds=0.5), client=client, sleep=sleeps.append)
    with pytest.raises(EmbeddingUnavailableError, match="after 3 attempt"):
        provider.embed_documents(["a"])
    assert attempts["embed"] == 3 and sleeps == [0.5, 1.0] and provider.request_count == 3


def test_server_errors_are_retried_and_can_recover() -> None:
    state = {"calls": 0}

    def flaky(body: dict) -> httpx.Response:
        state["calls"] += 1
        return httpx.Response(503, text="loading") if state["calls"] == 1 else unit_vectors(body)

    client, _ = mock_ollama(flaky)
    provider = OllamaEmbeddingProvider(settings(), client=client, sleep=lambda _: None)
    assert len(provider.embed_documents(["a"])) == 1 and provider.request_count == 2


def test_missing_model_and_client_errors_are_not_retried() -> None:
    client, _ = mock_ollama(unit_vectors, models=({"name": "other:latest", "digest": DIGEST},))
    with pytest.raises(EmbeddingModelMissingError, match="ollama pull nomic-embed-text"):
        OllamaEmbeddingProvider(settings(), client=client).embed_documents(["a"])
    client, calls = mock_ollama(lambda body: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(EmbeddingModelMissingError):
        OllamaEmbeddingProvider(settings(), client=client).embed_documents(["a"])
    client, calls = mock_ollama(lambda body: httpx.Response(400, json={"error": "input length exceeds context"}))
    with pytest.raises(EmbeddingResponseError, match="HTTP 400"):
        OllamaEmbeddingProvider(settings(), client=client).embed_documents(["a"])
    assert len(calls) == 1


def test_empty_wrong_dimension_and_pinned_digest_responses_fail() -> None:
    client, _ = mock_ollama(lambda body: httpx.Response(200, json={"model": body["model"], "embeddings": []}))
    with pytest.raises(EmbeddingResponseError, match="Expected 1"):
        OllamaEmbeddingProvider(settings(), client=client).embed_documents(["a"])
    client, _ = mock_ollama(unit_vectors, dimensions=768)
    with pytest.raises(EmbeddingModelMissingError, match="768 dimensions"):
        OllamaEmbeddingProvider(settings(), client=client).embed_documents(["a"])
    client, _ = mock_ollama(unit_vectors)
    with pytest.raises(EmbeddingModelMissingError, match="expected_digest"):
        OllamaEmbeddingProvider(settings(expected_digest="c" * 64), client=client).embed_documents(["a"])
    client, _ = mock_ollama(lambda body: httpx.Response(200, text="not json"))
    with pytest.raises(EmbeddingResponseError, match="invalid JSON"):
        OllamaEmbeddingProvider(settings(), client=client).embed_documents(["a"])


def test_model_replaced_while_running_is_refused_and_recovers_when_restored() -> None:
    """The identity is resolved once, so a re-pulled tag must never return vectors under the old fingerprint."""
    installed = {"digest": DIGEST}
    embed_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            embed_calls.append(request)
            return unit_vectors(json.loads(request.content))
        return metadata_response(request, ({"name": "nomic-embed-text:latest", "digest": installed["digest"]},))

    client = httpx.Client(base_url="http://ollama.test:11434", transport=httpx.MockTransport(handler))
    provider = OllamaEmbeddingProvider(settings(), client=client)
    provider.embed_query("first")
    installed["digest"] = "b" * 64
    with pytest.raises(EmbeddingModelMismatchError):
        provider.embed_query("second")
    assert len(embed_calls) == 1  # refused before any text was embedded by the other model
    installed["digest"] = DIGEST
    assert provider.embed_query("third") == [0.6, 0.8, 0.0]


def test_index_settings_load_real_config_and_environment_overrides(monkeypatch, tmp_path: Path) -> None:
    loaded = load_index_settings(ROOT / "config.yaml")
    assert loaded.embeddings.model == "nomic-embed-text" and loaded.embeddings.expected_dimensions == 768
    assert loaded.storage.publication_strategy == "versioned_generation_pointer"
    assert loaded.storage.metadata_db.is_relative_to(ROOT / "data/indexes")
    monkeypatch.setenv("ENTERPRISEMIND_EMBEDDING_MODEL", "   ")  # empty override is ignored
    monkeypatch.setenv("ENTERPRISEMIND_OLLAMA_BASE_URL", "http://10.0.0.5:11434")
    overridden = load_index_settings(ROOT / "config.yaml")
    assert overridden.embeddings.model == "nomic-embed-text"
    assert overridden.embeddings.base_url == "http://10.0.0.5:11434"
    unsafe = (ROOT / "config.yaml").read_text(encoding="utf-8").replace(
        "embedding_cache: data/indexes/embedding_cache.sqlite3", "embedding_cache: data/documents/cache.sqlite3")
    unsafe = unsafe.replace("documents: data/documents", f"documents: {(ROOT / 'data/documents').as_posix()}")
    unsafe = unsafe.replace("evaluation: data/evaluation", f"evaluation: {(ROOT / 'data/evaluation').as_posix()}")
    unsafe = unsafe.replace("data/documents/cache.sqlite3", f"{(ROOT / 'data/documents').as_posix()}/cache.sqlite3")
    (tmp_path / "config.yaml").write_text(unsafe, encoding="utf-8")
    with pytest.raises(ValueError, match="must not be inside"):
        load_index_settings(tmp_path / "config.yaml")
    with pytest.raises(ValueError):
        EmbeddingSettings(model=" padded ", base_url="http://x:1")


def test_cache_hits_misses_and_persistence_across_reopen(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider()
    path = tmp_path / "cache.sqlite3"
    cache = EmbeddingCache(path)
    first = cache.lookup(["1" * 64, "2" * 64], provider.identity)
    assert first.hits == {} and first.misses == ["1" * 64, "2" * 64]
    assert cache.store({"1" * 64: provider.vector("alpha"), "2" * 64: provider.vector("beta")}, provider.identity) == 2
    cache.close()
    reopened = EmbeddingCache(path)  # restart: same file, new connection
    second = reopened.lookup(["1" * 64, "2" * 64, "3" * 64], provider.identity)
    assert set(second.hits) == {"1" * 64, "2" * 64} and second.misses == ["3" * 64]
    assert second.hits["1" * 64] == provider.vector("alpha")  # float64 round trip is exact
    assert reopened.statistics() == {"entries": 2, "fingerprints": 1}
    reopened.close()


def test_cache_is_isolated_by_embedding_fingerprint(tmp_path: Path) -> None:
    original, upgraded = FakeEmbeddingProvider(), FakeEmbeddingProvider(digest="e" * 64)
    cache = EmbeddingCache(tmp_path / "cache.sqlite3")
    cache.store({"1" * 64: original.vector("alpha")}, original.identity)
    assert cache.lookup(["1" * 64], upgraded.identity).misses == ["1" * 64]  # same content, new model revision
    resized = FakeEmbeddingProvider(dimensions=32)
    assert cache.lookup(["1" * 64], resized.identity).misses == ["1" * 64]
    with pytest.raises(ValueError, match="invalid vector"):
        cache.store({"2" * 64: [1.0] * 10}, original.identity)
    cache.close()


def test_corrupt_cached_vectors_are_never_reused(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider()
    path = tmp_path / "cache.sqlite3"
    cache = EmbeddingCache(path)
    cache.store({"1" * 64: provider.vector("alpha"), "2" * 64: provider.vector("beta"),
                 "3" * 64: provider.vector("gamma")}, provider.identity)
    raw = sqlite3.connect(path)
    raw.execute("UPDATE embedding_cache SET vector = zeroblob(length(vector)) WHERE content_hash = ?", ("1" * 64,))
    raw.execute("UPDATE embedding_cache SET vector = substr(vector, 1, 16) WHERE content_hash = ?", ("2" * 64,))
    raw.commit()
    raw.close()
    result = cache.lookup(["1" * 64, "2" * 64, "3" * 64], provider.identity)
    assert sorted(result.corrupt) == ["1" * 64, "2" * 64] and set(result.hits) == {"3" * 64}
    assert sorted(result.misses) == ["1" * 64, "2" * 64]
    assert all(math.isfinite(v) for v in result.hits["3" * 64])
    cache.close()


@pytest.mark.parametrize(("tags_body", "show_body"), [
    ({"models": "nomic-embed-text"}, None),
    ({"models": ["nomic-embed-text:latest"]}, None),
    ({"models": [{"name": "nomic-embed-text:latest", "digest": 12345}]}, None),
    (None, {"capabilities": ["embedding"], "model_info": {"nomic-bert.embedding_length": "768"}}),
    (None, {"capabilities": ["embedding"], "model_info": {"nomic-bert.embedding_length": [3]}}),
    (None, {"capabilities": ["embedding"], "model_info": ["nomic-bert.embedding_length"]}),
])
def test_malformed_embedding_model_metadata_is_a_typed_response_error(tags_body, show_body) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags" and tags_body is not None:
            return httpx.Response(200, json=tags_body)
        if request.url.path == "/api/show" and show_body is not None:
            return httpx.Response(200, json=show_body)
        return metadata_response(request)

    client = httpx.Client(base_url="http://ollama.test:11434", transport=httpx.MockTransport(handler))
    with pytest.raises(EmbeddingResponseError):
        OllamaEmbeddingProvider(settings(), client=client).resolve_identity()
