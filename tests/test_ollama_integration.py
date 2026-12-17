"""REAL-MODEL integration tests: require a running Ollama with nomic-embed-text installed.

Excluded from the default run (pyproject addopts). Run explicitly:
    .\\.venv\\Scripts\\python.exe -m pytest -m requires_models -q
They check the real API contract and end-to-end publication on a corpus copy. They do
not measure retrieval quality; that is the evaluation's job.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from enterprisemind.embeddings.base import EmbeddingUnavailableError
from enterprisemind.embeddings.ollama import OllamaEmbeddingProvider
from enterprisemind.pipelines.indexing import build_index
from enterprisemind.storage.vector.index_reader import query_active_index
from fakes import corpus_copy, index_settings

pytestmark = [pytest.mark.integration, pytest.mark.requires_models]


@pytest.fixture
def real_env(tmp_path: Path):
    settings = index_settings(tmp_path, corpus_copy(tmp_path))
    provider = OllamaEmbeddingProvider(settings.embeddings)
    try:
        provider.identity
    except EmbeddingUnavailableError as error:
        pytest.skip(f"Ollama not reachable: {error}")
    return settings, provider


def test_real_ollama_embedding_contract(real_env) -> None:
    settings, provider = real_env
    identity = provider.identity
    assert identity.model == "nomic-embed-text" and len(identity.model_digest) == 64 and identity.dimensions == 768
    documents = provider.embed_documents(["Up to 6 unused earned leave days may be carried forward.",
                                          "Laptops are refreshed every four years."])
    query = provider.embed_query("How many leave days can I carry forward?")
    for vector in (*documents, query):
        assert len(vector) == 768 and all(math.isfinite(v) for v in vector)
        assert math.sqrt(sum(v * v for v in vector)) == pytest.approx(1.0, abs=1e-3)  # observed: L2-normalized
    cosine = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert cosine(query, documents[0]) > cosine(query, documents[1])
    assert provider.embed_documents(["Up to 6 unused earned leave days may be carried forward."])[0] == documents[0]


def test_real_end_to_end_publication_on_corpus_copy(real_env) -> None:
    settings, provider = real_env
    report = build_index(settings, provider)
    assert report.status == "published" and (report.occurrence_count, report.unique_content_count) == (72, 72)
    assert report.texts_embedded == 72 and report.embedding_requests == -(-72 // settings.embeddings.batch_size)
    again = OllamaEmbeddingProvider(settings.embeddings)
    assert build_index(settings, again).status == "unchanged" and again.request_count == 0
    _, hits = query_active_index(settings, provider, "How many unused earned leave days can be carried forward?")
    assert hits[0].metadata["source_filename"] == "leave_policy.pdf" and hits[0].metadata["section_id"] == "S2"


def test_real_retrieval_all_modes_and_local_cross_encoder(real_env) -> None:
    from enterprisemind.core.config import load_retrieval_settings
    from enterprisemind.retrieval.pipeline import RetrievalPipeline
    from enterprisemind.retrieval.reranker import CrossEncoderScorer
    from fakes import ROOT
    settings, provider = real_env
    retrieval, reranker_settings = load_retrieval_settings(ROOT / "config.yaml")
    build = build_index(settings, provider)
    scorer = CrossEncoderScorer(reranker_settings)
    pipeline = RetrievalPipeline(settings, retrieval, provider, scorer=scorer)
    # NC-Q006 is a development case; no held-out questions or reference labels loaded.
    question = "What is the minimum password length and is MFA mandatory?"
    for mode in ("baseline", "hybrid", "reranked"):
        result = pipeline.retrieve_documents(question, mode)
        assert result.generation_id == build.generation_id and len(result.hits) == 5
        assert result.hits[0].metadata["source_filename"] == "it_security_policy.pdf"
        if mode == "reranked":
            assert all(math.isfinite(hit.reranker_score) for hit in result.hits)
            assert result.reranker["revision"] == reranker_settings.revision
    model = scorer._model
    assert len(scorer.score_pairs([(question, "Passwords must contain at least 14 characters.")])) == 1
    assert scorer._model is model  # same application lifecycle, no reload
