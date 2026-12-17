"""Offline retrieval contracts, ranking and real Chroma generation consistency."""

import shutil

import pytest

from enterprisemind.core.config import RetrievalSettings, load_retrieval_settings
from enterprisemind.embeddings.ollama import create_embedding_provider
from enterprisemind.embeddings.ollama import OllamaEmbeddingProvider
from enterprisemind.pipelines.indexing import build_index
from enterprisemind.storage.vector.index_reader import IncompatibleEmbeddingError, NoActiveIndexError, open_active_index
from enterprisemind.retrieval.fusion import reciprocal_rank_fusion
from enterprisemind.retrieval.keyword import KeywordIndex, tokenize
from enterprisemind.retrieval.models import RankedChunk
from enterprisemind.retrieval.pipeline import RetrievalPipeline
from enterprisemind.retrieval.reranker import CrossEncoderScorer, RerankerError, rerank_documents
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from fakes import ROOT, FakeEmbeddingProvider, corpus_copy, index_settings


def hit(chunk_id: str, **scores) -> RankedChunk:
    return RankedChunk(chunk_id=chunk_id, text="same text", metadata={"source_path": chunk_id}, **scores)


class FakeScorer:
    def __init__(self, scores=None):
        self.scores = scores
        self.calls = []

    def score_pairs(self, pairs):
        self.calls.append(pairs)
        if self.scores is not None:
            return self.scores
        return list(range(len(pairs)))


@pytest.fixture
def published(tmp_path):
    settings = index_settings(tmp_path, corpus_copy(tmp_path))
    provider = FakeEmbeddingProvider()
    build_index(settings, provider)
    return settings, provider


def test_factory_uses_configuration_without_service_call():
    settings = index_settings(ROOT / "tmp/not-used", ROOT / "data/documents")
    provider = create_embedding_provider(settings.embeddings)
    assert isinstance(provider, OllamaEmbeddingProvider)
    assert provider.settings == settings.embeddings and provider.request_count == 0
    with pytest.raises(ValueError):
        create_embedding_provider(settings.embeddings.model_copy(update={"provider": "unknown"}))


def test_tokenization_preserves_identifiers_numbers_technical_terms():
    assert tokenize("NC-IT-001 MFA VPN 1.5 14 ISO/27001 C++") == [
        "nc-it-001", "mfa", "vpn", "1.5", "14", "iso/27001", "c++"]
    assert tokenize("!!! \n") == []


def test_keyword_exact_identifier_ranking_and_metadata(published):
    settings, _ = published
    manifest = open_active_index(settings).active.manifest
    index = KeywordIndex(manifest)
    chunk = next(chunk for chunk in manifest.all_chunks() if chunk.metadata.policy_id)
    matches = index.search(chunk.metadata.policy_id, 10)
    assert matches and matches[0].metadata["policy_id"] == chunk.metadata.policy_id
    for match in matches:
        assert match.metadata["content_hash"]
        assert match.keyword_rank >= 1 and match.keyword_score is not None
        assert chunk.metadata.policy_id.casefold() in tokenize(match.text)
    assert index.search("zxqv987654321", 10) == []
    assert index.search("", 10) == []
    assert index.search("!!!", 10) == []
    with pytest.raises(ValueError):
        index.search("MFA", 0)
    empty = manifest.model_copy(update={"documents": ()})
    assert KeywordIndex(empty).search("MFA", 10) == []
    with pytest.raises(ValueError, match="published"):
        KeywordIndex(manifest.model_copy(update={"publication_state": "candidate"}))


def test_keyword_ranks_number_and_technical_match(published):
    settings, _ = published
    index = KeywordIndex(open_active_index(settings).active.manifest)
    results = index.search("14 MFA password", 5)
    assert results[0].metadata["source_filename"] == "it_security_policy.pdf"
    assert results[0].metadata["section_id"] == "S1"
    assert results[0].keyword_score >= results[-1].keyword_score


def test_rrf_formula_merges_scores_and_preserves_distinct_occurrences():
    first = hit("a", semantic_distance=0.2, semantic_similarity=0.8)
    second = hit("b", keyword_score=90)
    result = reciprocal_rank_fusion([first, hit("c")], [second, hit("a", keyword_score=2)])
    assert [item.chunk_id for item in result] == ["a", "b", "c"]
    assert result[0].rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert result[0].semantic_distance == 0.2 and result[0].keyword_score == 2
    assert result[0].semantic_rank == 1 and result[0].keyword_rank == 2
    assert result[1].text == result[2].text and result[1].chunk_id != result[2].chunk_id
    assert [item.chunk_id for item in reciprocal_rank_fusion([hit("b")], [hit("a")])] == ["a", "b"]
    assert reciprocal_rank_fusion([], []) == []
    assert reciprocal_rank_fusion([], [second])[0].rrf_score == pytest.approx(1 / 61)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([first, first], [])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([first], [first.model_copy(update={"text": "conflict"})])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], 0)


def test_rerank_order_ties_metadata_and_scores():
    candidates = [hit("c", rrf_score=0.02), hit("b"), hit("a")]
    scorer = FakeScorer([1.0, 2.0, 2.0])
    ranked = rerank_documents("question", candidates, scorer)
    assert [item.chunk_id for item in ranked] == ["a", "b", "c"]
    assert ranked[-1].metadata == candidates[0].metadata and ranked[-1].rrf_score == 0.02
    assert scorer.calls == [[("question", "same text")] * 3]
    assert rerank_documents("question", [], scorer) == [] and len(scorer.calls) == 1


@pytest.mark.parametrize("scores", [[], [float("nan")], [float("inf")], [True], [[1.0]], ["1"]])
def test_reranker_rejects_invalid_scores(scores):
    with pytest.raises(RerankerError):
        rerank_documents("question", [hit("a")], FakeScorer(scores))


def test_cross_encoder_load_failure_is_explicit_and_empty_does_not_load():
    _, settings = load_retrieval_settings(ROOT / "config.yaml")
    def fail(*args, **kwargs):
        assert kwargs["local_files_only"] and kwargs["revision"] == settings.revision
        raise OSError("model missing")
    scorer = CrossEncoderScorer(settings, model_loader=fail)
    assert scorer.score_pairs([]) == []
    with pytest.raises(RerankerError, match="Cannot load local reranker"):
        scorer.score_pairs([("question", "text")])


def test_cross_encoder_model_loaded_once_and_batches_are_configured():
    import numpy as np
    _, settings = load_retrieval_settings(ROOT / "config.yaml")
    loads = []
    class FakeModel:
        def predict(self, pairs, **kwargs):
            assert kwargs["batch_size"] == settings.batch_size
            assert not kwargs["show_progress_bar"]
            return np.array([1.0] * len(pairs))
    def load(name, **kwargs):
        loads.append((name, kwargs))
        return FakeModel()
    scorer = CrossEncoderScorer(settings, model_loader=load)
    assert scorer.score_pairs([("q", "t")]) == [1.0]
    assert scorer.score_pairs([("q", "t"), ("q", "u")]) == [1.0, 1.0]
    assert len(loads) == 1 and loads[0][1]["trust_remote_code"] is False


@pytest.mark.parametrize("updates", [{"semantic_top_k": 0}, {"keyword_top_k": True}, {"rrf_constant": -1},
                                      {"final_context_chunks": 11}, {"rerank_candidates": 21},
                                      {"rerank_candidates": 4}])
def test_invalid_retrieval_settings(updates):
    with pytest.raises(ValueError):
        RetrievalSettings(**updates)


@pytest.mark.parametrize("question", [None, "", " \n ", 123])
def test_invalid_question_fails_before_index_or_provider(tmp_path, question):
    settings = index_settings(tmp_path, tmp_path / "absent")
    provider = FakeEmbeddingProvider(fail_on_call=1)
    pipeline = RetrievalPipeline(settings, RetrievalSettings(), provider)
    with pytest.raises(ValueError, match="Question"):
        pipeline.retrieve_documents(question, "baseline")
    assert provider.request_count == 0 and not settings.storage.metadata_db.exists()


def test_missing_index_mode_and_scorer_failures(tmp_path):
    settings = index_settings(tmp_path, tmp_path / "absent")
    pipeline = RetrievalPipeline(settings, RetrievalSettings(), FakeEmbeddingProvider())
    with pytest.raises(NoActiveIndexError):
        pipeline.retrieve_documents("leave", "baseline")
    with pytest.raises(ValueError, match="mode"):
        pipeline.retrieve_documents("leave", "bad")
    # A missing scorer cannot conceal a missing index with a degraded result.
    with pytest.raises(NoActiveIndexError):
        pipeline.retrieve_documents("leave", "reranked")


@pytest.mark.parametrize("mode", ["baseline", "hybrid", "reranked"])
def test_modes_metadata_limits_and_compatibility(published, mode):
    settings, provider = published
    scorer = FakeScorer()
    pipeline = RetrievalPipeline(settings, RetrievalSettings(), provider, scorer=scorer)
    result = pipeline.retrieve_documents("14 MFA password", mode)
    assert result.mode == mode and len(result.hits) == 5
    assert len(result.stages["semantic"]) == 10
    for match in result.hits:
        assert match.metadata["source_filename"] and match.metadata["content_hash"]
        assert match.chunk_id and match.text
    if mode == "baseline":
        assert set(result.stages) == {"semantic"} and scorer.calls == []
    else:
        assert result.stages["keyword"] and len(result.stages["fused"]) <= 20
        assert result.hits[0].rrf_score is not None
    if mode == "reranked":
        assert len(scorer.calls) == 1 and len(scorer.calls[0]) <= 15
        pipeline.scorer = FakeScorer([])
        degraded = pipeline.retrieve_documents("14 MFA password", mode)
        assert degraded.mode == "reranked" and degraded.effective_mode == "hybrid"
        assert degraded.degradation.failure_stage == "score_validation"
        assert degraded.generation_id == result.generation_id
        assert degraded.hits == degraded.stages["fused"][:5]
        assert "reranked" not in degraded.stages
    incompatible = RetrievalPipeline(settings, RetrievalSettings(), FakeEmbeddingProvider(digest="e" * 64))
    with pytest.raises(IncompatibleEmbeddingError):
        incompatible.retrieve_documents("leave", "baseline")


def test_publication_during_query_pins_both_stages_and_invalidates_cache(published, monkeypatch):
    settings, provider = published
    pipeline = RetrievalPipeline(settings, RetrievalSettings(), provider)
    old = pipeline.retrieve_documents("desk working hours", "hybrid")
    old_index = pipeline.keyword_cache.index
    pipeline.retrieve_documents("MFA", "hybrid")
    assert pipeline.keyword_cache.index is old_index
    real_embed = provider.embed_query
    def publish_during_embedding(question):
        path = settings.ingestion.documents / "it_support_guide.txt"
        path.write_text(path.read_text(encoding="utf-8").replace("4 desk working hours", "9 desk working hours"),
                        encoding="utf-8")
        build_index(settings, FakeEmbeddingProvider())
        return real_embed(question)
    monkeypatch.setattr(provider, "embed_query", publish_during_embedding)
    concurrent = pipeline.retrieve_documents("desk working hours", "hybrid")
    assert concurrent.generation_id == old.generation_id
    assert pipeline.keyword_cache.index is old_index
    assert any("4 desk working hours" in item.text for item in concurrent.stages["keyword"])
    assert all("9 desk working hours" not in item.text for item in concurrent.stages["keyword"])
    monkeypatch.setattr(provider, "embed_query", real_embed)
    updated = pipeline.retrieve_documents("desk working hours", "hybrid")
    assert updated.generation_id != old.generation_id and pipeline.keyword_cache.index is not old_index
    assert any("9 desk working hours" in item.text for item in updated.stages["keyword"])


def test_duplicate_content_retains_source_occurrences(published):
    settings, provider = published
    documents = settings.ingestion.documents
    shutil.copyfile(documents / "it_support_guide.txt", documents / "duplicate_support.txt")
    build_index(settings, provider)
    index = KeywordIndex(open_active_index(settings).active.manifest)
    matches = index.search("desk working hours", 20)
    duplicates = []
    for match in matches:
        if "4 desk working hours" in match.text:
            duplicates.append(match)
    assert len(duplicates) == 2 and duplicates[0].chunk_id != duplicates[1].chunk_id
    assert duplicates[0].metadata["content_hash"] == duplicates[1].metadata["content_hash"]
    assert len(reciprocal_rank_fusion(duplicates, duplicates)) == 2


def test_pipeline_detects_tampered_vector_evidence(published):
    settings, provider = published
    pinned = open_active_index(settings)
    chunk = pinned.active.manifest.all_chunks()[0]
    pinned.collection.update(ids=[chunk.chunk_id], documents=["tampered"], embeddings=[provider.vector("tampered")])
    pipeline = RetrievalPipeline(settings, RetrievalSettings(semantic_top_k=100), provider)
    with pytest.raises(StorageError, match="evidence"):
        pipeline.retrieve_documents("tampered", "baseline")
