"""Chroma storage, generation publication, failure recovery and incremental behaviour.

All tests use a deterministic fake embedding provider on temporary corpus copies.
They verify storage/publication plumbing, not embedding model quality.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

from chromadb.api.client import SharedSystemClient
import pytest

from enterprisemind.embeddings.base import EmbeddingUnavailableError
from enterprisemind.ingestion.documents.discovery import capture_document_snapshot
from enterprisemind.ingestion.processing.planner import plan_ingestion
from enterprisemind.pipelines import indexing
from enterprisemind.pipelines.indexing import IndexingError, build_index
from enterprisemind.storage.vector.index_reader import (IncompatibleEmbeddingError, NoActiveIndexError, inspect_index,
                                                     open_active_index, query_active_index)
from enterprisemind.storage.locking import WriterBusyError, WriterLock
from enterprisemind.storage.metadata.registry import GenerationRegistry, PublicationConflictError
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.storage.vector.vector_store import (VectorValidationError, build_collection, chunk_metadata,
                                                 open_client, validate_collection)
from fakes import ROOT, FakeEmbeddingProvider, corpus_copy, index_settings


@pytest.fixture
def env(tmp_path: Path):
    documents = corpus_copy(tmp_path)
    return index_settings(tmp_path, documents), documents


def active_id(settings) -> str | None:
    registry = GenerationRegistry(settings.storage.metadata_db)
    try:
        return registry.active_generation_id(settings.ingestion.corpus_id)
    finally:
        registry.close()


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, "mutation target missing from corpus copy"
    path.write_text(text.replace(old, new), encoding="utf-8")


# -- Chroma storage -------------------------------------------------------------------
def test_chunk_metadata_preserves_provenance_without_fabricating_pages(tmp_path: Path) -> None:
    settings = index_settings(tmp_path, ROOT / "data/documents")
    plan = plan_ingestion(capture_document_snapshot(ROOT / "data/documents", corpus_id="c"),
                          settings.ingestion.processing)
    chunks = {c.metadata.source_filename: c for d in plan.candidate_manifest.documents for c in d.chunks
              if c.metadata.section_id == "S2"}
    pdf, docx, txt = (chunk_metadata(chunks[n]) for n in ("leave_policy.pdf", "promotion_policy.docx",
                                                          "it_support_guide.txt"))
    assert pdf["page_number"] >= 1 and pdf["policy_id"] and pdf["content_hash"] == chunks["leave_policy.pdf"].content_hash
    assert "page_number" not in docx and "page_number" not in txt  # absent, not invented
    assert all(value is not None for meta in (pdf, docx, txt) for value in meta.values())
    assert {"document_id", "source_path", "file_hash", "section_index", "piece_index"} <= docx.keys()


def test_collection_requires_explicit_embeddings_and_validation_detects_tampering(tmp_path: Path) -> None:
    provider = FakeEmbeddingProvider()
    plan = plan_ingestion(snapshot := capture_document_snapshot(ROOT / "data/documents", corpus_id="c"),
                          index_settings(tmp_path, ROOT / "data/documents").ingestion.processing)
    manifest = plan.candidate_manifest
    vectors = {c.content_hash: provider.vector(c.text) for d in manifest.documents for c in d.chunks}
    client = open_client(tmp_path / "chroma")
    meta = {"generation_id": "g1", "dimensions": 64}
    collection = build_collection(client, "emind-gen-g1", manifest, vectors, collection_metadata=meta)
    assert validate_collection(collection, manifest, vectors, dimensions=64, collection_metadata=meta) == 72
    with pytest.raises(ValueError, match="embedding function"):
        collection.add(ids=["implicit"], documents=["no vector supplied"])  # no default model fallback
    with pytest.raises(ValueError, match="embedding function"):
        collection.query(query_texts=["leave"], n_results=1)
    with pytest.raises(Exception):  # get_or_create=False: never reuse/mutate an existing collection
        build_collection(client, "emind-gen-g1", manifest, vectors, collection_metadata=meta)
    victim = manifest.documents[0].chunks[0]
    with pytest.raises(ValueError, match="embedding function"):
        collection.update(ids=[victim.chunk_id], documents=["text without a vector"])
    collection.update(ids=[victim.chunk_id], documents=["tampered text"], embeddings=[vectors[victim.content_hash]])
    with pytest.raises(VectorValidationError, match="Stored text differs"):
        validate_collection(collection, manifest, vectors, dimensions=64, collection_metadata=meta)
    collection.update(ids=[victim.chunk_id], documents=[victim.text], embeddings=[provider.vector("other words")])
    with pytest.raises(VectorValidationError, match="differs from cached embedding"):
        validate_collection(collection, manifest, vectors, dimensions=64, collection_metadata=meta)
    collection.delete(ids=[victim.chunk_id])
    with pytest.raises(VectorValidationError, match="71 records"):
        validate_collection(collection, manifest, vectors, dimensions=64, collection_metadata=meta)
    assert snapshot.complete


# -- Publication and incremental behaviour ----------------------------------------------
def test_first_publication_counts_pinned_reader_and_semantic_smoke(env) -> None:
    settings, _ = env
    provider = FakeEmbeddingProvider()
    report = build_index(settings, provider)
    assert report.status == "published" and report.previous_generation_id is None
    assert (report.document_count, report.occurrence_count, report.unique_content_count) == (12, 72, 72)
    assert (report.cache_hits, report.cache_misses, report.texts_embedded, report.embedding_requests) == (0, 72, 72, 1)
    assert active_id(settings) == report.generation_id
    pinned = open_active_index(settings)
    assert pinned.collection.count() == 72 and pinned.active.manifest.publication_state == "published"
    _, hits = query_active_index(settings, provider, "carry forward unused earned leave days lapse", top_k=3)
    assert hits[0].metadata["source_filename"] == "leave_policy.pdf" and hits[0].metadata["section_id"] == "S2"
    assert hits[0].distance == pytest.approx(1 - hits[0].similarity) and 0 <= hits[0].distance <= 2
    assert hits[0].distance <= hits[1].distance <= hits[2].distance


def test_unchanged_run_makes_zero_embedding_requests_and_no_generation(env) -> None:
    settings, _ = env
    first = build_index(settings, FakeEmbeddingProvider())
    provider = FakeEmbeddingProvider()
    second = build_index(settings, provider)
    assert second.status == "unchanged" and second.embedding_requests == 0 and provider.request_count == 0
    assert second.active_generation_id == first.generation_id and second.generation_id is None
    assert len(inspect_index(settings)["generations"]) == 1


def test_modified_paragraph_embeds_one_new_content_and_retains_previous_generation(env) -> None:
    settings, documents = env
    first = build_index(settings, FakeEmbeddingProvider())
    old_pinned = open_active_index(settings)  # a reader pinned before the update
    edit(documents / "it_support_guide.txt", "within 4 desk working hours", "within 5 desk working hours")
    provider = FakeEmbeddingProvider()
    report = build_index(settings, provider)
    assert report.status == "published" and report.change_counts["modified"] == 1
    assert (report.cache_hits, report.cache_misses, report.texts_embedded) == (71, 1, 1)
    assert "5 desk working hours" in provider.embedded_texts[0] and report.obsolete_occurrences == 1
    assert active_id(settings) == report.generation_id != first.generation_id
    assert old_pinned.collection.count() == 72  # previous generation retained and still readable
    old_texts = old_pinned.collection.get(include=["documents"])["documents"]
    assert any("4 desk working hours" in text for text in old_texts)


def test_deleted_document_is_absent_from_new_active_generation(env) -> None:
    settings, documents = env
    build_index(settings, FakeEmbeddingProvider())
    (documents / "company_faqs.txt").unlink()
    provider = FakeEmbeddingProvider()
    report = build_index(settings, provider)
    assert report.status == "published" and report.change_counts["deleted"] == 1
    assert (report.occurrence_count, report.texts_embedded, report.embedding_requests) == (66, 0, 0)
    sources = {m["source_filename"] for m in open_active_index(settings).collection.get(include=["metadatas"])["metadatas"]}
    assert "company_faqs.txt" not in sources and len(sources) == 11


def test_duplicate_document_and_shared_source_deletion(env) -> None:
    settings, documents = env
    build_index(settings, FakeEmbeddingProvider())
    shutil.copyfile(documents / "it_support_guide.txt", documents / "duplicate_support.txt")
    provider = FakeEmbeddingProvider()
    added = build_index(settings, provider)
    assert (added.occurrence_count, added.unique_content_count, added.cache_hits, added.texts_embedded) == (78, 72, 72, 0)
    stored = open_active_index(settings).collection.get(include=["metadatas", "embeddings"])
    by_source: dict[str, dict[str, list[float]]] = {}
    for metadata, vector in zip(stored["metadatas"], stored["embeddings"]):
        by_source.setdefault(metadata["source_filename"], {})[metadata["content_hash"]] = list(vector)
    assert by_source["duplicate_support.txt"].keys() == by_source["it_support_guide.txt"].keys()
    assert all(by_source["duplicate_support.txt"][h] == by_source["it_support_guide.txt"][h]
               for h in by_source["it_support_guide.txt"])
    (documents / "it_support_guide.txt").unlink()
    removed = build_index(settings, FakeEmbeddingProvider())
    assert (removed.occurrence_count, removed.unique_content_count, removed.texts_embedded) == (72, 72, 0)
    sources = [m["source_filename"] for m in open_active_index(settings).collection.get(include=["metadatas"])["metadatas"]]
    assert sources.count("duplicate_support.txt") == 6 and "it_support_guide.txt" not in sources


def test_model_fingerprint_change_invalidates_reuse_and_incompatible_queries(env) -> None:
    settings, _ = env
    original = FakeEmbeddingProvider()
    first = build_index(settings, original)
    upgraded = FakeEmbeddingProvider(digest="e" * 64)  # same model name, new installed revision
    with pytest.raises(IncompatibleEmbeddingError):
        query_active_index(settings, upgraded, "leave")
    report = build_index(settings, upgraded)
    assert report.status == "published" and report.change_counts["unchanged"] == 12
    assert (report.cache_hits, report.cache_misses, report.texts_embedded) == (0, 72, 72)
    assert report.embedding_fingerprint != first.embedding_fingerprint
    with pytest.raises(IncompatibleEmbeddingError):
        query_active_index(settings, original, "leave")
    assert inspect_index(settings)["embedding_cache"] == {"entries": 144, "fingerprints": 2}


@pytest.mark.parametrize("failure", ["embedding", "validation", "sources_changed", "pointer_write"])
def test_failed_update_preserves_previous_active_generation(env, monkeypatch, failure: str) -> None:
    settings, documents = env
    first = build_index(settings, FakeEmbeddingProvider())
    client = open_client(settings.storage.chroma_path)
    deletion_calls = []
    def forbidden_delete(*args, **kwargs):
        deletion_calls.append(args)
        raise AssertionError("Publication must never delete a collection")
    monkeypatch.setattr(client, "delete_collection", forbidden_delete)
    edit(documents / "it_support_guide.txt", "within 4 desk working hours", "within 6 desk working hours")
    provider = FakeEmbeddingProvider(fail_on_call=1 if failure == "embedding" else None)
    expected: type[BaseException] = EmbeddingUnavailableError
    if failure == "validation":
        def broken_validation(*args, **kwargs):
            raise VectorValidationError("simulated validation failure")
        monkeypatch.setattr(indexing, "validate_collection", broken_validation)
        expected = VectorValidationError
    elif failure == "sources_changed":
        calls = {"n": 0}
        real = indexing.default_snapshot_function(settings)
        def changing_snapshot():
            calls["n"] += 1
            if calls["n"] == 2:  # the pre-publication recheck sees a concurrent edit
                (documents / "company_faqs.txt").write_text("changed during build", encoding="utf-8")
            return real()
        monkeypatch.setattr(indexing, "default_snapshot_function", lambda _: changing_snapshot)
        expected = IndexingError
    elif failure == "pointer_write":
        def broken_pointer(*args, **kwargs):
            raise sqlite3.OperationalError("simulated disk failure during pointer write")
        monkeypatch.setattr(GenerationRegistry, "_write_pointer", broken_pointer)
        expected = sqlite3.OperationalError
    with pytest.raises(expected):
        build_index(settings, provider)
    assert active_id(settings) == first.generation_id
    state = inspect_index(settings)
    failed = [g for g in state["generations"] if g["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["published_at"] is None
    assert failed[0]["collection_present"] is (failure != "embedding")
    assert deletion_calls == []
    expected_retained = [] if failure == "embedding" else [failed[0]["collection"]]
    assert state["retained_failed_collections"] == expected_retained
    assert state["orphan_collections"] == []
    _, hits = query_active_index(settings, FakeEmbeddingProvider(), "desk working hours", top_k=1)
    assert hits  # the previous generation still answers queries
    texts = open_active_index(settings).collection.get(include=["documents"])["documents"]
    assert any("4 desk working hours" in t for t in texts) and not any("6 desk working hours" in t for t in texts)


def test_first_ingestion_failure_creates_no_active_generation(env) -> None:
    settings, _ = env
    with pytest.raises(EmbeddingUnavailableError):
        build_index(settings, FakeEmbeddingProvider(fail_on_call=1))
    assert active_id(settings) is None
    with pytest.raises(NoActiveIndexError):
        open_active_index(settings)


def test_publication_conflict_and_ready_state_are_rechecked(env) -> None:
    settings, _ = env
    report = build_index(settings, FakeEmbeddingProvider())
    registry = GenerationRegistry(settings.storage.metadata_db)
    try:
        with pytest.raises(PublicationConflictError):
            registry.publish(report.generation_id, corpus_id=settings.ingestion.corpus_id, expected_active="someone-else")
        registry.create_building(corpus_id=settings.ingestion.corpus_id, collection_name="emind-gen-x", generation_id="x",
                                 parent_generation_id=report.generation_id, embedding_fingerprint="f",
                                 embedding_identity_json="{}", processing_fingerprint="p")
        with pytest.raises(StorageError, match="not a ready generation"):
            registry.publish("x", corpus_id=settings.ingestion.corpus_id, expected_active=report.generation_id)
        assert registry.active_generation_id(settings.ingestion.corpus_id) == report.generation_id
    finally:
        registry.close()


def test_concurrent_writer_is_rejected(env) -> None:
    settings, _ = env
    with WriterLock(settings.storage.writer_lock):
        with pytest.raises(WriterBusyError):
            build_index(settings, FakeEmbeddingProvider())
        assert not settings.storage.metadata_db.exists() or active_id(settings) is None
    assert build_index(settings, FakeEmbeddingProvider()).status == "published"  # lock released


def test_empty_corpus_is_refused_and_previous_generation_kept(env, tmp_path: Path) -> None:
    settings, documents = env
    empty = tmp_path / "empty"
    empty.mkdir()
    empty_settings = settings.model_copy(update={"ingestion": settings.ingestion.model_copy(update={"documents": empty})})
    first_empty = build_index(empty_settings, FakeEmbeddingProvider())
    assert first_empty.status == "blocked" and "empty corpus" in first_empty.reason and active_id(settings) is None
    published = build_index(settings, FakeEmbeddingProvider())
    for file in documents.iterdir():
        file.unlink()
    emptied = build_index(settings, FakeEmbeddingProvider())
    assert emptied.status == "blocked" and active_id(settings) == published.generation_id


def test_blocked_planning_does_not_create_generation(env) -> None:
    settings, documents = env
    published = build_index(settings, FakeEmbeddingProvider())
    (documents / "it_support_guide.txt").write_bytes(b"")  # unloadable source blocks the whole candidate
    report = build_index(settings, FakeEmbeddingProvider())
    assert report.status == "blocked" and report.errors and active_id(settings) == published.generation_id
    assert len(inspect_index(settings)["generations"]) == 1


def test_missing_active_collection_reader_error_and_writer_repair(env) -> None:
    settings, _ = env
    first = build_index(settings, FakeEmbeddingProvider())
    open_client(settings.storage.chroma_path).delete_collection(f"emind-gen-{first.generation_id}")
    with pytest.raises(StorageError, match="missing"):
        open_active_index(settings)
    provider = FakeEmbeddingProvider()
    repaired = build_index(settings, provider)
    assert repaired.status == "published" and "active collection unusable" in repaired.repaired_active_state
    assert provider.request_count == 0 and repaired.cache_hits == 72  # vectors come from the cache
    assert open_active_index(settings).collection.count() == 72


def test_corrupt_active_manifest_reader_error_and_writer_repair(env) -> None:
    settings, _ = env
    first = build_index(settings, FakeEmbeddingProvider())
    raw = sqlite3.connect(settings.storage.metadata_db)
    raw.execute("UPDATE generations SET manifest_json = replace(manifest_json, 'NexaCore', 'Tampered') "
                "WHERE generation_id = ?", (first.generation_id,))
    raw.commit()
    raw.close()
    with pytest.raises(StorageError, match="digest mismatch"):
        open_active_index(settings)
    repaired = build_index(settings, FakeEmbeddingProvider())
    assert repaired.status == "published" and "active metadata unusable" in repaired.repaired_active_state
    assert repaired.change_counts["new"] == 12 and repaired.texts_embedded == 0
    assert open_active_index(settings).active.record.generation_id == repaired.generation_id


def test_non_sqlite_registry_file_fails_clearly(env) -> None:
    settings, _ = env
    settings.storage.metadata_db.parent.mkdir(parents=True)
    settings.storage.metadata_db.write_bytes(b"this is not a database" * 100)
    with pytest.raises(StorageError):
        open_active_index(settings)


def test_crashed_staging_build_is_abandoned_and_retained(env) -> None:
    settings, documents = env
    first = build_index(settings, FakeEmbeddingProvider())
    registry = GenerationRegistry(settings.storage.metadata_db)
    registry.create_building(corpus_id=settings.ingestion.corpus_id, collection_name="emind-gen-crashed",
                             generation_id="crashed", parent_generation_id=first.generation_id,
                             embedding_fingerprint="f", embedding_identity_json="{}", processing_fingerprint="p")
    registry.close()
    open_client(settings.storage.chroma_path).create_collection("emind-gen-crashed", embedding_function=None)
    assert "emind-gen-crashed" in inspect_index(settings)["orphan_collections"]
    edit(documents / "it_support_guide.txt", "within 4 desk working hours", "within 7 desk working hours")
    report = build_index(settings, FakeEmbeddingProvider())
    assert report.abandoned_builds == ["crashed"] and report.status == "published"
    state = inspect_index(settings)
    assert state["orphan_collections"] == []
    assert state["retained_failed_collections"] == ["emind-gen-crashed"]
    assert next(g for g in state["generations"] if g["generation_id"] == "crashed")["status"] == "failed"


def test_index_survives_process_restart(env) -> None:
    settings, _ = env
    report = build_index(settings, FakeEmbeddingProvider())
    SharedSystemClient.clear_system_cache()  # drop in-process Chroma state, forcing a reload from disk
    pinned = open_active_index(settings)
    assert pinned.active.record.generation_id == report.generation_id and pinned.collection.count() == 72
    _, hits = query_active_index(settings, FakeEmbeddingProvider(), "laptop password security", top_k=2, pinned=pinned)
    assert len(hits) == 2
    assert build_index(settings, FakeEmbeddingProvider()).status == "unchanged"


def test_cli_index_modes_validate_arguments_and_inspect_empty_state(tmp_path: Path) -> None:
    config = (ROOT / "config.yaml").read_text(encoding="utf-8")
    for key in ("documents", "evaluation"):
        config = config.replace(f"{key}: data/{key}", f"{key}: {(ROOT / 'data' / key).as_posix()}")
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    command = [sys.executable, "-m", "scripts.ingest_documents", "--config", str(tmp_path / "config.yaml")]
    run = lambda *args: subprocess.run([*command, *args], cwd=ROOT, capture_output=True, text=True, check=False)
    assert run("--publish", "--dry-run").returncode == 2
    assert run("--publish", "--inspect").returncode == 2
    assert run("--query", "x", "--top-k", "0").returncode == 2
    inspected = run("--inspect")
    assert inspected.returncode == 0 and json.loads(inspected.stdout)["active_generation_id"] is None
    assert not (tmp_path / "data/indexes/metadata.sqlite3").exists()
    missing = run("--query", "leave carry forward")
    assert missing.returncode == 1 and "NoActiveIndexError" in missing.stderr
