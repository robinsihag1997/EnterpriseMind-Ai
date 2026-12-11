"""Measure Module 3 incremental indexing with the REAL Ollama embedding model on a temporary corpus copy.

Runs one chained history against a fresh temporary index (cold cache):
first -> unchanged -> modified paragraph -> deleted document -> duplicate added ->
shared source deleted -> injected failed update -> embedding-configuration change.
The canonical corpus and the real data/indexes are never touched. The failure step
uses an explicitly labelled fault injection; every count is measured, not asserted.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

from chromadb.api.client import SharedSystemClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import StorageSettings, load_index_settings
from enterprisemind.embeddings.base import EmbeddingUnavailableError
from enterprisemind.embeddings.ollama import OllamaEmbeddingProvider
from enterprisemind.ingestion.discovery import capture_document_snapshot
from enterprisemind.pipelines.indexing import build_index, inspect_index, open_active_index, query_active_index

FIELDS = ("status", "generation_id", "previous_generation_id", "document_count", "occurrence_count",
          "unique_content_count", "cache_hits", "cache_misses", "embedding_requests", "texts_embedded",
          "change_counts", "obsolete_occurrences", "reason")


class InjectedFailureProvider(OllamaEmbeddingProvider):
    """FAULT INJECTION: real identity, but document embedding fails like an outage."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingUnavailableError("INJECTED FAILURE for demonstration: simulated Ollama outage")


def main() -> None:
    base_settings = load_index_settings(ROOT / "config.yaml")
    output = ROOT / "tmp/module3_demo"
    output.mkdir(parents=True, exist_ok=True)
    canonical = [(f.source_path, f.file_hash) for f in capture_document_snapshot(
        base_settings.ingestion.documents, corpus_id=base_settings.ingestion.corpus_id).files]
    results: dict[str, object] = {}
    # Chroma keeps HNSW files open on Windows; tolerate leftovers in the ignored tmp/ tree.
    with tempfile.TemporaryDirectory(prefix="index-", dir=output, ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        documents = work / "documents"
        shutil.copytree(base_settings.ingestion.documents, documents)
        indexes = work / "indexes"
        storage = StorageSettings(indexes=indexes, metadata_db=indexes / "metadata.sqlite3",
                                  embedding_cache_db=indexes / "embedding_cache.sqlite3",
                                  chroma_path=indexes / "chroma", writer_lock=indexes / "writer.lock")
        ingestion = base_settings.ingestion.model_copy(update={"documents": documents, "evaluation": work / "evaluation"})
        settings = base_settings.model_copy(update={"ingestion": ingestion, "storage": storage})

        def run(name: str, provider: OllamaEmbeddingProvider | None = None) -> None:
            provider = provider or OllamaEmbeddingProvider(settings.embeddings)
            started = time.perf_counter()
            report = build_index(settings, provider)
            summary = {key: getattr(report, key) for key in FIELDS}
            summary["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            summary["active_generation_after"] = report.active_generation_id
            results[name] = summary

        def replace(filename: str, old: str, new: str) -> None:
            path = documents / filename
            text = path.read_text(encoding="utf-8")
            if old not in text:
                raise ValueError(f"Demo mutation target missing in {filename}")
            path.write_text(text.replace(old, new), encoding="utf-8")

        run("1_first_ingestion_cold_cache")
        run("2_unchanged")
        replace("it_support_guide.txt", "within 4 desk working hours", "within 5 desk working hours")
        run("3_modified_paragraph")
        (documents / "company_faqs.txt").unlink()
        run("4_deleted_document")
        shutil.copyfile(documents / "it_support_guide.txt", documents / "duplicate_support.txt")
        run("5_duplicate_document_added")
        (documents / "it_support_guide.txt").unlink()
        run("6_shared_source_deleted")
        remaining = [m["source_filename"] for m in
                     open_active_index(settings).collection.get(include=["metadatas"])["metadatas"]]
        results["6_shared_source_deleted"]["duplicate_support_occurrences_remaining"] = remaining.count("duplicate_support.txt")

        active_before = open_active_index(settings).active.record.generation_id
        replace("duplicate_support.txt", "within 5 desk working hours",
                "within 9 desk working hours")
        try:
            build_index(settings, InjectedFailureProvider(settings.embeddings))
            results["7_injected_failed_update"] = {"status": "unexpected success"}
        except EmbeddingUnavailableError as error:
            pinned = open_active_index(settings)
            texts = pinned.collection.get(include=["documents"])["documents"]
            results["7_injected_failed_update"] = {
                "label": "FAULT INJECTION", "error": str(error),
                "active_before": active_before, "active_after": pinned.active.record.generation_id,
                "previous_generation_unchanged": pinned.active.record.generation_id == active_before,
                "failed_text_absent_from_active": not any("9 desk working hours" in t for t in texts),
                "previous_text_still_served": any("5 desk working hours" in t for t in texts)}
        replace("duplicate_support.txt", "within 9 desk working hours", "within 5 desk working hours")

        changed = settings.model_copy(update={"embeddings": settings.embeddings.model_copy(
            update={"input_preprocessing_version": "prefix-v1-demo-change"})})
        provider = OllamaEmbeddingProvider(changed.embeddings)
        started = time.perf_counter()
        report = build_index(changed, provider)
        results["8_embedding_configuration_change"] = {
            **{key: getattr(report, key) for key in FIELDS}, "elapsed_seconds": round(time.perf_counter() - started, 3),
            "note": "input_preprocessing_version changed; same model digest. Fingerprint differs so no reuse."}

        queries = {}
        for question in ("How many unused earned leave days can be carried forward?",
                         "What is the hotel limit per night for domestic travel?",
                         "How quickly will the IT service desk respond to a ticket?"):
            pinned, hits = query_active_index(changed, provider, question, top_k=3)
            queries[question] = [{"distance": round(h.distance, 4), "source": h.metadata["source_filename"],
                                  "section_id": h.metadata.get("section_id")} for h in hits]
        results["final_generation_queries"] = queries
        results["final_inspection"] = inspect_index(changed)
        SharedSystemClient.clear_system_cache()  # release Chroma file handles before cleanup

    after = [(f.source_path, f.file_hash) for f in capture_document_snapshot(
        base_settings.ingestion.documents, corpus_id=base_settings.ingestion.corpus_id).files]
    if after != canonical:
        raise AssertionError("Canonical corpus changed during demonstration")
    results["canonical_corpus_unchanged"] = True
    (output / "report.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Report: {output / 'report.json'}")


if __name__ == "__main__":
    main()
