"""Reproduce Module 2 scenarios with TEST-ONLY published-state fixtures and temp copies."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import ProcessingConfig, load_ingestion_settings
from enterprisemind.ingestion.discovery import capture_document_snapshot
from enterprisemind.ingestion.models import CorpusSnapshot, FileSnapshot, Manifest
from enterprisemind.ingestion.planner import plan_ingestion


def as_published_test_fixture(candidate: Manifest) -> Manifest:
    """Simulate prior storage success for planner testing, never publish a real index."""
    return Manifest.model_validate({**candidate.model_dump(), "publication_state": "published"})


def main() -> None:
    """Save a reproducible scenario report and clearly labelled fixture under tmp only."""
    settings = load_ingestion_settings(ROOT / "config.yaml")
    output = ROOT / "tmp/module2_demo"
    output.mkdir(parents=True, exist_ok=True)
    dataset_manifest = (ROOT / "data/manifest.json").read_bytes()
    snapshot = capture_document_snapshot(settings.documents, corpus_id=settings.corpus_id,
                                         protected_roots=(settings.evaluation,))
    first = plan_ingestion(snapshot, settings.processing)
    if not first.candidate_manifest:
        raise ValueError(f"Cannot demonstrate ingestion: {first.summary()}")
    fixture = as_published_test_fixture(first.candidate_manifest)
    (output / "TEST_ONLY_previous_published_fixture.json").write_text(fixture.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (output / "candidate_manifest.json").write_text(first.candidate_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    def forbid_loading(_):
        raise AssertionError("Unchanged-source fast path loaded a document")
    unchanged = plan_ingestion(snapshot, settings.processing, fixture, loader=forbid_loading)
    scenarios = {"first": first.summary(), "unchanged_with_test_fixture": unchanged.summary()}

    def captured(path: Path) -> CorpusSnapshot:
        return capture_document_snapshot(path, corpus_id=settings.corpus_id)

    with tempfile.TemporaryDirectory(prefix="mutations-", dir=output) as temporary:
        temporary_root = Path(temporary)
        modified = temporary_root / "modified"
        shutil.copytree(settings.documents, modified)
        target = modified / "it_support_guide.txt"
        text = target.read_text(encoding="utf-8")
        if "within 4 desk working hours" not in text:
            raise ValueError("Demo mutation target changed; review scenario source")
        target.write_text(text.replace("within 4 desk working hours", "within 5 desk working hours"), encoding="utf-8")
        scenarios["modified_temporary_copy"] = plan_ingestion(captured(modified), settings.processing, fixture).summary()

        deleted = temporary_root / "deleted"
        shutil.copytree(settings.documents, deleted)
        (deleted / "company_faqs.txt").unlink()
        scenarios["deleted_temporary_copy"] = plan_ingestion(captured(deleted), settings.processing, fixture).summary()

        duplicate = temporary_root / "duplicate"
        shutil.copytree(settings.documents, duplicate)
        shutil.copyfile(duplicate / "it_support_guide.txt", duplicate / "duplicate_support.txt")
        duplicated = plan_ingestion(captured(duplicate), settings.processing, fixture)
        scenarios["duplicate_added_temporary_copy"] = duplicated.summary()
        (duplicate / "it_support_guide.txt").unlink()
        scenarios["shared_source_deleted_temporary_copy"] = plan_ingestion(
            captured(duplicate), settings.processing, as_published_test_fixture(duplicated.candidate_manifest)).summary()

        failed = temporary_root / "failed"
        shutil.copytree(settings.documents, failed)
        (failed / "it_support_guide.txt").write_bytes(b"")
        (failed / "company_faqs.txt").unlink()
        scenarios["failed_load_prevents_deletion_candidate"] = plan_ingestion(captured(failed), settings.processing, fixture).summary()

    repeat = b"S1 Rule\n\n18 days.\n\nS1 Rule\n\n18 days."
    repeated = plan_ingestion(CorpusSnapshot(corpus_id="repeat-test", files=(FileSnapshot(source_path="repeat.txt", content=repeat),)), settings.processing)
    scenarios["repeated_content_occurrences"] = repeated.summary()
    scenarios["processing_change"] = plan_ingestion(snapshot, ProcessingConfig(chunk_size=250, chunk_overlap=30), fixture).summary()
    examples = []
    for filename, section_id in (("leave_policy.pdf", "S2"), ("travel_policy.pdf", "S3"), ("work_from_home_policy.docx", "S3")):
        document = next(d for d in first.candidate_manifest.documents if d.metadata.source_filename == filename)
        examples.append(next(c for c in document.chunks if c.metadata.section_id == section_id).model_dump())
    after = captured(settings.documents)
    if ([(f.source_path, f.file_hash) for f in after.files] != [(f.source_path, f.file_hash) for f in snapshot.files]
            or (ROOT / "data/manifest.json").read_bytes() != dataset_manifest):
        raise AssertionError("Canonical dataset changed during demonstration")
    report = {"fixture_warning": "TEST ONLY. No storage/index was published. Prior success is simulated solely for planner verification.",
              "scenarios": scenarios, "documents": [
                  {"source_path": d.metadata.source_path, "chunks": len(d.chunks)} for d in first.candidate_manifest.documents],
              "representative_chunks": examples, "canonical_dataset_unchanged": True}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {key: summary[key] for key in (
        "status", "document_count", "chunk_count", "change_counts", "loaded_documents", "reused_documents",
        "new_unique_contents_requiring_embeddings", "reusable_unique_contents", "obsolete_chunk_occurrences", "unreferenced_contents")}
        for name, summary in scenarios.items()}, indent=2))
    print(f"Test-only fixtures and full report: {output}")


if __name__ == "__main__":
    main()
