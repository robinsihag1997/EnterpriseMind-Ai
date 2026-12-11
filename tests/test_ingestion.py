"""Module 2 preparation, provenance, incremental planning and failure boundaries."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

from docx import Document
import pytest
from reportlab.pdfgen.canvas import Canvas

from enterprisemind.core.config import ProcessingConfig, load_ingestion_settings
from enterprisemind.ingestion.chunking import chunk_document
from enterprisemind.ingestion.discovery import capture_document_snapshot, discover_supported_documents
from enterprisemind.ingestion.extraction import extract_plain_text, extract_units
from enterprisemind.ingestion.hashing import (compute_file_hash, content_identity, document_identity,
                                            normalize_source_path, sha256_bytes)
from enterprisemind.ingestion.loading import SnapshotDocumentLoader, load_document, normalize_text
from enterprisemind.ingestion.models import CorpusSnapshot, FileSnapshot, Manifest
from enterprisemind.ingestion.planner import detect_document_changes, plan_ingestion
import enterprisemind.ingestion.discovery as discovery

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ProcessingConfig()


def published_fixture(candidate: Manifest) -> Manifest:
    """Simulate successful downstream storage ONLY in tests; no production publisher exists."""
    return Manifest.model_validate({**candidate.model_dump(), "publication_state": "published"})


def snapshot_of(**files: str) -> CorpusSnapshot:
    return CorpusSnapshot(corpus_id="test-corpus", files=tuple(
        FileSnapshot(source_path=filename, content=text.encode()) for filename, text in sorted(files.items())
    ))


def one_source(text: str, filename: str = "policy.txt") -> FileSnapshot:
    return FileSnapshot(source_path=filename, content=text.encode())


@pytest.fixture(scope="module")
def corpus_first():
    settings = load_ingestion_settings(ROOT / "config.yaml")
    snapshot = capture_document_snapshot(settings.documents, corpus_id=settings.corpus_id,
                                          protected_roots=(settings.evaluation,))
    return snapshot, plan_ingestion(snapshot, settings.processing)


@pytest.mark.parametrize("filename", ["leave_policy.pdf", "work_from_home_policy.docx", "it_support_guide.txt"])
def test_three_formats_preserve_policy_and_source_metadata(filename: str) -> None:
    source = FileSnapshot(source_path=f"department/{filename}", content=(ROOT / "data/documents" / filename).read_bytes())
    loaded = load_document(source)
    assert loaded.metadata.document_id == document_identity(f"department/{filename}")
    assert loaded.metadata.source_path == f"department/{filename}"
    assert loaded.metadata.source_filename == filename
    assert loaded.metadata.file_hash == sha256_bytes(source.content)
    assert loaded.metadata.document_version == "1.0"
    assert loaded.metadata.policy_id.startswith("NC-")
    assert [section.section_id for section in loaded.sections if section.section_id] == ["S1", "S2", "S3", "S4", "S5"]
    assert all(section.section_heading for section in loaded.sections if section.section_id)
    if filename.endswith(".pdf"):
        assert {s.page_number for s in loaded.sections} == {1}
    else:
        assert all(s.page_number is None for s in loaded.sections)
    adapter = SnapshotDocumentLoader(source).load()
    assert len(adapter) == len(loaded.sections)
    assert adapter[1].metadata["section_id"] == "S1"
    assert adapter[1].page_content == loaded.sections[1].text


def test_unavailable_metadata_is_not_invented() -> None:
    loaded = load_document(one_source("A paragraph without policy markers.\n\nAnother paragraph."))
    assert loaded.metadata.policy_id is None and loaded.metadata.document_version is None
    assert loaded.sections[0].section_id is None and loaded.sections[0].page_number is None
    assert "page_number" not in SnapshotDocumentLoader(one_source("Plain text.")).load()[0].metadata


def test_pdf_page_continuation_preserves_section_and_real_pages() -> None:
    stream = BytesIO()
    pdf = Canvas(stream, invariant=1)
    pdf.drawString(40, 800, "S1 Eligibility")
    pdf.drawString(40, 780, "Employees receive 18 days.")
    pdf.showPage()
    pdf.drawString(40, 800, "Contractors do not qualify.")
    pdf.drawString(40, 780, "S2 Requests")
    pdf.drawString(40, 760, "Apply 5 working days ahead.")
    pdf.save()
    loaded = load_document(FileSnapshot(source_path="two_pages.pdf", content=stream.getvalue()))
    assert [(s.section_id, s.page_number) for s in loaded.sections] == [("S1", 1), ("S1", 2), ("S2", 2)]
    assert "Contractors do not qualify" in loaded.sections[1].text


def test_docx_style_heading_and_paragraphs_are_preserved() -> None:
    document = Document()
    document.add_heading("Eligibility and exceptions", level=1)
    document.add_paragraph("Employees qualify.")
    document.add_paragraph("Contractors do not qualify.")
    output = BytesIO()
    document.save(output)
    loaded = load_document(FileSnapshot(source_path="generic.docx", content=output.getvalue()))
    assert loaded.sections[0].section_heading == "Eligibility and exceptions"
    assert loaded.sections[0].section_id is None
    assert loaded.sections[0].text == "Employees qualify.\n\nContractors do not qualify."


def test_heading_only_content_is_retained_without_duplicate_headings() -> None:
    document = load_document(one_source("S1 Eligibility\n\nS2 Requests"))
    chunks = chunk_document(document, CONFIG).chunks
    assert [chunk.text for chunk in chunks] == ["S1 Eligibility", "S2 Requests"]


@pytest.mark.parametrize("file_type,content", [
    ("pdf", b"not a PDF"), ("pdf", b"%PDF-1.7\nnot a valid body"), ("docx", b"not a ZIP"),
    ("txt", b"\xff"), ("txt", b"\x00bad"), ("txt", b" \r\n\t"),
    ("pdf", b""), ("docx", b""), ("txt", b""),
])
def test_corrupt_empty_or_unreadable_text_is_a_clear_error(file_type: str, content: bytes) -> None:
    with pytest.raises(ValueError, match="empty|text|Unreadable|signature"):
        extract_units(content, file_type)
    source = FileSnapshot(source_path=f"bad.{file_type}", content=content)
    plan = plan_ingestion(CorpusSnapshot(corpus_id="x", files=(source,)), CONFIG)
    assert plan.status == "blocked" and plan.candidate_manifest is None
    assert plan.errors[0].source_path == f"bad.{file_type}"


def test_nonzero_blank_pdf_and_docx_are_rejected() -> None:
    output = BytesIO()
    pdf = Canvas(output)
    pdf.showPage()
    pdf.save()
    with pytest.raises(ValueError, match="no extractable text"):
        extract_units(output.getvalue(), "pdf")
    output = BytesIO()
    Document().save(output)
    with pytest.raises(ValueError, match="no extractable text"):
        extract_units(output.getvalue(), "docx")


def test_conservative_normalization_retains_evidence_and_paragraphs() -> None:
    original = " S1  Limits\r\n\r\nINR\u00a01,000  on 2026-04-01; NC-HR-001.\r\n\r\n\r\nDo NOT share API keys!  "
    expected = "S1 Limits\n\nINR 1,000 on 2026-04-01; NC-HR-001.\n\nDo NOT share API keys!"
    assert normalize_text(original) == expected
    assert normalize_text(expected) == expected
    chunks = chunk_document(load_document(one_source(original)), CONFIG).chunks
    assert len(chunks) == 1
    assert chunks[0].text == expected


def test_hashes_and_normalized_identities_are_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "policy.txt"
    path.write_bytes(b"18 days\r\n")
    assert compute_file_hash(path) == compute_file_hash(path) == sha256_bytes(path.read_bytes())
    assert normalize_source_path("department\\./policy.txt") == "department/policy.txt"
    assert document_identity("department\\policy.txt") == document_identity("department/policy.txt")
    assert normalize_source_path("cafe\u0301/policy.txt") == "caf\u00e9/policy.txt"
    with pytest.raises(ValueError):
        normalize_source_path("../evaluation/answers.txt")
    with pytest.raises(ValueError):
        normalize_source_path("C:\\evaluation\\answers.txt")
    first = chunk_document(load_document(one_source("S1 Rule\n\nDo NOT spend over INR 1,000.")), CONFIG)
    second = chunk_document(load_document(one_source("S1 Rule\n\nDo NOT spend over INR 1,000.")), CONFIG)
    assert first == second
    assert first.chunks[0].content_hash == content_identity(first.chunks[0].text)


def test_sections_do_not_overlap_each_other() -> None:
    loaded = load_document(one_source("S1 Leave\n\n18 days.\n\nS2 Security\n\nNever share passwords."))
    chunks = chunk_document(loaded, CONFIG).chunks
    assert len(chunks) == 2
    assert "Security" not in chunks[0].text and "18 days" not in chunks[1].text
    assert [c.metadata.section_id for c in chunks] == ["S1", "S2"]


def test_oversized_section_has_bounded_chunks_and_configured_overlap() -> None:
    body = "abcdefghij" * 250
    config = ProcessingConfig(chunk_size=800, chunk_overlap=100)
    chunks = chunk_document(load_document(one_source("S1 Long\n\n" + body)), config).chunks
    assert len(chunks) > 2 and all(len(c.text) <= 800 for c in chunks)
    prefix = "S1 Long\n\n"
    pieces = [c.text.removeprefix(prefix) for c in chunks]
    assert all(c.text.startswith(prefix) for c in chunks)
    assert all(left[-100:] == right[:100] for left, right in zip(pieces, pieces[1:]))
    reconstructed = pieces[0] + "".join(piece[100:] for piece in pieces[1:])
    assert reconstructed == body
    assert chunk_document(load_document(one_source("S1 Long\n\n" + body)), config).chunks == chunks


def test_paragraph_fallback_preserves_values_and_negations() -> None:
    paragraph = "On 2026-04-01, NC-FIN-006 permits INR 1,000; contractors do NOT qualify."
    loaded = load_document(one_source("S1 Rules\n\n" + "\n\n".join([paragraph] * 30)))
    chunks = chunk_document(loaded, CONFIG).chunks
    assert len(chunks) > 1
    assert all("S1 Rules" in c.text and len(c.text) <= 800 for c in chunks)
    for token in ("2026-04-01", "NC-FIN-006", "INR 1,000", "do NOT qualify"):
        assert token in "\n".join(c.text for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, 101), (100, -1), (True, 0)])
def test_invalid_chunk_configuration_is_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        ProcessingConfig(chunk_size=size, chunk_overlap=overlap)


def test_first_ingestion_on_real_corpus_and_no_dataset_mutation(corpus_first) -> None:
    snapshot, first = corpus_first
    dataset_manifest = ROOT / "data/manifest.json"
    original = dataset_manifest.read_bytes()
    assert snapshot.complete and len(snapshot.files) == 12
    assert first.status == "ready_candidate"
    assert len(first.changes.new) == 12 and first.changes.deleted == ()
    assert len(first.candidate_manifest.documents) == 12
    assert sum(len(d.chunks) for d in first.candidate_manifest.documents) == 72
    assert len(first.new_content_hashes) == 72 and first.embeddings_generated == 0
    assert first.candidate_manifest.publication_state == "candidate"
    assert plan_ingestion(snapshot, CONFIG).model_dump() == first.model_dump()
    assert dataset_manifest.read_bytes() == original


def test_unchanged_valid_manifest_skips_loading_and_is_immutable(corpus_first) -> None:
    snapshot, first = corpus_first
    previous = published_fixture(first.candidate_manifest)
    before = previous.model_dump_json()
    def forbidden_loader(_):
        raise AssertionError("Unchanged documents must not be loaded")
    plan = plan_ingestion(snapshot, CONFIG, previous, loader=forbidden_loader)
    assert len(plan.changes.unchanged) == 12
    assert len(plan.reused_document_ids) == 12 and not plan.loaded_document_ids
    assert len(plan.reusable_content_hashes) == 72 and not plan.new_content_hashes
    assert not plan.obsolete_chunk_ids and not plan.metadata_updated_chunk_ids
    assert previous.model_dump_json() == before
    assert plan.candidate_manifest.publication_state == "candidate"


def test_modified_source_reuses_unchanged_content_and_updates_metadata() -> None:
    first = plan_ingestion(snapshot_of(**{"policy.txt": "Policy ID NC-001 | Version 1.0\n\nS1 Leave\n\n18 days.\n\nS2 Security\n\nDo not share keys."}), CONFIG)
    previous = published_fixture(first.candidate_manifest)
    second = plan_ingestion(snapshot_of(**{"policy.txt": "Policy ID NC-001 | Version 1.0\n\nS1 Leave\n\n18 days.\n\nS2 Security\n\nDo not share keys or passwords."}), CONFIG, previous)
    assert len(second.changes.modified) == 1 and not second.changes.new
    assert len(second.reusable_content_hashes) == 2 and len(second.new_content_hashes) == 1
    assert len(second.obsolete_chunk_ids) == 1 and len(second.unreferenced_content_hashes) == 1
    assert len(second.metadata_updated_chunk_ids) == 2 and len(second.updated_document_ids) == 1
    assert previous.documents[0].metadata.file_hash != second.candidate_manifest.documents[0].metadata.file_hash


def test_policy_version_changes_preserve_section_content_and_refresh_provenance() -> None:
    original = "Policy ID NC-001 | Version 1.0\n\nS1 Rule\n\n18 days."
    previous = published_fixture(plan_ingestion(snapshot_of(**{"policy.txt": original}), CONFIG).candidate_manifest)
    plan = plan_ingestion(snapshot_of(**{"policy.txt": original.replace("Version 1.0", "Version 1.1")}), CONFIG, previous)
    assert len(plan.reusable_content_hashes) == 1
    assert len(plan.metadata_updated_chunk_ids) == 1
    assert plan.candidate_manifest.documents[0].chunks[1].metadata.document_version == "1.1"


def test_added_deleted_and_renamed_documents() -> None:
    first = plan_ingestion(snapshot_of(**{"a.txt": "First rule.", "b.txt": "Second rule."}), CONFIG)
    previous = published_fixture(first.candidate_manifest)
    plan = plan_ingestion(snapshot_of(**{"a.txt": "First rule.", "c.txt": "Third rule."}), CONFIG, previous)
    assert len(plan.changes.new) == len(plan.changes.deleted) == len(plan.changes.unchanged) == 1
    assert plan.changes.deleted == (document_identity("b.txt"),)
    assert len(plan.obsolete_chunk_ids) == len(plan.unreferenced_content_hashes) == 1
    renamed = plan_ingestion(snapshot_of(**{"renamed.txt": "First rule.", "b.txt": "Second rule."}), CONFIG, previous)
    assert len(renamed.changes.new) == len(renamed.changes.deleted) == 1
    assert not renamed.new_content_hashes  # renamed content still has a prior content match


def test_duplicate_content_keeps_separate_sources_and_shared_content_after_deletion() -> None:
    text = "S1 Eligibility\n\nRegular employees receive 18 days."
    first = plan_ingestion(snapshot_of(**{"a.txt": text, "b.txt": text}), CONFIG)
    chunks = [d.chunks[0] for d in first.candidate_manifest.documents]
    assert chunks[0].content_hash == chunks[1].content_hash
    assert chunks[0].chunk_id != chunks[1].chunk_id
    assert chunks[0].metadata.source_path != chunks[1].metadata.source_path
    assert len(first.new_content_hashes) == 1
    plan = plan_ingestion(snapshot_of(**{"b.txt": text}), CONFIG, published_fixture(first.candidate_manifest))
    assert len(plan.obsolete_chunk_ids) == 1
    assert len(plan.reusable_content_hashes) == 1 and not plan.unreferenced_content_hashes


def test_repeated_content_within_one_document_has_independent_occurrences() -> None:
    text = "S1 Rule\n\n18 days.\n\nS1 Rule\n\n18 days."
    chunks = chunk_document(load_document(one_source(text)), CONFIG).chunks
    assert len(chunks) == 2 and chunks[0].content_hash == chunks[1].content_hash
    assert chunks[0].chunk_id != chunks[1].chunk_id
    assert [c.metadata.section_index for c in chunks] == [0, 1]


def test_processing_change_reprocesses_unchanged_files(corpus_first) -> None:
    snapshot, first = corpus_first
    config = ProcessingConfig(chunk_size=250, chunk_overlap=30)
    plan = plan_ingestion(snapshot, config, published_fixture(first.candidate_manifest))
    assert plan.changes.processing_changed
    assert len(plan.changes.unchanged) == len(plan.changes.reprocess) == len(plan.loaded_document_ids) == 12
    assert not plan.reused_document_ids
    assert all(len(c.text) <= 250 for d in plan.candidate_manifest.documents for c in d.chunks)
    assert plan.candidate_manifest.processing_fingerprint != first.candidate_manifest.processing_fingerprint


@pytest.mark.parametrize("change", ["processor", "extractor_dependency"])
def test_processing_version_changes_invalidate_fast_path(corpus_first, change: str) -> None:
    snapshot, first = corpus_first
    updates = {"processor_version": "ingestion-v2"} if change == "processor" else {
        "dependency_versions": (("pypdf", "future-version"),)}
    config = ProcessingConfig(**updates)
    plan = plan_ingestion(snapshot, config, published_fixture(first.candidate_manifest))
    assert plan.changes.processing_changed and len(plan.loaded_document_ids) == 12
    assert not plan.reused_document_ids
    assert len(plan.reusable_content_hashes) == 72  # same canonical text, not proof of compatible embeddings


def test_oversized_heading_blocks_candidate_with_clear_error() -> None:
    snapshot = snapshot_of(**{"policy.txt": "S1 " + "Heading" * 200 + "\n\nA body."})
    plan = plan_ingestion(snapshot, CONFIG)
    assert plan.status == "blocked" and plan.candidate_manifest is None
    assert plan.errors[0].stage == "chunk" and "heading" in plan.errors[0].message.lower()


def test_candidates_invalid_manifests_and_wrong_corpora_cannot_drive_reuse(corpus_first) -> None:
    snapshot, first = corpus_first
    assert plan_ingestion(snapshot, CONFIG, first.candidate_manifest).status == "blocked"
    previous = published_fixture(first.candidate_manifest)
    wrong_corpus = previous.model_copy(update={"corpus_id": "different"})
    assert plan_ingestion(snapshot, CONFIG, wrong_corpus).status == "blocked"
    invalid = previous.model_copy(update={"processing_fingerprint": "tampered"})
    assert plan_ingestion(snapshot, CONFIG, invalid).status == "blocked"
    chunk = previous.documents[0].chunks[0]
    changed = chunk.model_copy(update={"text": "Tampered content"})
    document = previous.documents[0].model_copy(update={"chunks": (changed, *previous.documents[0].chunks[1:])})
    invalid = previous.model_copy(update={"documents": (document, *previous.documents[1:])})
    assert plan_ingestion(snapshot, CONFIG, invalid).status == "blocked"


def test_discovery_orders_relative_paths_and_excludes_hidden_temporary_and_evaluation(tmp_path: Path) -> None:
    for name in ("b.TXT", "a.txt", "nested/c.txt", ".hidden.txt", "~$office.docx", "backup.txt~", "unsupported.json", "evaluation/answers.txt", "held_out/policy.txt", "reference_answers.txt", ".private/secret.txt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("text")
    files, errors = discover_supported_documents(tmp_path)
    assert not errors
    assert [p.relative_to(tmp_path).as_posix() for p in files] == ["a.txt", "b.TXT", "nested/c.txt"]
    assert [f.source_path for f in capture_document_snapshot(tmp_path).files] == ["a.txt", "b.TXT", "nested/c.txt"]


def test_protected_evaluation_roots_and_ancestors_are_rejected(tmp_path: Path) -> None:
    evaluation = tmp_path / "data/evaluation"
    evaluation.mkdir(parents=True)
    for root in (evaluation, evaluation.parent):
        snapshot = capture_document_snapshot(root, protected_roots=(evaluation,))
        assert not snapshot.complete and snapshot.errors


def test_missing_directory_is_not_a_mass_deletion(tmp_path: Path) -> None:
    previous = published_fixture(plan_ingestion(snapshot_of(**{"a.txt": "Existing rule."}), CONFIG).candidate_manifest)
    snapshot = capture_document_snapshot(tmp_path / "missing", corpus_id="test-corpus")
    plan = plan_ingestion(snapshot, CONFIG, previous)
    assert plan.status == "blocked" and not plan.changes.deleted
    assert plan.candidate_manifest is None and not plan.obsolete_chunk_ids
    with pytest.raises(ValueError, match="incomplete"):
        detect_document_changes(previous, snapshot, CONFIG)


def test_inaccessible_subdirectory_is_not_a_successful_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "closed").mkdir()
    scandir = discovery.os.scandir
    def denied(path):
        if Path(path).name == "closed":
            raise PermissionError("simulated directory access denied")
        return scandir(path)
    monkeypatch.setattr(discovery.os, "scandir", denied)
    snapshot = capture_document_snapshot(tmp_path)
    assert not snapshot.complete and snapshot.errors[0].stage == "discovery"
    assert plan_ingestion(snapshot, CONFIG).candidate_manifest is None


def test_failed_file_read_preserves_previous_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "a.txt"
    source.write_text("Existing rule.")
    snapshot = capture_document_snapshot(tmp_path)
    previous = published_fixture(plan_ingestion(snapshot, CONFIG).candidate_manifest)
    before = previous.model_dump_json()
    read_bytes = Path.read_bytes
    def denied(path):
        if path == source:
            raise PermissionError("simulated file access denied")
        return read_bytes(path)
    monkeypatch.setattr(Path, "read_bytes", denied)
    failed = capture_document_snapshot(tmp_path)
    plan = plan_ingestion(failed, CONFIG, previous)
    assert plan.status == "blocked" and not plan.changes.deleted
    assert previous.model_dump_json() == before and plan.candidate_manifest is None


def test_file_changing_during_capture_blocks_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "policy.txt"
    source.write_bytes(b"Original text")
    read_bytes = Path.read_bytes
    def changing(path):
        content = read_bytes(path)
        if path == source:
            path.write_bytes(b"A newer and longer version of this document")
        return content
    monkeypatch.setattr(Path, "read_bytes", changing)
    snapshot = capture_document_snapshot(tmp_path)
    assert not snapshot.complete and "changed while capturing" in snapshot.errors[0].message
    assert plan_ingestion(snapshot, CONFIG).candidate_manifest is None


def test_corrupt_changed_file_blocks_candidate_and_other_deletions() -> None:
    first = plan_ingestion(snapshot_of(**{"a.txt": "Existing.", "b.txt": "Also existing."}), CONFIG)
    previous = published_fixture(first.candidate_manifest)
    before = previous.model_dump_json()
    failed = plan_ingestion(snapshot_of(**{"a.txt": ""}), CONFIG, previous)
    assert failed.status == "blocked" and failed.candidate_manifest is None
    assert not failed.changes.deleted and not failed.obsolete_chunk_ids
    assert previous.model_dump_json() == before


def test_successful_empty_snapshot_can_plan_all_deletions() -> None:
    previous = published_fixture(plan_ingestion(snapshot_of(**{"a.txt": "Existing."}), CONFIG).candidate_manifest)
    plan = plan_ingestion(CorpusSnapshot(corpus_id="test-corpus"), CONFIG, previous)
    assert plan.status == "ready_candidate" and len(plan.changes.deleted) == 1
    assert plan.candidate_manifest.documents == ()


def test_cli_dry_run_candidate_output_and_no_publication(tmp_path: Path) -> None:
    dataset = ROOT / "data/manifest.json"
    before = dataset.read_bytes()
    def run(*args):
        return subprocess.run([sys.executable, "-m", "scripts.ingest_documents", *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, check=False)
    dry = run("--dry-run")
    assert dry.returncode == 0 and json.loads(dry.stdout)["chunk_count"] == 72
    output = tmp_path / "candidate"
    saved = run("--output-dir", output)
    assert saved.returncode == 0
    candidate_path = output / "candidate_manifest.json"
    candidate = Manifest.model_validate_json(candidate_path.read_text())
    assert candidate.publication_state == "candidate"
    rejected = run("--previous", candidate_path, "--dry-run")
    assert rejected.returncode == 1 and json.loads(rejected.stdout)["status"] == "blocked"
    previous_path = tmp_path / "published_fixture.json"
    previous_path.write_text(published_fixture(candidate).model_dump_json())
    previous_bytes = previous_path.read_bytes()
    unchanged = run("--previous", previous_path, "--dry-run")
    assert unchanged.returncode == 0
    assert json.loads(unchanged.stdout)["loaded_documents"] == 0
    assert previous_path.read_bytes() == previous_bytes and dataset.read_bytes() == before
    assert not (output / "published_manifest.json").exists()


def test_cli_rejects_dangerous_output_and_previous_overwrite(tmp_path: Path, corpus_first) -> None:
    previous = published_fixture(corpus_first[1].candidate_manifest)
    destination = tmp_path / "protected"
    destination.mkdir()
    previous_path = destination / "candidate_manifest.json"
    previous_path.write_text(previous.model_dump_json())
    before = previous_path.read_bytes()
    command = [sys.executable, "-m", "scripts.ingest_documents"]
    result = subprocess.run([*command, "--previous", str(previous_path), "--output-dir", str(destination)],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1 and previous_path.read_bytes() == before
    result = subprocess.run([*command, "--output-dir", str(ROOT / "data/documents/invalid_output")],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1 and not (ROOT / "data/documents/invalid_output").exists()
