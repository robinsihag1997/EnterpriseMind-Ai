"""Isolated upload/publication tests; never modify the assessment corpus."""

from io import BytesIO

from docx import Document
import pytest
from reportlab.pdfgen.canvas import Canvas

from enterprisemind.core.config import load_index_settings, RetrievalSettings
from enterprisemind.services.documents import DocumentWorkspace, mutable_settings, validate_upload
from enterprisemind.retrieval.pipeline import RetrievalPipeline
from enterprisemind.storage.metadata.registry import GenerationRegistry
from enterprisemind.storage.locking import WriterLock, WriterBusyError
from fakes import FakeEmbeddingProvider, ROOT


@pytest.fixture
def manager(tmp_path):
    base = load_index_settings(ROOT / "config.yaml")
    return DocumentWorkspace(mutable_settings(base, tmp_path / "mutable"))


def upload(name="policy.txt", text="Employees receive 17 days of annual leave."):
    return validate_upload(name, text.encode(), 1024 * 1024)


def test_valid_formats_and_multiple_files(manager):
    word = BytesIO()
    document = Document()
    document.add_paragraph("Employees receive 17 days of annual leave.")
    document.save(word)
    pdf = BytesIO()
    canvas = Canvas(pdf)
    canvas.drawString(40, 700, "Employees receive 17 days of annual leave.")
    canvas.save()
    files = (upload(), validate_upload("policy.docx", word.getvalue(), 100000),
             validate_upload("policy.pdf", pdf.getvalue(), 100000))
    preview = manager.preview(files, set(), set())
    assert preview.plan.status == "ready_candidate"
    assert preview.plan.changes.counts()["new"] == 3
    assert len(preview.plan.candidate_manifest.documents) == 3


@pytest.mark.parametrize("name,content", [
    ("../policy.txt", b"text"), ("C:\\policy.txt", b"text"), ("policy.exe", b"text"),
    ("policy.pdf", b"garbage"), ("policy.docx", b"garbage"), ("policy.txt", b""),
    ("policy.txt", b"\x00bad"), ("policy.txt", b"   "), ("CON.txt", b"text"),
    ("evaluation.txt", b"text"), (".hidden.txt", b"text"), ("policy.txt", b"\xff"),
])
def test_invalid_uploads(name, content):
    with pytest.raises(ValueError):
        validate_upload(name, content, 10000)


def test_upload_size_limit():
    with pytest.raises(ValueError):
        validate_upload("policy.txt", b"too large", 2)


def test_duplicate_and_explicit_replacement(manager):
    file = upload()
    with pytest.raises(ValueError, match="Duplicate"):
        manager.preview((file, file), set(), set())
    provider = FakeEmbeddingProvider()
    first = manager.publish(manager.preview((file,), set(), set()), provider)
    active = manager.active()
    original_source = manager.settings.ingestion.documents / active.record.manifest_sha256 / file.source_path
    modified_at = original_source.stat().st_mtime_ns
    unchanged = manager.publish(manager.preview((file,), set(), set()), provider)
    assert unchanged.status == "unchanged" and unchanged.active_generation_id == first.active_generation_id
    assert original_source.stat().st_mtime_ns == modified_at
    with pytest.raises(ValueError, match="replacement"):
        manager.preview((upload(text="Employees receive 21 days."),), set(), set())


def test_publish_reuse_retrieval_delete_and_stale_submission(manager):
    provider = FakeEmbeddingProvider()
    files = (upload(), upload("security.txt", "Employees must use multifactor authentication."))
    preview = manager.preview(files, set(), set())
    first = manager.publish(preview, provider)
    assert first.status == "published" and first.texts_embedded == 2
    with pytest.raises(ValueError, match="changed since preview"):
        manager.publish(preview, provider)
    second = manager.publish(manager.preview((upload(text="Employees receive 21 days of annual leave."),),
                                             {"policy.txt"}, set()), provider)
    assert second.cache_hits == 1 and second.texts_embedded == 1
    retrieval = RetrievalPipeline(manager.settings, RetrievalSettings(), provider)
    result = retrieval.retrieve_documents("annual leave days", "hybrid")
    assert result.generation_id == second.active_generation_id
    assert any("21 days" in hit.text for hit in result.hits)
    deleted = manager.publish(manager.preview((), set(), {"security.txt"}), provider)
    assert deleted.document_count == 1 and deleted.texts_embedded == 0
    assert manager.sources(manager.active()).files[0].source_path == "policy.txt"


@pytest.mark.parametrize("failure", ["embedding", "publication"])
def test_failure_preserves_generation_and_source_bytes(manager, monkeypatch, failure):
    provider = FakeEmbeddingProvider()
    manager.publish(manager.preview((upload(),), set(), set()), provider)
    before = manager.active()
    previous_sources = manager.sources(before)
    preview = manager.preview((upload(text="Employees receive 21 days."),), {"policy.txt"}, set())
    if failure == "embedding":
        provider.fail_on_call = provider.request_count + 1
    else:
        def fail(*args, **kwargs):
            raise OSError("Injected pointer failure")
        monkeypatch.setattr(GenerationRegistry, "_write_pointer", fail)
    with pytest.raises(Exception):
        manager.publish(preview, provider)
    after = manager.active()
    assert after.record.generation_id == before.record.generation_id
    assert manager.sources(after) == previous_sources
    provider.fail_on_call = None
    hits = RetrievalPipeline(manager.settings, RetrievalSettings(), provider).retrieve_documents("leave", "baseline").hits
    assert any("17 days" in hit.text for hit in hits)


def test_single_writer_and_original_workspace_protection(manager):
    preview = manager.preview((upload(),), set(), set())
    with WriterLock(manager.settings.storage.indexes / "document-management.lock"):
        with pytest.raises(WriterBusyError):
            manager.publish(preview, FakeEmbeddingProvider())
    base = load_index_settings(ROOT / "config.yaml")
    with pytest.raises(ValueError):
        DocumentWorkspace(base)
    for root in (base.ingestion.documents, base.ingestion.evaluation, base.storage.indexes):
        with pytest.raises(ValueError):
            mutable_settings(base, root)


def test_missing_published_sources_fail_closed(manager):
    manager.publish(manager.preview((upload(),), set(), set()), FakeEmbeddingProvider())
    active = manager.active()
    directory = manager.settings.ingestion.documents / active.record.manifest_sha256
    (directory / "policy.txt").write_text("unexpected manual edit")
    with pytest.raises(ValueError, match="missing or changed"):
        manager.preview((), set(), set())


def test_delete_last_document_preserves_previous_generation(manager):
    provider = FakeEmbeddingProvider()
    first = manager.publish(manager.preview((upload(),), set(), set()), provider)
    report = manager.publish(manager.preview((), set(), {"policy.txt"}), provider)
    assert report.status == "blocked"
    assert manager.active().record.generation_id == first.active_generation_id


def test_candidate_bytes_changed_before_backend_capture_are_rejected(manager, monkeypatch):
    import enterprisemind.services.documents as documents
    provider = FakeEmbeddingProvider()
    first = manager.publish(manager.preview((upload(),), set(), set()), provider)
    previous_sources = manager.sources(manager.active())
    original_build = documents.build_index

    def alter_then_build(settings, provider, **kwargs):
        (settings.ingestion.documents / "policy.txt").write_text("Unexpected candidate bytes.")
        return original_build(settings, provider, **kwargs)

    monkeypatch.setattr(documents, "build_index", alter_then_build)
    preview = manager.preview((upload(text="Employees receive 21 days."),), {"policy.txt"}, set())
    with pytest.raises(ValueError, match="changed after preview"):
        manager.publish(preview, provider)
    assert manager.active().record.generation_id == first.active_generation_id
    assert manager.sources(manager.active()) == previous_sources
