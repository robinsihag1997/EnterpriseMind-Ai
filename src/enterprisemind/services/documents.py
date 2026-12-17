"""Mutable workspace with immutable source revisions and the existing index publisher.

The registry manifest digest selects both the index and its source directory. There
is no second active-source pointer to reconcile after a crash. Failed revisions are
retained. Only this service writes the mutable workspace; the assessment is read-only.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile, BadZipFile

from enterprisemind.core.config import IndexSettings, StorageSettings
from enterprisemind.embeddings.base import EmbeddingProvider
from enterprisemind.ingestion.documents.discovery import excluded_name, capture_document_snapshot
from enterprisemind.ingestion.documents.extraction import extract_units
from enterprisemind.ingestion.models import CorpusSnapshot, FileSnapshot, IngestionPlan
from enterprisemind.ingestion.processing.planner import plan_ingestion
from enterprisemind.pipelines.indexing import build_index, IndexBuildReport
from enterprisemind.storage.locking import WriterLock
from enterprisemind.storage.metadata.registry import ActiveGeneration, GenerationRegistry, manifest_digest


def validate_upload(name: str, content: bytes, max_bytes: int) -> FileSnapshot:
    """Validate before staging; reject paths, Windows device names and archive bombs."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,119}", name):
        raise ValueError("Use a simple filename of at most 120 characters without paths.")
    if name.endswith((" ", ".")) or excluded_name(name):
        raise ValueError("Reserved or excluded filename.")
    if re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", name.split(".")[0].upper()):
        raise ValueError("Reserved filename.")
    extension = Path(name).suffix.lower().lstrip(".")
    if extension not in {"pdf", "docx", "txt"}:
        raise ValueError("Only PDF, DOCX and TXT documents are supported.")
    if not content or len(content) > max_bytes:
        raise ValueError("File is empty or exceeds the configured upload limit.")
    if extension == "docx":
        try:
            with ZipFile(BytesIO(content)) as archive:
                if sum(item.file_size for item in archive.infolist()) > max_bytes * 10:
                    raise ValueError("Expanded DOCX exceeds the safety limit.")
        except BadZipFile as error:
            raise ValueError("Corrupted DOCX archive.") from error
    extract_units(content, extension)
    return FileSnapshot(source_path=name.lower(), content=content)


def mutable_settings(base: IndexSettings, root: Path) -> IndexSettings:
    """Caller supplies the fixed application workspace, never an end-user path."""
    root = root.resolve()
    protected = (base.ingestion.documents.resolve(), base.ingestion.evaluation.resolve(), base.storage.indexes.resolve())
    for path in protected:
        if root.is_relative_to(path) or path.is_relative_to(root):
            raise ValueError("Mutable workspace overlaps protected assessment data.")
    indexes = root / "indexes"
    storage = StorageSettings(indexes=indexes, metadata_db=indexes / "metadata.sqlite3",
                              embedding_cache_db=indexes / "embedding_cache.sqlite3",
                              chroma_path=indexes / "chroma", writer_lock=indexes / "writer.lock")
    ingestion = base.ingestion.model_copy(update={"documents": root / "sources",
                                                "processed": root / "processed", "corpus_id": "mutable-workspace-v1"})
    return base.model_copy(update={"ingestion": ingestion, "storage": storage})


@dataclass(frozen=True)
class DocumentPreview:
    previous_generation: str | None
    snapshot: CorpusSnapshot
    plan: IngestionPlan
    new_chunk_occurrences: int

    def summary(self) -> dict[str, object]:
        summary = self.plan.summary()
        summary["new_chunk_occurrences"] = self.new_chunk_occurrences
        summary["potential_embedding_reuse"] = len(self.plan.reusable_content_hashes)
        summary["verified_embedding_reuse"] = "Not checked until processing"
        return summary


class DocumentWorkspace:
    """Preview in memory, then serialize writers and reject stale submissions."""

    def __init__(self, settings: IndexSettings) -> None:
        if settings.ingestion.corpus_id != "mutable-workspace-v1":
            raise ValueError("Document management requires the mutable workspace.")
        self.settings = settings

    def active(self) -> ActiveGeneration | None:
        registry = GenerationRegistry(self.settings.storage.metadata_db)
        try:
            return registry.resolve_active(self.settings.ingestion.corpus_id)
        finally:
            registry.close()

    def sources(self, active: ActiveGeneration | None) -> CorpusSnapshot:
        """Read the stored source files of the published index and check their hashes.

        Raises ValueError when a file is missing or changed, so an upload is never planned
        on top of a corpus that no longer matches the published index.
        """
        if active is None:
            return CorpusSnapshot(corpus_id=self.settings.ingestion.corpus_id)
        directory = self.settings.ingestion.documents / active.record.manifest_sha256
        snapshot = capture_document_snapshot(directory, corpus_id=self.settings.ingestion.corpus_id,
                                             protected_roots=(self.settings.ingestion.evaluation,))
        expected = {}
        for document in active.manifest.documents:
            expected[document.metadata.source_path] = document.metadata.file_hash
        actual = {file.source_path: file.file_hash for file in snapshot.files}
        if not snapshot.complete or actual != expected:
            raise ValueError("Published source revision is missing or changed; restore it before processing.")
        return snapshot

    def preview(self, uploads: tuple[FileSnapshot, ...], replacements: set[str], deletions: set[str]) -> DocumentPreview:
        """Plan the requested uploads, replacements and deletions without writing anything.

        Replacing a file with different content needs explicit confirmation. Returns the
        candidate plan and how many new chunk occurrences it would add; raises ValueError.
        """
        active = self.active()
        snapshot = self.sources(active)
        files = {file.source_path: file for file in snapshot.files}
        seen = set()
        for upload in uploads:
            validated = validate_upload(upload.source_path, upload.content, 100 * 1024 * 1024)
            if validated.source_path != upload.source_path:
                raise ValueError("Upload filenames must be normalized before preview.")
            if upload.source_path in seen:
                raise ValueError("Duplicate filename in upload batch.")
            seen.add(upload.source_path)
            previous = files.get(upload.source_path)
            if previous and previous.file_hash != upload.file_hash and upload.source_path not in replacements:
                raise ValueError("Explicit replacement confirmation is required.")
            files[upload.source_path] = upload
        for name in deletions:
            if name not in files or name in seen:
                raise ValueError("Deletion must name an existing document without a simultaneous upload.")
            del files[name]
        candidate = CorpusSnapshot(corpus_id=snapshot.corpus_id, files=tuple(files[name] for name in sorted(files)))
        previous_manifest = active.manifest if active else None
        plan = plan_ingestion(candidate, self.settings.ingestion.processing, previous_manifest)
        previous_chunk_ids = set()
        if previous_manifest:
            previous_chunk_ids = {chunk.chunk_id for chunk in previous_manifest.all_chunks()}
        new_occurrences = 0
        if plan.candidate_manifest:
            for chunk in plan.candidate_manifest.all_chunks():
                if chunk.chunk_id not in previous_chunk_ids:
                    new_occurrences += 1
        return DocumentPreview(active.record.generation_id if active else None, candidate, plan, new_occurrences)

    def publish(self, preview: DocumentPreview, provider: EmbeddingProvider) -> IndexBuildReport:
        """Retain original sources on every failure; a successful pointer selects the revision."""
        with WriterLock(self.settings.storage.indexes / "document-management.lock"):
            active = self.active()
            current = active.record.generation_id if active else None
            if current != preview.previous_generation:
                raise ValueError("Workspace changed since preview; analyze changes again.")
            manifest = preview.plan.candidate_manifest
            if preview.plan.status != "ready_candidate" or manifest is None:
                raise ValueError("Cannot publish a blocked preview.")
            digest = manifest_digest(manifest.model_dump_json())
            directory = self.settings.ingestion.documents / digest
            directory.mkdir(parents=True, exist_ok=True)
            for file in preview.snapshot.files:
                target = directory / file.source_path
                if target.exists():
                    if target.read_bytes() != file.content:
                        raise ValueError("Retained candidate source bytes differ; recovery review required.")
                    continue
                target.write_bytes(file.content)
            ingestion = self.settings.ingestion.model_copy(update={"documents": directory})
            settings = self.settings.model_copy(update={"ingestion": ingestion})
            expected_files = {file.source_path: file.file_hash for file in preview.snapshot.files}

            def capture_revision() -> CorpusSnapshot:
                snapshot = capture_document_snapshot(directory, corpus_id=ingestion.corpus_id,
                                                     protected_roots=(ingestion.evaluation,))
                actual_files = {file.source_path: file.file_hash for file in snapshot.files}
                if not snapshot.complete or actual_files != expected_files:
                    raise ValueError("Candidate source bytes changed after preview; publication refused.")
                return snapshot

            return build_index(settings, provider, snapshot_function=capture_revision)
