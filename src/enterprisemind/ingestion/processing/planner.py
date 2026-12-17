"""Compare the current files with the last published index and plan the next index.

Each file is classed as new, modified, unchanged or deleted by comparing SHA-256 file hashes.
Unchanged files reuse their previous chunks; the others are loaded and chunked again. The planner
only prepares a candidate: it never writes files and never publishes anything.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from enterprisemind.core.config import ProcessingConfig
from enterprisemind.ingestion.processing.chunking import chunk_document
from enterprisemind.ingestion.documents.loading import load_document
from enterprisemind.ingestion.models import (Chunk, CorpusSnapshot, DocumentChanges, DocumentRecord, FileSnapshot,
                     IngestionError, IngestionPlan, LoadedDocument, Manifest)

DocumentLoader = Callable[[FileSnapshot], LoadedDocument]


def validate_previous(previous: Manifest | None, snapshot: CorpusSnapshot) -> Manifest | None:
    """Check the previous published manifest again before trusting it to skip unchanged files."""
    if previous is None:
        return None
    validated = Manifest.model_validate_json(previous.model_dump_json())
    if validated.publication_state != "published":
        raise ValueError("Previous state must be a published manifest, not an uncommitted candidate")
    if validated.corpus_id != snapshot.corpus_id:
        raise ValueError("Previous manifest belongs to a different corpus_id")
    return validated


def _documents_by_id(manifest: Manifest | None) -> dict[str, DocumentRecord]:
    if manifest is None:
        return {}
    return {document.metadata.document_id: document for document in manifest.documents}


def _chunks_by_id(documents: list[DocumentRecord]) -> dict[str, Chunk]:
    chunks = {}
    for document in documents:
        for chunk in document.chunks:
            chunks[chunk.chunk_id] = chunk
    return chunks


def detect_document_changes(previous: Manifest | None, snapshot: CorpusSnapshot,
                            config: ProcessingConfig) -> DocumentChanges:
    """Classify each file as new, modified, unchanged or deleted (only after a complete scan)."""
    if not snapshot.complete:
        raise ValueError("Cannot infer changes/deletions from an incomplete document snapshot")
    previous = validate_previous(previous, snapshot)
    previous_documents = _documents_by_id(previous)
    current_files = {file.document_id: file for file in snapshot.files}

    new, modified, unchanged, deleted = [], [], [], []
    for document_id in sorted(current_files):
        previous_document = previous_documents.get(document_id)
        if previous_document is None:
            new.append(document_id)
        elif previous_document.metadata.file_hash == current_files[document_id].file_hash:
            unchanged.append(document_id)
        else:
            modified.append(document_id)
    for document_id in sorted(previous_documents):
        if document_id not in current_files:
            deleted.append(document_id)

    # A processing change (chunk size, extractor version...) forces every kept document to be reprocessed.
    processing_changed = previous is not None and previous.processing_fingerprint != config.fingerprint
    reprocess = sorted(modified + unchanged) if processing_changed else []
    return DocumentChanges(
        new=tuple(new),
        modified=tuple(modified),
        unchanged=tuple(unchanged),
        deleted=tuple(deleted),
        reprocess=tuple(reprocess),
        processing_changed=processing_changed,
    )


@dataclass
class _PreparedDocuments:
    """Outcome of loading and chunking every current source."""

    records: list[DocumentRecord] = field(default_factory=list)
    errors: list[IngestionError] = field(default_factory=list)
    loaded_ids: list[str] = field(default_factory=list)
    reused_ids: list[str] = field(default_factory=list)


def _prepare_documents(snapshot: CorpusSnapshot, changes: DocumentChanges,
                       previous_documents: dict[str, DocumentRecord], config: ProcessingConfig,
                       loader: DocumentLoader) -> _PreparedDocuments:
    """Reuse unchanged records; load and chunk everything else, collecting per-file errors."""
    prepared = _PreparedDocuments()
    for file in sorted(snapshot.files, key=lambda item: item.source_path):
        can_reuse = file.document_id in changes.unchanged and not changes.processing_changed
        if can_reuse:
            prepared.records.append(previous_documents[file.document_id])
            prepared.reused_ids.append(file.document_id)
            continue
        try:
            document = loader(file)
        except (ValueError, OSError) as error:
            prepared.errors.append(IngestionError(source_path=file.source_path, stage="load", message=str(error)))
            continue
        try:
            record = chunk_document(document, config)
        except ValueError as error:
            prepared.errors.append(IngestionError(source_path=file.source_path, stage="chunk", message=str(error)))
            continue
        prepared.records.append(record)
        prepared.loaded_ids.append(file.document_id)
    return prepared


def _blocked_plan(errors: tuple[IngestionError, ...], prepared: _PreparedDocuments | None = None) -> IngestionPlan:
    """A blocked plan has no candidate and no actionable changes."""
    if prepared is None:
        return IngestionPlan(status="blocked", changes=DocumentChanges(), errors=errors)
    return IngestionPlan(status="blocked", changes=DocumentChanges(), errors=errors,
                         loaded_document_ids=tuple(prepared.loaded_ids),
                         reused_document_ids=tuple(prepared.reused_ids))


def plan_ingestion(snapshot: CorpusSnapshot, config: ProcessingConfig, previous: Manifest | None = None,
                   *, loader: DocumentLoader = load_document) -> IngestionPlan:
    """Prepare the complete candidate document set. Nothing is written or published here.

    Returns a plan with status "ready_candidate", or "blocked" with the errors when any file failed:
    a partial candidate would silently drop documents, so one error blocks the whole plan.
    """
    # 1. Refuse to plan from an incomplete scan (it could make readable files look deleted).
    if not snapshot.complete:
        errors = snapshot.errors
        if not errors:
            errors = (IngestionError(source_path=".", stage="discovery", message="Incomplete document snapshot"),)
        return _blocked_plan(errors)
    # 2. Classify every file as new, modified, unchanged or deleted against the published manifest.
    try:
        previous = validate_previous(previous, snapshot)
        changes = detect_document_changes(previous, snapshot, config)
    except ValueError as error:
        return _blocked_plan((IngestionError(source_path="previous_manifest", stage="load", message=str(error)),))

    # 3. Reuse unchanged documents; load and chunk the new and modified ones.
    previous_documents = _documents_by_id(previous)
    prepared = _prepare_documents(snapshot, changes, previous_documents, config, loader)
    if prepared.errors:
        return _blocked_plan(tuple(prepared.errors), prepared)

    # 4. The candidate manifest describes the complete next index; it is not published here.
    candidate = Manifest(corpus_id=snapshot.corpus_id, processing=config,
                         processing_fingerprint=config.fingerprint, documents=tuple(prepared.records))

    # 5. Compare occurrences (chunk IDs) and contents (content hashes) with the previous state.
    #    Content hashes shared by both states can reuse their cached embeddings.
    old_chunks = _chunks_by_id(list(previous_documents.values()))
    new_chunks = _chunks_by_id(prepared.records)
    old_contents = {chunk.content_hash for chunk in old_chunks.values()}
    new_contents = {chunk.content_hash for chunk in new_chunks.values()}

    metadata_updated = []
    for chunk_id in old_chunks.keys() & new_chunks.keys():
        if old_chunks[chunk_id].metadata != new_chunks[chunk_id].metadata:
            metadata_updated.append(chunk_id)

    updated_documents = []
    for record in prepared.records:
        document_id = record.metadata.document_id
        if document_id in previous_documents and record != previous_documents[document_id]:
            updated_documents.append(document_id)

    return IngestionPlan(
        status="ready_candidate",
        changes=changes,
        candidate_manifest=candidate,
        loaded_document_ids=tuple(prepared.loaded_ids),
        reused_document_ids=tuple(prepared.reused_ids),
        reusable_content_hashes=tuple(sorted(old_contents & new_contents)),
        new_content_hashes=tuple(sorted(new_contents - old_contents)),
        obsolete_chunk_ids=tuple(sorted(old_chunks.keys() - new_chunks.keys())),
        unreferenced_content_hashes=tuple(sorted(old_contents - new_contents)),
        metadata_updated_chunk_ids=tuple(sorted(metadata_updated)),
        updated_document_ids=tuple(sorted(updated_documents)),
    )
