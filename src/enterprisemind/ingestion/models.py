"""Data passed between the ingestion steps, from captured file bytes to the planned index.

Every model is immutable and rejects unknown fields, so a value cannot be changed or mistyped
after it has been checked. Source provenance (file, section, page) travels with every chunk so
that answers can cite it later.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from enterprisemind.core.config import ProcessingConfig
from enterprisemind.ingestion.processing.hashing import chunk_identity, content_identity, document_identity, normalize_source_path, sha256_bytes


class FrozenModel(BaseModel):
    """Immutable and strict: unknown fields are rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# One problem with one file (or the whole folder) at a named ingestion stage.
class IngestionError(FrozenModel):
    source_path: str
    stage: Literal["discovery", "read", "load", "chunk"]
    message: str


class FileSnapshot(FrozenModel):
    """Original bytes captured once, so the file hash describes loaded content."""

    source_path: str
    content: bytes = Field(repr=False, exclude=True)

    @model_validator(mode="after")
    def valid_path(self) -> FileSnapshot:
        if self.source_path != normalize_source_path(self.source_path):
            raise ValueError("Snapshot path must already be normalized")
        return self

    @property
    def document_id(self) -> str:
        return document_identity(self.source_path)

    @property
    def file_hash(self) -> str:
        return sha256_bytes(self.content)


# Every file captured in one scan; ``complete`` is False when any file or folder could not be read.
class CorpusSnapshot(FrozenModel):
    corpus_id: str
    files: tuple[FileSnapshot, ...] = ()
    errors: tuple[IngestionError, ...] = ()
    complete: bool = True

    @model_validator(mode="after")
    def unique_paths(self) -> CorpusSnapshot:
        unique_paths = {file.source_path for file in self.files}
        if len(unique_paths) != len(self.files):
            raise ValueError("Duplicate normalized source paths")
        if self.errors and self.complete:
            raise ValueError("A snapshot with errors cannot be complete")
        return self


# Provenance of one source file: path, type, file hash and, when present, policy ID and version.
class SourceMetadata(FrozenModel):
    document_id: str
    source_path: str
    source_filename: str
    file_type: Literal["pdf", "docx", "txt"]
    file_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    policy_id: str | None = None
    document_version: str | None = None

    @model_validator(mode="after")
    def valid_source(self) -> SourceMetadata:
        normalized = normalize_source_path(self.source_path)
        if normalized != self.source_path or self.document_id != document_identity(normalized):
            raise ValueError("Invalid document identity")
        expected_filename = normalized.rsplit("/", 1)[-1]
        has_matching_extension = normalized.lower().endswith("." + self.file_type)
        if self.source_filename != expected_filename or not has_matching_extension:
            raise ValueError("Inconsistent filename or file type")
        return self


# One section of a document: its text, heading and (for PDFs) real page number.
class Section(FrozenModel):
    text: str
    section_index: int = Field(ge=0)
    section_id: str | None = None
    section_heading: str | None = None
    page_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def meaningful_section(self) -> Section:
        if not self.text.strip() and not self.section_heading:
            raise ValueError("Section needs text or a meaningful heading")
        return self


# One parsed file: its provenance plus its sections in reading order.
class LoadedDocument(FrozenModel):
    metadata: SourceMetadata
    sections: tuple[Section, ...]


# Provenance of one chunk: the file's metadata plus its section and position in that section.
class ChunkMetadata(SourceMetadata):
    section_index: int = Field(ge=0)
    piece_index: int = Field(ge=0)
    section_id: str | None = None
    section_heading: str | None = None
    page_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def valid_page(self) -> ChunkMetadata:
        if self.file_type != "pdf" and self.page_number is not None:
            raise ValueError("DOCX/TXT page numbers are unavailable")
        return self


# The unit that is embedded, searched and cited: text, content hash, occurrence ID and provenance.
class Chunk(FrozenModel):
    text: str = Field(min_length=1)
    content_hash: str
    chunk_id: str
    metadata: ChunkMetadata

    @model_validator(mode="after")
    def valid_hashes(self) -> Chunk:
        if self.content_hash != content_identity(self.text):
            raise ValueError("Chunk content hash mismatch")
        expected = chunk_identity(self.metadata.document_id, self.metadata.section_index,
                                  self.metadata.piece_index, self.content_hash)
        if self.chunk_id != expected:
            raise ValueError("Chunk occurrence identity mismatch")
        return self


# One document's chunks, as stored in the manifest of an index generation.
class DocumentRecord(FrozenModel):
    metadata: SourceMetadata
    chunks: tuple[Chunk, ...]

    @model_validator(mode="after")
    def valid_chunks(self) -> DocumentRecord:
        unique_chunk_ids = {chunk.chunk_id for chunk in self.chunks}
        if not self.chunks or len(unique_chunk_ids) != len(self.chunks):
            raise ValueError("A document needs nonempty, unique chunk occurrences")
        source_fields = self.metadata.model_dump()
        for chunk in self.chunks:
            for field_name, source_value in source_fields.items():
                if getattr(chunk.metadata, field_name) != source_value:
                    raise ValueError("Chunk/source metadata mismatch")
        return self


class Manifest(FrozenModel):
    """Candidate by default; only downstream storage may publish real state."""

    schema_version: Literal[1] = 1
    publication_state: Literal["candidate", "published"] = "candidate"
    corpus_id: str
    processing: ProcessingConfig
    processing_fingerprint: str
    documents: tuple[DocumentRecord, ...]

    @model_validator(mode="after")
    def valid_manifest(self) -> Manifest:
        if self.processing_fingerprint != self.processing.fingerprint:
            raise ValueError("Manifest processing fingerprint mismatch")
        identities = [document.metadata.document_id for document in self.documents]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate manifest source identities")
        for chunk in self.all_chunks():
            if len(chunk.text) > self.processing.chunk_size:
                raise ValueError("Manifest chunk exceeds configured size")
        return self

    def all_chunks(self) -> list[Chunk]:
        """Every chunk occurrence, in document order then chunk order."""
        chunks: list[Chunk] = []
        for document in self.documents:
            chunks.extend(document.chunks)
        return chunks


CHANGE_CATEGORIES = ("new", "modified", "unchanged", "deleted", "reprocess")


# Document IDs grouped by what happened since the last published index.
class DocumentChanges(FrozenModel):
    new: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    reprocess: tuple[str, ...] = ()
    processing_changed: bool = False

    def counts(self) -> dict[str, int]:
        """Number of documents in each change category."""
        counts = {}
        for category in CHANGE_CATEGORIES:
            counts[category] = len(getattr(self, category))
        return counts


class IngestionPlan(FrozenModel):
    """An error blocks the entire candidate; no partial deletions are actionable."""

    status: Literal["ready_candidate", "blocked"]
    changes: DocumentChanges
    candidate_manifest: Manifest | None = None
    errors: tuple[IngestionError, ...] = ()
    loaded_document_ids: tuple[str, ...] = ()
    reused_document_ids: tuple[str, ...] = ()
    reusable_content_hashes: tuple[str, ...] = ()
    new_content_hashes: tuple[str, ...] = ()
    obsolete_chunk_ids: tuple[str, ...] = ()
    unreferenced_content_hashes: tuple[str, ...] = ()
    metadata_updated_chunk_ids: tuple[str, ...] = ()
    updated_document_ids: tuple[str, ...] = ()
    embeddings_generated: Literal[0] = 0

    @model_validator(mode="after")
    def candidate_boundary(self) -> IngestionPlan:
        if self.status == "blocked" and self.candidate_manifest is not None:
            raise ValueError("Blocked plans cannot contain a candidate manifest")
        if self.status == "ready_candidate" and (self.candidate_manifest is None or self.errors):
            raise ValueError("Ready plans require a complete, error-free candidate")
        if self.candidate_manifest and self.candidate_manifest.publication_state != "candidate":
            raise ValueError("A planner cannot produce published state")
        return self

    def summary(self) -> dict[str, object]:
        """Report content requirements without claiming any embeddings exist."""
        document_count = None
        chunk_count = None
        if self.candidate_manifest is not None:
            document_count = len(self.candidate_manifest.documents)
            chunk_count = len(self.candidate_manifest.all_chunks())
        return {
            "status": self.status,
            "publication_state": "not_published",
            "document_count": document_count,
            "chunk_count": chunk_count,
            "changes": self.changes.model_dump(mode="json"),
            "change_counts": self.changes.counts(),
            "loaded_documents": len(self.loaded_document_ids),
            "reused_documents": len(self.reused_document_ids),
            "reusable_unique_contents": len(self.reusable_content_hashes),
            "new_unique_contents_requiring_embeddings": len(self.new_content_hashes),
            "obsolete_chunk_occurrences": len(self.obsolete_chunk_ids),
            "unreferenced_contents": len(self.unreferenced_content_hashes),
            "metadata_updated_occurrences": len(self.metadata_updated_chunk_ids),
            "errors": [error.model_dump() for error in self.errors],
            "embeddings_generated": 0,
            "reuse_note": "Content reuse candidates only; Module 3 must verify embedding model/configuration cache compatibility.",
        }
