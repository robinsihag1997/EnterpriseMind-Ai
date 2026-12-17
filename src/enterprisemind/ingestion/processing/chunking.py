"""Split each document section into chunks that fit the configured size.

A chunk is the unit that is embedded, searched and cited. Each section is chunked separately,
so a chunk never mixes two sections. A section that fits (800 characters by default) stays whole;
a longer one is split at paragraph, line, sentence and then word boundaries, with 100 characters
of overlap so a sentence cut at a boundary still appears whole in one of the two chunks.
Every chunk starts with its section heading, so it still makes sense when read alone.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from enterprisemind.core.config import ProcessingConfig
from enterprisemind.ingestion.processing.hashing import chunk_identity, content_identity
from enterprisemind.ingestion.documents.loading import normalize_text
from enterprisemind.ingestion.models import Chunk, ChunkMetadata, DocumentRecord, LoadedDocument, Section

# Prefer paragraph, then line, then sentence, then word boundaries.
SPLIT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _heading_prefix(section: Section) -> str:
    """'S2 Leave Carry-Forward' followed by a blank line, or empty without a heading."""
    heading_parts = []
    if section.section_id:
        heading_parts.append(section.section_id)
    if section.section_heading:
        heading_parts.append(section.section_heading)
    if not heading_parts:
        return ""
    return " ".join(heading_parts) + "\n\n"


def _split_body(prefix: str, body: str, config: ProcessingConfig) -> list[str]:
    """Keep a section whole when it fits; otherwise split the body in the space left after the heading."""
    if len(prefix) + len(body) <= config.chunk_size:
        return [body]
    body_budget = config.chunk_size - len(prefix)
    if body_budget <= config.chunk_overlap:
        raise ValueError("Section heading leaves insufficient space for configured overlap; increase chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=body_budget,
        chunk_overlap=config.chunk_overlap,
        separators=SPLIT_SEPARATORS,
        keep_separator="end",
        strip_whitespace=False,
    )
    return splitter.split_text(body)


def _make_chunk(document: LoadedDocument, section: Section, piece_index: int, text: str) -> Chunk:
    """Attach full source and section provenance to one chunk occurrence."""
    content_hash = content_identity(text)
    metadata = ChunkMetadata(
        **document.metadata.model_dump(),
        **section.model_dump(exclude={"text"}),
        piece_index=piece_index,
    )
    chunk_id = chunk_identity(metadata.document_id, metadata.section_index, piece_index, content_hash)
    return Chunk(text=text, content_hash=content_hash, chunk_id=chunk_id, metadata=metadata)


def chunk_document(document: LoadedDocument, config: ProcessingConfig) -> DocumentRecord:
    """Chunk every section of one document; the heading is repeated at the start of each piece."""
    chunks = []
    for section in document.sections:
        prefix = _heading_prefix(section)
        body = normalize_text(section.text)
        pieces = _split_body(prefix, body, config)
        for piece_index, piece in enumerate(pieces):
            text = normalize_text(prefix + piece)
            if not text:
                continue
            chunks.append(_make_chunk(document, section, piece_index, text))
    return DocumentRecord(metadata=document.metadata, chunks=tuple(chunks))
