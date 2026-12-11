"""Separate source, content and occurrence identities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import unicodedata
from typing import Any


def normalize_source_path(value: str) -> str:
    """Return a case-preserving NFC POSIX relative path, rejecting traversal."""
    value = unicodedata.normalize("NFC", value.replace("\\", "/"))
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ":" in value or ".." in path.parts:
        raise ValueError("Source identity must be a relative path without traversal")
    result = path.as_posix()
    if result == ".":
        raise ValueError("Source identity cannot be empty")
    return result


def sha256_bytes(content: bytes) -> str:
    """Hash original bytes without decoding or normalization."""
    return hashlib.sha256(content).hexdigest()


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 incrementally; propagate read failures to the scanner."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def hash_structure(value: Any) -> str:
    """Hash a stable JSON representation for fingerprints and occurrence IDs."""
    canonical_json = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(canonical_json.encode("utf-8"))


def document_identity(source_path: str) -> str:
    """Identify a source by normalized relative path rather than its content."""
    return sha256_bytes(normalize_source_path(source_path).encode("utf-8"))


def content_identity(text: str) -> str:
    """Hash canonical UTF-8 chunk text, retaining case, punctuation and headings."""
    return sha256_bytes(text.encode("utf-8"))


def chunk_identity(document_id: str, section_index: int, piece_index: int, content_hash: str) -> str:
    """Identify one occurrence, including repeated content in the same source."""
    return hash_structure([document_id, section_index, piece_index, content_hash])
