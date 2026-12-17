"""Find the supported source files and read each one exactly once.

Files are found in a fixed (sorted) order, so two runs over the same folder give the same result.
If any file or folder cannot be read, the scan is marked incomplete. An incomplete scan is never
used to decide that a document was deleted, so a temporary read error cannot remove documents.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat

from enterprisemind.ingestion.processing.hashing import normalize_source_path
from enterprisemind.ingestion.models import CorpusSnapshot, FileSnapshot, IngestionError

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
EXCLUDED_DIRECTORIES = {"evaluation", "evaluations", "held_out", "reference_answers", "ground_truth"}
EXCLUDED_STEMS = ("test_dataset", "development_dataset", "reference_answer", "ground_truth", "evaluation")
EXCLUDED_FILENAMES = {"answers.txt", "answers.pdf", "answers.docx"}
HIDDEN_OR_LOCK_PREFIXES = (".", "~", "#")
BACKUP_SUFFIXES = ("~", ".tmp", ".bak", ".swp")
SKIPPED_ATTRIBUTES = stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_REPARSE_POINT


def excluded_name(name: str) -> bool:
    """Ignore hidden, Office lock, editor backup and labelled evaluation files."""
    lower = name.casefold()
    if lower.startswith(HIDDEN_OR_LOCK_PREFIXES):
        return True
    if lower.endswith(BACKUP_SUFFIXES):
        return True
    if lower in EXCLUDED_DIRECTORIES or lower in EXCLUDED_FILENAMES:
        return True
    return lower.startswith(EXCLUDED_STEMS)


def _relative_identity(path: Path, root: Path) -> str:
    return normalize_source_path(path.relative_to(root).as_posix())


def _validated_root(root: Path, protected_roots: tuple[Path, ...]) -> Path:
    """Resolve the document root and refuse evaluation data or overlapping roots."""
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Document root is not a directory")
    for part in root.parts:
        if part.casefold() in EXCLUDED_DIRECTORIES:
            raise ValueError("Evaluation/reference directories cannot be ingestion roots")
    for protected in protected_roots:
        protected = protected.resolve()
        if root.is_relative_to(protected) or protected.is_relative_to(root):
            raise ValueError("Document root overlaps protected evaluation data")
    return root


def _scan_directory(directory: Path, root: Path, found: list[Path], errors: list[IngestionError]) -> None:
    """Recursively collect supported files in sorted order, recording every failure."""
    try:
        with os.scandir(directory) as iterator:
            entries = sorted(iterator, key=lambda entry: (entry.name.casefold(), entry.name))
    except OSError as error:
        errors.append(IngestionError(source_path=directory.relative_to(root).as_posix(),
                                     stage="discovery", message=str(error)))
        return

    for entry in entries:
        if excluded_name(entry.name):
            continue
        entry_path = Path(entry.path)
        relative = _relative_identity(entry_path, root)
        try:
            info = entry.stat(follow_symlinks=False)
            attributes = getattr(info, "st_file_attributes", 0)
            # Do not follow symlinks, Windows junctions or other reparse points.
            if entry.is_symlink() or attributes & SKIPPED_ATTRIBUTES:
                continue
            if entry.is_dir(follow_symlinks=False):
                _scan_directory(entry_path, root, found, errors)
            elif entry.is_file(follow_symlinks=False) and entry_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(entry_path)
        except OSError as error:
            errors.append(IngestionError(source_path=relative, stage="discovery", message=str(error)))


def discover_supported_documents(
    root: Path, *, protected_roots: tuple[Path, ...] = ()
) -> tuple[tuple[Path, ...], tuple[IngestionError, ...]]:
    """List supported files under the document folder. Any read error marks the scan incomplete."""
    try:
        root = _validated_root(root, protected_roots)
    except (OSError, ValueError) as error:
        return (), (IngestionError(source_path=".", stage="discovery", message=str(error)),)

    found: list[Path] = []
    errors: list[IngestionError] = []
    _scan_directory(root, root, found, errors)
    found.sort(key=lambda path: _relative_identity(path, root))

    identities = [_relative_identity(path, root) for path in found]
    if len(set(identities)) != len(identities):
        errors.append(IngestionError(source_path=".", stage="discovery", message="Normalized source identity collision"))
    return tuple(found), tuple(errors)


def _read_stable_bytes(path: Path) -> bytes:
    """Read a file once and refuse it if size, mtime or inode changed during the read."""
    before = path.stat()
    content = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise OSError("File changed while capturing snapshot; retry ingestion")
    return content


def capture_document_snapshot(root: Path, *, corpus_id: str = "nexacore-documents-v1",
                              protected_roots: tuple[Path, ...] = ()) -> CorpusSnapshot:
    """Read every file's bytes once, so later steps work only on this in-memory copy."""
    # 1. Find the supported files (sorted, so every run sees them in the same order).
    files, discovery_errors = discover_supported_documents(root, protected_roots=protected_roots)
    errors = list(discovery_errors)
    # 2. Read each file once; later steps hash and parse this copy, never the file on disk.
    snapshots = []
    resolved_root = root.resolve()
    for path in files:
        relative = _relative_identity(path, resolved_root)
        try:
            content = _read_stable_bytes(path)
        except OSError as error:
            errors.append(IngestionError(source_path=relative, stage="read", message=str(error)))
            continue
        snapshots.append(FileSnapshot(source_path=relative, content=content))

    # A collision must not be passed through to a misleading partial snapshot.
    unique_paths = {snapshot.source_path for snapshot in snapshots}
    if len(unique_paths) != len(snapshots):
        snapshots = []
    return CorpusSnapshot(corpus_id=corpus_id, files=tuple(snapshots), errors=tuple(errors), complete=not errors)
