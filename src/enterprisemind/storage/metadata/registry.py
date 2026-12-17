"""SQLite record of every index build ("generation") and of the one that is live.

Each build is stored as a new generation: building -> ready -> published (or failed). The chat
reads only the generation named by the single ``active_generation`` row. Publishing a new index
is one SQLite transaction that changes that row, so users see either the old index or the new
one, never a half-built mix. A failed build leaves the previous generation live.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import secrets
import sqlite3

from pydantic import BaseModel, ConfigDict

from enterprisemind.ingestion.models import Manifest
from enterprisemind.storage.metadata.sqlite_utils import StorageError, connect, utc_now

SCHEMA = """
CREATE TABLE IF NOT EXISTS generations (
    generation_id TEXT PRIMARY KEY,
    corpus_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('building', 'ready', 'failed')),
    collection_name TEXT NOT NULL UNIQUE,
    parent_generation_id TEXT,
    embedding_fingerprint TEXT NOT NULL,
    embedding_identity_json TEXT NOT NULL,
    processing_fingerprint TEXT NOT NULL,
    manifest_sha256 TEXT,
    manifest_json TEXT,
    document_count INTEGER,
    occurrence_count INTEGER,
    unique_content_count INTEGER,
    created_at TEXT NOT NULL,
    completed_at TEXT,
    published_at TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS active_generation (
    corpus_id TEXT PRIMARY KEY,
    generation_id TEXT NOT NULL REFERENCES generations(generation_id),
    previous_generation_id TEXT,
    published_at TEXT NOT NULL
);
"""


class PublicationConflictError(StorageError):
    """The active generation changed after this build read it; publication refused."""


class GenerationRecord(BaseModel):
    """Immutable view of one generation row (manifest JSON kept separately)."""

    model_config = ConfigDict(frozen=True)
    generation_id: str
    corpus_id: str
    status: str
    collection_name: str
    parent_generation_id: str | None
    embedding_fingerprint: str
    embedding_identity_json: str
    processing_fingerprint: str
    manifest_sha256: str | None
    document_count: int | None
    occurrence_count: int | None
    unique_content_count: int | None
    created_at: str
    completed_at: str | None
    published_at: str | None
    error: str | None


class ActiveGeneration(BaseModel):
    """A reader's pinned view: resolve once, then use only these artifacts."""

    model_config = ConfigDict(frozen=True)
    record: GenerationRecord
    manifest: Manifest


def new_generation_id() -> str:
    """Sortable UTC timestamp plus randomness; safe as part of a Chroma collection name."""
    return datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%S%f") + "-" + secrets.token_hex(4)


def manifest_digest(manifest_json: str) -> str:
    """SHA-256 of the stored manifest JSON; detects corrupt or edited metadata."""
    return hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()


class GenerationRegistry:
    """Generation metadata plus the single authoritative active pointer per corpus."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._connection = connect(path)
        try:
            self._connection.executescript(SCHEMA)
        except sqlite3.DatabaseError as error:
            raise StorageError(f"Generation registry schema error: {error}") from error

    def close(self) -> None:
        self._connection.close()

    # -- writer operations --------------------------------------------------------
    def create_building(self, *, corpus_id: str, collection_name: str, generation_id: str,
                        parent_generation_id: str | None, embedding_fingerprint: str,
                        embedding_identity_json: str, processing_fingerprint: str) -> None:
        """Record a staging build before touching Chroma, so crashes leave a visible trace."""
        self._connection.execute(
            "INSERT INTO generations (generation_id, corpus_id, status, collection_name, parent_generation_id, "
            "embedding_fingerprint, embedding_identity_json, processing_fingerprint, created_at) "
            "VALUES (?, ?, 'building', ?, ?, ?, ?, ?, ?)",
            (generation_id, corpus_id, collection_name, parent_generation_id, embedding_fingerprint,
             embedding_identity_json, processing_fingerprint, utc_now()))

    def mark_ready(self, generation_id: str, *, manifest: Manifest, unique_content_count: int) -> str:
        """Store the validated candidate manifest; still invisible until published."""
        manifest_json = manifest.model_dump_json()
        digest = manifest_digest(manifest_json)
        cursor = self._connection.execute(
            "UPDATE generations SET status='ready', manifest_json=?, manifest_sha256=?, document_count=?, "
            "occurrence_count=?, unique_content_count=?, completed_at=? WHERE generation_id=? AND status='building'",
            (manifest_json, digest, len(manifest.documents), len(manifest.all_chunks()),
             unique_content_count, utc_now(), generation_id))
        if cursor.rowcount != 1:
            raise StorageError(f"Generation {generation_id} is not in building state")
        return digest

    def mark_failed(self, generation_id: str, error: str) -> None:
        """Best-effort failure record; never touches the active pointer."""
        self._connection.execute(
            "UPDATE generations SET status='failed', error=?, completed_at=? WHERE generation_id=? AND status != 'failed'",
            (error[:2000], utc_now(), generation_id))

    def publish(self, generation_id: str, *, corpus_id: str, expected_active: str | None) -> None:
        """Make a ready generation live by switching the active pointer in one transaction.

        ``expected_active`` must still be the live generation; if another build published in the
        meantime, nothing changes and ``PublicationConflictError`` is raised. Any error rolls back.
        """
        connection = self._connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            current = self.active_generation_id(corpus_id)
            if current != expected_active:
                raise PublicationConflictError(
                    f"Active generation changed from {expected_active} to {current}; rebuild required")
            candidate = connection.execute(
                "SELECT status, corpus_id, manifest_sha256 FROM generations WHERE generation_id=?",
                (generation_id,)).fetchone()
            is_publishable = (candidate is not None
                              and candidate["status"] == "ready"
                              and candidate["corpus_id"] == corpus_id
                              and bool(candidate["manifest_sha256"]))
            if not is_publishable:
                raise StorageError(f"Generation {generation_id} is not a ready generation for {corpus_id}")
            published_at = utc_now()
            connection.execute("UPDATE generations SET published_at=? WHERE generation_id=?",
                               (published_at, generation_id))
            self._write_pointer(corpus_id, generation_id, current, published_at)
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise

    def _write_pointer(self, corpus_id: str, generation_id: str, previous: str | None, published_at: str) -> None:
        """Insert or replace the corpus's single active-pointer row."""
        self._connection.execute(
            "INSERT INTO active_generation (corpus_id, generation_id, previous_generation_id, published_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(corpus_id) DO UPDATE SET generation_id=excluded.generation_id, "
            "previous_generation_id=excluded.previous_generation_id, published_at=excluded.published_at",
            (corpus_id, generation_id, previous, published_at))

    def abandon_stale_builds(self, corpus_id: str) -> list[GenerationRecord]:
        """Mark builds left in 'building' by a crashed writer as failed (caller holds the writer lock)."""
        stale = []
        for record in self.list_generations(corpus_id):
            if record.status == "building":
                self.mark_failed(record.generation_id, "abandoned: writer did not finish (crash or interruption)")
                stale.append(record)
        return stale

    # -- reader operations ------------------------------------------------------------
    def active_generation_id(self, corpus_id: str) -> str | None:
        """The generation the pointer names, or None before the first publication."""
        row = self._connection.execute("SELECT generation_id FROM active_generation WHERE corpus_id=?",
                                       (corpus_id,)).fetchone()
        return row["generation_id"] if row else None

    def resolve_active(self, corpus_id: str) -> ActiveGeneration | None:
        """Read pointer and generation in one read transaction and verify the manifest digest.

        The returned manifest is marked ``published`` because the pointer, and only the
        pointer, establishes publication.
        """
        connection = self._connection
        connection.execute("BEGIN")
        try:
            row = connection.execute(
                "SELECT g.* FROM active_generation a "
                "JOIN generations g ON g.generation_id = a.generation_id WHERE a.corpus_id=?", (corpus_id,)).fetchone()
        finally:
            connection.execute("COMMIT")
        if row is None:
            return None
        if row["status"] != "ready" or not row["manifest_json"]:
            raise StorageError(f"Active generation {row['generation_id']} is not a ready generation")
        if manifest_digest(row["manifest_json"]) != row["manifest_sha256"]:
            raise StorageError(f"Active generation {row['generation_id']} manifest digest mismatch (corrupt metadata)")
        try:
            candidate = Manifest.model_validate_json(row["manifest_json"])
        except ValueError as error:
            raise StorageError(f"Active generation manifest is invalid: {error}") from error
        manifest = candidate.model_copy(update={"publication_state": "published"})
        return ActiveGeneration(record=self._record(row), manifest=manifest)

    def get(self, generation_id: str) -> GenerationRecord | None:
        row = self._connection.execute("SELECT * FROM generations WHERE generation_id=?", (generation_id,)).fetchone()
        if row is None:
            return None
        return self._record(row)

    def list_generations(self, corpus_id: str) -> list[GenerationRecord]:
        rows = self._connection.execute(
            "SELECT * FROM generations WHERE corpus_id=? ORDER BY created_at, generation_id", (corpus_id,)).fetchall()
        return [self._record(row) for row in rows]

    @staticmethod
    def _record(row: sqlite3.Row) -> GenerationRecord:
        """Copy the row's columns that GenerationRecord declares (manifest_json is left out)."""
        values = {}
        for field_name in GenerationRecord.model_fields:
            values[field_name] = row[field_name]
        return GenerationRecord(**values)
