"""SQLite cache of chunk embeddings, so unchanged text is never embedded twice.

Key: (content hash of the chunk text, embedding fingerprint). The fingerprint is a hash of the
embedding model name, its installed digest, the vector size, the text prefixes and the
preprocessing version. A vector is
reused only when both parts match, so a vector from another model is never mixed into the index.
Cached vectors are checked (size, finite numbers, not all zero) every time they are read.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import sqlite3
import struct

from enterprisemind.embeddings.base import EmbeddingIdentity
from enterprisemind.storage.metadata.sqlite_utils import StorageError, connect, utc_now

# Stay well below SQLite's limit on bound variables in one statement.
LOOKUP_BATCH_SIZE = 500

SCHEMA = """
CREATE TABLE IF NOT EXISTS embedding_identities (
    fingerprint TEXT PRIMARY KEY CHECK (length(fingerprint) = 64),
    identity_json TEXT NOT NULL,
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embedding_cache (
    content_hash TEXT NOT NULL CHECK (length(content_hash) = 64),
    fingerprint TEXT NOT NULL REFERENCES embedding_identities(fingerprint),
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    vector BLOB NOT NULL,
    vector_sha256 TEXT NOT NULL CHECK (length(vector_sha256) = 64),
    created_at TEXT NOT NULL,
    PRIMARY KEY (content_hash, fingerprint)
);
"""


def encode_vector(vector: list[float]) -> bytes:
    """Little-endian float64: the exact values the provider returned."""
    return struct.pack(f"<{len(vector)}d", *vector)


def decode_vector(blob: bytes, dimensions: int) -> list[float]:
    """Inverse of :func:`encode_vector`; refuses a blob of the wrong length."""
    if len(blob) != dimensions * 8:
        raise ValueError(f"Vector blob has {len(blob)} bytes; expected {dimensions * 8}")
    return list(struct.unpack(f"<{dimensions}d", blob))


def _is_usable(vector: list[float]) -> bool:
    """Finite values and not all zero (cosine similarity needs a non-zero vector)."""
    for value in vector:
        if not math.isfinite(value):
            return False
    return any(vector)


def _verified_vector(row: sqlite3.Row, dimensions: int) -> list[float]:
    """Decode a cached row, raising ValueError if anything about it is wrong."""
    if row["dimensions"] != dimensions:
        raise ValueError("dimension mismatch")
    if hashlib.sha256(row["vector"]).hexdigest() != row["vector_sha256"]:
        raise ValueError("vector checksum mismatch")
    vector = decode_vector(row["vector"], dimensions)
    if not _is_usable(vector):
        raise ValueError("non-finite or zero vector")
    return vector


@dataclass
class CacheLookup:
    """Result of one lookup: validated hits, misses and rejected corrupt entries."""

    hits: dict[str, list[float]] = field(default_factory=dict)
    misses: list[str] = field(default_factory=list)
    corrupt: list[str] = field(default_factory=list)


class EmbeddingCache:
    """Add-only cache: entries are never changed, so a reader never sees a half-written vector."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._connection = connect(path)
        try:
            self._connection.executescript(SCHEMA)
        except sqlite3.DatabaseError as error:
            raise StorageError(f"Embedding cache schema error: {error}") from error

    def close(self) -> None:
        self._connection.close()

    def register_identity(self, identity: EmbeddingIdentity) -> None:
        """Record the full identity JSON once, so every fingerprint is explainable later."""
        self._connection.execute(
            "INSERT OR IGNORE INTO embedding_identities VALUES (?, ?, ?, ?)",
            (identity.fingerprint, identity.model_dump_json(), identity.dimensions, utc_now()))

    def _fetch_rows(self, content_hashes: list[str], fingerprint: str) -> dict[str, sqlite3.Row]:
        """Load cached rows for this fingerprint, in batches of LOOKUP_BATCH_SIZE hashes."""
        rows: dict[str, sqlite3.Row] = {}
        for start in range(0, len(content_hashes), LOOKUP_BATCH_SIZE):
            batch = content_hashes[start:start + LOOKUP_BATCH_SIZE]
            placeholders = ",".join("?" * len(batch))
            query = ("SELECT content_hash, dimensions, vector, vector_sha256 FROM embedding_cache "
                     f"WHERE fingerprint = ? AND content_hash IN ({placeholders})")
            for row in self._connection.execute(query, (fingerprint, *batch)):
                rows[row["content_hash"]] = row
        return rows

    def lookup(self, content_hashes: Iterable[str], identity: EmbeddingIdentity) -> CacheLookup:
        """Return only entries for this exact fingerprint whose bytes and values verify.

        A corrupt entry is reported and treated as a miss, so it is re-embedded.
        """
        result = CacheLookup()
        wanted = sorted(set(content_hashes))
        rows = self._fetch_rows(wanted, identity.fingerprint)
        for content_hash in wanted:
            row = rows.get(content_hash)
            if row is None:
                result.misses.append(content_hash)
                continue
            try:
                vector = _verified_vector(row, identity.dimensions)
            except (ValueError, struct.error):
                result.corrupt.append(content_hash)
                result.misses.append(content_hash)
                continue
            result.hits[content_hash] = vector
        return result

    def store(self, vectors: Mapping[str, list[float]], identity: EmbeddingIdentity) -> int:
        """Persist validated vectors in one transaction; replaces corrupt entries."""
        if not vectors:
            return 0
        now = utc_now()
        rows = []
        for content_hash, vector in vectors.items():
            if len(vector) != identity.dimensions or not _is_usable(vector):
                raise ValueError(f"Refusing to cache invalid vector for {content_hash[:12]}")
            blob = encode_vector(vector)
            checksum = hashlib.sha256(blob).hexdigest()
            rows.append((content_hash, identity.fingerprint, identity.dimensions, blob, checksum, now))
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            self.register_identity(identity)
            self._connection.executemany("INSERT OR REPLACE INTO embedding_cache VALUES (?, ?, ?, ?, ?, ?)", rows)
            self._connection.execute("COMMIT")
        except Exception:
            self._connection.execute("ROLLBACK")
            raise
        return len(rows)

    def statistics(self) -> dict[str, int]:
        """Entry count and number of distinct embedding identities."""
        row = self._connection.execute(
            "SELECT COUNT(*) AS entries, COUNT(DISTINCT fingerprint) AS fingerprints FROM embedding_cache").fetchone()
        return {"entries": row["entries"], "fingerprints": row["fingerprints"]}
