"""One place for how SQLite connections are opened, so every metadata database behaves the same."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3


class StorageError(RuntimeError):
    """A local database or index artifact is missing, corrupt or inconsistent."""


def utc_now() -> str:
    """ISO-8601 UTC timestamp stored in metadata rows."""
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path) -> sqlite3.Connection:
    """Open SQLite with explicit transactions, WAL and FULL synchronous durability.

    ``isolation_level=None`` disables Python's implicit transactions so callers use
    explicit ``BEGIN IMMEDIATE`` / ``COMMIT`` boundaries.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        connection = sqlite3.connect(path, timeout=10.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection
    except sqlite3.DatabaseError as error:
        raise StorageError(f"Cannot open SQLite database {path.name}: {error}") from error
