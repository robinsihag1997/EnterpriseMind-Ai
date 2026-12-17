"""Allow only one index writer at a time, using the ``filelock`` package.

The operating system releases the lock automatically if the writing process crashes, so a crash
never leaves the index locked. Readers (the chat) never take this lock.
"""

from __future__ import annotations

from pathlib import Path
from types import TracebackType

from filelock import FileLock, Timeout

from enterprisemind.storage.metadata.sqlite_utils import StorageError


class WriterBusyError(StorageError):
    """Another index writer currently holds the lock."""


class WriterLock:
    """Context manager guarding index builds and publication (readers never take it)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = FileLock(path, blocking=False, fallback_to_soft=False)

    def __enter__(self) -> WriterLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._lock.acquire()
        except Timeout as error:
            raise WriterBusyError(f"Another index writer holds {self.path.name}; retry after it finishes") from error
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self._lock.release()
