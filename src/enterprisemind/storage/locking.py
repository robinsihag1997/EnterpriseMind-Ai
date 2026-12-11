"""Single-writer coordination using the established ``filelock`` package.

``filelock`` takes an operating-system lock on the lock file (``msvcrt.locking`` on
Windows, ``fcntl.flock`` on POSIX). The OS releases it when the holding process
exits or crashes, so a stale lock file never blocks later writers.
``fallback_to_soft=False`` refuses the file-existence fallback, which a crash
could leave behind. Acquisition is non-blocking: a second writer fails fast.
"""

from __future__ import annotations

from pathlib import Path
from types import TracebackType

from filelock import FileLock, Timeout

from .sqlite_utils import StorageError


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
