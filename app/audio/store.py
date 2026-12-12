"""RecordingStore — the single source of truth for on-disk recordings.

All ``whispertyper_recording_*.wav`` listing goes through this class, with one
consistent ordering (newest by modification time first).

Single responsibility: locate / enumerate / prune recording files. No Qt, no audio.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from collections import Counter
from datetime import datetime
from typing import List, Optional
from uuid import uuid4


class RecordingStore:
    """Locates, lists and prunes WhisperTyper recording files in a directory."""

    PREFIX = "whispertyper_recording_"
    SUFFIX = ".wav"

    def __init__(self, directory: Optional[str] = None) -> None:
        """Bind the store to a directory (defaults to the system temp dir)."""
        self._readers: Counter[str] = Counter()
        self._dir = directory or tempfile.gettempdir()

    @property
    def directory(self) -> str:
        """Directory the recordings live in."""
        return self._dir

    def new_path(self, when: Optional[datetime] = None) -> str:
        """Build a path for a new recording, unique even for simultaneous takes."""
        stamp = (when or datetime.now()).strftime("%Y%m%d_%H%M%S")
        return os.path.join(self._dir, f"{self.PREFIX}{stamp}_{uuid4().hex}{self.SUFFIX}")

    def owns(self, path: str) -> bool:
        """True if ``path`` names a recording of this store; a pure path check without a directory scan."""
        directory, name = os.path.split(os.path.abspath(path))
        return (
            os.path.normcase(directory) == os.path.normcase(os.path.abspath(self._dir))
            and name.startswith(self.PREFIX)
            and name.endswith(self.SUFFIX)
        )

    def retain(self, path: str) -> None:
        """Pin a source on the controller thread until all its consumers finish."""
        self._readers[os.path.normcase(os.path.abspath(path))] += 1

    def release(self, path: str) -> None:
        """Drop one source reference after its last read."""
        key = os.path.normcase(os.path.abspath(path))
        self._readers[key] -= 1
        if self._readers[key] <= 0:
            del self._readers[key]

    def _snapshot(self, *, include_partial: bool = False) -> list[tuple[float, str]]:
        """Gather each modification time once from the directory enumeration."""
        items = []
        try:
            with os.scandir(self._dir) as entries:
                for entry in entries:
                    suffixes = (self.SUFFIX, self.SUFFIX + ".part") if include_partial else (self.SUFFIX,)
                    if entry.name.startswith(self.PREFIX) and entry.name.endswith(suffixes):
                        try:
                            if entry.is_file(follow_symlinks=False):
                                items.append((entry.stat().st_mtime, entry.path))
                        except OSError:
                            continue
        except OSError:
            return []
        return sorted(items, reverse=True)

    def list(self) -> List[str]:
        """List retained recordings newest first."""
        return [path for _, path in self._snapshot()]

    def latest(self) -> Optional[str]:
        """Return the newest recording path, or None if there is none."""
        items = self.list()
        return items[0] if items else None

    def exists(self) -> bool:
        """True if at least one recording is present."""
        return self.latest() is not None

    def prune(self, max_age_seconds: float, keep_newest: bool = True) -> None:
        """Delete recordings older than ``max_age_seconds``; the newest one stays if ``keep_newest``."""
        now = time.time()
        for modified, path in self._snapshot(include_partial=True):
            if keep_newest and path.endswith(self.SUFFIX):
                keep_newest = False
                continue
            if now - modified > max_age_seconds:
                self._remove(path)

    def cleanup_all(self) -> None:
        """Delete all recordings (used on startup)."""
        for _, path in self._snapshot(include_partial=True):
            self._remove(path)

    def _remove(self, path: str) -> None:
        if self._readers[os.path.normcase(os.path.abspath(path.removesuffix(".part")))]:
            return
        try:
            os.remove(path)
        except OSError as e:
            logging.warning(f"Could not delete old recording {os.path.basename(path)}: {e}")
