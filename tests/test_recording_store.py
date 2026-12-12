"""Tests for app/audio/store.py (RecordingStore)."""

from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path

import pytest

from app.audio.store import RecordingStore


@pytest.fixture
def store(tmp_path: Path) -> RecordingStore:
    return RecordingStore(str(tmp_path))


def create_recording(store: RecordingStore, when: datetime, mtime: float) -> str:
    path = store.new_path(when)
    with open(path, "wb") as f:
        f.write(b"RIFF")
    os.utime(path, (mtime, mtime))
    return path


class TestRecordingStore:
    def test_owns_recognizes_own_recordings_without_listing(self, store: RecordingStore, tmp_path: Path):
        assert store.owns(store.new_path(datetime(2026, 1, 2, 3, 4, 5)))
        assert not store.owns(str(tmp_path / "whispertyper_recording_x.mp3"))
        assert not store.owns(str(tmp_path / "other.wav"))
        assert not store.owns(str(tmp_path / "sub" / "whispertyper_recording_x.wav"))

    def test_empty_directory(self, store: RecordingStore):
        assert store.list() == []
        assert store.latest() is None
        assert store.exists() is False

    def test_list_is_sorted_newest_first_by_mtime(self, store: RecordingStore):
        now = time.time()
        old = create_recording(store, datetime(2026, 1, 1, 10, 0, 0), now - 100)
        new = create_recording(store, datetime(2026, 1, 1, 9, 0, 0), now)  # older name, newer mtime
        assert store.list() == [new, old]
        assert store.latest() == new

    def test_unrelated_files_are_ignored(self, store: RecordingStore, tmp_path: Path):
        (tmp_path / "other.wav").write_bytes(b"x")
        (tmp_path / "whispertyper_recording_x.txt").write_bytes(b"x")
        assert store.list() == []

    def test_prune_zero_keeps_only_newest(self, store: RecordingStore):
        now = time.time()
        create_recording(store, datetime(2026, 1, 1, 10, 0, 0), now - 100)
        newest = create_recording(store, datetime(2026, 1, 1, 11, 0, 0), now)
        store.prune(0)
        assert store.list() == [newest]

    def test_prune_keeps_recordings_within_retention(self, store: RecordingStore):
        now = time.time()
        create_recording(store, datetime(2026, 1, 1, 9, 0, 0), now - 20 * 60)
        recent = create_recording(store, datetime(2026, 1, 1, 10, 0, 0), now - 5 * 60)
        newest = create_recording(store, datetime(2026, 1, 1, 11, 0, 0), now)
        store.prune(15 * 60)
        assert store.list() == [newest, recent]

    def test_prune_keeps_newest_even_if_expired(self, store: RecordingStore):
        newest = create_recording(store, datetime(2026, 1, 1, 11, 0, 0), time.time() - 3600)
        store.prune(60)
        assert store.list() == [newest]
        store.prune(60, keep_newest=False)
        assert store.list() == []

    def test_cleanup_all(self, store: RecordingStore):
        now = time.time()
        create_recording(store, datetime(2026, 1, 1, 10, 0, 0), now - 100)
        create_recording(store, datetime(2026, 1, 1, 11, 0, 0), now)
        store.cleanup_all()
        assert store.list() == []
        assert store.exists() is False


def test_same_second_takes_and_active_readers_survive_retention(store):
    now = time.time()
    when = datetime.now()
    first = create_recording(store, when, now - 30)
    second = create_recording(store, when, now)
    assert first != second
    partial = Path(first + ".part")
    partial.touch()
    os.utime(partial, (now - 30, now - 30))
    store.retain(first)
    store.retain(first)
    store.release(first)
    store.prune(0)
    assert store.list() == [second, first] and partial.exists()
    store.release(first)
    store.prune(0)
    assert store.list() == [second] and not partial.exists()
