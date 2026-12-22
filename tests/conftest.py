"""Shared test hygiene: windows a test module leaves open are deleted when the module ends.

Without this, every settings window, balloon and palette a module creates stays alive for the
rest of the run (hundreds of windows, ~14,000 widgets), and each later stylesheet change has to
repolish all of them, which made the Qt tests slower and slower. Module scope keeps the windows
of module-scoped fixtures alive while their tests run.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
from typing import Dict, Iterator, Optional, Set
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QApplication
except ImportError:  # The lightweight CI matrix runs without Qt.
    QApplication = None  # type: ignore[assignment,misc]


@pytest.fixture(scope="session", autouse=True)
def _noninteractive_windows_errors():
    """Let pytest report a crashed worker without blocking on a Windows error dialog."""
    if os.name != "nt":
        yield
        return
    import ctypes

    kernel = ctypes.windll.kernel32
    previous = kernel.GetErrorMode()
    kernel.SetErrorMode(previous | 0x0002)  # SEM_NOGPFAULTERRORBOX
    try:
        yield
    finally:
        kernel.SetErrorMode(previous)


def _reset_singletons() -> None:
    """Forget the shared overlay/balloon instances, whose windows were just deleted."""
    from app.ui.floating_buttons import FloatingButtonWindow, RecordingPromptOverlay
    from app.ui.tooltip import MouseFollowerTooltip

    for cls in (FloatingButtonWindow, RecordingPromptOverlay, MouseFollowerTooltip):
        cls._instance = None


@pytest.fixture(autouse=True)
def _keep_real_microphones_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test take must never open this computer's input devices (tests run the scout directly)."""
    if importlib.util.find_spec("pyaudio") is None:  # The lightweight CI matrix runs without PyAudio.
        return
    from app.audio.mic_scout import MicrophoneScout

    monkeypatch.setattr(MicrophoneScout, "start", lambda _self: None)


@pytest.fixture(autouse=True)
def run_key(monkeypatch: pytest.MonkeyPatch) -> Dict[str, str]:
    """A test never reads or writes this computer's start at login: the Run key value lives in a dict."""
    from app.platform import autostart

    values: Dict[str, str] = {}

    def write(command_line: Optional[str]) -> None:
        if command_line is None:
            values.pop(autostart.VALUE_NAME, None)
        else:
            values[autostart.VALUE_NAME] = command_line

    monkeypatch.setattr(autostart, "_read_run_value", lambda: values.get(autostart.VALUE_NAME))
    monkeypatch.setattr(autostart, "_write_run_value", write)
    return values


def _windows_now() -> Set[int]:
    """IDs of the open top-level windows (none without a Qt application)."""
    app = QApplication.instance() if QApplication is not None else None
    return set(map(id, app.topLevelWidgets())) if app is not None else set()


def _delete_windows_opened_since(before: Set[int]) -> None:
    """Close and really delete every top-level window that is not in ``before``."""
    app = QApplication.instance() if QApplication is not None else None
    if app is None:
        return
    leftovers = [widget for widget in app.topLevelWidgets() if id(widget) not in before]
    for widget in leftovers:
        widget.close()
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    app.processEvents()
    _reset_singletons()


@pytest.fixture(autouse=True, scope="module")
def _delete_leftover_windows() -> Iterator[None]:
    before = _windows_now()
    yield
    _delete_windows_opened_since(before)


@pytest.fixture
def delete_windows_after_test() -> Iterator[None]:
    """Opt-in for modules that build a settings window per test: each test's windows go right away."""
    before = _windows_now()
    yield
    _delete_windows_opened_since(before)


@pytest.fixture(scope="session")
def qapp():
    """Keep one application alive per worker, even when running a single Qt module."""
    if QApplication is None:
        pytest.skip("PyQt6 is not installed")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def settings_window(qapp, tmp_path: Path, delete_windows_after_test, monkeypatch, request):
    """Build the real form with isolated settings. A second open reads the saved file."""
    from app.audio.store import RecordingStore
    from app.context import AppContext
    from app.core.config_store import ConfigStore
    from app.core.hotkeys import normalize_hotkey_string
    from app.ui.settings.window import SettingsWindow

    # Only the probe test needs to simulate a local FFmpeg installation.
    monkeypatch.setattr("app.ui.settings.transcription_page.resolve_ffmpeg", lambda _path: None)
    path = tmp_path / "config.json"

    def open_window(**config):
        if not path.exists():
            path.write_text(json.dumps({"ui_language": "en", **config}), encoding="utf-8")
        ctx = AppContext(ConfigStore(str(path), normalize_hotkey_string), RecordingStore(str(tmp_path)))
        window = SettingsWindow(
            ctx,
            recording=Mock(selectable_input_devices=Mock(return_value=[])),
            hotkeys=Mock(capturing=False),
            files=Mock(log_file_exists=Mock(return_value=False)),
            quit_app=Mock(),
        )
        # The standalone form owns its controller. Stop child processes before Qt deletes the form.
        request.addfinalizer(window.local_engine.shutdown)
        return window

    return open_window


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A disposable checkout with a fixed identity for commits and annotated tags."""
    from app.services.gitutil import git_available
    from tests.git_repo import git

    if not git_available():
        pytest.skip("git is not installed")
    git(tmp_path, "init", "--quiet", "--initial-branch=main")
    git(tmp_path, "config", "user.name", "bjspi")
    git(tmp_path, "config", "user.email", "43368639+bjspi@users.noreply.github.com")
    return tmp_path


@pytest.fixture
def app_context(qapp, tmp_path):
    """Controller tests get independent defaults, a temporary recording store and no disk settings."""
    from app.audio.store import RecordingStore
    from app.context import AppContext
    from app.core.constants import DEFAULT_CONFIG

    config = copy.deepcopy(DEFAULT_CONFIG)
    store = Mock(load_warnings=[], load=Mock(return_value=(config, False)), save=Mock(return_value=True))
    ctx = AppContext(store, RecordingStore(str(tmp_path)))
    ctx.notifier = Mock()
    ctx.save_config_keys = Mock()
    return ctx
