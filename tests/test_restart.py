"""Restarting the app: a new instance that cannot launch must leave this one running."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from app import application  # noqa: E402
from app.application import WhisperTyperApp  # noqa: E402


def make_app(ctx):
    """Use the real shutdown path without installing listeners or opening devices."""
    app = WhisperTyperApp.__new__(WhisperTyperApp)
    application.QObject.__init__(app)
    app.ctx = ctx
    ctx.config.update(api_endpoint="https://test.invalid/api", transcription_key_profile_id="none")
    app._closing = False
    app.workers = application.WorkerThreads()
    app._file_log_handler = None
    for name in ("recording", "hotkeys", "settings", "tray", "local_engine", "text_output", "warmup", "sound_player"):
        setattr(app, name, Mock())
    app.settings.isVisible.return_value = False
    app.settings.connection_test_running = False
    app.warmup.http.running = False
    app.pipeline = application.TranscriptionPipeline(ctx, app.text_output, app.warmup, app.workers)
    return app


def test_a_failed_launch_keeps_this_instance_running(monkeypatch, app_context):
    """Regression: PyQt6 returns ``(False, -1)``, a truthy tuple, so the failure quit the app."""
    monkeypatch.setattr(application.QProcess, "startDetached", lambda *_args: (False, -1))
    quit_app = Mock()
    monkeypatch.setattr(application.QApplication, "instance", lambda: Mock(quit=quit_app))
    app = make_app(app_context)
    app.restart_app()
    assert app.workers.accepting and not app.pipeline.closing
    quit_app.assert_not_called()
    app.local_engine.shutdown.assert_not_called()
    app.hotkeys.restart.assert_called_once()
    app.recording.apply_settings.assert_called_once()


def test_quit_waits_for_blocked_request_without_late_delivery(qapp, app_context, tmp_path, monkeypatch):
    import threading

    import httpx

    from tests.test_recording_pipeline import wait_until

    gate = threading.Event()
    entered = threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        gate.wait(5)
        return httpx.Response(200, json={"text": "late"})

    monkeypatch.setattr("app.services.transcription.request", blocked)
    closed = Mock()
    monkeypatch.setattr(application, "close_transport", closed)
    monkeypatch.setattr(application.QApplication, "quit", Mock())
    app = make_app(app_context)
    app.ctx.config.update(quit_without_confirmation=True, transcription_second_pass="off")
    path = tmp_path / "test.wav"
    path.write_bytes(b"test")
    app.pipeline.start(str(path))
    try:
        wait_until(entered.is_set)
        app.quit_app()
        closed.assert_not_called()
    finally:
        gate.set()
        wait_until(lambda: not app.workers.running)
    wait_until(lambda: closed.called)
    app.text_output.insert.assert_not_called()
