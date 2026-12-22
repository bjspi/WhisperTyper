"""WhisperTyper composition root.

``WhisperTyperApp`` builds the shared context, the controllers and the windows, wires their
signals and owns the startup/quit lifecycle. Every component receives its collaborators in
its constructor (see docs/ARCHITECTURE.md for the layering and threading model). The process
entry point and bootstrap (single-instance lock, stderr redirect, venv re-exec, base logging)
live in ``run.py`` / ``app/bootstrap.py``.
"""

from __future__ import annotations

import logging
import os
import sys
from logging import Handler
from typing import Optional

from PyQt6.QtCore import QObject, QProcess, QTimer
from PyQt6.QtWidgets import QApplication

from app.audio.sound import SoundPlayer
from app.audio.store import RecordingStore
from app.context import AppContext
from app.controllers.file_actions import FileActions
from app.controllers.hotkeys import HotkeyController
from app.controllers.local_engine import LocalEngineController
from app.controllers.permissions import MacPermissions
from app.controllers.post_rephrase import PostRephraseController
from app.controllers.recording import RecordingController
from app.controllers.system_integration import SystemIntegration, is_new_installation
from app.controllers.text_output import TextOutput
from app.controllers.transcription import TranscriptionPipeline
from app.controllers.tray import TrayController
from app.controllers.warmup import WarmupScheduler
from app.controllers.workers import WorkerThreads
from app.core.api_keys import transcription_configured
from app.core.config_store import ConfigStore
from app.core.constants import CONFIG_FILE
from app.core.hotkeys import normalize_hotkey_string
from app.core.paths import resource_path
from app.services.http_transport import close_transport, set_ip_family
from app.services.logging_config import apply_logging_config
from app.ui import message_dialog
from app.ui.durations import BALLOON_INFO_MS, BALLOON_SHORT_MS
from app.ui.onboarding import run_onboarding
from app.ui.settings.window import SettingsWindow

# Suppress verbose DEBUG messages from the pyuic module
logging.getLogger("PyQt6.uic").setLevel(logging.WARNING)


class WhisperTyperApp(QObject):
    """Builds and connects the application's components; owns startup and shutdown."""

    def __init__(self, show_settings: Optional[int] = None) -> None:
        """Create every component, wire them together and start the listeners."""
        super().__init__()
        self.ctx = AppContext(ConfigStore(CONFIG_FILE, normalize_hotkey_string), RecordingStore())
        config = self.ctx.config
        self.ctx.prune_recordings(startup=True)
        self._file_log_handler: Optional[Handler] = None
        self.apply_logging_configuration()
        for warning in self.ctx.config_warnings:
            logging.warning(warning)
        # Before the windows exist, so they are built from the choices made here.
        # Read before the guide marks it done: a new installation starts at login by default.
        new_installation = is_new_installation(config)
        if new_installation:
            run_onboarding(self.ctx, local_supported=LocalEngineController.supported())
        set_ip_family(config.get("network_ip_family", "auto"))

        self._closing = False
        self.workers = WorkerThreads()
        self.warmup = WarmupScheduler(
            config, is_recording=lambda: self.recording.is_recording, rephrasing_first=lambda: self.recording.rephrasing_expected()
        )
        self.permissions = MacPermissions(self.ctx, dialog_parent=lambda: self.settings)
        self.text_output = TextOutput(config, self.ctx.tr, self.ctx.notifier.show, self.permissions.warn)
        # Local transcription; runs only while enabled and needed (see LocalEngineController).
        self.local_engine = LocalEngineController(self.ctx)
        self.pipeline = TranscriptionPipeline(
            self.ctx,
            self.text_output,
            self.warmup,
            self.workers,
            local_engine=self.local_engine,
            switch_provider=lambda provider: self.settings.select_transcription_provider(provider),
        )
        # Preload short sound effects & prepare reusable output streams for low latency.
        self.sound_player = SoundPlayer(resource_path)
        # Turned off, no output stream is opened (and on Windows no keepalive runs).
        self.sound_player.set_enabled(bool(config.get("play_sounds", True)))
        self.sound_player.preload(["sound_start.wav", "sound_end.wav"])
        self.recording = RecordingController(
            self.ctx,
            permissions=self.permissions,
            warmup=self.warmup,
            output=self.text_output,
            pipeline=self.pipeline,
            sounds=self.sound_player,
            open_settings=lambda: self.settings.show_window(),
            palette_anchor=lambda: self.tray.anchor(),
        )
        self.hotkeys = HotkeyController(self.ctx, self.recording, self.permissions)
        self.post_rephrase = PostRephraseController(self.ctx, self.text_output, self.pipeline)
        self.files = FileActions(self.ctx)
        # The terminal command and the Start menu entry, kept up to date at every start.
        self.system_integration = SystemIntegration(self.ctx)
        self.settings = SettingsWindow(
            self.ctx,
            recording=self.recording,
            hotkeys=self.hotkeys,
            files=self.files,
            quit_app=self.quit_app,
            local_engine=self.local_engine,
        )
        self.tray = TrayController(
            self.ctx,
            self.settings,
            self.settings,
            recording=self.recording,
            pipeline=self.pipeline,
            files=self.files,
            local_engine=self.local_engine,
            restart=self.restart_app,
            quit_app=self.quit_app,
        )
        self.tray.build()
        self.hotkeys.restart()

        # Hotkey actions arrive from listener threads (queued onto the GUI thread).
        self.hotkeys.action_triggered.connect(self._on_hotkey_action)
        self.settings.saved.connect(self._on_settings_saved)
        self.settings.hotkeys_changed.connect(self.hotkeys.restart)
        self.settings.language_changed.connect(self._on_language_changed)
        # The tray menu draws its icons in the theme's colours.
        self.settings.appearance_changed.connect(self.tray.build)
        self.settings.system_integration_changed.connect(lambda: self.system_integration.apply(report=True))
        self.settings.transcription_provider_switched.connect(self._on_transcription_provider_switched)
        self.recording.input_language_changed.connect(self.settings.select_input_language)
        # A local transcription loads the engine while the user still speaks (on demand, after an idle unload).
        self.recording.state_changed.connect(self._on_recording_state_changed)

        self.tray.set_tooltip(self.ctx.tr("tray_ready_tooltip", hotkey=config["hotkey"]))
        logging.info(f"Application started. Press '{config['hotkey']}' to start/stop recording.")
        self.ctx.notifier.show(self.ctx.tr("tray_started_message"), BALLOON_SHORT_MS)

        self.system_integration.apply(new_installation=new_installation)

        if self.recording.keep_mic_hot():
            self.recording.start_background_capture()

        QTimer.singleShot(0, self.settings.start_aac_bitrate_probe)
        if config.get("local_engine_setup_pending"):
            QTimer.singleShot(0, self.local_engine.setup_in_background)
        else:  # also when switched off: stops an engine a previous instance left running
            QTimer.singleShot(0, self.local_engine.apply_config)

        if self.permissions.startup_prompts_wanted():
            QTimer.singleShot(900, lambda: self.permissions.request_at_startup(self.recording.probe_microphone))

        # On a fresh install no API key is configured yet. Recording is impossible
        # in that state, so open the settings window right away to guide the user.
        if not transcription_configured(config):
            logging.info("No valid API key configured on startup; opening settings window.")
            QTimer.singleShot(600, self.settings.show_window)
        elif show_settings is not None:
            # A restart from the tray reopens the settings window on the tab that was open before.
            QTimer.singleShot(600, lambda: self._show_settings_tab(show_settings))

    def _show_settings_tab(self, tab: int) -> None:
        """Open the settings window on ``tab`` (Qt ignores an index that does not exist)."""
        self.settings.tabs.setCurrentIndex(tab)
        self.settings.show_window()

    def _on_recording_state_changed(self, active: bool) -> None:
        """A started recording loads the local engine meanwhile, if it is used and not loaded."""
        if active:
            self.local_engine.ensure_running()

    def _on_hotkey_action(self, action: str, detected_ns: Optional[int] = None) -> None:
        """Dispatch a hotkey action (GUI thread)."""
        if self._closing:
            return
        recording = self.recording
        if action == "transcription":
            if self.ctx.config.get("push_to_talk", False):
                if not recording.is_recording:
                    recording.push_to_talk_active = True
                    recording.toggle(detected_ns=detected_ns)
            else:
                recording.toggle(detected_ns=detected_ns)
        elif action == "stop_transcription":
            if recording.is_recording:
                recording.push_to_talk_active = False
                recording.toggle(detected_ns=detected_ns)
        elif action == "post_rephrase":
            self.post_rephrase.trigger()

    def _on_transcription_provider_switched(self) -> None:
        """The tray switched the provider: warm up its connection and start or stop the local engine."""
        self.warmup.schedule(activate=True)
        self.local_engine.apply_config()

    def _on_settings_saved(self) -> None:
        """Apply a saved form to the running components."""
        self.recording.apply_settings()
        self.sound_player.set_enabled(bool(self.ctx.config.get("play_sounds", True)))
        self.pipeline.reload_replacements()
        if self.ctx.last_save_ok:  # A failed write was already reported by the settings window.
            self.ctx.notifier.show(self.ctx.tr("settings_saved_message", hotkey=self.ctx.config["hotkey"]), BALLOON_SHORT_MS)
        self.tray.set_tooltip(self.ctx.tr("tray_ready_tooltip", hotkey=self.ctx.config["hotkey"]))
        self.apply_logging_configuration()
        set_ip_family(self.ctx.config.get("network_ip_family", "auto"))
        self.warmup.schedule(activate=True)
        self.local_engine.apply_config()
        self.ctx.files_changed.emit()

    def _on_language_changed(self) -> None:
        """Rebuild the tray menu in the new language."""
        self.tray.build()

    def apply_logging_configuration(self) -> None:
        """Apply the saved logging level, redaction and file logging."""
        self._file_log_handler = apply_logging_config(self.ctx.config, self._file_log_handler)

    def restart_app(self) -> None:
        """Drain this instance before the replacement can reclaim the lock."""
        self._shutdown(restart=True)

    def _launch_replacement(self) -> bool:
        if getattr(sys, "frozen", False):
            program, arguments = sys.executable, ["-r"]
        else:
            program, arguments = sys.executable, [os.path.abspath(sys.argv[0]), "-r"]
        if self.settings.isVisible():
            arguments += ["--show-settings", str(self.settings.tabs.currentIndex())]

        try:
            started, _pid = QProcess.startDetached(program, arguments)
            return started
        except (OSError, RuntimeError):
            return False

    def quit_app(self) -> None:
        """Quit cleanly, optionally after a confirmation dialog."""
        if self._closing:
            return
        tr = self.ctx.tr
        if not self.ctx.config.get("quit_without_confirmation", False):
            if not message_dialog.ask(
                self.settings, tr("quit_dialog_title"), tr("quit_dialog_text"), tr("quit_confirm_button"), tr("dialog_cancel_button")
            ):
                return

        self._shutdown(restart=False)

    def _shutdown(self, restart: bool) -> None:
        """Stop producers, then let Qt dispatch pending completions until the last reader leaves."""
        if self._closing:
            return
        self._closing = True
        self.pipeline.shutdown()
        self.tray.cancel_preflight()
        self.settings.setEnabled(False)
        if self.tray.tray_menu is not None:
            self.tray.tray_menu.setEnabled(False)
        self.hotkeys.stop()
        self.warmup.close()
        self.recording.abandon_prompt_selection()
        self.recording.shutdown()
        self.text_output.cancel_pending()
        self.workers.drain(
            lambda: self._finish_shutdown(restart),
            lambda: self.warmup.http.running or self.settings.connection_test_running,
            lambda: self.ctx.notifier.show(self.ctx.tr("shutdown_wait_message"), 0, spinner=True),
        )

    def _finish_shutdown(self, restart: bool) -> None:
        """Keep services recoverable until a replacement has actually started."""
        self.text_output.restore_clipboard_now()
        if restart and not self._launch_replacement():
            self.workers.accepting = True
            self.pipeline.closing = False
            self._closing = False
            self.settings.setEnabled(True)
            if self.tray.tray_menu is not None:
                self.tray.tray_menu.setEnabled(True)
            self.hotkeys.restart()
            self.recording.apply_settings()
            self.warmup.resume()
            self.ctx.notifier.show(self.ctx.tr("restart_failed_message"), BALLOON_INFO_MS)
            return
        self.local_engine.shutdown()
        close_transport()
        try:
            # Close sound playback streams + PyAudio (owned by SoundPlayer)
            self.sound_player.close()
        except Exception as e:
            logging.debug(f"Audio teardown raised during quit: {e}")
        try:
            if self._file_log_handler is not None:
                logging.getLogger().removeHandler(self._file_log_handler)
                try:
                    self._file_log_handler.close()
                except Exception:
                    pass
                self._file_log_handler = None
        except Exception as e:
            logging.debug(f"Log-handler teardown raised during quit: {e}")
        self.tray.hide()
        app = QApplication.instance()
        if app is not None:
            app.quit()
