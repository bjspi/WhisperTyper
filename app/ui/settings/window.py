"""The settings window: composes the pages, loads/saves the form and announces changes."""

from __future__ import annotations

import copy
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from PyQt6 import uic
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QCloseEvent
from PyQt6.QtWidgets import QApplication, QSizePolicy, QStyle

from app.audio.playback import WavPlayer
from app.context import AppContext
from app.controllers.file_actions import FileActions
from app.controllers.hotkeys import HotkeyController
from app.controllers.local_engine import LOCAL_ENGINE_SUPPORTED, LocalEngineController
from app.controllers.recording import RecordingController
from app.core.api_keys import rephrasing_enabled
from app.core.config_diff import describe_changes
from app.core.constants import WINDOW_MIN_HEIGHT, WINDOW_MIN_WIDTH
from app.core.env import is_MACOS
from app.core.hotkeys import is_clipboard_shortcut, normalize_hotkey_string, pretty_hotkey
from app.core.paths import resource_path
from app.core.replacements import ReplacementError, Replacements
from app.ui import message_dialog, theme
from app.ui.api_keys import ApiKeysTab
from app.ui.connection_tester import ConnectionTester
from app.ui.local_engine_tab import LocalEngineTab
from app.ui.replacements import ReplacementsTab
from app.ui.settings.api_page import ApiPage
from app.ui.settings.autosave import Autosave
from app.ui.settings.bindings import PLATFORMS, load_bindings, save_bindings
from app.ui.settings.general_page import GeneralPage
from app.ui.settings.modern_chrome import CHROME_WIDTH, ModernChrome
from app.ui.settings.modern_prompts import ModernPromptsPage
from app.ui.settings.recording_page import RecordingPage
from app.ui.settings.texts import apply_texts
from app.ui.settings.theme_page import ThemePage
from app.ui.settings.transcription_page import TranscriptionPage
from app.ui.settings.widgets import SliderWheelToScrollArea, compact_layouts, fit_button_to_captions
from app.ui.transformations_tab import InstructionControls, TransformationsEditor
from app.ui.tray_icons import app_icon

#: Default window width on first launch (the height default lives in the config).
_DEFAULT_WINDOW_WIDTH = 760


class SettingsWindow(ApiPage, TranscriptionPage, RecordingPage, GeneralPage, ThemePage, ModernChrome, ModernPromptsPage):
    """Settings form; the runtime components react to its signals instead of being driven from here."""

    #: Changed settings were written to the config (and disk).
    saved = pyqtSignal()
    #: Saved hotkeys differ from the running listeners' (not emitted on macOS, which asks for a restart).
    hotkeys_changed = pyqtSignal()
    #: The UI language changed; other translated surfaces (tray menu) rebuild.
    language_changed = pyqtSignal()

    def __init__(
        self,
        ctx: AppContext,
        *,
        recording: RecordingController,
        hotkeys: HotkeyController,
        files: FileActions,
        quit_app: Callable[[], None],
        local_engine: Optional[LocalEngineController] = None,
    ) -> None:
        """Build the window from main_window.ui and load the saved configuration into it."""
        super().__init__()
        self.ctx = ctx
        self.config = ctx.config
        self.translator = ctx.translator
        self._recording = recording
        self._hotkeys = hotkeys
        self._files = files
        self._quit_app = quit_app
        self.local_engine = local_engine or LocalEngineController(ctx)

        uic.loadUi(resource_path("resources", "main_window.ui"), self)
        self._build_window_actions()

        # Pages and controls the .ui file does not contain.
        self._api_keys_tab = ApiKeysTab(self.config["api_key_profiles"], self.translator, self)
        self._api_keys_tab.groq_rotation.setChecked(self.config["groq_key_rotation"])
        # Tab order: API providers, API keys, Local transcription, Prompts, Replacements, General.
        self.tabs.insertTab(self.tabs.indexOf(self.transcription_tab) + 1, self._api_keys_tab, "")
        self._local_engine_tab = LocalEngineTab(ctx, self.local_engine, self.translator, self)
        if LOCAL_ENGINE_SUPPORTED:
            self.tabs.insertTab(self.tabs.indexOf(self._api_keys_tab) + 1, self._local_engine_tab, "")
        else:
            self._local_engine_tab.hide()  # macOS: no local engine; the page stays only for the form logic
        self._replacements_tab = ReplacementsTab(
            self.config["replacements_rules"], self.config["replacements_enabled"], self.translator, self
        )
        self.tabs.insertTab(self.tabs.indexOf(self.general_tab), self._replacements_tab, "")
        self._init_transcription_page()
        self._build_recording_controls()
        self._build_general_page()
        self._init_transformations_page()

        load_bindings(self, self.config)
        self.hotkey_display.setText(self.config["hotkey"])
        self.pr_hotkey_display.setText(self.config["post_rephrase_hotkey"])

        # Live behaviour, connected after loading so the saved values do not trigger handlers.
        self._connect_transcription_page()
        self._connect_recording_controls()
        self._connect_general_page()
        self._init_api_settings()
        self.config["post_rephrasing_entries"] = self._transformations.entries()  # normalized once
        self._connection_tester = ConnectionTester(self)
        self.test_transcription_api_button.clicked.connect(self._connection_tester.test_transcription)
        self.test_rephrasing_api_button.clicked.connect(self._connection_tester.test_rephrasing)
        self.test_internet_button.clicked.connect(self._connection_tester.test_internet)
        self.set_hotkey_button.clicked.connect(lambda: self._hotkeys.start_capture(self.hotkey_display, self.set_hotkey_button))
        self.set_pr_hotkey_button.clicked.connect(lambda: self._hotkeys.start_capture(self.pr_hotkey_display, self.set_pr_hotkey_button))
        self.liveprompt_help_button.setFixedSize(22, 22)  # Rendered as a round "?" badge by the theme.
        self.liveprompt_help_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.liveprompt_help_button.clicked.connect(self.show_liveprompt_help)
        if is_MACOS:
            # Trackpad scrolling over a slider should scroll the page, not change the temperature.
            SliderWheelToScrollArea(self.transcription_temp_slider, self.transcription_scroll_area)
            SliderWheelToScrollArea(self.rephrasing_temp_slider, self.transcription_scroll_area)
        self._build_footer()
        self._install_modern_chrome()
        self._init_playback()
        self.aac_bitrates_ready.connect(self._apply_aac_bitrates)
        ctx.files_changed.connect(self.refresh_actions)

        icon = app_icon()
        style = self.style()
        if icon.isNull() and style is not None:
            icon = style.standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
        self.setWindowIcon(icon)
        self.apply_theme()
        compact_layouts(self)
        theme.round_combo_popups(self)
        self._build_modern_rows()
        self._apply_expert_mode()  # also refreshes the API state: the sidebar follows a switched-off rephrasing
        self.retranslate_ui()
        self.refresh_actions()
        self._show_save_state()
        # Last, so loading the saved values is not an edit.
        self._autosave = Autosave(self.tabs, self.save_settings)
        self._api_keys_tab.profiles_changed.connect(self._autosave.edited)
        self._transformations.changed.connect(self._autosave.edited)
        self.recording_palette_languages_selector.selection_changed.connect(self._autosave.edited)

        # Enforce a minimum window size and restore the last size.
        # The minimum width includes the sidebar (see ``_install_modern_chrome``).
        self.setMinimumHeight(WINDOW_MIN_HEIGHT)
        try:
            width = max(int(self.config.get("window_width", _DEFAULT_WINDOW_WIDTH)), WINDOW_MIN_WIDTH)
            height = max(int(self.config.get("window_height", WINDOW_MIN_HEIGHT)), WINDOW_MIN_HEIGHT)
        except (TypeError, ValueError):
            width, height = _DEFAULT_WINDOW_WIDTH, WINDOW_MIN_HEIGHT
        self.resize(width + CHROME_WIDTH, height)
        self.fit_height_to_pages()

    def _build_window_actions(self) -> None:
        """The actions of the sidebar's More menu (captions come from retranslate, icons from the theme)."""
        for attr, handler in (
            ("open_config_action", self._files.open_config_file),
            ("open_log_file_action", self._files.open_log_file),
            ("exit_action", self._quit_app),
            ("about_action", self.show_about_dialog),
            ("github_action", self._files.open_github_link),
        ):
            action = QAction("", self)
            action.triggered.connect(lambda _checked=False, handler=handler: handler())
            setattr(self, attr, action)

    def _init_playback(self) -> None:
        """The sidebar's play button plays the last recording in the app."""
        self._player = WavPlayer()
        self._playback_generation = 0
        self._playing_path: Optional[str] = None
        self.play_button.clicked.connect(self._toggle_playback)
        self.playback_finished.connect(self._on_playback_finished)
        # The microphone would record the playback from the speakers: stop it when a recording starts.
        self._recording.state_changed.connect(self._stop_playback_for_recording)

    def _build_footer(self) -> None:
        """Footer row: the Prompts tab's add/remove buttons share the line with the save state."""
        self.save_state_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.footer_row.setStretch(self.footer_row.indexOf(self.save_state_label), 1)
        self.tabs.currentChanged.connect(self._update_footer_buttons)
        self._update_footer_buttons()

    def _update_footer_buttons(self, *_args: object) -> None:
        """The add/remove buttons act on the prompt list, so they show only on the Prompts tab."""
        on_prompts = self.tabs.currentWidget() is self.post_rephrasing_tab
        self.post_rp_add_btn.setVisible(on_prompts)
        self.post_rp_remove_btn.setVisible(on_prompts)

    def _init_transformations_page(self) -> None:
        """Prompt editor on the Prompts tab."""
        # Description texts take minimal height; the editor splitter takes the rest.
        for label in (self.transformations_tab_description_label, self.transformations_unavailable_label, self.transformations_info_label):
            label.setSizePolicy(label.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Maximum)
        self.splitter.setSizePolicy(self.splitter.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Expanding)
        self._transformations = TransformationsEditor(
            self.config.get("post_rephrasing_entries", []),
            self.translator,
            splitter=self.splitter,
            list_placeholder=self.post_rp_list_placeholder,
            caption_edit=self.post_rp_caption_edit,
            text_label=self.text_label,
            text_edit=self.post_rp_text_edit,
            show_during_recording=self.post_rp_show_during_recording_checkbox,
            auto_apply=self.post_rp_auto_apply_checkbox,
            instruction=InstructionControls(
                active=self.post_rp_instruction_enabled_checkbox,
                options=self.post_rp_instruction_options,
                trigger_enabled=self.liveprompt_enabled_checkbox,
                trigger_words=self.liveprompt_trigger_words_input,
                scan_depth=self.liveprompt_trigger_scan_depth_input,
                strip_trigger=self.liveprompt_strip_trigger_checkbox,
                selection_context=self.rephrase_context_checkbox,
            ),
            add_button=self.post_rp_add_btn,
            remove_button=self.post_rp_remove_btn,
            selection_context_supported=PLATFORMS["not_macos"],
        )
        self.post_rp_list = self._transformations.list

    def refresh_actions(self) -> None:
        """Enable the file actions only when their files exist."""
        self.open_log_file_action.setEnabled(self._files.log_file_exists())
        latest = self.ctx.recordings.latest()
        self.play_button.setEnabled(latest is not None)
        if self._playing_path is not None and self._playing_path != latest:
            # A new recording replaced the one playing: the button belongs to the newest recording.
            self._stop_playback()

    # --- Playback of the last recording (sidebar button) --------------------------------
    def _toggle_playback(self) -> None:
        """Play the newest recording in the app, or stop the running playback."""
        if self._playing_path is not None:
            self._stop_playback()
            return
        latest = self.ctx.recordings.latest()
        if latest is None:
            return
        self._playback_generation += 1
        generation = self._playback_generation
        self._playing_path = latest
        self.set_playback_active(True)
        logging.info("recording_playback start file=%s", os.path.basename(latest))
        self._player.play(latest, lambda: self.playback_finished.emit(generation))

    def _stop_playback(self) -> None:
        """Stop playing and show Play again."""
        if self._playing_path is not None:
            logging.info("recording_playback stop file=%s", os.path.basename(self._playing_path))
        self._player.stop()
        self._playback_generation += 1  # the stopped playback's completion no longer applies
        self._playing_path = None
        self.set_playback_active(False)

    def _stop_playback_for_recording(self, recording: bool) -> None:
        """Stop a running playback as soon as a recording starts."""
        if recording and self._playing_path is not None:
            self._stop_playback()

    def _on_playback_finished(self, generation: int) -> None:
        """GUI thread: the recording played to its end."""
        if generation == self._playback_generation:
            self._playing_path = None
            self.set_playback_active(False)

    # --- Save ----------------------------------------------------------------------------
    def save_settings(self) -> None:
        """Store the form (see ``Autosave``); ``saved`` lets the runtime apply it.

        What cannot be used keeps its saved value and is named in the footer.
        """
        if self._hotkeys.capturing:
            self._autosave.edited()  # the hotkey field only shows a preview yet
            return
        problems: List[str] = []
        before = copy.deepcopy(self.config)
        raw_rules = self._replacements_tab.editor.toPlainText()
        try:
            Replacements(raw_rules)
            self.config["replacements_rules"] = raw_rules
        except ReplacementError as error:
            problems.append(self.translator.tr("replacements_invalid", line=error.line))
        self.config["replacements_enabled"] = self._replacements_tab.enabled.isChecked()
        self._save_api_settings()
        save_bindings(self, self.config)
        self._save_transcription_prompts()
        self._local_engine_tab.save(self.config)
        self._save_recording_controls()
        self.config["post_rephrasing_entries"] = self._transformations.entries()
        rejected_hotkey = self._restore_clipboard_hotkeys()
        hotkeys_changed = self._apply_pending_hotkeys()
        if before != self.config or not self.ctx.last_save_ok:
            self._store_changes(before, hotkeys_changed)
        if not self.ctx.last_save_ok:
            problems.append(self.translator.tr("config_save_failed_message", error=self.ctx.save_error()))
        self._show_save_state(problems, self._collect_validation_warnings(self.model_dropdown.currentText().strip()))
        if rejected_hotkey:
            message_dialog.inform(
                self,
                self.translator.tr("hotkey_clipboard_conflict_title"),
                self.translator.tr("hotkey_clipboard_conflict_text", hotkey=rejected_hotkey),
                self.translator.tr("ok_button"),
                message_dialog.WARNING,
            )

    def _store_changes(self, before: Dict[str, Any], hotkeys_changed: bool) -> None:
        """Write the changed config and have the running components apply it."""
        # Push-to-talk needs the key-up, which an OS-registered hotkey never reports: the
        # listeners are rebuilt for the new mode.
        hotkeys_changed |= bool(before.get("push_to_talk")) != bool(self.config.get("push_to_talk"))
        # Switched off, the rephrase hotkey is not registered at all.
        hotkeys_changed |= rephrasing_enabled(before) != rephrasing_enabled(self.config)
        self.ctx.save_config()
        logging.info("settings_saved changes: %s", describe_changes(before, self.config))
        self.update_hotkey_badge()
        if hotkeys_changed:
            self.hotkeys_changed.emit()
        self.saved.emit()

    def flush_edits(self) -> None:
        """Save an edit that is still waiting, e.g. in the field being typed in, before the app quits."""
        self._hotkeys.cancel_capture()
        self._autosave.flush()

    def _show_save_state(self, problems: Sequence[str] = (), hints: Optional[Sequence[str]] = None) -> None:
        """The footer names what was not saved, else says "saved" with ``hints``; None: nothing was saved yet."""
        tr = self.translator.tr
        state = tr("settings_autosave_hint") if hints is None else tr("settings_saved_state")
        self.save_state_label.setText(" · ".join(problems or (state, *(hints or ()))))
        theme.set_style_state(self.save_state_label, "problem", bool(problems))

    def _restore_clipboard_hotkeys(self) -> str:
        """Select all/Copy/Paste cannot be a global hotkey: put the saved one back; returns the rejected one."""
        rejected = ""
        for field, key in ((self.hotkey_display, "hotkey"), (self.pr_hotkey_display, "post_rephrase_hotkey")):
            if is_clipboard_shortcut(field.text()):
                rejected = pretty_hotkey(normalize_hotkey_string(field.text()))
                field.setText(self.config[key])
        return rejected

    def _apply_pending_hotkeys(self) -> bool:
        """Adopt edited hotkeys; True if the running listeners must restart."""
        pending = normalize_hotkey_string(self.hotkey_display.text()) or self.hotkey_display.text().strip()
        pending_pr = normalize_hotkey_string(self.pr_hotkey_display.text()) or self.pr_hotkey_display.text().strip()
        self.hotkey_display.setText(pending)
        self.pr_hotkey_display.setText(pending_pr)
        if pending == self.config["hotkey"] and pending_pr == self.config["post_rephrase_hotkey"]:
            return False
        self.config["hotkey"] = pending
        self.config["post_rephrase_hotkey"] = pending_pr
        if is_MACOS:
            # Restarting the listener at runtime conflicts with the macOS accessibility permissions.
            message_dialog.inform(
                self,
                self.translator.tr("macos_hotkey_restart_title"),
                self.translator.tr("macos_hotkey_restart_text"),
                self.translator.tr("ok_button"),
            )
            return False
        return True

    # --- Translation and window lifecycle -----------------------------------------------
    def retranslate_ui(self) -> None:
        """Apply the current UI language to every text of the window."""
        tr = self.translator.tr
        self.setWindowTitle(tr("window_title"))
        apply_texts(self, tr)
        self._retranslate_recording_controls()
        self.transformations_info_label.setText(tr("transformations_info", max_entries=self._transformations.max_entries))
        self._transformations.retranslate()
        self._api_keys_tab.retranslate_ui()
        self._local_engine_tab.retranslate_ui()
        self._replacements_tab.retranslate_ui()
        self._retranslate_api_settings()
        self._retranslate_general_page()
        self._retranslate_transcription_page()
        # Test buttons show "testing…" while running; a fixed width keeps the slider/proxy field still.
        for button in (self.test_internet_button, self.test_transcription_api_button, self.test_rephrasing_api_button):
            fit_button_to_captions(button, tr("api_test_testing_button"))
        self._update_recording_format_controls()
        self._render_ffmpeg_status()
        self._refresh_api_state()
        # The texts table sets the general temperature tooltip; models without temperature say why.
        self._update_prompt_token_counter()
        self.update_hotkey_badge()
        self._retranslate_modern_chrome()  # page titles and subtitles too
        self._show_save_state()
        self.language_changed.emit()

    def show_window(self) -> None:
        """Bring the window reliably to the foreground and log its geometry."""
        t0 = time.perf_counter()
        self.refresh_start_at_login_switch()
        try:
            if self.isMinimized():
                self.showNormal()
            else:
                self.show()
            self.raise_()
            self.activateWindow()
            t_shown = time.perf_counter()
            # show() returns before the first paint happens; flush pending events so the timing
            # below reflects the real time until the window is actually rendered.
            QApplication.processEvents()
            t_painted = time.perf_counter()
            logging.info(
                "show_settings_window timing: show/raise/activate=%.0fms, first_paint_flush=%.0fms, total=%.0fms",
                (t_shown - t0) * 1000,
                (t_painted - t_shown) * 1000,
                (t_painted - t0) * 1000,
            )

            geo = self.geometry()
            frame = self.frameGeometry()
            screen = QApplication.screenAt(frame.center()) or QApplication.primaryScreen()
            screen_info = ""
            if screen:
                sg = screen.availableGeometry()
                screen_info = f", screen='{screen.name()}' available=({sg.x()},{sg.y()},{sg.width()}x{sg.height()})"
            logging.info(
                "Settings window shown: "
                f"visible={self.isVisible()}, active={self.isActiveWindow()}, minimized={self.isMinimized()}, "
                f"geometry=({geo.x()},{geo.y()},{geo.width()}x{geo.height()}), "
                f"frame=({frame.x()},{frame.y()},{frame.width()}x{frame.height()})"
                f"{screen_info}"
            )
        except Exception as e:
            logging.error(f"Failed to show settings window: {e}")

        # Refresh the mic list AFTER the window is visible, on the next event-loop tick, so a slow
        # PyAudio enumeration never blocks the window from appearing.
        QTimer.singleShot(0, self.populate_input_devices)

    @property
    def connection_test_running(self) -> bool:
        """Keep the shared HTTP pool alive through a settings connection test."""
        return self._connection_tester.busy

    def show_local_engine(self) -> None:
        """Open the window on the local transcription page."""
        self.tabs.setCurrentWidget(self._local_engine_tab)
        self.show_window()

    def show_transformations(self) -> None:
        """Open the window directly on the transformations templates tab."""
        self.tabs.setCurrentWidget(self.post_rephrasing_tab)
        self.show_window()

    def closeEvent(self, event: QCloseEvent | None) -> None:  # noqa: N802 - Qt API
        """Hide instead of quitting; save what is still waiting, remember the size and prune old recordings."""
        # An unfinished hotkey capture must restore the global listeners, or every hotkey stays dead.
        self.flush_edits()
        try:
            # The width excludes the sidebar: it is the width of the pages.
            self.config["window_width"] = self.width() - CHROME_WIDTH
            self.config["window_height"] = self.height()
            self.ctx.save_config_keys("window_width", "window_height")
        except Exception as e:
            logging.debug(f"Could not persist window size on close: {e}")
        if event is not None:
            event.ignore()
        self.hide()
        self.ctx.prune_recordings()
