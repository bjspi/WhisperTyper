"""Tray menu and expert mode: the expert tools leave the menu while it is off."""

from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import MagicMock, Mock

import pytest

QtWidgets = pytest.importorskip("PyQt6.QtWidgets")

from app.audio.store import RecordingStore  # noqa: E402
from app.context import AppContext  # noqa: E402
from app.controllers import tray as tray_module  # noqa: E402
from app.controllers.local_engine import LOCAL_ENGINE_SUPPORTED  # noqa: E402
from app.controllers.transcription import HistoryEntry  # noqa: E402
from app.core.config_store import ConfigStore  # noqa: E402
from app.core.expert_mode import expert_mode_shown  # noqa: E402
from app.core.hotkeys import normalize_hotkey_string  # noqa: E402
from app.ui import theme  # noqa: E402

pytestmark = pytest.mark.usefixtures("delete_windows_after_test")


def _make_tray(tmp_path, monkeypatch, *, expert_mode, **config):
    """A built tray for the given expert mode; the updater never asks GitHub."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"ui_language": "en", "expert_mode": expert_mode, **config}), encoding="utf-8")
    ctx = AppContext(ConfigStore(str(path), normalize_hotkey_string), RecordingStore(str(tmp_path)))
    monkeypatch.setattr(tray_module, "GitUpdater", lambda _parent: MagicMock(root=None))
    settings = Mock(theme_palette=lambda: theme.palette(False))
    controller = tray_module.TrayController(
        ctx,
        QtWidgets.QWidget(),
        settings,
        recording=Mock(is_recording=False),
        pipeline=Mock(history=[]),
        files=Mock(log_file_exists=Mock(return_value=True)),
        restart=Mock(),
        quit_app=Mock(),
    )
    controller.build()
    return controller


def _expert_tools(controller):
    return (controller.open_config_action, controller.open_log_action, controller.mark_bad_action)


def test_expert_mode_off_hides_and_disables_the_expert_tools(qapp, tmp_path, monkeypatch):
    controller = _make_tray(tmp_path, monkeypatch, expert_mode=False)
    for action in _expert_tools(controller):
        assert not action.isVisible() and not action.isEnabled()  # a hidden badge key must not trigger it
    assert controller.play_action.isVisible() and controller.retranscribe_action.isVisible()


def test_the_menu_follows_expert_mode_when_it_opens(qapp, tmp_path, monkeypatch):
    controller = _make_tray(tmp_path, monkeypatch, expert_mode=False)
    controller._ctx.config["expert_mode"] = True
    controller.tray_menu.aboutToShow.emit()
    assert all(action.isVisible() for action in _expert_tools(controller))
    assert controller.open_config_action.isEnabled()


def test_expert_mode_defaults_to_shown():
    assert expert_mode_shown({})
    assert not expert_mode_shown({"expert_mode": False})


def _provider_entries(controller):
    controller.tray_menu.aboutToShow.emit()
    return {action.text(): action for action in controller._provider_menu.actions()}


def test_the_provider_submenu_switches_between_the_ready_providers_in_expert_mode(qapp, tmp_path, monkeypatch):
    controller = _make_tray(
        tmp_path,
        monkeypatch,
        expert_mode=True,
        tray_transcription_providers=True,
        api_endpoint="https://api.groq.com/openai/v1/audio/transcriptions",
        transcription_custom_url="http://127.0.0.1:9/v1/audio/transcriptions",
        transcription_key_profile_id="c1",
        api_key_profiles=[
            {"id": "g1", "name": "Groq", "provider": "groq", "key": "gsk-test-0000"},
            {"id": "c1", "name": "Server", "provider": "custom", "key": "custom-test-key"},
        ],
    )
    entries = _provider_entries(controller)
    assert controller._provider_menu_action.isVisible()
    # The selector's providers; one without a key is greyed out, Local turns its engine on when chosen.
    expected = {"Groq", "Custom", "OpenAI (not set up)"} | ({"Local (this PC)"} if LOCAL_ENGINE_SUPPORTED else set())
    assert set(entries) == expected
    assert not entries["OpenAI (not set up)"].isEnabled() and entries["Custom"].isEnabled()
    entries["Custom"].trigger()
    controller._settings.select_transcription_provider.assert_called_once_with("custom")

    controller._ctx.config["expert_mode"] = False
    _provider_entries(controller)
    assert not controller._provider_menu_action.isVisible() and not controller._provider_menu_action.isEnabled()


def test_rebuilding_the_tray_deletes_the_old_submenus(tmp_path, monkeypatch, qapp):
    """Regression: submenus belonged to the window, so every language or theme change leaked them."""
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent

    controller = _make_tray(tmp_path, monkeypatch, expert_mode=False)
    old_submenu = controller._provider_menu
    controller.build()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    assert sip.isdeleted(old_submenu)
    controller.hide()


def test_the_tray_copies_earlier_transcriptions_and_the_original_of_the_last(qapp, tmp_path, monkeypatch):
    controller = _make_tray(tmp_path, monkeypatch, expert_mode=False)
    assert not controller._history_menu_action.isEnabled() and not controller.copy_original_action.isVisible()
    at = datetime(2026, 1, 2, 9, 5)
    controller._pipeline.history = [HistoryEntry("polished", "raw", at), HistoryEntry("Q & A\nlong " + "x" * 200, "", at)]
    controller.tray_menu.aboutToShow.emit()
    older = controller._history_menu.actions()[1]
    assert older.text().startswith("09:05   Q && A long")
    older.trigger()
    controller._pipeline.copy_from_history.assert_called_with(controller._pipeline.history[1].text)
    controller.copy_original_action.trigger()
    controller._pipeline.copy_from_history.assert_called_with("raw")


def test_letters_of_closed_submenus_work_in_the_open_tray_menu(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    controller = _make_tray(tmp_path, monkeypatch, expert_mode=False)
    (tmp_path / "config.json").touch()
    monkeypatch.setattr(controller._ctx.recordings, "exists", lambda: True)
    controller._pipeline.history = [HistoryEntry("newest", "raw", datetime.now()), HistoryEntry("older", "", datetime.now())]
    menu = controller.tray_menu
    menu.aboutToShow.emit()
    QTest.keyClick(menu, Qt.Key.Key_M)  # Last Recording > Play
    controller._files.play_latest_recording.assert_called_once()
    QTest.keyClick(menu, Qt.Key.Key_2)  # Recent Transcriptions > second entry
    controller._pipeline.copy_from_history.assert_called_once_with("older")
    QTest.keyClick(controller._history_menu, Qt.Key.Key_N)  # A letter of another submenu, from inside an open one.
    controller._restart.assert_called_once()
    QTest.keyClick(menu, Qt.Key.Key_O)  # Hidden without expert mode.
    controller._files.open_config_file.assert_not_called()


def test_accelerators_are_unique_across_the_tray_menus(qapp, tmp_path, monkeypatch):
    controller = _make_tray(tmp_path, monkeypatch, expert_mode=True)
    menus = [controller.tray_menu, *(action.menu() for action in controller.tray_menu.actions() if action.menu())]
    keys = [action.data() for menu in menus for action in menu.actions() if action.data()]
    assert len(keys) == len(set(keys))
