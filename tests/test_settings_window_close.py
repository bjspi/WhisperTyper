"""The settings save themselves: choices soon, typed text once its field is left, the rest when the window closes."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtTest import QTest  # noqa: E402

from app.ui.settings.modern_chrome import CHROME_WIDTH  # noqa: E402

PROFILES = [{"id": "g1", "name": "Groq one", "provider": "groq", "key": "gsk-test-one-0000"}]


@pytest.fixture
def make_window(settings_window, tmp_path):
    def build(**config):
        window = settings_window(api_key_profiles=PROFILES, **config)
        return window, tmp_path / "config.json"

    return build


def on_disk(path):
    return json.loads(path.read_text(encoding="utf-8"))


def wait_for_save(window, qapp):
    deadline = time.monotonic() + 5
    while window._autosave._pending and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)


def test_a_choice_is_saved_without_a_button_and_only_when_it_changed_something(make_window, qapp):
    window, path = make_window(play_sounds=True)
    saved = Mock()
    window.saved.connect(saved)
    window.play_sounds_checkbox.click()
    wait_for_save(window, qapp)
    assert on_disk(path)["play_sounds"] is False
    assert window.save_state_label.text() == window.translator.tr("settings_saved_state")
    saved.assert_called_once()

    window.post_rp_list.setCurrentRow(window.post_rp_list.count() - 1)  # Reloads the editor, changes nothing.
    wait_for_save(window, qapp)
    window.close()
    saved.assert_called_once()


def test_half_typed_text_is_saved_only_after_leaving_the_field(make_window, qapp):
    window, path = make_window(proxy_url="")
    field = window.proxy_url_input
    window.tabs.setCurrentWidget(window.general_tab)
    window.show()
    window.activateWindow()
    field.setFocus()
    qapp.processEvents()
    assert qapp.focusWidget() is field
    QTest.keyClicks(field, "http://proxy")
    assert not window._autosave._timer.isActive() and on_disk(path)["proxy_url"] == ""
    window.expert_mode_checkbox.setFocus()
    wait_for_save(window, qapp)
    assert on_disk(path)["proxy_url"] == "http://proxy"


def test_closing_saves_what_is_still_waiting(make_window):
    window, path = make_window()
    window.post_rp_add_btn.click()
    window.post_rp_caption_edit.setText("New caption")
    window.ui_language_selector.setCurrentIndex(window.ui_language_selector.findData("de"))
    window.close()
    saved = on_disk(path)
    assert saved["post_rephrasing_entries"][-1]["caption"] == "New caption"
    assert saved["ui_language"] == "de"
    # The stored width leaves out the sidebar: it is the width of the pages.
    assert saved["window_width"] == window.width() - CHROME_WIDTH and saved["window_height"] == window.height()


def test_unusable_edits_keep_the_saved_value_and_are_named_while_the_rest_is_saved(make_window, monkeypatch):
    window, path = make_window(replacements_rules="croc ; Groq", hotkey="<f9>")
    dialog = Mock()
    monkeypatch.setattr("app.ui.message_dialog.inform", dialog)
    window._replacements_tab.editor.setPlainText("valid ; rule\nbroken")
    window.hotkey_display.setText("<ctrl>+c")
    window.play_sounds_checkbox.setChecked(False)
    window.save_settings()
    saved = on_disk(path)
    assert saved["replacements_rules"] == "croc ; Groq" and saved["hotkey"] == "<f9>" and saved["play_sounds"] is False
    assert window.hotkey_display.text() == "<f9>"
    dialog.assert_called_once()
    assert window.save_state_label.property("problem") is True and "2" in window.save_state_label.text()


def test_a_failed_write_is_named_and_tried_again_by_the_next_save(make_window):
    window, path = make_window(play_sounds=True)
    window.play_sounds_checkbox.setChecked(False)
    with patch.object(window.ctx._store, "save", return_value=False):
        window.save_settings()
    assert window.save_state_label.property("problem") is True and on_disk(path)["play_sounds"] is True
    window.save_settings()
    assert on_disk(path)["play_sounds"] is False and window.save_state_label.property("problem") is False


def test_removing_a_written_prompt_or_key_asks_first(make_window, monkeypatch):
    window, _path = make_window()
    answer = Mock(return_value=False)
    monkeypatch.setattr("app.ui.message_dialog.ask", answer)
    window.post_rp_add_btn.click()
    window.post_rp_text_edit.setPlainText("Translate")
    prompts, keys = window.post_rp_list.count(), window._api_keys_tab.table
    keys.selectRow(0)
    for confirmed in (False, True):
        answer.return_value = confirmed
        window.post_rp_remove_btn.click()
        window._api_keys_tab.remove_button.click()
        assert window.post_rp_list.count() == prompts - confirmed and keys.rowCount() == 1 - confirmed
    assert answer.call_count == 4


def test_save_normalizes_palette_languages_and_keeps_the_palette_pick(make_window):
    window, path = make_window(
        input_language="de", recording_palette_language_switch=True, recording_palette_languages=["fr", "de", "fr", False, "unknown", "en"]
    )
    window.language_input.setCurrentIndex(window.language_input.findData("it"))
    selector = window.recording_palette_languages_selector

    def enabled(code):
        return selector.model().item(selector.findData(code)).isEnabled()

    assert "it" in selector.checked_values() and not enabled("it")

    window.select_input_language("")
    assert window.language_input.currentData() == ""
    assert "" in selector.checked_values() and not enabled("")
    assert "it" in selector.checked_values() and enabled("it")
    with patch.object(window, "_collect_validation_warnings", return_value=[]):
        window.save_settings()
    saved = on_disk(path)
    assert saved["input_language"] == ""
    assert saved["recording_palette_language_switch"] is True
    assert saved["recording_palette_languages"] == ["", "en", "de", "fr", "it"]


def test_ffmpeg_probe_runs_once_in_the_background_and_retranslates_from_its_cache(make_window, qapp):
    probing_threads = []

    def fake_probe(_exe):
        probing_threads.append(threading.current_thread())
        return "7.1-test"

    with patch("app.ui.settings.transcription_page.probe_version", side_effect=fake_probe) as probe:
        window, _path = make_window()
        assert window.ffmpeg_status_label.text() == ""  # nothing until the probe reports
        deadline = time.monotonic() + 5
        while not window._ffmpeg_probed and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert window.ffmpeg_status_label.text() == window.translator.tr("ffmpeg_status_detected", version="7.1-test")
        assert probe.call_count == 1 and probing_threads[0] is not threading.main_thread()
        window.change_language("de")
        assert "FFmpeg erkannt: 7.1-test" in window.ffmpeg_status_label.text()
        assert probe.call_count == 1  # retranslating only re-renders the cached result
        window.ffmpeg_path_input.setText("C:/nowhere/ffmpeg.exe")
        deadline = time.monotonic() + 5
        while probe.call_count < 2 and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert probe.call_count == 2  # a typed path is probed again after the debounce pause
